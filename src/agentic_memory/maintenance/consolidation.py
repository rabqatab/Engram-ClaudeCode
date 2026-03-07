"""Consolidation engine for graph maintenance.

Handles three jobs:
1. Entity resolution / duplicate merging via embedding similarity.
2. Orphan pruning (nodes with zero edges older than a threshold).
3. Community rebuild signaling after structural changes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from agentic_memory.graph.operations import GraphOperations

logger = logging.getLogger(__name__)


@dataclass
class ConsolidationReport:
    """Summary of a consolidation run."""

    duplicates_merged: int = 0
    orphans_pruned: int = 0
    communities_rebuilt: bool = False
    details: list[dict[str, Any]] = field(default_factory=list)


class ConsolidationEngine:
    """Consolidates the knowledge graph by merging duplicates and pruning orphans."""

    def __init__(
        self,
        ops: GraphOperations,
        embeddings: Any | None = None,
    ) -> None:
        self._ops = ops
        self._embeddings = embeddings

    async def consolidate(
        self,
        similarity_threshold: float = 0.95,
        orphan_age_days: int = 30,
        rebuild_communities: bool = True,
    ) -> ConsolidationReport:
        """Run full consolidation: merge duplicates, prune orphans, signal rebuild.

        Args:
            similarity_threshold: Minimum embedding similarity to consider
                two entities as duplicates.
            orphan_age_days: Minimum age in days for an orphan node to be pruned.
            rebuild_communities: Whether to signal community rebuild after changes.

        Returns:
            A ConsolidationReport summarizing the actions taken.
        """
        report = ConsolidationReport()

        # Step 1: Entity resolution - find and merge duplicates
        await self._merge_duplicates(report, similarity_threshold)

        # Step 2: Prune orphans
        await self._prune_orphans(report, orphan_age_days)

        # Step 3: Signal community rebuild
        if rebuild_communities:
            report.communities_rebuilt = await self._rebuild_communities()

        return report

    # ------------------------------------------------------------------
    # Step 1: Duplicate detection and merging
    # ------------------------------------------------------------------

    async def _merge_duplicates(
        self, report: ConsolidationReport, similarity_threshold: float,
    ) -> None:
        """Find duplicate Entity nodes via embedding similarity and merge them."""
        # Fetch all Entity nodes with embeddings
        entities = await self._ops.client.execute(
            "MATCH (n:Entity) WHERE n.embedding IS NOT NULL "
            "RETURN elementId(n) AS id, properties(n) AS props"
        )

        if not entities:
            return

        # Build a lookup of entity id -> entity record
        entity_map: dict[str, dict[str, Any]] = {
            e["id"]: e for e in entities
        }

        # Find duplicate pairs via vector search
        duplicate_pairs: list[tuple[str, str]] = []
        for entity in entities:
            node_id = entity["id"]
            props = entity["props"]
            embedding = props.get("embedding")

            if embedding is None:
                continue

            candidates = await self._ops.vector_search(
                "entity_embedding", embedding, top_k=5,
            )

            for candidate in candidates:
                cand_id = candidate["id"]

                # Skip self-match
                if cand_id == node_id:
                    continue

                score = candidate.get("score", 0.0)
                if score >= similarity_threshold:
                    # Add as a pair (ordered to avoid duplicates)
                    pair = (min(node_id, cand_id), max(node_id, cand_id))
                    if pair not in duplicate_pairs:
                        duplicate_pairs.append(pair)

        if not duplicate_pairs:
            return

        # Build transitive clusters using union-find
        clusters = self._build_clusters(duplicate_pairs)

        # Merge each cluster
        for cluster in clusters:
            primary_id = self._select_primary(cluster, entity_map)
            secondary_ids = [nid for nid in cluster if nid != primary_id]

            for secondary_id in secondary_ids:
                await self._transfer_edges(secondary_id, primary_id)
                await self._delete_node(secondary_id)
                report.duplicates_merged += 1
                report.details.append({
                    "action": "merge",
                    "primary_id": primary_id,
                    "secondary_id": secondary_id,
                    "primary_name": entity_map.get(primary_id, {}).get("props", {}).get("name", ""),
                    "secondary_name": entity_map.get(secondary_id, {}).get("props", {}).get("name", ""),
                })

    @staticmethod
    def _build_clusters(
        pairs: list[tuple[str, str]],
    ) -> list[list[str]]:
        """Build transitive clusters from pairs using union-find.

        If A~B and B~C, they all end up in the same cluster [A, B, C].
        """
        parent: dict[str, str] = {}

        def find(x: str) -> str:
            if x not in parent:
                parent[x] = x
            while parent[x] != x:
                parent[x] = parent[parent[x]]  # path compression
                x = parent[x]
            return x

        def union(a: str, b: str) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for a, b in pairs:
            union(a, b)

        # Group by root
        groups: dict[str, list[str]] = {}
        for node in parent:
            root = find(node)
            groups.setdefault(root, []).append(node)

        return list(groups.values())

    @staticmethod
    def _select_primary(
        cluster: list[str], entity_map: dict[str, dict[str, Any]],
    ) -> str:
        """Select the primary node from a cluster.

        Strategy: node with longest description wins. On tie, earliest
        created_at is used as tiebreaker. Falls back to first in list.
        """

        def sort_key(node_id: str) -> tuple[int, str]:
            record = entity_map.get(node_id, {})
            props = record.get("props", {})
            desc_len = len(props.get("description", ""))
            # Use created_at as tiebreaker (earlier = better, so we want
            # ascending sort for created_at but descending for desc_len)
            created_at = props.get("created_at", "9999-12-31")
            return (-desc_len, created_at)

        return min(cluster, key=sort_key)

    async def _transfer_edges(self, from_id: str, to_id: str) -> None:
        """Transfer all relationships from one node to another.

        Queries all relationships on the source node, re-creates them
        pointing to/from the target node, then the caller deletes the source.
        """
        # Find all relationships on the source node
        rels = await self._ops.client.execute(
            """
            MATCH (n)-[r]-(m)
            WHERE elementId(n) = $id
            RETURN type(r) AS rel_type,
                   elementId(startNode(r)) AS start_id,
                   elementId(endNode(r)) AS end_id,
                   properties(r) AS rel_props
            """,
            {"id": from_id},
        )

        for rel in rels:
            rel_type = rel["rel_type"]
            start_id = rel["start_id"]
            end_id = rel["end_id"]
            rel_props = rel.get("rel_props", {})

            # Determine the new start and end
            if start_id == from_id:
                new_start = to_id
                new_end = end_id
            else:
                new_start = start_id
                new_end = to_id

            # Skip if both ends would be the same node (self-loop after merge)
            if new_start == new_end:
                continue

            # Create the new relationship
            await self._ops.client.execute_write(
                f"""
                MATCH (a) WHERE elementId(a) = $start_id
                MATCH (b) WHERE elementId(b) = $end_id
                MERGE (a)-[r:{rel_type}]->(b)
                SET r += $props
                """,
                {
                    "start_id": new_start,
                    "end_id": new_end,
                    "props": rel_props,
                },
            )

    async def _delete_node(self, node_id: str) -> None:
        """Delete a node and all its remaining relationships."""
        await self._ops.client.execute_write(
            "MATCH (n) WHERE elementId(n) = $id DETACH DELETE n",
            {"id": node_id},
        )

    # ------------------------------------------------------------------
    # Step 2: Orphan pruning
    # ------------------------------------------------------------------

    async def _prune_orphans(
        self, report: ConsolidationReport, orphan_age_days: int,
    ) -> None:
        """Delete nodes with no edges that are older than the age threshold."""
        result = await self._ops.client.execute_write(
            """
            MATCH (n) WHERE NOT (n)--()
            AND n.created_at < datetime() - duration({days: $days})
            DELETE n
            RETURN count(n) AS pruned
            """,
            {"days": orphan_age_days},
        )
        if result:
            report.orphans_pruned = result[0].get("pruned", 0)

    # ------------------------------------------------------------------
    # Step 3: Community rebuild
    # ------------------------------------------------------------------

    async def _rebuild_communities(self) -> bool:
        """Signal that communities need to be rebuilt.

        For MVP this is a no-op stub that returns True. The actual Leiden
        community detection is triggered externally via the community module.
        """
        return True
