"""Community detection using the Leiden algorithm.

Exports the Neo4j graph to igraph, runs Leiden community detection,
and writes Community nodes with BELONGS_TO edges back to Neo4j.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import igraph as ig
import leidenalg

from agentic_memory.graph.client import GraphClient


class CommunityDetector:
    """Detects communities in the knowledge graph using the Leiden algorithm."""

    def __init__(self, client: GraphClient):
        self._client = client

    async def detect(self, level: int = 0) -> list[str]:
        """Run Leiden community detection and persist results to Neo4j.

        Clears any previous communities at the given level before creating
        new ones to ensure idempotent re-runs.

        Args:
            level: The hierarchical level to assign to the created Community nodes.

        Returns:
            List of community IDs that were created.
        """
        # Step 0: Clean up previous communities at this level
        await self._client.execute_write(
            "MATCH (c:Community {level: $level}) DETACH DELETE c",
            {"level": level},
        )

        # Step 1: Export nodes and edges from Neo4j
        nodes, edges = await self._export_graph()

        if len(nodes) < 2:
            return []

        # Step 2: Build igraph and run Leiden
        graph, element_ids = self._build_igraph(nodes, edges)

        if graph.ecount() == 0:
            return []

        partition = leidenalg.find_partition(graph, leidenalg.ModularityVertexPartition)

        # Step 3: Group nodes by community
        communities: dict[int, list[str]] = {}
        for vertex_idx, community_id in enumerate(partition.membership):
            communities.setdefault(community_id, []).append(element_ids[vertex_idx])

        # Step 4: Write Community nodes and BELONGS_TO edges to Neo4j
        created_ids: list[str] = []
        for _community_idx, member_element_ids in communities.items():
            community_id = str(uuid.uuid4())
            await self._write_community(
                community_id=community_id,
                level=level,
                member_element_ids=member_element_ids,
            )
            created_ids.append(community_id)

        return created_ids

    async def _export_graph(self) -> tuple[list[dict], list[dict]]:
        """Export all content nodes and their edges from Neo4j.

        Returns nodes and edges as lists of dicts. Only exports node types
        that participate in community detection (DocChunk, Entity, CodeSymbol,
        Memory) and relationship types that represent meaningful connections
        (excludes BELONGS_TO, PARENT_OF which are community-structural).
        """
        node_query = """
            MATCH (n)
            WHERE n:DocChunk OR n:Entity OR n:CodeSymbol OR n:Memory
            RETURN elementId(n) AS id, labels(n) AS labels
        """
        nodes = await self._client.execute(node_query)

        edge_query = """
            MATCH (a)-[r]->(b)
            WHERE (a:DocChunk OR a:Entity OR a:CodeSymbol OR a:Memory)
              AND (b:DocChunk OR b:Entity OR b:CodeSymbol OR b:Memory)
              AND NOT type(r) IN ['BELONGS_TO', 'PARENT_OF']
            RETURN elementId(a) AS source, elementId(b) AS target, type(r) AS rel_type
        """
        edges = await self._client.execute(edge_query)

        return nodes, edges

    @staticmethod
    def _build_igraph(
        nodes: list[dict], edges: list[dict]
    ) -> tuple[ig.Graph, list[str]]:
        """Build an igraph Graph from exported nodes and edges.

        Deduplicates edges to prevent multi-edges from inflating modularity.

        Returns the graph and a list mapping vertex index -> Neo4j element ID.
        """
        element_ids: list[str] = [n["id"] for n in nodes]
        id_to_idx: dict[str, int] = {eid: idx for idx, eid in enumerate(element_ids)}

        graph = ig.Graph(n=len(element_ids), directed=False)

        edge_set: set[tuple[int, int]] = set()
        for e in edges:
            src_idx = id_to_idx.get(e["source"])
            tgt_idx = id_to_idx.get(e["target"])
            if src_idx is not None and tgt_idx is not None:
                # Normalize edge direction for undirected dedup
                edge_set.add((min(src_idx, tgt_idx), max(src_idx, tgt_idx)))

        if edge_set:
            graph.add_edges(list(edge_set))

        return graph, element_ids

    async def _write_community(
        self,
        community_id: str,
        level: int,
        member_element_ids: list[str],
    ) -> None:
        """Create a Community node and BELONGS_TO edges for its members.

        Uses MERGE for idempotency and a single transaction for atomicity.
        """
        now = datetime.now(UTC).isoformat()
        query = """
            MERGE (c:Community {id: $community_id})
            SET c.level = $level,
                c.summary = '',
                c.member_count = $member_count,
                c.created_at = $created_at
            WITH c
            UNWIND $member_ids AS mid
            MATCH (n) WHERE elementId(n) = mid
            MERGE (n)-[:BELONGS_TO {source: 'leiden', confidence: 1.0, created_at: $created_at}]->(c)
        """
        await self._client.execute_write(query, {
            "community_id": community_id,
            "level": level,
            "member_count": len(member_element_ids),
            "member_ids": member_element_ids,
            "created_at": now,
        })
