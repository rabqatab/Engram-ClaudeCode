"""Memory evolution: enrich existing nodes when new knowledge arrives."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from agentic_memory.config import settings
from agentic_memory.graph.operations import GraphOperations
from agentic_memory.ingestion.embeddings import EmbeddingService

logger = logging.getLogger(__name__)


class EvolutionEngine:
    """Post-ingestion enrichment of neighboring nodes."""

    def __init__(
        self,
        ops: GraphOperations,
        embedding_service: EmbeddingService,
    ) -> None:
        self._ops = ops
        self._embeddings = embedding_service

    async def evolve_neighbors(
        self,
        node_id: str,
        node_name: str,
        node_description: str,
        *,
        max_neighbors: int | None = None,
        similarity_threshold: float | None = None,
    ) -> int:
        """Find similar existing nodes and append context annotations.

        Returns the number of neighbors updated.
        """
        max_n = max_neighbors or settings.evolution_max_neighbors
        threshold = similarity_threshold or settings.evolution_similarity_threshold

        embedding = self._embeddings.embed_query(node_description)

        # Search for similar entities
        candidates = await self._ops.vector_search(
            "entity_embedding", embedding, top_k=max_n + 1,
        )

        updated = 0
        for cand in candidates:
            cand_id = cand["id"]
            if cand_id == node_id:
                continue
            score = cand.get("score", 0.0)
            if score < threshold:
                continue

            annotation = (
                f"[{datetime.now(UTC).strftime('%Y-%m-%d')}] "
                f"Related to '{node_name}': {node_description[:200]}"
            )
            await self._append_context(cand_id, annotation)

            # Re-embed the updated node
            props = cand.get("props", {})
            old_desc = props.get("description", "")
            new_desc = f"{old_desc} {annotation}".strip()
            new_embedding = self._embeddings.embed_query(new_desc)
            await self._update_embedding(cand_id, new_embedding)

            updated += 1
            if updated >= max_n:
                break

        return updated

    async def _append_context(self, node_id: str, annotation: str) -> None:
        query = """
            MATCH (n) WHERE elementId(n) = $id
            SET n.description = coalesce(n.description, '') + ' ' + $annotation,
                n.evolved_at = $now
        """
        await self._ops.client.execute_write(query, {
            "id": node_id,
            "annotation": annotation,
            "now": datetime.now(UTC).isoformat(),
        })

    async def _update_embedding(
        self, node_id: str, embedding: list[float],
    ) -> None:
        query = """
            MATCH (n) WHERE elementId(n) = $id
            SET n.embedding = $embedding
        """
        await self._ops.client.execute_write(query, {
            "id": node_id,
            "embedding": embedding,
        })
