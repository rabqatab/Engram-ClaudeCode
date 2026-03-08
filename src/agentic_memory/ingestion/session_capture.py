"""Capture and ingest Claude Code session transcripts."""

from __future__ import annotations

import logging
from typing import Any

from agentic_memory.graph.operations import GraphOperations
from agentic_memory.ingestion.embeddings import EmbeddingService
from agentic_memory.ingestion.llm_extractor import LLMExtractor
from agentic_memory.models.edges import EdgeType, GraphEdge
from agentic_memory.models.nodes import Conversation, ConversationTurn

logger = logging.getLogger(__name__)


class SessionCapture:
    """Process session transcripts into conversations + entities."""

    def __init__(
        self,
        ops: GraphOperations,
        embedding_service: EmbeddingService,
        extractor: LLMExtractor | None = None,
    ) -> None:
        self._ops = ops
        self._embeddings = embedding_service
        self._extractor = extractor

    async def ingest_session(
        self,
        session_id: str,
        messages: list[dict[str, str]],
        project: str | None = None,
    ) -> dict[str, int]:
        """Ingest a session transcript.

        Parameters
        ----------
        session_id:
            Unique session identifier.
        messages:
            List of dicts with "role" and "content" keys.
        project:
            Optional project name.

        Returns
        -------
        dict with counts: turns_created, entities_extracted, edges_created
        """
        stats = {"turns_created": 0, "entities_extracted": 0, "edges_created": 0}

        # Deduplicate: check if session already ingested
        existing = await self._ops.client.execute(
            "MATCH (c:Conversation {session_id: $sid}) RETURN c",
            {"sid": session_id},
        )
        if existing:
            logger.info("Session %s already ingested, skipping", session_id)
            return stats

        # Summarize messages into turns
        turns: list[dict[str, str]] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if not content.strip():
                continue
            # Truncate long messages for summary
            summary = content[:500] if len(content) > 500 else content
            turns.append({"role": role, "content_summary": summary})

        if not turns:
            return stats

        # Create conversation node
        full_text = " ".join(t["content_summary"] for t in turns)
        conv_embedding = self._embeddings.embed(full_text[:1000])
        conversation = Conversation(
            session_id=session_id,
            project=project,
            summary=full_text[:500],
            embedding=conv_embedding,
        )
        conv_id = await self._ops.upsert_node("Conversation", conversation)

        # Create turn nodes
        turn_ids: list[str] = []
        for idx, turn_data in enumerate(turns):
            turn_id = f"{session_id}_turn_{idx}"
            embedding = self._embeddings.embed(turn_data["content_summary"])
            turn = ConversationTurn(
                turn_id=turn_id,
                session_id=session_id,
                role=turn_data["role"],
                content_summary=turn_data["content_summary"],
                embedding=embedding,
            )
            turn_eid = await self._ops.upsert_node("ConversationTurn", turn)
            turn_ids.append(turn_eid)
            stats["turns_created"] += 1

            # PART_OF edge
            await self._ops.create_edge(GraphEdge(
                source_id=turn_eid,
                target_id=conv_id,
                edge_type=EdgeType.PART_OF,
                source="session_capture",
            ))
            stats["edges_created"] += 1

        # NEXT edges
        for i in range(len(turn_ids) - 1):
            await self._ops.create_edge(GraphEdge(
                source_id=turn_ids[i],
                target_id=turn_ids[i + 1],
                edge_type=EdgeType.NEXT,
                source="session_capture",
            ))
            stats["edges_created"] += 1

        # Optional: extract entities from combined text
        if self._extractor:
            extracted = self._extractor.extract(full_text[:2000])
            stats["entities_extracted"] = len(extracted.entities)

        return stats
