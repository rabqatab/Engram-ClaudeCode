"""Community summarizer using Gemini 3 Pro.

For each Community node, gathers member content, generates a summary
via the Gemini judge model, embeds the summary, and stores both on the
Community node.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from google import genai

from agentic_memory.config import settings
from agentic_memory.graph.client import GraphClient
from agentic_memory.ingestion.embeddings import EmbeddingService

logger = logging.getLogger(__name__)

SUMMARY_PROMPT = """\
You are summarizing a community of related nodes in a knowledge graph.
Given the following member descriptions, write a concise summary (2-4 sentences)
that captures the main themes, relationships, and purpose of this community.

Member content:
{content}

Summary:"""


class CommunitySummarizer:
    """Generate and store summaries for Community nodes."""

    def __init__(
        self,
        client: GraphClient,
        embedding_service: EmbeddingService,
        api_key: str | None = None,
    ):
        self._client = client
        self._embedding_service = embedding_service
        self._genai_client = genai.Client(api_key=api_key or settings.gemini_api_key)
        self._model = settings.gemini_judge_model

    async def summarize_all(self) -> int:
        """Summarize all Community nodes.

        Returns:
            Number of communities summarized.
        """
        communities = await self._client.execute(
            "MATCH (c:Community) RETURN c.id AS id"
        )

        count = 0
        for community in communities:
            community_id = community["id"]
            member_content = await self._gather_member_content(community_id)

            if not member_content.strip():
                logger.warning(
                    "Community %s has no member content, skipping", community_id
                )
                continue

            summary = self._generate_summary(member_content)
            if not summary:
                logger.warning(
                    "Failed to generate summary for community %s", community_id
                )
                continue

            embedding = self._embedding_service.embed(summary)

            await self._client.execute_write(
                "MATCH (c:Community {id: $community_id}) "
                "SET c.summary = $summary, c.embedding = $embedding, "
                "c.generated_at = $generated_at",
                {
                    "community_id": community_id,
                    "summary": summary,
                    "embedding": embedding,
                    "generated_at": datetime.now(UTC).isoformat(),
                },
            )
            count += 1

        return count

    async def _gather_member_content(self, community_id: str) -> str:
        """Gather content from all member nodes of a community.

        Queries members via BELONGS_TO edges and extracts relevant text
        fields depending on node type.
        """
        query = """
            MATCH (n)-[:BELONGS_TO]->(c:Community {id: $community_id})
            RETURN labels(n) AS labels,
                   n.name AS name,
                   n.heading AS heading,
                   n.content AS content,
                   n.description AS description,
                   n.kind AS kind,
                   n.file_path AS file_path,
                   n.anchor AS anchor,
                   n.entity_type AS entity_type,
                   n.key AS key
        """
        members = await self._client.execute(query, {"community_id": community_id})

        parts: list[str] = []
        for member in members:
            parts.append(self._format_member(member))

        return "\n".join(parts)

    @staticmethod
    def _format_member(member: dict) -> str:
        """Format a single member node's content into readable text."""
        labels = member.get("labels", [])
        pieces: list[str] = []

        if "Entity" in labels:
            name = member.get("name", "")
            entity_type = member.get("entity_type", "")
            description = member.get("description", "")
            pieces.append(f"Entity: {name} ({entity_type}) - {description}")
        elif "DocChunk" in labels:
            heading = member.get("heading", "")
            content = member.get("content", "")
            pieces.append(f"Document: {heading} - {content}")
        elif "CodeSymbol" in labels:
            name = member.get("name", "")
            kind = member.get("kind", "")
            file_path = member.get("file_path", "")
            pieces.append(f"Code: {name} ({kind}) in {file_path}")
        elif "Memory" in labels:
            key = member.get("key", "")
            content = member.get("content", "")
            pieces.append(f"Memory: {key} - {content}")
        else:
            # Fallback: include whatever fields are available
            name = member.get("name") or member.get("heading") or member.get("key", "")
            description = member.get("description") or member.get("content", "")
            pieces.append(f"{name} - {description}")

        return "\n".join(pieces)

    def _generate_summary(self, content: str) -> str:
        """Call Gemini to generate a community summary."""
        prompt = SUMMARY_PROMPT.format(content=content)

        try:
            response = self._genai_client.models.generate_content(
                model=self._model,
                contents=prompt,
            )
        except Exception:
            logger.exception("Gemini API call failed during community summarization")
            return ""

        text = response.text
        if not text:
            logger.warning("Gemini returned empty summary")
            return ""

        return text.strip()
