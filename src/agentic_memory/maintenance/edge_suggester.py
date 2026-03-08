"""Edge suggester for the maintenance subsystem.

Finds "lonely" nodes (recently created nodes with few connections) and suggests
new edges based on embedding similarity + LLM relationship assessment.

Suggestions are queued for human review -- never auto-applied.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import types

from agentic_memory.config import settings
from agentic_memory.graph.operations import GraphOperations
from agentic_memory.models.edges import EdgeType

logger = logging.getLogger(__name__)

# Maps node labels to their corresponding vector index name in Neo4j.
_LABEL_INDEX_MAP: dict[str, str] = {
    "Entity": "entity_embedding",
    "DocChunk": "doc_chunk_embedding",
    "Memory": "memory_embedding",
    "Community": "community_embedding",
    "CodeSymbol": "code_symbol_embedding",
}

# Valid edge type names for fast lookup during LLM response parsing.
_VALID_EDGE_TYPES: set[str] = {e.value for e in EdgeType}

_ASSESSMENT_PROMPT = """\
You are analysing two nodes in a knowledge graph to decide whether a meaningful \
relationship exists between them.

Node A:
{node_a_props}

Node B:
{node_b_props}

Is there a meaningful relationship between these two nodes?
If yes, respond with a JSON object containing:
- "edge_type": one of {edge_types}
- "confidence": a float between 0.0 and 1.0
- "reason": a short explanation of the relationship

If no meaningful relationship exists, respond with:
{{"edge_type": null, "confidence": 0.0, "reason": "No meaningful relationship"}}

Respond ONLY with the JSON object, no additional text.
"""


@dataclass
class EdgeSuggestion:
    """A suggested edge that the maintenance agent wants to create."""

    source_id: str
    target_id: str
    edge_type: EdgeType
    confidence: float
    reason: str
    source_label: str
    target_label: str


class EdgeSuggester:
    """Suggests new edges for lonely nodes using vector similarity + LLM assessment."""

    def __init__(
        self,
        ops: GraphOperations,
        llm_client: Any | None = None,
    ) -> None:
        self._ops = ops
        self._llm = llm_client or genai.Client(api_key=settings.gemini_api_key)
        self._model = settings.gemini_extraction_model

    async def suggest(
        self,
        *,
        max_age_days: int = 7,
        min_edges: int = 2,
        similarity_threshold: float = 0.8,
        confidence_threshold: float = 0.6,
    ) -> list[EdgeSuggestion]:
        """Find lonely nodes and suggest edges for them.

        Args:
            max_age_days: Only consider nodes created in the last N days.
            min_edges: Nodes with fewer than this many edges are "lonely".
            similarity_threshold: Minimum vector similarity score for candidates.
            confidence_threshold: Minimum LLM confidence to accept a suggestion.

        Returns:
            A list of edge suggestions (not auto-applied).
        """
        lonely_nodes = await self._find_lonely_nodes(max_age_days, min_edges)
        suggestions: list[EdgeSuggestion] = []

        cache_name = (
            self._create_assessment_cache(lonely_nodes)
            if len(lonely_nodes) > 1
            else None
        )

        try:
            for node in lonely_nodes:
                node_id = node["id"]
                labels = node["labels"]
                props = node["props"]
                embedding = props.get("embedding")

                if embedding is None:
                    logger.debug("Skipping node %s: no embedding", node_id)
                    continue

                index_name = self._resolve_index(labels)
                if index_name is None:
                    logger.debug(
                        "Skipping node %s: no vector index for labels %s", node_id, labels,
                    )
                    continue

                candidates = await self._ops.vector_search(
                    index_name, embedding, top_k=5,
                )

                for candidate in candidates:
                    cand_id = candidate["id"]

                    # Skip self-loops.
                    if cand_id == node_id:
                        continue

                    score = candidate.get("score", 0.0)
                    if score < similarity_threshold:
                        continue

                    suggestion = self._assess_relationship(
                        node_id=node_id,
                        node_props=props,
                        cand_id=cand_id,
                        cand_props=candidate["props"],
                        confidence_threshold=confidence_threshold,
                        cache_name=cache_name,
                    )
                    if suggestion is not None:
                        suggestions.append(suggestion)
        finally:
            if cache_name:
                self._delete_cache(cache_name)

        return suggestions

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    async def _find_lonely_nodes(
        self, max_age_days: int, min_edges: int,
    ) -> list[dict[str, Any]]:
        """Query Neo4j for recently created nodes with few connections."""
        query = """
            MATCH (n)
            WHERE n.created_at > datetime() - duration($age_duration)
            AND size((n)--()) < $min_edges
            RETURN elementId(n) AS id,
                   labels(n) AS labels,
                   properties(n) AS props
        """
        return await self._ops.client.execute(query, {
            "age_duration": f"P{max_age_days}D",
            "min_edges": min_edges,
        })

    @staticmethod
    def _resolve_index(labels: list[str]) -> str | None:
        """Return the vector index name for the first matching label, or None."""
        for label in labels:
            if label in _LABEL_INDEX_MAP:
                return _LABEL_INDEX_MAP[label]
        return None

    def _create_assessment_cache(
        self, lonely_nodes: list[dict[str, Any]], *, ttl: str = "300s",
    ) -> str | None:
        """Cache assessment prompt + lonely node descriptions for batch assessment."""
        node_descriptions = []
        for node in lonely_nodes:
            props = node["props"]
            display = {k: v for k, v in props.items() if k != "embedding"}
            node_descriptions.append(
                f"Node [{node['id']}] (labels: {node['labels']}):\n"
                f"{json.dumps(display, indent=2, default=str)}"
            )
        context = "\n\n".join(node_descriptions)

        if len(context) < 4096:
            return None

        system = (
            "You are analysing nodes in a knowledge graph to decide whether "
            "meaningful relationships exist between them. "
            "The following are descriptions of recently created nodes with few connections. "
            "When asked to assess a pair, respond ONLY with a JSON object containing: "
            '"edge_type" (one of ' + ", ".join(sorted(_VALID_EDGE_TYPES)) + "), "
            '"confidence" (float 0.0-1.0), and "reason" (short explanation). '
            "If no relationship exists, return "
            '{"edge_type": null, "confidence": 0.0, "reason": "No meaningful relationship"}.'
        )

        try:
            cache = self._llm.caches.create(
                model=self._model,
                config=types.CreateCachedContentConfig(
                    contents=[context],
                    system_instruction=system,
                    ttl=ttl,
                ),
            )
            return cache.name
        except Exception:
            logger.warning("Failed to create assessment cache")
            return None

    def _delete_cache(self, cache_name: str) -> None:
        """Delete an explicit cache after use."""
        try:
            self._llm.caches.delete(name=cache_name)
        except Exception:
            logger.debug("Cache deletion failed: %s", cache_name)

    def _assess_relationship(
        self,
        *,
        node_id: str,
        node_props: dict[str, Any],
        cand_id: str,
        cand_props: dict[str, Any],
        confidence_threshold: float,
        cache_name: str | None = None,
    ) -> EdgeSuggestion | None:
        """Ask the LLM whether two nodes should be connected.

        Returns an EdgeSuggestion if the LLM thinks there is a meaningful
        relationship with confidence above the threshold, or None otherwise.
        """
        # Build display-friendly property dicts (exclude embedding to save tokens).
        a_display = {k: v for k, v in node_props.items() if k != "embedding"}
        b_display = {k: v for k, v in cand_props.items() if k != "embedding"}

        try:
            if cache_name:
                pair_prompt = (
                    f"Assess the relationship between these two nodes:\n\n"
                    f"Node A:\n{json.dumps(a_display, indent=2, default=str)}\n\n"
                    f"Node B:\n{json.dumps(b_display, indent=2, default=str)}"
                )
                response = self._llm.models.generate_content(
                    model=self._model,
                    contents=pair_prompt,
                    config=types.GenerateContentConfig(
                        cached_content=cache_name,
                    ),
                )
            else:
                prompt = _ASSESSMENT_PROMPT.format(
                    node_a_props=json.dumps(a_display, indent=2, default=str),
                    node_b_props=json.dumps(b_display, indent=2, default=str),
                    edge_types=", ".join(sorted(_VALID_EDGE_TYPES)),
                )
                response = self._llm.models.generate_content(
                    model=self._model,
                    contents=prompt,
                )
            result = json.loads(response.text)
        except Exception:
            logger.debug(
                "LLM assessment failed for %s <-> %s", node_id, cand_id,
                exc_info=True,
            )
            return None

        edge_type_str = result.get("edge_type")
        confidence = result.get("confidence", 0.0)
        reason = result.get("reason", "")

        if edge_type_str is None or edge_type_str not in _VALID_EDGE_TYPES:
            return None

        if confidence < confidence_threshold:
            return None

        return EdgeSuggestion(
            source_id=node_id,
            target_id=cand_id,
            edge_type=EdgeType(edge_type_str),
            confidence=confidence,
            reason=reason,
            source_label=node_props.get("name", node_props.get("key", str(node_id))),
            target_label=cand_props.get("name", cand_props.get("key", str(cand_id))),
        )
