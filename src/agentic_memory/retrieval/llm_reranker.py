"""LLM-based re-ranking for retrieval candidates."""

from __future__ import annotations

import json
import logging
from typing import Any

from google import genai

from agentic_memory.config import settings
from agentic_memory.retrieval.reranker import ScoredCandidate

logger = logging.getLogger(__name__)

_RERANK_PROMPT = """\
Rate the relevance of each candidate to the query on a scale of 0.0 to 1.0.

Query: {query}

Candidates:
{candidates}

Return a JSON array of floats (one per candidate), nothing else.
"""


class LLMReranker:
    """Score candidates using LLM relevance assessment."""

    def __init__(self, llm_client: Any | None = None) -> None:
        self._llm = llm_client or genai.Client(api_key=settings.gemini_api_key)
        self._model = settings.gemini_extraction_model

    def score(
        self,
        query: str,
        candidates: list[ScoredCandidate],
        max_candidates: int | None = None,
    ) -> list[float]:
        """Return LLM relevance scores for each candidate.

        Returns a list of floats (0.0-1.0), one per candidate.
        Falls back to all-zeros on failure.
        """
        max_c = max_candidates or settings.llm_reranking_max_candidates
        subset = candidates[:max_c]

        candidate_descriptions = []
        for i, c in enumerate(subset):
            name = c.properties.get("name", c.node_id)
            desc = c.properties.get("description", "")[:200]
            candidate_descriptions.append(f"{i+1}. {name}: {desc}")

        prompt = _RERANK_PROMPT.format(
            query=query,
            candidates="\n".join(candidate_descriptions),
        )

        try:
            response = self._llm.models.generate_content(
                model=self._model, contents=prompt,
            )
            scores = json.loads(response.text)
            if not isinstance(scores, list):
                return [0.0] * len(subset)
            # Pad/truncate to match candidate count
            result = [
                max(0.0, min(1.0, float(s))) for s in scores[:len(subset)]
            ]
            while len(result) < len(subset):
                result.append(0.0)
            # Pad zeros for candidates beyond max_c
            while len(result) < len(candidates):
                result.append(0.0)
            return result
        except Exception:
            logger.debug("LLM re-ranking failed", exc_info=True)
            return [0.0] * len(candidates)


def should_rerank(candidates: list[ScoredCandidate], spread_threshold: float = 0.3) -> bool:
    """Determine if LLM re-ranking would help.

    Skip when score spread is large (top results are clearly differentiated).
    """
    if len(candidates) < 2:
        return False
    scores = [c.score for c in candidates]
    spread = max(scores) - min(scores)
    return spread < spread_threshold


def apply_llm_scores(
    candidates: list[ScoredCandidate],
    llm_scores: list[float],
    weight: float = 0.0,
) -> list[ScoredCandidate]:
    """Blend LLM scores into existing composite scores.

    new_score = (1 - weight) * old_score + weight * llm_score
    Re-sorts by new score.
    """
    if weight <= 0.0 or not llm_scores:
        return candidates

    result = []
    for i, c in enumerate(candidates):
        llm_s = llm_scores[i] if i < len(llm_scores) else 0.0
        new_score = (1 - weight) * c.score + weight * llm_s
        result.append(ScoredCandidate(
            node_id=c.node_id,
            score=new_score,
            properties=c.properties,
            vector_similarity_score=c.vector_similarity_score,
            edge_confidence_score=c.edge_confidence_score,
            hop_distance_score=c.hop_distance_score,
            node_freshness_score=c.node_freshness_score,
            explicit_edge_bonus_score=c.explicit_edge_bonus_score,
        ))
    result.sort(key=lambda c: c.score, reverse=True)
    return result
