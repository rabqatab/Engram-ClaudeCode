"""Hybrid search: run local + global in parallel, fuse with RRF.

Hybrid search is the default retrieval mode.  It combines local search
(specific graph nodes found via vector similarity and graph traversal)
with global search (community summaries), merging results using
Reciprocal Rank Fusion (RRF).

Community summaries are **always** included as framing context,
regardless of their RRF score.  The final assembled context respects a
configurable token budget.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any

from agentic_memory.config import settings
from agentic_memory.retrieval.global_search import CommunityResult, GlobalSearch
from agentic_memory.retrieval.local_search import LocalSearch
from agentic_memory.retrieval.reranker import ScoredCandidate

__all__ = ["HybridResult", "HybridSearch"]

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class HybridResult:
    """Container for hybrid search output.

    Attributes
    ----------
    results:
        RRF-fused :class:`ScoredCandidate` list, truncated to fit the
        token budget.
    community_summaries:
        Community summaries from global search, always included as
        framing context.
    total_tokens:
        Estimated total token count of the assembled context (summaries
        + fused results).
    """

    results: list[ScoredCandidate] = field(default_factory=list)
    community_summaries: list[CommunityResult] = field(default_factory=list)
    total_tokens: int = 0


# ---------------------------------------------------------------------------
# Hybrid search class
# ---------------------------------------------------------------------------


class HybridSearch:
    """Combine local and global search using Reciprocal Rank Fusion.

    Parameters
    ----------
    local_search:
        A :class:`LocalSearch` instance.
    global_search:
        A :class:`GlobalSearch` instance.
    query_expander:
        Optional :class:`QueryExpander` for query reformulation.
    """

    def __init__(
        self,
        local_search: LocalSearch,
        global_search: GlobalSearch,
        query_expander: "QueryExpander | None" = None,
    ) -> None:
        self._local = local_search
        self._global = global_search
        self._expander = query_expander

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def search(
        self,
        query: str,
        top_k: int | None = None,
        top_communities: int = 3,
        token_budget: int | None = None,
    ) -> HybridResult:
        """Run hybrid search: local + global in parallel, then RRF fusion.

        Steps
        -----
        1. Launch local and global searches concurrently.
        2. Flatten community member entities into a ranked list.
        3. Apply Reciprocal Rank Fusion across the local results and
           the community-member list.
        4. Assemble final context within the token budget, always
           including community summaries as framing.

        Parameters
        ----------
        query:
            Natural-language query string.
        top_k:
            Maximum number of fused results to return.  Falls back to
            ``settings.default_top_k``.
        top_communities:
            Number of communities to request from global search.
        token_budget:
            Maximum estimated tokens for the assembled context.  Falls
            back to ``settings.token_budget``.

        Returns
        -------
        HybridResult
            Fused results with community summaries and token estimate.
        """
        top_k = top_k if top_k is not None else settings.default_top_k
        token_budget = (
            token_budget if token_budget is not None else settings.token_budget
        )

        # 1. Run local and global in parallel
        if self._expander and settings.query_expansion_enabled:
            queries = self._expander.expand(
                query, max_expansions=settings.query_expansion_max,
            )
            local_coro = self._local.search_expanded(queries, top_k=top_k)
        else:
            local_coro = self._local.search(query, top_k=top_k)

        local_results, global_results = await asyncio.gather(
            local_coro,
            self._global.search(query, top_communities=top_communities),
        )
        logger.debug(
            "Parallel search returned %d local, %d global results",
            len(local_results),
            len(global_results),
        )

        # 2. Flatten community key_members into ScoredCandidate-like items
        community_member_candidates = _flatten_community_members(global_results)

        # 3. RRF fusion
        ranked_lists: list[list[ScoredCandidate]] = [local_results]
        if community_member_candidates:
            ranked_lists.append(community_member_candidates)

        fused = reciprocal_rank_fusion(ranked_lists, k=60)
        fused = fused[:top_k]

        # 4. Assemble context within token budget
        return _assemble_context(
            fused_results=fused,
            community_summaries=global_results,
            token_budget=token_budget,
        )

    # ------------------------------------------------------------------
    # Static / module-level utilities exposed for testing
    # ------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion
# ---------------------------------------------------------------------------


def reciprocal_rank_fusion(
    ranked_lists: list[list[ScoredCandidate]],
    k: int = 60,
) -> list[ScoredCandidate]:
    """Merge multiple ranked lists using Reciprocal Rank Fusion.

    For each item that appears in one or more lists, its RRF score is::

        score = sum(1 / (k + rank_i))

    where ``rank_i`` is the 1-based rank in list *i*.

    Parameters
    ----------
    ranked_lists:
        Two or more ranked lists of :class:`ScoredCandidate`.
    k:
        Smoothing constant (default 60, from the original RRF paper).

    Returns
    -------
    list[ScoredCandidate]
        Merged list sorted by RRF score descending.  Each candidate's
        ``.score`` attribute is replaced with its RRF score.
    """
    # Accumulate RRF scores keyed by node_id.
    rrf_scores: dict[str, float] = {}
    # Keep the best candidate object per node_id (from whichever list
    # had the highest original score) so we preserve properties.
    best_candidate: dict[str, ScoredCandidate] = {}

    for ranked_list in ranked_lists:
        for rank_0, candidate in enumerate(ranked_list):
            rank = rank_0 + 1  # 1-based
            contribution = 1.0 / (k + rank)
            rrf_scores[candidate.node_id] = (
                rrf_scores.get(candidate.node_id, 0.0) + contribution
            )
            # Keep the version with the higher original score.
            prev = best_candidate.get(candidate.node_id)
            if prev is None or candidate.score > prev.score:
                best_candidate[candidate.node_id] = candidate

    # Build result list with RRF scores.
    results: list[ScoredCandidate] = []
    for node_id, rrf_score in rrf_scores.items():
        cand = best_candidate[node_id]
        results.append(ScoredCandidate(
            node_id=cand.node_id,
            score=rrf_score,
            properties=cand.properties,
            vector_similarity_score=cand.vector_similarity_score,
            edge_confidence_score=cand.edge_confidence_score,
            hop_distance_score=cand.hop_distance_score,
            node_freshness_score=cand.node_freshness_score,
            explicit_edge_bonus_score=cand.explicit_edge_bonus_score,
        ))

    results.sort(key=lambda c: c.score, reverse=True)
    return results


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _estimate_tokens(text: str) -> int:
    """Estimate the token count of *text* using a word-count heuristic.

    A common approximation is ``tokens ~= words / 0.75`` (i.e. roughly
    1.33 tokens per word).
    """
    if not text:
        return 0
    word_count = len(text.split())
    return int(word_count / 0.75)


def _flatten_community_members(
    community_results: list[CommunityResult],
) -> list[ScoredCandidate]:
    """Convert community key_members into a flat list of ScoredCandidates.

    Members are ranked by the community's score (higher-scoring
    communities contribute higher-ranked members).  Within a community,
    members retain insertion order.
    """
    candidates: list[ScoredCandidate] = []
    for cr in community_results:
        for member in cr.key_members:
            node_id = member.get("id", "") or member.get("name", "") or member.get("properties", {}).get("name", "")
            if not node_id:
                continue
            candidates.append(ScoredCandidate(
                node_id=node_id,
                score=cr.score,
                properties=member.get("properties", {}),
            ))
    return candidates


def _assemble_context(
    fused_results: list[ScoredCandidate],
    community_summaries: list[CommunityResult],
    token_budget: int,
) -> HybridResult:
    """Assemble fused results and community summaries within a token budget.

    Community summaries are *always* included first (as framing context).
    Fused results are then added one-by-one until the budget is exhausted.

    Parameters
    ----------
    fused_results:
        RRF-fused candidates (already truncated to top_k).
    community_summaries:
        Community-level summaries from global search.
    token_budget:
        Maximum estimated tokens for the assembled context.

    Returns
    -------
    HybridResult
        The final assembled hybrid result.
    """
    tokens_used = 0

    # Always include community summaries as framing context.
    for cs in community_summaries:
        tokens_used += _estimate_tokens(cs.summary)

    # Add fused results within remaining budget.
    budget_results: list[ScoredCandidate] = []
    for candidate in fused_results:
        # Estimate tokens from properties (mainly content/name fields).
        candidate_text = " ".join(
            str(v) for v in candidate.properties.values() if v
        )
        candidate_tokens = _estimate_tokens(candidate_text)

        if tokens_used + candidate_tokens > token_budget:
            break

        budget_results.append(candidate)
        tokens_used += candidate_tokens

    return HybridResult(
        results=budget_results,
        community_summaries=community_summaries,
        total_tokens=tokens_used,
    )
