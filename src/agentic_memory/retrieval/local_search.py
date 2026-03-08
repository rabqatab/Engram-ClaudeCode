"""Local search: embed query -> vector search -> graph expand -> rerank.

Local search is the "SPECIFIC" retrieval mode.  It finds initial candidate
nodes via vector similarity across multiple indexes, expands each candidate
through graph traversal (up to N hops), deduplicates, and reranks using
the graph-aware reranker from :mod:`agentic_memory.retrieval.reranker`.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from agentic_memory.config import settings
from agentic_memory.graph.operations import GraphOperations
from agentic_memory.ingestion.embeddings import EmbeddingService
from agentic_memory.retrieval.llm_reranker import (
    LLMReranker,
    apply_llm_scores,
    should_rerank,
)
from agentic_memory.retrieval.reranker import ScoredCandidate, rerank

__all__ = ["LocalSearch"]

logger = logging.getLogger(__name__)

# Vector indexes to search across (one per node label that carries embeddings).
DEFAULT_INDEXES = [
    "doc_chunk_embedding",
    "entity_embedding",
    "memory_embedding",
    "code_symbol_embedding",
    "conversation_turn_embedding",
]


class LocalSearch:
    """Retrieve graph nodes relevant to a query via local (specific) search.

    Parameters
    ----------
    graph_ops:
        :class:`GraphOperations` instance wired to a live Neo4j connection.
    embedding_service:
        :class:`EmbeddingService` used to embed the query text.
    indexes:
        Vector index names to query.  Defaults to :data:`DEFAULT_INDEXES`.
    """

    def __init__(
        self,
        graph_ops: GraphOperations,
        embedding_service: EmbeddingService,
        indexes: list[str] | None = None,
        llm_reranker: "LLMReranker | None" = None,
    ) -> None:
        self._graph = graph_ops
        self._embeddings = embedding_service
        self._indexes = indexes or list(DEFAULT_INDEXES)
        self._llm_reranker = llm_reranker

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def search(
        self,
        query: str,
        top_k: int | None = None,
        hops: int | None = None,
        min_confidence: float | None = None,
        weights: dict[str, float] | None = None,
    ) -> list[ScoredCandidate]:
        """Run the full local-search pipeline.

        Steps
        -----
        1. Embed the query text.
        2. Vector-search across each configured index (top_k * 3 per index).
        3. For every unique vector candidate, traverse N hops in the graph.
        4. Merge vector candidates and their graph neighbours, keeping the
           best signals per node (deduplication).
        5. Rerank using the graph-aware reranker.
        6. Return the top_k results.

        Parameters
        ----------
        query:
            Natural-language query string.
        top_k:
            Number of results to return.  Falls back to
            ``settings.default_top_k``.
        hops:
            Maximum traversal depth.  Falls back to ``settings.default_hops``.
        min_confidence:
            Minimum edge confidence for traversal.  Falls back to
            ``settings.min_edge_confidence``.
        weights:
            Optional override for reranker signal weights.

        Returns
        -------
        list[ScoredCandidate]
            Up to *top_k* results, sorted highest-score-first.
        """
        top_k = top_k if top_k is not None else settings.default_top_k
        hops = hops if hops is not None else settings.default_hops
        min_confidence = (
            min_confidence
            if min_confidence is not None
            else settings.min_edge_confidence
        )

        # 1. Embed the query
        query_vector = self._embeddings.embed_query(query)

        # 2. Vector search across all indexes
        vector_candidates = await self._vector_search_all(
            query_vector, top_k=top_k * 3,
        )
        logger.debug(
            "Vector search returned %d candidates across %d indexes",
            len(vector_candidates),
            len(self._indexes),
        )

        # 3. Graph expansion (traverse from each vector candidate)
        expanded = await self._expand_graph(
            vector_candidates, hops=hops, min_confidence=min_confidence,
        )
        logger.debug(
            "Graph expansion produced %d total candidate entries",
            len(expanded),
        )

        # 4. Deduplicate – keep best signals per node_id
        merged = self._deduplicate(expanded)
        logger.debug("%d unique candidates after deduplication", len(merged))

        # 5. Rerank
        scored = rerank(list(merged.values()), weights=weights)

        # 5b. Optional LLM re-ranking
        if (self._llm_reranker and settings.llm_reranking_enabled
                and should_rerank(scored, settings.llm_reranking_spread_threshold)):
            llm_scores = self._llm_reranker.score(query, scored[:top_k])
            scored = apply_llm_scores(
                scored, llm_scores, weight=settings.llm_reranking_weight,
            )

        # 6. Truncate to top_k
        return scored[:top_k]

    async def search_expanded(
        self,
        queries: list[str],
        top_k: int | None = None,
        hops: int | None = None,
        min_confidence: float | None = None,
        weights: dict[str, float] | None = None,
    ) -> list[ScoredCandidate]:
        """Run local search for each query, merge via RRF."""
        from agentic_memory.retrieval.hybrid_search import reciprocal_rank_fusion

        if len(queries) <= 1:
            return await self.search(
                queries[0] if queries else "",
                top_k=top_k, hops=hops,
                min_confidence=min_confidence, weights=weights,
            )

        tasks = [
            self.search(q, top_k=top_k, hops=hops,
                        min_confidence=min_confidence, weights=weights)
            for q in queries
        ]
        results_per_query = await asyncio.gather(*tasks)
        fused = reciprocal_rank_fusion(list(results_per_query), k=60)
        effective_top_k = top_k if top_k is not None else settings.default_top_k
        return fused[:effective_top_k]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _vector_search_all(
        self,
        query_vector: list[float],
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Query every configured index and merge results."""
        tasks = [
            self._graph.vector_search(index, query_vector, top_k=top_k)
            for index in self._indexes
        ]
        results_per_index = await asyncio.gather(*tasks, return_exceptions=True)

        candidates: list[dict[str, Any]] = []
        for idx_name, result in zip(self._indexes, results_per_index):
            if isinstance(result, BaseException):
                logger.warning(
                    "Vector search on index %r failed: %s", idx_name, result,
                )
                continue
            for record in result:
                candidates.append({
                    "node_id": record["id"],
                    "vector_score": float(record.get("score", 0.0)),
                    "hop_distance": 0,
                    "edge_confidence": 1.0,
                    "labels": record.get("labels", []),
                    **record.get("props", {}),
                })
        return candidates

    async def _expand_graph(
        self,
        vector_candidates: list[dict[str, Any]],
        hops: int,
        min_confidence: float,
    ) -> list[dict[str, Any]]:
        """Traverse the graph from each vector candidate and return expanded list.

        The returned list contains both the original vector candidates (at
        hop_distance 0) **and** any neighbours discovered via traversal.
        """
        # Gather unique starting node IDs to avoid redundant traversals.
        seen_starts: set[str] = set()
        traversal_tasks: list[tuple[str, Any]] = []

        for cand in vector_candidates:
            nid = cand["node_id"]
            if nid not in seen_starts:
                seen_starts.add(nid)
                traversal_tasks.append((
                    nid,
                    self._graph.traverse(nid, max_hops=hops, min_confidence=min_confidence),
                ))

        # Run all traversals concurrently.
        coro_results = await asyncio.gather(
            *(t[1] for t in traversal_tasks), return_exceptions=True,
        )

        # Build expanded list: start with the vector candidates themselves.
        expanded: list[dict[str, Any]] = list(vector_candidates)

        for (start_id, _), result in zip(traversal_tasks, coro_results):
            if isinstance(result, BaseException):
                logger.warning(
                    "Traversal from %s failed: %s", start_id, result,
                )
                continue
            for record in result:
                expanded.append({
                    "node_id": record["id"],
                    "vector_score": 0.0,  # no direct vector match
                    "hop_distance": int(record.get("distance", 1)),
                    # Approximation: actual per-edge confidence is not returned
                    # by traverse(); using min_confidence as a floor estimate.
                    # TODO: Expose path confidence from traverse() for accuracy.
                    "edge_confidence": min_confidence,
                    "labels": record.get("labels", []),
                    **record.get("props", {}),
                })

        return expanded

    @staticmethod
    def _deduplicate(
        candidates: list[dict[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        """Merge duplicate node entries, keeping the best signal per key.

        When the same node appears multiple times (e.g. via vector search
        *and* as a neighbour), we keep the **maximum** vector_score and
        edge_confidence, and the **minimum** hop_distance.  Other properties
        are taken from the first occurrence.
        """
        merged: dict[str, dict[str, Any]] = {}
        for cand in candidates:
            nid = cand["node_id"]
            if nid not in merged:
                merged[nid] = dict(cand)
            else:
                existing = merged[nid]
                existing["vector_score"] = max(
                    existing.get("vector_score", 0.0),
                    cand.get("vector_score", 0.0),
                )
                existing["edge_confidence"] = max(
                    existing.get("edge_confidence", 0.0),
                    cand.get("edge_confidence", 0.0),
                )
                existing["hop_distance"] = min(
                    existing.get("hop_distance", 0),
                    cand.get("hop_distance", 0),
                )
        return merged
