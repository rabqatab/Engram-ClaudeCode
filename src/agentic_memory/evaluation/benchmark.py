"""Benchmark runner for evaluating MemoryGraph retrieval quality.

Executes a set of predefined queries through the MemoryGraph API, records
results, and measures latency.  The results can then be scored by the
:class:`~agentic_memory.evaluation.judge.LLMJudge`.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from agentic_memory.api import MemoryGraph, QueryResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Predefined benchmark queries
# ---------------------------------------------------------------------------

BENCHMARK_QUERIES: list[dict[str, Any]] = [
    # Specific
    {
        "query": "How does refresh_access_token handle expired tokens?",
        "type": "specific",
        "expected_sources": ["src/auth/service.py"],
    },
    # Broad
    {
        "query": "What are the main architectural patterns?",
        "type": "broad",
        "expected_topics": ["auth", "caching", "retry"],
    },
    # Hybrid
    {
        "query": "Why does the auth system use Redis for locking?",
        "type": "hybrid",
    },
    # Memory recall
    {
        "query": "What does the user prefer for package management?",
        "type": "memory",
        "expected_answer": "bun",
    },
    # Provenance
    {
        "query": "When did we decide to use Neo4j?",
        "type": "provenance",
        "expected_source_type": "Conversation",
    },
]


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class BenchmarkResult:
    """Per-query benchmark result.

    Attributes
    ----------
    query:
        The original query text.
    query_type:
        The type label from the benchmark query dict (e.g. ``"specific"``).
    mode:
        The :class:`~agentic_memory.retrieval.classifier.QueryMode` that was
        used for this query.
    results:
        The ``results`` list from :class:`~agentic_memory.api.QueryResult`.
    community_summaries:
        The ``community_summaries`` list from
        :class:`~agentic_memory.api.QueryResult`.
    latency_ms:
        Wall-clock time in milliseconds for the query.
    expected:
        Any ``expected_*`` fields from the benchmark query dict, collected
        into a single dict for convenience.
    """

    query: str
    query_type: str
    mode: str
    results: list[dict[str, Any]] = field(default_factory=list)
    community_summaries: list[dict[str, Any]] = field(default_factory=list)
    latency_ms: float = 0.0
    expected: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class BenchmarkRunner:
    """Execute benchmark queries against a :class:`MemoryGraph` instance.

    Parameters
    ----------
    memory:
        A connected :class:`MemoryGraph` instance.
    """

    def __init__(self, memory: MemoryGraph) -> None:
        self._memory = memory

    async def run(
        self,
        queries: list[dict[str, Any]] | None = None,
    ) -> list[BenchmarkResult]:
        """Run a set of benchmark queries and collect results.

        Parameters
        ----------
        queries:
            Optional list of query dicts.  Defaults to
            :data:`BENCHMARK_QUERIES` when ``None``.

        Returns
        -------
        list[BenchmarkResult]
            One result per query, in the same order as *queries*.
        """
        if queries is None:
            queries = BENCHMARK_QUERIES

        results: list[BenchmarkResult] = []
        for query_dict in queries:
            result = await self.run_single(query_dict)
            results.append(result)

        return results

    async def run_single(
        self,
        query_dict: dict[str, Any],
    ) -> BenchmarkResult:
        """Run a single benchmark query.

        Parameters
        ----------
        query_dict:
            A dict with at least ``"query"`` and ``"type"`` keys, plus
            optional ``expected_*`` fields.

        Returns
        -------
        BenchmarkResult
            The benchmark result including latency measurement.
        """
        query_text = query_dict["query"]
        query_type = query_dict.get("type", "unknown")

        # Collect expected_* fields
        expected: dict[str, Any] = {
            key: value
            for key, value in query_dict.items()
            if key.startswith("expected_")
        }

        # Execute the query and measure latency
        start = time.perf_counter()
        try:
            query_result: QueryResult = await self._memory.query(query_text)
        except Exception:
            logger.exception("Benchmark query failed: %s", query_text)
            elapsed_ms = (time.perf_counter() - start) * 1000
            return BenchmarkResult(
                query=query_text,
                query_type=query_type,
                mode="ERROR",
                results=[],
                community_summaries=[],
                latency_ms=elapsed_ms,
                expected=expected,
            )
        elapsed_ms = (time.perf_counter() - start) * 1000

        return BenchmarkResult(
            query=query_text,
            query_type=query_type,
            mode=query_result.mode,
            results=query_result.results,
            community_summaries=query_result.community_summaries,
            latency_ms=elapsed_ms,
            expected=expected,
        )
