# tests/test_evaluation/test_benchmark.py
"""Tests for the benchmark runner."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from agentic_memory.api import QueryResult
from agentic_memory.evaluation.benchmark import (
    BENCHMARK_QUERIES,
    BenchmarkResult,
    BenchmarkRunner,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_query_result(
    results: list[dict] | None = None,
    community_summaries: list[dict] | None = None,
    mode: str = "HYBRID",
) -> QueryResult:
    return QueryResult(
        results=results or [],
        community_summaries=community_summaries or [],
        mode=mode,
    )


def _make_mock_memory(query_result: QueryResult | None = None) -> MagicMock:
    """Create a mock MemoryGraph whose query() returns a fixed result."""
    mock = MagicMock()
    result = query_result or _make_query_result(
        results=[
            {
                "node_id": "n1",
                "score": 0.9,
                "properties": {"content": "token refresh logic"},
            },
        ],
        community_summaries=[
            {
                "community_id": "c1",
                "summary": "Auth community",
                "score": 0.85,
                "key_members": [],
            },
        ],
        mode="HYBRID",
    )
    mock.query = AsyncMock(return_value=result)
    return mock


# ---------------------------------------------------------------------------
# BENCHMARK_QUERIES data tests
# ---------------------------------------------------------------------------


class TestBenchmarkQueries:
    def test_benchmark_queries_is_nonempty_list(self):
        assert isinstance(BENCHMARK_QUERIES, list)
        assert len(BENCHMARK_QUERIES) > 0

    def test_each_query_has_required_keys(self):
        for q in BENCHMARK_QUERIES:
            assert "query" in q, f"Missing 'query' key in {q}"
            assert "type" in q, f"Missing 'type' key in {q}"

    def test_expected_types_present(self):
        types = {q["type"] for q in BENCHMARK_QUERIES}
        assert "specific" in types
        assert "broad" in types
        assert "hybrid" in types
        assert "memory" in types
        assert "provenance" in types


# ---------------------------------------------------------------------------
# BenchmarkResult tests
# ---------------------------------------------------------------------------


class TestBenchmarkResult:
    def test_dataclass_fields(self):
        result = BenchmarkResult(
            query="test query",
            query_type="specific",
            mode="LOCAL",
            results=[{"node_id": "n1", "score": 0.9, "properties": {}}],
            community_summaries=[],
            latency_ms=42.5,
            expected={"expected_sources": ["src/auth/service.py"]},
        )
        assert result.query == "test query"
        assert result.query_type == "specific"
        assert result.mode == "LOCAL"
        assert len(result.results) == 1
        assert result.community_summaries == []
        assert result.latency_ms == 42.5
        assert result.expected == {"expected_sources": ["src/auth/service.py"]}

    def test_defaults(self):
        result = BenchmarkResult(query="q", query_type="t", mode="HYBRID")
        assert result.results == []
        assert result.community_summaries == []
        assert result.latency_ms == 0.0
        assert result.expected == {}


# ---------------------------------------------------------------------------
# BenchmarkRunner tests
# ---------------------------------------------------------------------------


class TestBenchmarkRunner:
    async def test_run_single_basic(self):
        """run_single executes a query and returns a BenchmarkResult."""
        mock_memory = _make_mock_memory()
        runner = BenchmarkRunner(mock_memory)

        result = await runner.run_single(
            {"query": "How does refresh_access_token work?", "type": "specific"},
        )

        assert isinstance(result, BenchmarkResult)
        assert result.query == "How does refresh_access_token work?"
        assert result.query_type == "specific"
        assert result.mode == "HYBRID"
        assert len(result.results) == 1
        assert result.latency_ms > 0
        mock_memory.query.assert_awaited_once_with(
            "How does refresh_access_token work?",
        )

    async def test_run_single_collects_expected_fields(self):
        """run_single gathers expected_* keys into the expected dict."""
        mock_memory = _make_mock_memory()
        runner = BenchmarkRunner(mock_memory)

        result = await runner.run_single({
            "query": "test",
            "type": "specific",
            "expected_sources": ["src/auth/service.py"],
            "expected_answer": "bun",
        })

        assert result.expected == {
            "expected_sources": ["src/auth/service.py"],
            "expected_answer": "bun",
        }

    async def test_run_single_no_expected_fields(self):
        """run_single works when there are no expected_* keys."""
        mock_memory = _make_mock_memory()
        runner = BenchmarkRunner(mock_memory)

        result = await runner.run_single({"query": "test", "type": "hybrid"})
        assert result.expected == {}

    async def test_run_single_preserves_mode_from_query_result(self):
        """The mode in BenchmarkResult comes from QueryResult."""
        qr = _make_query_result(mode="LOCAL")
        mock_memory = _make_mock_memory(qr)
        runner = BenchmarkRunner(mock_memory)

        result = await runner.run_single({"query": "test", "type": "specific"})
        assert result.mode == "LOCAL"

    async def test_run_single_handles_query_failure(self):
        """run_single returns ERROR mode when query raises an exception."""
        mock_memory = MagicMock()
        mock_memory.query = AsyncMock(side_effect=RuntimeError("Neo4j down"))
        runner = BenchmarkRunner(mock_memory)

        result = await runner.run_single({"query": "fail", "type": "specific"})

        assert result.mode == "ERROR"
        assert result.results == []
        assert result.community_summaries == []
        assert result.latency_ms > 0

    async def test_run_single_defaults_unknown_type(self):
        """run_single defaults query_type to 'unknown' when not provided."""
        mock_memory = _make_mock_memory()
        runner = BenchmarkRunner(mock_memory)

        result = await runner.run_single({"query": "no type here"})
        assert result.query_type == "unknown"

    async def test_run_default_queries(self):
        """run() uses BENCHMARK_QUERIES by default."""
        mock_memory = _make_mock_memory()
        runner = BenchmarkRunner(mock_memory)

        results = await runner.run()

        assert len(results) == len(BENCHMARK_QUERIES)
        assert mock_memory.query.await_count == len(BENCHMARK_QUERIES)
        for result, query_dict in zip(results, BENCHMARK_QUERIES):
            assert result.query == query_dict["query"]
            assert result.query_type == query_dict["type"]

    async def test_run_custom_queries(self):
        """run() accepts a custom query list."""
        mock_memory = _make_mock_memory()
        runner = BenchmarkRunner(mock_memory)

        custom = [
            {"query": "custom query 1", "type": "specific"},
            {"query": "custom query 2", "type": "broad"},
        ]
        results = await runner.run(queries=custom)

        assert len(results) == 2
        assert results[0].query == "custom query 1"
        assert results[1].query == "custom query 2"

    async def test_run_empty_queries(self):
        """run() with empty list returns empty results."""
        mock_memory = _make_mock_memory()
        runner = BenchmarkRunner(mock_memory)

        results = await runner.run(queries=[])
        assert results == []
        mock_memory.query.assert_not_awaited()

    async def test_run_measures_latency(self):
        """run_single records a positive latency_ms."""
        mock_memory = _make_mock_memory()
        runner = BenchmarkRunner(mock_memory)

        result = await runner.run_single({"query": "timing test", "type": "test"})
        assert result.latency_ms >= 0

    async def test_run_single_empty_results(self):
        """run_single handles QueryResult with no results gracefully."""
        qr = _make_query_result(results=[], community_summaries=[], mode="GLOBAL")
        mock_memory = _make_mock_memory(qr)
        runner = BenchmarkRunner(mock_memory)

        result = await runner.run_single({"query": "nothing", "type": "broad"})

        assert result.results == []
        assert result.community_summaries == []
        assert result.mode == "GLOBAL"
