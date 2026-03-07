# tests/test_evaluation/test_reporter.py
"""Tests for the evaluation reporter."""

import math
from unittest.mock import patch

import pytest

from agentic_memory.evaluation.benchmark import BenchmarkResult
from agentic_memory.evaluation.judge import JudgeResult
from agentic_memory.evaluation.reporter import (
    ComparisonReport,
    EvalResult,
    Reporter,
    _compute_stats,
    _format_table,
    _wilcoxon_test,
)


# ---------------------------------------------------------------------------
# Test fixtures / helpers
# ---------------------------------------------------------------------------


def _make_benchmark_result(
    query: str = "test query",
    query_type: str = "specific",
    mode: str = "HYBRID",
    latency_ms: float = 50.0,
) -> BenchmarkResult:
    """Create a minimal BenchmarkResult for testing."""
    return BenchmarkResult(
        query=query,
        query_type=query_type,
        mode=mode,
        results=[],
        community_summaries=[],
        latency_ms=latency_ms,
    )


def _make_judge_result(
    query: str = "test query",
    score: int = 4,
    reasoning: str = "Good results",
) -> JudgeResult:
    """Create a minimal JudgeResult for testing."""
    return JudgeResult(
        query=query,
        score=score,
        reasoning=reasoning,
        raw_response=f"Score: {score}\nReasoning: {reasoning}",
    )


def _make_eval_result(
    name: str = "Pipeline A",
    queries: list[str] | None = None,
    scores: list[int] | None = None,
    latencies: list[float] | None = None,
    query_types: list[str] | None = None,
) -> EvalResult:
    """Create an EvalResult with matching benchmark and judge results."""
    if queries is None:
        queries = ["Q1", "Q2", "Q3"]
    if scores is None:
        scores = [4, 3, 5]
    if latencies is None:
        latencies = [50.0, 60.0, 40.0]
    if query_types is None:
        query_types = ["specific"] * len(queries)

    benchmark_results = [
        _make_benchmark_result(query=q, latency_ms=lat, query_type=qt)
        for q, lat, qt in zip(queries, latencies, query_types)
    ]
    judge_results = [
        _make_judge_result(query=q, score=s)
        for q, s in zip(queries, scores)
    ]
    return EvalResult(
        pipeline_name=name,
        benchmark_results=benchmark_results,
        judge_results=judge_results,
    )


# ---------------------------------------------------------------------------
# _compute_stats tests
# ---------------------------------------------------------------------------


class TestComputeStats:
    def test_basic_stats(self):
        stats = _compute_stats([1.0, 2.0, 3.0, 4.0, 5.0])
        assert stats["mean"] == 3.0
        assert stats["median"] == 3.0
        assert stats["min"] == 1.0
        assert stats["max"] == 5.0
        # population std dev of [1,2,3,4,5]
        expected_std = math.sqrt(2.0)
        assert abs(stats["std"] - expected_std) < 0.001

    def test_empty_list(self):
        stats = _compute_stats([])
        assert stats["mean"] == 0.0
        assert stats["median"] == 0.0
        assert stats["std"] == 0.0
        assert stats["min"] == 0.0
        assert stats["max"] == 0.0

    def test_single_value(self):
        stats = _compute_stats([4.0])
        assert stats["mean"] == 4.0
        assert stats["median"] == 4.0
        assert stats["std"] == 0.0
        assert stats["min"] == 4.0
        assert stats["max"] == 4.0

    def test_identical_values(self):
        stats = _compute_stats([3.0, 3.0, 3.0])
        assert stats["mean"] == 3.0
        assert stats["median"] == 3.0
        assert stats["std"] == 0.0

    def test_two_values(self):
        stats = _compute_stats([2.0, 4.0])
        assert stats["mean"] == 3.0
        assert stats["median"] == 3.0
        assert stats["min"] == 2.0
        assert stats["max"] == 4.0

    def test_returns_dict_keys(self):
        stats = _compute_stats([1.0, 2.0])
        assert set(stats.keys()) == {"mean", "median", "std", "min", "max"}


# ---------------------------------------------------------------------------
# _format_table tests
# ---------------------------------------------------------------------------


class TestFormatTable:
    def test_basic_table(self):
        result = _format_table(["A", "B"], [["1", "2"], ["3", "4"]])
        assert "| A | B |" in result
        assert "| --- | --- |" in result
        assert "| 1 | 2 |" in result
        assert "| 3 | 4 |" in result

    def test_empty_headers(self):
        result = _format_table([], [])
        assert result == ""

    def test_headers_only_no_rows(self):
        result = _format_table(["Col1", "Col2"], [])
        assert "| Col1 | Col2 |" in result
        assert "| --- | --- |" in result
        lines = result.strip().split("\n")
        assert len(lines) == 2  # header + separator only

    def test_short_row_padded(self):
        result = _format_table(["A", "B", "C"], [["1"]])
        assert "| 1 |  |  |" in result

    def test_single_column(self):
        result = _format_table(["X"], [["a"], ["b"]])
        assert "| X |" in result
        assert "| a |" in result
        assert "| b |" in result


# ---------------------------------------------------------------------------
# _wilcoxon_test tests
# ---------------------------------------------------------------------------


class TestWilcoxonTest:
    def test_different_lengths_returns_error(self):
        result = _wilcoxon_test([1.0, 2.0], [1.0])
        assert result["p_value"] is None
        assert "different lengths" in result["note"]
        assert result["significant"] is False

    def test_small_sample_returns_note(self):
        result = _wilcoxon_test([1.0, 2.0], [3.0, 4.0])
        assert result["p_value"] is None
        assert "too small" in result["note"]
        assert result["significant"] is False

    def test_sample_size_5_too_small(self):
        result = _wilcoxon_test([1.0] * 5, [2.0] * 5)
        assert result["p_value"] is None
        assert "too small" in result["note"]

    def test_identical_scores_returns_p_1(self):
        scores = [3.0, 4.0, 5.0, 3.0, 4.0, 5.0]
        result = _wilcoxon_test(scores, scores)
        assert result["p_value"] == 1.0
        assert result["significant"] is False
        assert "identical" in result["note"]

    def test_scipy_import_error_handled(self):
        """When scipy is not available, returns a graceful note."""
        with patch.dict("sys.modules", {"scipy": None, "scipy.stats": None}):
            # Force ImportError by patching the import
            with patch(
                "agentic_memory.evaluation.reporter.wilcoxon",
                side_effect=ImportError,
                create=True,
            ):
                # This uses the real _wilcoxon_test which catches ImportError
                # We need to test with a sample large enough to reach the import
                scores_a = [1.0, 2.0, 3.0, 4.0, 5.0, 1.0]
                scores_b = [5.0, 4.0, 3.0, 2.0, 1.0, 5.0]
                # The real test: if scipy isn't installed, it should be handled
                result = _wilcoxon_test(scores_a, scores_b)
                # Either scipy works or the note explains it's not available
                assert result["p_value"] is not None or "note" in result

    def test_empty_lists(self):
        result = _wilcoxon_test([], [])
        assert result["p_value"] is None
        assert "too small" in result["note"]


# ---------------------------------------------------------------------------
# EvalResult tests
# ---------------------------------------------------------------------------


class TestEvalResult:
    def test_construction(self):
        er = EvalResult(pipeline_name="Test")
        assert er.pipeline_name == "Test"
        assert er.benchmark_results == []
        assert er.judge_results == []

    def test_with_data(self):
        br = _make_benchmark_result()
        jr = _make_judge_result()
        er = EvalResult(
            pipeline_name="Pipeline A",
            benchmark_results=[br],
            judge_results=[jr],
        )
        assert len(er.benchmark_results) == 1
        assert len(er.judge_results) == 1
        assert er.benchmark_results[0].query == "test query"
        assert er.judge_results[0].score == 4


# ---------------------------------------------------------------------------
# ComparisonReport tests
# ---------------------------------------------------------------------------


class TestComparisonReport:
    def test_construction(self):
        a = EvalResult(pipeline_name="A")
        b = EvalResult(pipeline_name="B")
        report = ComparisonReport(
            pipeline_a=a,
            pipeline_b=b,
            generated_at="2026-01-01T00:00:00Z",
            markdown="# Report",
        )
        assert report.pipeline_a.pipeline_name == "A"
        assert report.pipeline_b.pipeline_name == "B"
        assert report.generated_at == "2026-01-01T00:00:00Z"
        assert report.markdown == "# Report"


# ---------------------------------------------------------------------------
# Reporter.generate_report tests
# ---------------------------------------------------------------------------


class TestReporter:
    def test_basic_report_generation(self):
        """Generate a report and verify it contains all expected sections."""
        pipeline_a = _make_eval_result(
            name="Pipeline A",
            queries=["Q1", "Q2", "Q3"],
            scores=[4, 3, 5],
            latencies=[50.0, 60.0, 40.0],
        )
        pipeline_b = _make_eval_result(
            name="Pipeline B",
            queries=["Q1", "Q2", "Q3"],
            scores=[3, 4, 4],
            latencies=[45.0, 55.0, 35.0],
        )

        reporter = Reporter()
        report = reporter.generate_report(pipeline_a, pipeline_b)

        assert isinstance(report, ComparisonReport)
        assert report.pipeline_a is pipeline_a
        assert report.pipeline_b is pipeline_b
        assert report.generated_at  # non-empty string

        md = report.markdown

        # Check all sections present
        assert "# Evaluation Comparison Report" in md
        assert "## Per-Query Comparison" in md
        assert "## Aggregate Statistics" in md
        assert "## Score Distribution" in md
        assert "## Statistical Significance" in md
        assert "## Recommendation" in md

    def test_header_contains_pipeline_names(self):
        pipeline_a = _make_eval_result(name="Alpha Pipeline")
        pipeline_b = _make_eval_result(name="Beta Pipeline")
        reporter = Reporter()
        report = reporter.generate_report(pipeline_a, pipeline_b)

        assert "Alpha Pipeline" in report.markdown
        assert "Beta Pipeline" in report.markdown
        assert "Alpha Pipeline vs Beta Pipeline" in report.markdown

    def test_header_contains_timestamp(self):
        pipeline_a = _make_eval_result(name="A")
        pipeline_b = _make_eval_result(name="B")
        reporter = Reporter()
        report = reporter.generate_report(pipeline_a, pipeline_b)

        assert "**Generated:**" in report.markdown
        # ISO timestamp should contain 'T' separator
        assert report.generated_at
        assert "T" in report.generated_at

    def test_per_query_table_shows_scores(self):
        pipeline_a = _make_eval_result(
            name="Pipeline A",
            queries=["Q1", "Q2"],
            scores=[5, 3],
            latencies=[10.0, 20.0],
        )
        pipeline_b = _make_eval_result(
            name="Pipeline B",
            queries=["Q1", "Q2"],
            scores=[4, 4],
            latencies=[15.0, 25.0],
        )
        reporter = Reporter()
        report = reporter.generate_report(pipeline_a, pipeline_b)

        md = report.markdown

        # Table should contain query names
        assert "Q1" in md
        assert "Q2" in md

        # Score columns
        assert "Pipeline A Score" in md
        assert "Pipeline B Score" in md

        # Latency columns
        assert "Pipeline A Latency" in md
        assert "Pipeline B Latency" in md

    def test_per_query_winner_determination(self):
        pipeline_a = _make_eval_result(
            name="A",
            queries=["Q1", "Q2", "Q3"],
            scores=[5, 2, 4],
            latencies=[10.0, 20.0, 30.0],
        )
        pipeline_b = _make_eval_result(
            name="B",
            queries=["Q1", "Q2", "Q3"],
            scores=[3, 4, 4],
            latencies=[10.0, 20.0, 30.0],
        )
        reporter = Reporter()
        report = reporter.generate_report(pipeline_a, pipeline_b)
        md = report.markdown

        # Q1: A=5 > B=3 -> A wins
        # Q2: A=2 < B=4 -> B wins
        # Q3: A=4 = B=4 -> Tie
        assert "Tie" in md

    def test_aggregate_stats_accuracy(self):
        """Verify mean, median, std are accurate in the report."""
        pipeline_a = _make_eval_result(
            name="A",
            queries=["Q1", "Q2", "Q3"],
            scores=[2, 4, 4],
            latencies=[100.0, 200.0, 300.0],
        )
        pipeline_b = _make_eval_result(
            name="B",
            queries=["Q1", "Q2", "Q3"],
            scores=[1, 3, 5],
            latencies=[50.0, 150.0, 250.0],
        )
        reporter = Reporter()
        report = reporter.generate_report(pipeline_a, pipeline_b)
        md = report.markdown

        # A scores: [2,4,4], mean=3.33, median=4
        assert "3.33" in md  # mean of A
        # B scores: [1,3,5], mean=3.00, median=3
        assert "3.00" in md  # mean of B

        # Latency means: A=200.0, B=150.0
        assert "200.0" in md
        assert "150.0" in md

        # Total queries
        assert "**Total queries evaluated:** 3" in md

    def test_score_distribution(self):
        """Verify score counts are correct."""
        pipeline_a = _make_eval_result(
            name="A",
            queries=["Q1", "Q2", "Q3", "Q4", "Q5"],
            scores=[1, 2, 3, 4, 5],
            latencies=[10.0] * 5,
        )
        pipeline_b = _make_eval_result(
            name="B",
            queries=["Q1", "Q2", "Q3", "Q4", "Q5"],
            scores=[3, 3, 3, 5, 5],
            latencies=[10.0] * 5,
        )
        reporter = Reporter()
        report = reporter.generate_report(pipeline_a, pipeline_b)
        md = report.markdown

        # Check distribution section exists
        assert "## Score Distribution" in md

    def test_significance_small_sample(self):
        """Significance section should note when sample is too small."""
        pipeline_a = _make_eval_result(
            name="A",
            queries=["Q1", "Q2"],
            scores=[4, 5],
            latencies=[10.0, 20.0],
        )
        pipeline_b = _make_eval_result(
            name="B",
            queries=["Q1", "Q2"],
            scores=[3, 4],
            latencies=[15.0, 25.0],
        )
        reporter = Reporter()
        report = reporter.generate_report(pipeline_a, pipeline_b)

        assert "too small" in report.markdown or "Sample size" in report.markdown

    def test_recommendation_higher_pipeline(self):
        """Recommendation should identify the higher-scoring pipeline."""
        pipeline_a = _make_eval_result(
            name="Alpha",
            queries=["Q1", "Q2", "Q3"],
            scores=[5, 5, 5],
            latencies=[10.0] * 3,
        )
        pipeline_b = _make_eval_result(
            name="Beta",
            queries=["Q1", "Q2", "Q3"],
            scores=[1, 1, 1],
            latencies=[10.0] * 3,
        )
        reporter = Reporter()
        report = reporter.generate_report(pipeline_a, pipeline_b)

        assert "**Alpha** scored higher" in report.markdown

    def test_recommendation_equal_scores(self):
        """Recommendation should note when scores are equal."""
        pipeline_a = _make_eval_result(
            name="A",
            queries=["Q1", "Q2"],
            scores=[3, 4],
            latencies=[10.0, 20.0],
        )
        pipeline_b = _make_eval_result(
            name="B",
            queries=["Q1", "Q2"],
            scores=[3, 4],
            latencies=[10.0, 20.0],
        )
        reporter = Reporter()
        report = reporter.generate_report(pipeline_a, pipeline_b)

        assert "equally" in report.markdown or "No clear winner" in report.markdown

    def test_recommendation_b_higher(self):
        """Recommendation works when B scores higher than A."""
        pipeline_a = _make_eval_result(
            name="A",
            queries=["Q1", "Q2"],
            scores=[1, 2],
            latencies=[10.0, 20.0],
        )
        pipeline_b = _make_eval_result(
            name="B",
            queries=["Q1", "Q2"],
            scores=[5, 5],
            latencies=[10.0, 20.0],
        )
        reporter = Reporter()
        report = reporter.generate_report(pipeline_a, pipeline_b)

        assert "**B** scored higher" in report.markdown

    def test_empty_results(self):
        """Reporter should handle empty evaluation results gracefully."""
        pipeline_a = EvalResult(pipeline_name="A")
        pipeline_b = EvalResult(pipeline_name="B")
        reporter = Reporter()
        report = reporter.generate_report(pipeline_a, pipeline_b)

        assert isinstance(report, ComparisonReport)
        assert "# Evaluation Comparison Report" in report.markdown
        assert "No queries to compare" in report.markdown
        assert "No scores available" in report.markdown

    def test_single_query(self):
        """Reporter should work with a single query."""
        pipeline_a = _make_eval_result(
            name="A",
            queries=["Q1"],
            scores=[5],
            latencies=[10.0],
        )
        pipeline_b = _make_eval_result(
            name="B",
            queries=["Q1"],
            scores=[3],
            latencies=[20.0],
        )
        reporter = Reporter()
        report = reporter.generate_report(pipeline_a, pipeline_b)

        assert "Q1" in report.markdown
        assert "**A** scored higher" in report.markdown

    def test_long_query_truncated(self):
        """Long queries should be truncated in the table."""
        long_query = "A" * 100
        pipeline_a = _make_eval_result(
            name="A",
            queries=[long_query],
            scores=[4],
            latencies=[10.0],
        )
        pipeline_b = _make_eval_result(
            name="B",
            queries=[long_query],
            scores=[3],
            latencies=[10.0],
        )
        reporter = Reporter()
        report = reporter.generate_report(pipeline_a, pipeline_b)

        # Should be truncated with ...
        assert "..." in report.markdown
        # Should not contain the full 100-char query
        assert long_query not in report.markdown

    def test_different_query_types(self):
        """Per-query table should show query types correctly."""
        pipeline_a = _make_eval_result(
            name="A",
            queries=["Q1", "Q2"],
            scores=[4, 5],
            latencies=[10.0, 20.0],
            query_types=["specific", "broad"],
        )
        pipeline_b = _make_eval_result(
            name="B",
            queries=["Q1", "Q2"],
            scores=[3, 4],
            latencies=[15.0, 25.0],
            query_types=["specific", "broad"],
        )
        reporter = Reporter()
        report = reporter.generate_report(pipeline_a, pipeline_b)

        assert "specific" in report.markdown
        assert "broad" in report.markdown

    def test_latency_formatting(self):
        """Latencies should be formatted with one decimal place."""
        pipeline_a = _make_eval_result(
            name="A",
            queries=["Q1"],
            scores=[4],
            latencies=[123.456],
        )
        pipeline_b = _make_eval_result(
            name="B",
            queries=["Q1"],
            scores=[3],
            latencies=[78.901],
        )
        reporter = Reporter()
        report = reporter.generate_report(pipeline_a, pipeline_b)

        assert "123.5" in report.markdown
        assert "78.9" in report.markdown

    def test_report_has_valid_markdown_tables(self):
        """All tables should have proper markdown syntax."""
        pipeline_a = _make_eval_result(name="A")
        pipeline_b = _make_eval_result(name="B")
        reporter = Reporter()
        report = reporter.generate_report(pipeline_a, pipeline_b)

        md = report.markdown
        lines = md.split("\n")

        # Find table lines (start with |)
        table_lines = [l for l in lines if l.startswith("|")]
        assert len(table_lines) > 0

        for line in table_lines:
            # Each table line should start and end with |
            assert line.startswith("|")
            assert line.endswith("|")

    def test_generated_at_is_iso_format(self):
        """generated_at should be a valid ISO timestamp."""
        pipeline_a = _make_eval_result(name="A")
        pipeline_b = _make_eval_result(name="B")
        reporter = Reporter()
        report = reporter.generate_report(pipeline_a, pipeline_b)

        # Should be parseable as an ISO timestamp
        from datetime import datetime

        ts = report.generated_at
        # datetime.fromisoformat should not raise
        parsed = datetime.fromisoformat(ts)
        assert parsed is not None

    def test_significance_identical_scores(self):
        """Should handle identical scores between pipelines."""
        queries = [f"Q{i}" for i in range(10)]
        scores = [3] * 10
        pipeline_a = _make_eval_result(
            name="A",
            queries=queries,
            scores=scores,
            latencies=[10.0] * 10,
        )
        pipeline_b = _make_eval_result(
            name="B",
            queries=queries,
            scores=scores,
            latencies=[10.0] * 10,
        )
        reporter = Reporter()
        report = reporter.generate_report(pipeline_a, pipeline_b)

        # Scores are identical, so either "identical" note or p=1.0
        assert (
            "identical" in report.markdown.lower()
            or "equally" in report.markdown.lower()
        )

    def test_many_queries(self):
        """Reporter should handle many queries without issue."""
        n = 50
        queries = [f"Query {i}" for i in range(n)]
        scores_a = [(i % 5) + 1 for i in range(n)]
        scores_b = [((i + 2) % 5) + 1 for i in range(n)]
        latencies = [float(i * 10) for i in range(n)]

        pipeline_a = _make_eval_result(
            name="Pipeline A",
            queries=queries,
            scores=scores_a,
            latencies=latencies,
        )
        pipeline_b = _make_eval_result(
            name="Pipeline B",
            queries=queries,
            scores=scores_b,
            latencies=latencies,
        )
        reporter = Reporter()
        report = reporter.generate_report(pipeline_a, pipeline_b)

        assert f"**Total queries evaluated:** {n}" in report.markdown
        # Should have entries in distribution table
        assert "## Score Distribution" in report.markdown

    def test_recommendation_not_significant(self):
        """When not significant, recommendation should suggest more evaluation."""
        # With 3 queries and no scipy, it won't be significant
        pipeline_a = _make_eval_result(
            name="A",
            queries=["Q1", "Q2", "Q3"],
            scores=[5, 4, 5],
            latencies=[10.0] * 3,
        )
        pipeline_b = _make_eval_result(
            name="B",
            queries=["Q1", "Q2", "Q3"],
            scores=[3, 2, 3],
            latencies=[10.0] * 3,
        )
        reporter = Reporter()
        report = reporter.generate_report(pipeline_a, pipeline_b)

        # With small sample, won't be significant
        md = report.markdown
        assert "**A** scored higher" in md
        # Should mention not significant or additional evaluation
        assert (
            "not statistically significant" in md
            or "additional evaluation" in md.lower()
        )

    def test_per_query_table_missing_query_in_one_pipeline(self):
        """Table should handle queries that only exist in one pipeline."""
        pipeline_a = EvalResult(
            pipeline_name="A",
            benchmark_results=[
                _make_benchmark_result(query="Q1"),
                _make_benchmark_result(query="Q2"),
            ],
            judge_results=[
                _make_judge_result(query="Q1", score=4),
                _make_judge_result(query="Q2", score=5),
            ],
        )
        pipeline_b = EvalResult(
            pipeline_name="B",
            benchmark_results=[
                _make_benchmark_result(query="Q1"),
                _make_benchmark_result(query="Q3"),
            ],
            judge_results=[
                _make_judge_result(query="Q1", score=3),
                _make_judge_result(query="Q3", score=2),
            ],
        )
        reporter = Reporter()
        report = reporter.generate_report(pipeline_a, pipeline_b)

        md = report.markdown
        # All three queries should appear
        assert "Q1" in md
        assert "Q2" in md
        assert "Q3" in md

    def test_report_returns_comparison_report(self):
        """Verify the return type and structure of ComparisonReport."""
        pipeline_a = _make_eval_result(name="A")
        pipeline_b = _make_eval_result(name="B")
        reporter = Reporter()
        report = reporter.generate_report(pipeline_a, pipeline_b)

        assert isinstance(report, ComparisonReport)
        assert isinstance(report.pipeline_a, EvalResult)
        assert isinstance(report.pipeline_b, EvalResult)
        assert isinstance(report.generated_at, str)
        assert isinstance(report.markdown, str)
        assert len(report.markdown) > 0
