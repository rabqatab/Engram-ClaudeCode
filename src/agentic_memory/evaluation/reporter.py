"""Evaluation reporter that generates markdown comparison reports.

Given evaluation scores from both Pipeline A and Pipeline B, the reporter
generates a markdown comparison report including per-query tables, aggregate
statistics, score distributions, statistical significance tests, and
recommendations.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from agentic_memory.evaluation.benchmark import BenchmarkResult
from agentic_memory.evaluation.judge import JudgeResult

# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class EvalResult:
    """Holds a single pipeline's evaluation results.

    Attributes
    ----------
    pipeline_name:
        Human-readable name (e.g. ``"Pipeline A"``).
    benchmark_results:
        The list of :class:`BenchmarkResult` from the benchmark run.
    judge_results:
        The list of :class:`JudgeResult` from the LLM judge.
    """

    pipeline_name: str
    benchmark_results: list[BenchmarkResult] = field(default_factory=list)
    judge_results: list[JudgeResult] = field(default_factory=list)


@dataclass
class ComparisonReport:
    """A rendered comparison report between two pipeline evaluations.

    Attributes
    ----------
    pipeline_a:
        Evaluation results for the first pipeline.
    pipeline_b:
        Evaluation results for the second pipeline.
    generated_at:
        ISO-8601 timestamp of when the report was generated.
    markdown:
        The rendered markdown report.
    """

    pipeline_a: EvalResult
    pipeline_b: EvalResult
    generated_at: str
    markdown: str


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _compute_stats(scores: list[float]) -> dict[str, float]:
    """Compute descriptive statistics for a list of scores.

    Parameters
    ----------
    scores:
        A list of numeric scores.

    Returns
    -------
    dict[str, float]
        Keys: ``mean``, ``median``, ``std``, ``min``, ``max``.
        Returns all zeros when *scores* is empty.
    """
    if not scores:
        return {"mean": 0.0, "median": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}

    mean = statistics.mean(scores)
    median = statistics.median(scores)
    std = statistics.pstdev(scores)  # population std dev
    return {
        "mean": mean,
        "median": median,
        "std": std,
        "min": min(scores),
        "max": max(scores),
    }


def _format_table(headers: list[str], rows: list[list[str]]) -> str:
    """Render a markdown table from headers and row data.

    Parameters
    ----------
    headers:
        Column header strings.
    rows:
        List of rows, each row being a list of cell strings.

    Returns
    -------
    str
        A markdown-formatted table string.
    """
    if not headers:
        return ""

    # Build header row
    header_line = "| " + " | ".join(headers) + " |"
    separator = "| " + " | ".join("---" for _ in headers) + " |"

    # Build data rows
    data_lines: list[str] = []
    for row in rows:
        # Pad row to match header length
        padded = row + [""] * (len(headers) - len(row))
        data_lines.append("| " + " | ".join(padded[: len(headers)]) + " |")

    return "\n".join([header_line, separator, *data_lines])


def _wilcoxon_test(
    scores_a: list[float],
    scores_b: list[float],
) -> dict[str, Any]:
    """Run a Wilcoxon signed-rank test on paired scores.

    Parameters
    ----------
    scores_a:
        Scores from pipeline A.
    scores_b:
        Scores from pipeline B (same length as *scores_a*).

    Returns
    -------
    dict[str, Any]
        Keys: ``statistic``, ``p_value``, ``significant``, ``note``.
        When scipy is unavailable or the sample is too small, ``note``
        explains the limitation and ``p_value`` is ``None``.
    """
    if len(scores_a) != len(scores_b):
        return {
            "statistic": None,
            "p_value": None,
            "significant": False,
            "note": "Cannot compare: score lists have different lengths.",
        }

    if len(scores_a) < 6:
        return {
            "statistic": None,
            "p_value": None,
            "significant": False,
            "note": (
                f"Sample size too small for Wilcoxon test "
                f"(n={len(scores_a)}, need at least 6)."
            ),
        }

    # Check if all differences are zero
    diffs = [a - b for a, b in zip(scores_a, scores_b)]
    if all(d == 0 for d in diffs):
        return {
            "statistic": None,
            "p_value": 1.0,
            "significant": False,
            "note": "All paired differences are zero; scores are identical.",
        }

    try:
        from scipy.stats import wilcoxon

        stat, p_value = wilcoxon(scores_a, scores_b)
        return {
            "statistic": float(stat),
            "p_value": float(p_value),
            "significant": p_value < 0.05,
            "note": "",
        }
    except ImportError:
        return {
            "statistic": None,
            "p_value": None,
            "significant": False,
            "note": "scipy is not installed; cannot run Wilcoxon test.",
        }
    except Exception as exc:
        return {
            "statistic": None,
            "p_value": None,
            "significant": False,
            "note": f"Wilcoxon test failed: {exc}",
        }


# ---------------------------------------------------------------------------
# Reporter
# ---------------------------------------------------------------------------


class Reporter:
    """Generate markdown comparison reports from evaluation results."""

    def generate_report(
        self,
        pipeline_a: EvalResult,
        pipeline_b: EvalResult,
    ) -> ComparisonReport:
        """Generate a full comparison report between two pipeline evaluations.

        Parameters
        ----------
        pipeline_a:
            Evaluation results for the first pipeline.
        pipeline_b:
            Evaluation results for the second pipeline.

        Returns
        -------
        ComparisonReport
            The comparison report with rendered markdown.
        """
        generated_at = datetime.now(timezone.utc).isoformat()

        scores_a = [jr.score for jr in pipeline_a.judge_results]
        scores_b = [jr.score for jr in pipeline_b.judge_results]

        stats_a = _compute_stats([float(s) for s in scores_a])
        stats_b = _compute_stats([float(s) for s in scores_b])

        latencies_a = [br.latency_ms for br in pipeline_a.benchmark_results]
        latencies_b = [br.latency_ms for br in pipeline_b.benchmark_results]

        latency_stats_a = _compute_stats(latencies_a)
        latency_stats_b = _compute_stats(latencies_b)

        wilcoxon_result = _wilcoxon_test(
            [float(s) for s in scores_a],
            [float(s) for s in scores_b],
        )

        sections: list[str] = []

        # --- Summary Header ---
        sections.append(self._render_header(pipeline_a, pipeline_b, generated_at))

        # --- Per-Query Comparison Table ---
        sections.append(
            self._render_per_query_table(pipeline_a, pipeline_b)
        )

        # --- Aggregate Statistics ---
        sections.append(
            self._render_aggregate_stats(
                pipeline_a, pipeline_b,
                stats_a, stats_b,
                latency_stats_a, latency_stats_b,
                scores_a, scores_b,
            )
        )

        # --- Score Distribution ---
        sections.append(
            self._render_score_distribution(pipeline_a, pipeline_b, scores_a, scores_b)
        )

        # --- Statistical Significance ---
        sections.append(self._render_significance(wilcoxon_result))

        # --- Recommendation ---
        sections.append(
            self._render_recommendation(
                pipeline_a, pipeline_b,
                stats_a, stats_b,
                wilcoxon_result,
            )
        )

        markdown = "\n\n".join(sections)

        return ComparisonReport(
            pipeline_a=pipeline_a,
            pipeline_b=pipeline_b,
            generated_at=generated_at,
            markdown=markdown,
        )

    # --- Section renderers ---

    def _render_header(
        self,
        pipeline_a: EvalResult,
        pipeline_b: EvalResult,
        generated_at: str,
    ) -> str:
        """Render the report summary header."""
        return (
            f"# Evaluation Comparison Report\n\n"
            f"**Generated:** {generated_at}\n\n"
            f"**Pipelines compared:** "
            f"{pipeline_a.pipeline_name} vs {pipeline_b.pipeline_name}"
        )

    def _render_per_query_table(
        self,
        pipeline_a: EvalResult,
        pipeline_b: EvalResult,
    ) -> str:
        """Render the per-query comparison table."""
        lines: list[str] = ["## Per-Query Comparison"]

        # Build a lookup from query -> (BenchmarkResult, JudgeResult) for each pipeline
        a_bench = {br.query: br for br in pipeline_a.benchmark_results}
        a_judge = {jr.query: jr for jr in pipeline_a.judge_results}
        b_bench = {br.query: br for br in pipeline_b.benchmark_results}
        b_judge = {jr.query: jr for jr in pipeline_b.judge_results}

        # Collect all unique queries in order of appearance
        seen: set[str] = set()
        all_queries: list[str] = []
        for br in pipeline_a.benchmark_results:
            if br.query not in seen:
                all_queries.append(br.query)
                seen.add(br.query)
        for br in pipeline_b.benchmark_results:
            if br.query not in seen:
                all_queries.append(br.query)
                seen.add(br.query)

        if not all_queries:
            lines.append("\n_No queries to compare._")
            return "\n".join(lines)

        headers = [
            "Query",
            "Type",
            f"{pipeline_a.pipeline_name} Score",
            f"{pipeline_b.pipeline_name} Score",
            "Winner",
            f"{pipeline_a.pipeline_name} Latency (ms)",
            f"{pipeline_b.pipeline_name} Latency (ms)",
        ]

        rows: list[list[str]] = []
        for query in all_queries:
            br_a = a_bench.get(query)
            jr_a = a_judge.get(query)
            br_b = b_bench.get(query)
            jr_b = b_judge.get(query)

            query_type = ""
            if br_a:
                query_type = br_a.query_type
            elif br_b:
                query_type = br_b.query_type

            score_a = jr_a.score if jr_a else "-"
            score_b = jr_b.score if jr_b else "-"
            latency_a = f"{br_a.latency_ms:.1f}" if br_a else "-"
            latency_b = f"{br_b.latency_ms:.1f}" if br_b else "-"

            # Determine winner
            if isinstance(score_a, int) and isinstance(score_b, int):
                if score_a > score_b:
                    winner = pipeline_a.pipeline_name
                elif score_b > score_a:
                    winner = pipeline_b.pipeline_name
                else:
                    winner = "Tie"
            else:
                winner = "-"

            # Truncate long queries for table readability
            display_query = query
            if len(display_query) > 60:
                display_query = display_query[:57] + "..."

            rows.append([
                display_query,
                query_type,
                str(score_a),
                str(score_b),
                winner,
                str(latency_a),
                str(latency_b),
            ])

        lines.append("")
        lines.append(_format_table(headers, rows))

        return "\n".join(lines)

    def _render_aggregate_stats(
        self,
        pipeline_a: EvalResult,
        pipeline_b: EvalResult,
        stats_a: dict[str, float],
        stats_b: dict[str, float],
        latency_stats_a: dict[str, float],
        latency_stats_b: dict[str, float],
        scores_a: list[int],
        scores_b: list[int],
    ) -> str:
        """Render aggregate statistics section."""
        lines: list[str] = ["## Aggregate Statistics"]

        total_queries = max(len(scores_a), len(scores_b))

        headers = ["Metric", pipeline_a.pipeline_name, pipeline_b.pipeline_name]
        rows = [
            [
                "Mean Score",
                f"{stats_a['mean']:.2f}",
                f"{stats_b['mean']:.2f}",
            ],
            [
                "Median Score",
                f"{stats_a['median']:.2f}",
                f"{stats_b['median']:.2f}",
            ],
            [
                "Std Dev",
                f"{stats_a['std']:.2f}",
                f"{stats_b['std']:.2f}",
            ],
            [
                "Mean Latency (ms)",
                f"{latency_stats_a['mean']:.1f}",
                f"{latency_stats_b['mean']:.1f}",
            ],
        ]

        lines.append("")
        lines.append(_format_table(headers, rows))
        lines.append("")
        lines.append(f"**Total queries evaluated:** {total_queries}")

        return "\n".join(lines)

    def _render_score_distribution(
        self,
        pipeline_a: EvalResult,
        pipeline_b: EvalResult,
        scores_a: list[int],
        scores_b: list[int],
    ) -> str:
        """Render score distribution section."""
        lines: list[str] = ["## Score Distribution"]

        headers = ["Score", pipeline_a.pipeline_name, pipeline_b.pipeline_name]
        rows: list[list[str]] = []

        for score_val in range(1, 6):
            count_a = scores_a.count(score_val)
            count_b = scores_b.count(score_val)
            rows.append([str(score_val), str(count_a), str(count_b)])

        lines.append("")
        lines.append(_format_table(headers, rows))

        return "\n".join(lines)

    def _render_significance(
        self,
        wilcoxon_result: dict[str, Any],
    ) -> str:
        """Render statistical significance section."""
        lines: list[str] = ["## Statistical Significance"]

        note = wilcoxon_result.get("note", "")
        p_value = wilcoxon_result.get("p_value")
        statistic = wilcoxon_result.get("statistic")
        significant = wilcoxon_result.get("significant", False)

        if note:
            lines.append("")
            lines.append(f"_{note}_")

        if p_value is not None:
            lines.append("")
            lines.append(f"- **Test:** Wilcoxon signed-rank test")
            if statistic is not None:
                lines.append(f"- **Statistic:** {statistic:.4f}")
            lines.append(f"- **p-value:** {p_value:.4f}")
            if significant:
                lines.append(
                    "- **Result:** The difference is **statistically significant** "
                    "(p < 0.05)."
                )
            else:
                lines.append(
                    "- **Result:** The difference is **not statistically significant** "
                    "(p >= 0.05)."
                )

        return "\n".join(lines)

    def _render_recommendation(
        self,
        pipeline_a: EvalResult,
        pipeline_b: EvalResult,
        stats_a: dict[str, float],
        stats_b: dict[str, float],
        wilcoxon_result: dict[str, Any],
    ) -> str:
        """Render the recommendation section."""
        lines: list[str] = ["## Recommendation"]

        mean_a = stats_a["mean"]
        mean_b = stats_b["mean"]
        significant = wilcoxon_result.get("significant", False)

        if mean_a == 0.0 and mean_b == 0.0:
            lines.append("")
            lines.append(
                "No scores available to make a recommendation."
            )
            return "\n".join(lines)

        if mean_a > mean_b:
            higher = pipeline_a.pipeline_name
            lower = pipeline_b.pipeline_name
            diff = mean_a - mean_b
        elif mean_b > mean_a:
            higher = pipeline_b.pipeline_name
            lower = pipeline_a.pipeline_name
            diff = mean_b - mean_a
        else:
            lines.append("")
            lines.append(
                f"Both pipelines scored equally (mean = {mean_a:.2f}). "
                f"No clear winner."
            )
            return "\n".join(lines)

        lines.append("")
        lines.append(
            f"**{higher}** scored higher on average "
            f"({diff:.2f} points above {lower})."
        )

        if significant:
            lines.append(
                "This difference is statistically significant (p < 0.05)."
            )
            lines.append(
                f"\n**Recommendation:** Use **{higher}** for production."
            )
        else:
            lines.append(
                "However, this difference is **not** statistically significant."
            )
            lines.append(
                f"\n**Recommendation:** Consider additional evaluation before choosing "
                f"between the pipelines."
            )

        return "\n".join(lines)
