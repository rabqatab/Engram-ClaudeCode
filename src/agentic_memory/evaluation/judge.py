"""LLM-based judge for scoring retrieval quality using Gemini.

Uses the Gemini 3 Pro model to rate how relevant a set of retrieved results
is to a given query, on a 1-5 scale.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from google import genai

from agentic_memory.config import settings
from agentic_memory.evaluation.benchmark import BenchmarkResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

JUDGE_PROMPT = """
Rate relevance on a 1-5 scale:
1 = Completely irrelevant
2 = Tangentially related
3 = Somewhat relevant but missing key info
4 = Mostly relevant, covers main points
5 = Highly relevant, directly answers the query

Query: {query}
Retrieved Context: {context}

Score (1-5):
Reasoning:
"""


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class JudgeResult:
    """Result from an LLM judge evaluation.

    Attributes
    ----------
    query:
        The original query text.
    score:
        Relevance score (1-5).
    reasoning:
        The LLM's reasoning for the score.
    raw_response:
        The full LLM response for debugging.
    """

    query: str
    score: int
    reasoning: str
    raw_response: str


# ---------------------------------------------------------------------------
# Score / reasoning parsing
# ---------------------------------------------------------------------------

# Try to match a score after a "Score" label (e.g. "Score (1-5): 4" or "Score: 3")
_SCORE_LABEL_RE = re.compile(
    r"[Ss]core\s*(?:\([^)]*\))?\s*:\s*([1-5])",
)
# Fallback: match a standalone digit 1-5 (not preceded/followed by other digits
# or inside a range like "1-5")
_SCORE_STANDALONE_RE = re.compile(r"(?<!\d)(?<!-)([1-5])(?![-\d])")


def _parse_score(text: str) -> int:
    """Extract a score digit 1-5 from *text*.

    First tries to find a score after a ``Score:`` or ``Score (1-5):``
    label.  Falls back to the first standalone digit 1-5 in the text.

    Returns 3 as the default when no valid score is found.
    """
    # Priority: look for a labeled score
    match = _SCORE_LABEL_RE.search(text)
    if match:
        return int(match.group(1))

    # Fallback: first standalone 1-5 digit
    match = _SCORE_STANDALONE_RE.search(text)
    if match:
        return int(match.group(1))

    return 3


def _parse_reasoning(text: str) -> str:
    """Extract reasoning text after ``Reasoning:`` if present.

    Falls back to the full text (stripped) when the marker is absent.
    """
    lower = text.lower()
    idx = lower.find("reasoning:")
    if idx != -1:
        # Everything after the "Reasoning:" label
        return text[idx + len("reasoning:"):].strip()
    return text.strip()


# ---------------------------------------------------------------------------
# Context assembly
# ---------------------------------------------------------------------------


def _assemble_context(
    results: list[dict[str, Any]],
    community_summaries: list[dict[str, Any]],
) -> str:
    """Build a textual context string from query results and community summaries.

    This assembles a human-readable representation that the LLM judge can
    evaluate for relevance.
    """
    parts: list[str] = []

    for i, result in enumerate(results, 1):
        props = result.get("properties", {})
        content = (
            props.get("content")
            or props.get("description")
            or props.get("name")
            or str(props)
        )
        score = result.get("score", "N/A")
        parts.append(f"Result {i} (score={score}): {content}")

    for i, cs in enumerate(community_summaries, 1):
        summary = cs.get("summary", "")
        parts.append(f"Community Summary {i}: {summary}")

    return "\n".join(parts) if parts else "(no results)"


# ---------------------------------------------------------------------------
# LLM Judge
# ---------------------------------------------------------------------------


class LLMJudge:
    """Score retrieval quality using Gemini 3 Pro as an LLM judge.

    Parameters
    ----------
    api_key:
        Optional Gemini API key.  Falls back to
        :attr:`~agentic_memory.config.Settings.gemini_api_key`.
    """

    def __init__(self, api_key: str | None = None) -> None:
        self._client = genai.Client(api_key=api_key or settings.gemini_api_key)
        self._model = settings.gemini_judge_model

    def judge(self, query: str, context: str) -> JudgeResult:
        """Score a query/context pair for relevance.

        Parameters
        ----------
        query:
            The original query text.
        context:
            The assembled textual context from retrieval results.

        Returns
        -------
        JudgeResult
            Contains the parsed score, reasoning, and raw response.
        """
        prompt = JUDGE_PROMPT.format(query=query, context=context)

        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=prompt,
            )
        except Exception:
            logger.exception("Gemini judge API call failed")
            return JudgeResult(
                query=query,
                score=3,
                reasoning="API call failed",
                raw_response="",
            )

        raw_text = response.text or ""

        return JudgeResult(
            query=query,
            score=_parse_score(raw_text),
            reasoning=_parse_reasoning(raw_text),
            raw_response=raw_text,
        )

    def judge_benchmark_result(
        self,
        benchmark_result: BenchmarkResult,
    ) -> JudgeResult:
        """Score a :class:`BenchmarkResult` for relevance.

        Assembles context from the benchmark result's ``results`` and
        ``community_summaries``, then delegates to :meth:`judge`.

        Parameters
        ----------
        benchmark_result:
            A benchmark result to evaluate.

        Returns
        -------
        JudgeResult
            The judge's evaluation.
        """
        context = _assemble_context(
            benchmark_result.results,
            benchmark_result.community_summaries,
        )
        return self.judge(benchmark_result.query, context)
