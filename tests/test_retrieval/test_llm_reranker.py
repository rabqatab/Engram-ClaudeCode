"""Tests for LLM-based re-ranking."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from agentic_memory.retrieval.llm_reranker import (
    LLMReranker,
    apply_llm_scores,
    should_rerank,
)
from agentic_memory.retrieval.reranker import ScoredCandidate


def _candidate(
    node_id: str = "n1",
    score: float = 0.5,
    name: str = "Entity",
    description: str = "A description",
) -> ScoredCandidate:
    return ScoredCandidate(
        node_id=node_id,
        score=score,
        properties={"name": name, "description": description},
    )


def _mock_llm(response_text: str) -> MagicMock:
    mock = MagicMock()
    mock.models.generate_content.return_value = MagicMock(text=response_text)
    return mock


# ---------------------------------------------------------------------------
# LLMReranker.score()
# ---------------------------------------------------------------------------


class TestLLMRerankerScore:
    def test_score_returns_relevance_scores(self):
        llm = _mock_llm("[0.9, 0.3, 0.7]")
        reranker = LLMReranker(llm_client=llm)
        candidates = [_candidate(f"n{i}") for i in range(3)]

        scores = reranker.score("query", candidates)

        assert len(scores) == 3
        assert scores[0] == pytest.approx(0.9)
        assert scores[1] == pytest.approx(0.3)
        assert scores[2] == pytest.approx(0.7)

    def test_score_fallback_on_failure(self):
        llm = MagicMock()
        llm.models.generate_content.side_effect = RuntimeError("API down")
        reranker = LLMReranker(llm_client=llm)
        candidates = [_candidate(f"n{i}") for i in range(3)]

        scores = reranker.score("query", candidates)

        assert scores == [0.0, 0.0, 0.0]

    def test_score_pads_short_response(self):
        llm = _mock_llm("[0.8]")  # Only 1 score for 3 candidates
        reranker = LLMReranker(llm_client=llm)
        candidates = [_candidate(f"n{i}") for i in range(3)]

        scores = reranker.score("query", candidates)

        assert len(scores) == 3
        assert scores[0] == pytest.approx(0.8)
        assert scores[1] == 0.0
        assert scores[2] == 0.0

    def test_score_clamps_values(self):
        llm = _mock_llm("[1.5, -0.3]")
        reranker = LLMReranker(llm_client=llm)
        candidates = [_candidate(f"n{i}") for i in range(2)]

        scores = reranker.score("query", candidates)

        assert scores[0] == 1.0  # clamped from 1.5
        assert scores[1] == 0.0  # clamped from -0.3


# ---------------------------------------------------------------------------
# should_rerank()
# ---------------------------------------------------------------------------


class TestShouldRerank:
    def test_should_rerank_low_spread(self):
        candidates = [_candidate(score=0.5), _candidate(score=0.6)]
        assert should_rerank(candidates, spread_threshold=0.3) is True

    def test_should_rerank_high_spread(self):
        candidates = [_candidate(score=0.1), _candidate(score=0.9)]
        assert should_rerank(candidates, spread_threshold=0.3) is False

    def test_should_rerank_single_candidate(self):
        assert should_rerank([_candidate()]) is False

    def test_should_rerank_empty(self):
        assert should_rerank([]) is False


# ---------------------------------------------------------------------------
# apply_llm_scores()
# ---------------------------------------------------------------------------


class TestApplyLLMScores:
    def test_apply_llm_scores_blends(self):
        candidates = [
            _candidate("a", score=0.8),
            _candidate("b", score=0.6),
        ]
        llm_scores = [0.2, 0.9]

        result = apply_llm_scores(candidates, llm_scores, weight=0.5)

        # a: (1-0.5)*0.8 + 0.5*0.2 = 0.5
        # b: (1-0.5)*0.6 + 0.5*0.9 = 0.75
        assert result[0].node_id == "b"  # b should rank higher
        assert result[0].score == pytest.approx(0.75)
        assert result[1].score == pytest.approx(0.5)

    def test_apply_llm_scores_zero_weight(self):
        candidates = [_candidate("a", score=0.8), _candidate("b", score=0.6)]
        llm_scores = [0.1, 0.9]

        result = apply_llm_scores(candidates, llm_scores, weight=0.0)

        # No change — should return original
        assert result[0].node_id == "a"
        assert result[0].score == pytest.approx(0.8)
