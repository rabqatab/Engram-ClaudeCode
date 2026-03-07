# tests/test_evaluation/test_judge.py
"""Tests for the LLM judge."""

import pytest
from unittest.mock import MagicMock, patch

from agentic_memory.evaluation.benchmark import BenchmarkResult
from agentic_memory.evaluation.judge import (
    JUDGE_PROMPT,
    JudgeResult,
    LLMJudge,
    _assemble_context,
    _parse_reasoning,
    _parse_score,
)


# ---------------------------------------------------------------------------
# _parse_score tests
# ---------------------------------------------------------------------------


class TestParseScore:
    def test_parses_score_at_start(self):
        assert _parse_score("5\nReasoning: Great") == 5

    def test_parses_score_in_sentence(self):
        assert _parse_score("Score: 4\nThe results are relevant") == 4

    def test_parses_first_valid_digit(self):
        assert _parse_score("Score: 3 out of 5") == 3

    def test_defaults_to_3_for_no_match(self):
        assert _parse_score("No numeric score here") == 3

    def test_defaults_to_3_for_empty_string(self):
        assert _parse_score("") == 3

    def test_ignores_digits_outside_1_5(self):
        # "0" and "9" should not match; default to 3
        assert _parse_score("Score: 0 out of 9") == 3

    def test_parses_each_valid_score(self):
        for i in range(1, 6):
            assert _parse_score(f"Score: {i}") == i

    def test_digit_in_word_ignored_if_not_1_5(self):
        # "7" is not in 1-5 range; only first match in [1-5] counts
        assert _parse_score("There were 7 results but score is 4") == 4

    def test_score_with_surrounding_whitespace(self):
        assert _parse_score("   2   ") == 2


# ---------------------------------------------------------------------------
# _parse_reasoning tests
# ---------------------------------------------------------------------------


class TestParseReasoning:
    def test_extracts_after_reasoning_marker(self):
        text = "Score: 4\nReasoning: The results cover the main topic well."
        assert _parse_reasoning(text) == "The results cover the main topic well."

    def test_case_insensitive_marker(self):
        text = "Score: 3\nREASONING: Some reasoning here."
        assert _parse_reasoning(text) == "Some reasoning here."

    def test_mixed_case_marker(self):
        text = "Score: 2\nrEaSoNiNg: Mixed case works too."
        assert _parse_reasoning(text) == "Mixed case works too."

    def test_no_marker_returns_full_text(self):
        text = "Just some text without the marker"
        assert _parse_reasoning(text) == "Just some text without the marker"

    def test_empty_string(self):
        assert _parse_reasoning("") == ""

    def test_reasoning_with_multiline(self):
        text = "Score: 5\nReasoning: Line one.\nLine two.\nLine three."
        result = _parse_reasoning(text)
        assert result.startswith("Line one.")
        assert "Line three." in result

    def test_reasoning_marker_at_end(self):
        text = "Score: 1\nReasoning:"
        assert _parse_reasoning(text) == ""


# ---------------------------------------------------------------------------
# _assemble_context tests
# ---------------------------------------------------------------------------


class TestAssembleContext:
    def test_assembles_results_and_summaries(self):
        results = [
            {
                "node_id": "n1",
                "score": 0.9,
                "properties": {"content": "Token refresh logic"},
            },
            {
                "node_id": "n2",
                "score": 0.7,
                "properties": {"content": "Auth middleware"},
            },
        ]
        summaries = [
            {
                "community_id": "c1",
                "summary": "Authentication community overview",
                "score": 0.85,
            },
        ]

        context = _assemble_context(results, summaries)

        assert "Result 1 (score=0.9): Token refresh logic" in context
        assert "Result 2 (score=0.7): Auth middleware" in context
        assert "Community Summary 1: Authentication community overview" in context

    def test_empty_results_and_summaries(self):
        context = _assemble_context([], [])
        assert context == "(no results)"

    def test_results_only(self):
        results = [
            {"node_id": "n1", "score": 0.8, "properties": {"content": "Some content"}},
        ]
        context = _assemble_context(results, [])
        assert "Result 1" in context
        assert "Community Summary" not in context

    def test_summaries_only(self):
        summaries = [
            {"community_id": "c1", "summary": "A summary", "score": 0.9},
        ]
        context = _assemble_context([], summaries)
        assert "Community Summary 1: A summary" in context
        assert "Result " not in context

    def test_falls_back_to_description(self):
        results = [
            {"node_id": "n1", "score": 0.5, "properties": {"description": "A desc"}},
        ]
        context = _assemble_context(results, [])
        assert "A desc" in context

    def test_falls_back_to_name(self):
        results = [
            {"node_id": "n1", "score": 0.5, "properties": {"name": "MyClass"}},
        ]
        context = _assemble_context(results, [])
        assert "MyClass" in context

    def test_falls_back_to_str_properties(self):
        results = [
            {"node_id": "n1", "score": 0.5, "properties": {"foo": "bar"}},
        ]
        context = _assemble_context(results, [])
        assert "foo" in context

    def test_missing_score_shows_na(self):
        results = [{"properties": {"content": "test"}}]
        context = _assemble_context(results, [])
        assert "score=N/A" in context

    def test_empty_properties(self):
        results = [{"node_id": "n1", "score": 0.5, "properties": {}}]
        context = _assemble_context(results, [])
        assert "Result 1" in context


# ---------------------------------------------------------------------------
# JUDGE_PROMPT tests
# ---------------------------------------------------------------------------


class TestJudgePrompt:
    def test_prompt_has_placeholders(self):
        assert "{query}" in JUDGE_PROMPT
        assert "{context}" in JUDGE_PROMPT

    def test_prompt_is_formattable(self):
        formatted = JUDGE_PROMPT.format(query="test query", context="test context")
        assert "test query" in formatted
        assert "test context" in formatted


# ---------------------------------------------------------------------------
# JudgeResult tests
# ---------------------------------------------------------------------------


class TestJudgeResult:
    def test_dataclass_fields(self):
        result = JudgeResult(
            query="test query",
            score=4,
            reasoning="Good results",
            raw_response="Score: 4\nReasoning: Good results",
        )
        assert result.query == "test query"
        assert result.score == 4
        assert result.reasoning == "Good results"
        assert "Score: 4" in result.raw_response


# ---------------------------------------------------------------------------
# LLMJudge tests
# ---------------------------------------------------------------------------


def _make_mock_genai_response(text: str) -> MagicMock:
    """Create a mock Gemini response with the given text."""
    response = MagicMock()
    response.text = text
    return response


class TestLLMJudge:
    @patch("agentic_memory.evaluation.judge.genai.Client")
    def test_judge_parses_valid_response(self, mock_client_cls):
        """judge() correctly parses a well-formed LLM response."""
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = _make_mock_genai_response(
            "Score (1-5): 4\nReasoning: The results are relevant and cover the query well."
        )
        mock_client_cls.return_value = mock_client

        judge = LLMJudge(api_key="test-key")
        result = judge.judge("How does auth work?", "Auth service handles tokens.")

        assert isinstance(result, JudgeResult)
        assert result.score == 4
        assert "relevant" in result.reasoning.lower()
        assert result.query == "How does auth work?"
        assert result.raw_response != ""

    @patch("agentic_memory.evaluation.judge.genai.Client")
    def test_judge_defaults_score_on_unparseable(self, mock_client_cls):
        """judge() defaults to score 3 when the response is unparseable."""
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = _make_mock_genai_response(
            "I cannot evaluate this properly."
        )
        mock_client_cls.return_value = mock_client

        judge = LLMJudge(api_key="test-key")
        result = judge.judge("test", "context")

        assert result.score == 3

    @patch("agentic_memory.evaluation.judge.genai.Client")
    def test_judge_handles_api_error(self, mock_client_cls):
        """judge() returns score 3 when the API call fails."""
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = RuntimeError("API down")
        mock_client_cls.return_value = mock_client

        judge = LLMJudge(api_key="test-key")
        result = judge.judge("test", "context")

        assert result.score == 3
        assert result.reasoning == "API call failed"
        assert result.raw_response == ""

    @patch("agentic_memory.evaluation.judge.genai.Client")
    def test_judge_handles_none_text(self, mock_client_cls):
        """judge() handles None response text."""
        mock_client = MagicMock()
        response = MagicMock()
        response.text = None
        mock_client.models.generate_content.return_value = response
        mock_client_cls.return_value = mock_client

        judge = LLMJudge(api_key="test-key")
        result = judge.judge("test", "context")

        # Empty string has no 1-5 digit, so defaults to 3
        assert result.score == 3

    @patch("agentic_memory.evaluation.judge.genai.Client")
    def test_judge_scores_1_through_5(self, mock_client_cls):
        """judge() correctly parses scores from 1 to 5."""
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        judge = LLMJudge(api_key="test-key")

        for expected_score in range(1, 6):
            mock_client.models.generate_content.return_value = (
                _make_mock_genai_response(
                    f"Score (1-5): {expected_score}\nReasoning: Test."
                )
            )
            result = judge.judge("q", "c")
            assert result.score == expected_score

    @patch("agentic_memory.evaluation.judge.genai.Client")
    def test_judge_benchmark_result(self, mock_client_cls):
        """judge_benchmark_result assembles context and calls judge."""
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = _make_mock_genai_response(
            "Score (1-5): 5\nReasoning: Excellent results."
        )
        mock_client_cls.return_value = mock_client

        judge = LLMJudge(api_key="test-key")
        benchmark_result = BenchmarkResult(
            query="How does auth work?",
            query_type="specific",
            mode="HYBRID",
            results=[
                {
                    "node_id": "n1",
                    "score": 0.9,
                    "properties": {"content": "Auth service logic"},
                },
            ],
            community_summaries=[
                {
                    "community_id": "c1",
                    "summary": "Auth community overview",
                    "score": 0.85,
                },
            ],
            latency_ms=50.0,
        )

        result = judge.judge_benchmark_result(benchmark_result)

        assert isinstance(result, JudgeResult)
        assert result.score == 5
        assert result.query == "How does auth work?"

        # Verify the assembled context was passed to the model
        call_args = mock_client.models.generate_content.call_args
        prompt = call_args.kwargs.get("contents") or call_args[1].get("contents")
        assert "Auth service logic" in prompt
        assert "Auth community overview" in prompt

    @patch("agentic_memory.evaluation.judge.genai.Client")
    def test_judge_benchmark_result_empty_results(self, mock_client_cls):
        """judge_benchmark_result handles empty results gracefully."""
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = _make_mock_genai_response(
            "Score (1-5): 1\nReasoning: No relevant results."
        )
        mock_client_cls.return_value = mock_client

        judge = LLMJudge(api_key="test-key")
        benchmark_result = BenchmarkResult(
            query="Something obscure",
            query_type="specific",
            mode="LOCAL",
            results=[],
            community_summaries=[],
            latency_ms=10.0,
        )

        result = judge.judge_benchmark_result(benchmark_result)

        assert result.score == 1
        # Verify "(no results)" was passed as context
        call_args = mock_client.models.generate_content.call_args
        prompt = call_args.kwargs.get("contents") or call_args[1].get("contents")
        assert "(no results)" in prompt

    @patch("agentic_memory.evaluation.judge.genai.Client")
    def test_judge_uses_settings_api_key(self, mock_client_cls):
        """LLMJudge falls back to settings.gemini_api_key when no key is provided."""
        with patch("agentic_memory.evaluation.judge.settings") as mock_settings:
            mock_settings.gemini_api_key = "settings-key"
            mock_settings.gemini_judge_model = "gemini-3-pro"
            LLMJudge()
            mock_client_cls.assert_called_once_with(api_key="settings-key")

    @patch("agentic_memory.evaluation.judge.genai.Client")
    def test_judge_uses_explicit_api_key(self, mock_client_cls):
        """LLMJudge uses the explicit api_key over settings."""
        LLMJudge(api_key="explicit-key")
        mock_client_cls.assert_called_once_with(api_key="explicit-key")

    @patch("agentic_memory.evaluation.judge.genai.Client")
    def test_judge_passes_correct_model(self, mock_client_cls):
        """judge() calls generate_content with the configured model."""
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = _make_mock_genai_response(
            "Score (1-5): 3\nReasoning: OK."
        )
        mock_client_cls.return_value = mock_client

        with patch("agentic_memory.evaluation.judge.settings") as mock_settings:
            mock_settings.gemini_api_key = "key"
            mock_settings.gemini_judge_model = "gemini-3-pro"

            judge = LLMJudge(api_key="test-key")
            judge.judge("q", "c")

            call_args = mock_client.models.generate_content.call_args
            assert call_args.kwargs.get("model") == "gemini-3-pro"

    @patch("agentic_memory.evaluation.judge.genai.Client")
    def test_judge_multiline_reasoning(self, mock_client_cls):
        """judge() handles multiline reasoning correctly."""
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = _make_mock_genai_response(
            "Score (1-5): 4\nReasoning: Line one.\nLine two is also reasoning.\nLine three."
        )
        mock_client_cls.return_value = mock_client

        judge = LLMJudge(api_key="test-key")
        result = judge.judge("q", "c")

        assert result.score == 4
        assert "Line one." in result.reasoning
        assert "Line three." in result.reasoning
