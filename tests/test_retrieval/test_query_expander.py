"""Tests for the QueryExpander class."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from agentic_memory.retrieval.query_expander import QueryExpander


def _mock_llm(response_text: str) -> MagicMock:
    """Create a mock LLM client that returns the given text."""
    mock = MagicMock()
    mock.models.generate_content.return_value = MagicMock(text=response_text)
    return mock


class TestQueryExpander:
    def test_expand_returns_original_plus_variations(self):
        llm = _mock_llm('["alt query 1", "alt query 2", "alt query 3"]')
        expander = QueryExpander(llm_client=llm)
        result = expander.expand("test query", max_expansions=3)
        assert result[0] == "test query"
        assert len(result) == 4  # original + 3

    def test_expand_deduplicates(self):
        llm = _mock_llm('["Test Query", "alt query", "test query"]')
        expander = QueryExpander(llm_client=llm)
        result = expander.expand("test query", max_expansions=3)
        # "Test Query" and "test query" both match original (case-insensitive)
        assert result[0] == "test query"
        assert len(result) == 2  # original + "alt query"

    def test_expand_limits_count(self):
        llm = _mock_llm('["a", "b", "c", "d", "e"]')
        expander = QueryExpander(llm_client=llm)
        result = expander.expand("query", max_expansions=2)
        assert len(result) <= 3  # original + max_expansions

    def test_expand_empty_query(self):
        llm = _mock_llm("[]")
        expander = QueryExpander(llm_client=llm)
        assert expander.expand("") == []
        assert expander.expand(None) == []

    def test_expand_llm_failure_returns_original(self):
        llm = MagicMock()
        llm.models.generate_content.side_effect = RuntimeError("API down")
        expander = QueryExpander(llm_client=llm)
        result = expander.expand("test query")
        assert result == ["test query"]
