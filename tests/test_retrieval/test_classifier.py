"""Tests for the query classifier."""

import pytest

from agentic_memory.retrieval.classifier import QueryMode, classify_query


# ---------------------------------------------------------------------------
# LOCAL: queries with specific code symbols, file paths, or line references
# ---------------------------------------------------------------------------


class TestLocalClassification:
    """Queries containing specific code artifacts should route to LOCAL."""

    @pytest.mark.parametrize(
        "query",
        [
            # Function calls
            "What does refresh_token() do?",
            "Show me the implementation of parse_config()",
            "Where is get_user() defined?",
            # CamelCase class names
            "How is GraphNode used?",
            "Find references to MemoryStore",
            "What fields does QueryResult have?",
            # Snake_case identifiers
            "What is refresh_access_token?",
            "Explain the build_index variable",
            "Where is community_id used?",
            # File paths with extensions
            "Show me src/auth/service.py",
            "What's in config.toml?",
            "Read the schema.sql file",
            "Look at tests/test_models.py",
            # Directory-style paths
            "Check src/agentic_memory/retrieval/classifier.py",
            # Line references
            "What happens at line 42?",
            "Show lines 10 through 20",
        ],
        ids=[
            "func_call_refresh_token",
            "func_call_parse_config",
            "func_call_get_user",
            "camel_GraphNode",
            "camel_MemoryStore",
            "camel_QueryResult",
            "snake_refresh_access_token",
            "snake_build_index",
            "snake_community_id",
            "file_path_py",
            "file_ext_toml",
            "file_ext_sql",
            "file_path_tests",
            "file_path_deep",
            "line_ref_single",
            "line_ref_range",
        ],
    )
    def test_specific_queries_return_local(self, query: str):
        assert classify_query(query) == QueryMode.LOCAL


# ---------------------------------------------------------------------------
# GLOBAL: broad / summary queries
# ---------------------------------------------------------------------------


class TestGlobalClassification:
    """Broad or summary-oriented queries should route to GLOBAL."""

    @pytest.mark.parametrize(
        "query",
        [
            "Summarize the project",
            "Give me an overview of the codebase",
            "Describe the architecture",
            "What does this project do?",
            "Explain the high level design",
            "What is the purpose of this repository?",
            "How does the system work?",
            "What are the main components?",
            "Give me the big picture",
            "Describe the overall structure",
            "What are the key concepts?",
        ],
        ids=[
            "summarize",
            "overview",
            "architecture",
            "what_does_project_do",
            "high_level_design",
            "purpose",
            "how_does_system",
            "main_components",
            "big_picture",
            "overall_structure",
            "key_concepts",
        ],
    )
    def test_broad_queries_return_global(self, query: str):
        assert classify_query(query) == QueryMode.GLOBAL


# ---------------------------------------------------------------------------
# HYBRID: mixed or ambiguous queries
# ---------------------------------------------------------------------------


class TestHybridClassification:
    """Mixed or unclassifiable queries should default to HYBRID."""

    @pytest.mark.parametrize(
        "query",
        [
            # Mixed: specific target + broad keyword
            "Summarize how GraphNode is used across the project",
            "Give me an overview of auth_service.py",
            # Ambiguous / generic questions with no strong signal
            "How do I add a new feature?",
            "What went wrong with the last deployment?",
            "Why is the test failing?",
            "Can you help me debug this?",
        ],
        ids=[
            "mixed_summary_and_symbol",
            "mixed_overview_and_file",
            "generic_how_to",
            "generic_deployment",
            "generic_test_failing",
            "generic_debug",
        ],
    )
    def test_mixed_or_ambiguous_returns_hybrid(self, query: str):
        assert classify_query(query) == QueryMode.HYBRID


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Edge cases and boundary conditions."""

    def test_empty_string_returns_hybrid(self):
        assert classify_query("") == QueryMode.HYBRID

    def test_whitespace_only_returns_hybrid(self):
        assert classify_query("   ") == QueryMode.HYBRID

    def test_single_word_returns_hybrid(self):
        # A single common word with no code signals
        assert classify_query("hello") == QueryMode.HYBRID

    def test_query_mode_is_string_enum(self):
        """QueryMode values can be used as strings."""
        assert QueryMode.LOCAL == "LOCAL"
        assert QueryMode.GLOBAL == "GLOBAL"
        assert QueryMode.HYBRID == "HYBRID"

    def test_classify_returns_query_mode_type(self):
        result = classify_query("test query")
        assert isinstance(result, QueryMode)
