"""Tests for the hybrid search pipeline (local + global + RRF fusion).

All external dependencies (LocalSearch, GlobalSearch) are mocked so these
tests run without a live Neo4j instance or Gemini API key.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agentic_memory.retrieval.global_search import CommunityResult
from agentic_memory.retrieval.hybrid_search import (
    HybridResult,
    HybridSearch,
    _assemble_context,
    _estimate_tokens,
    _flatten_community_members,
    reciprocal_rank_fusion,
)
from agentic_memory.retrieval.reranker import ScoredCandidate


# ---------------------------------------------------------------------------
# Helpers / factories
# ---------------------------------------------------------------------------


def _candidate(
    node_id: str = "n1",
    score: float = 0.5,
    properties: dict | None = None,
) -> ScoredCandidate:
    return ScoredCandidate(
        node_id=node_id,
        score=score,
        properties=properties or {},
    )


def _community(
    community_id: str = "comm-1",
    summary: str = "A community about testing",
    score: float = 0.9,
    key_members: list | None = None,
) -> CommunityResult:
    return CommunityResult(
        community_id=community_id,
        summary=summary,
        score=score,
        key_members=key_members or [],
    )


def _member(name: str = "EntityA") -> dict:
    return {
        "name": name,
        "labels": ["Entity"],
        "properties": {"name": name},
    }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_local() -> AsyncMock:
    local = AsyncMock()
    local.search.return_value = [
        _candidate("local-1", 0.9, {"content": "first result"}),
        _candidate("local-2", 0.7, {"content": "second result"}),
    ]
    return local


@pytest.fixture
def mock_global() -> AsyncMock:
    glob = AsyncMock()
    glob.search.return_value = [
        _community(
            "comm-1",
            "Community about architecture",
            0.85,
            [_member("MemberA"), _member("MemberB")],
        ),
    ]
    return glob


@pytest.fixture
def hybrid(mock_local, mock_global) -> HybridSearch:
    return HybridSearch(mock_local, mock_global)


# ---------------------------------------------------------------------------
# Parallel execution
# ---------------------------------------------------------------------------


class TestParallelExecution:
    """Local and global searches must both be called."""

    @pytest.mark.asyncio
    async def test_both_searches_are_called(self, hybrid, mock_local, mock_global):
        await hybrid.search("test query")
        mock_local.search.assert_awaited_once()
        mock_global.search.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_query_forwarded_to_both(self, hybrid, mock_local, mock_global):
        await hybrid.search("architecture overview")
        mock_local.search.assert_awaited_once()
        assert mock_local.search.call_args.args[0] == "architecture overview"
        assert mock_global.search.call_args.args[0] == "architecture overview"

    @pytest.mark.asyncio
    async def test_top_k_forwarded_to_local(self, hybrid, mock_local):
        await hybrid.search("query", top_k=5)
        assert mock_local.search.call_args.kwargs["top_k"] == 5

    @pytest.mark.asyncio
    async def test_top_communities_forwarded_to_global(self, hybrid, mock_global):
        await hybrid.search("query", top_communities=5)
        assert mock_global.search.call_args.kwargs["top_communities"] == 5


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion formula correctness
# ---------------------------------------------------------------------------


class TestReciprocalRankFusion:
    """RRF formula: score = sum(1/(k + rank)) across lists."""

    def test_single_list_preserves_order(self):
        candidates = [
            _candidate("a", 0.9),
            _candidate("b", 0.7),
            _candidate("c", 0.5),
        ]
        result = reciprocal_rank_fusion([candidates], k=60)

        assert [r.node_id for r in result] == ["a", "b", "c"]

    def test_single_list_rrf_scores(self):
        candidates = [_candidate("a"), _candidate("b")]
        result = reciprocal_rank_fusion([candidates], k=60)

        # rank 1: 1/(60+1) = 1/61, rank 2: 1/(60+2) = 1/62
        assert result[0].score == pytest.approx(1 / 61)
        assert result[1].score == pytest.approx(1 / 62)

    def test_two_lists_same_item_gets_boosted(self):
        list_a = [_candidate("shared", 0.9), _candidate("only-a", 0.8)]
        list_b = [_candidate("only-b", 0.7), _candidate("shared", 0.6)]

        result = reciprocal_rank_fusion([list_a, list_b], k=60)

        scores = {r.node_id: r.score for r in result}

        # "shared" appears at rank 1 in list_a and rank 2 in list_b
        expected_shared = 1 / (60 + 1) + 1 / (60 + 2)
        assert scores["shared"] == pytest.approx(expected_shared)

        # "only-a" at rank 2 in list_a only
        expected_only_a = 1 / (60 + 2)
        assert scores["only-a"] == pytest.approx(expected_only_a)

        # "only-b" at rank 1 in list_b only
        expected_only_b = 1 / (60 + 1)
        assert scores["only-b"] == pytest.approx(expected_only_b)

    def test_shared_item_ranked_higher(self):
        """An item in both lists should rank higher than one in only one."""
        list_a = [_candidate("shared"), _candidate("only-a")]
        list_b = [_candidate("shared"), _candidate("only-b")]

        result = reciprocal_rank_fusion([list_a, list_b], k=60)

        assert result[0].node_id == "shared"

    def test_empty_lists(self):
        result = reciprocal_rank_fusion([[], []], k=60)
        assert result == []

    def test_one_empty_list(self):
        candidates = [_candidate("a"), _candidate("b")]
        result = reciprocal_rank_fusion([candidates, []], k=60)
        assert len(result) == 2
        assert result[0].node_id == "a"

    def test_different_k_values(self):
        candidates = [_candidate("a")]
        result_k1 = reciprocal_rank_fusion([candidates], k=1)
        result_k100 = reciprocal_rank_fusion([candidates], k=100)

        # With k=1: score = 1/(1+1) = 0.5
        assert result_k1[0].score == pytest.approx(0.5)
        # With k=100: score = 1/(100+1) = 1/101
        assert result_k100[0].score == pytest.approx(1 / 101)

    def test_three_lists(self):
        list_a = [_candidate("x", 0.9)]
        list_b = [_candidate("x", 0.8)]
        list_c = [_candidate("x", 0.7)]

        result = reciprocal_rank_fusion([list_a, list_b, list_c], k=60)

        expected = 3 * (1 / (60 + 1))
        assert result[0].score == pytest.approx(expected)

    def test_preserves_best_properties(self):
        """When an item appears in multiple lists, keep the version with higher original score."""
        list_a = [_candidate("x", 0.9, {"content": "from-a"})]
        list_b = [_candidate("x", 0.3, {"content": "from-b"})]

        result = reciprocal_rank_fusion([list_a, list_b], k=60)

        assert result[0].properties["content"] == "from-a"


# ---------------------------------------------------------------------------
# Community summaries always included
# ---------------------------------------------------------------------------


class TestCommunitySummariesIncluded:
    """Community summaries must always appear in the result as framing."""

    @pytest.mark.asyncio
    async def test_summaries_always_in_result(self, hybrid, mock_global):
        result = await hybrid.search("query")
        assert len(result.community_summaries) > 0
        assert result.community_summaries[0].summary == "Community about architecture"

    @pytest.mark.asyncio
    async def test_summaries_included_even_with_empty_local(self, mock_global):
        local = AsyncMock()
        local.search.return_value = []
        hs = HybridSearch(local, mock_global)

        result = await hs.search("query")

        assert len(result.community_summaries) == 1

    @pytest.mark.asyncio
    async def test_multiple_community_summaries(self, mock_local):
        glob = AsyncMock()
        glob.search.return_value = [
            _community("c1", "Summary one", 0.9),
            _community("c2", "Summary two", 0.8),
            _community("c3", "Summary three", 0.7),
        ]
        hs = HybridSearch(mock_local, glob)

        result = await hs.search("query")

        assert len(result.community_summaries) == 3
        summaries = [cs.summary for cs in result.community_summaries]
        assert "Summary one" in summaries
        assert "Summary two" in summaries
        assert "Summary three" in summaries


# ---------------------------------------------------------------------------
# Token budget enforcement
# ---------------------------------------------------------------------------


class TestTokenBudget:
    """The assembled context must respect the token budget."""

    @pytest.mark.asyncio
    async def test_results_truncated_by_budget(self):
        """With a very small budget, not all results should fit."""
        local = AsyncMock()
        # Each candidate has ~40 words of content => ~53 tokens
        local.search.return_value = [
            _candidate(f"n{i}", 0.9 - i * 0.1, {"content": "word " * 40})
            for i in range(10)
        ]
        glob = AsyncMock()
        glob.search.return_value = []

        hs = HybridSearch(local, glob)
        # Budget of 100 tokens should fit only ~1-2 results
        result = await hs.search("query", token_budget=100)

        assert len(result.results) < 10
        assert result.total_tokens <= 100

    @pytest.mark.asyncio
    async def test_community_summaries_count_toward_budget(self):
        """Community summary tokens reduce remaining budget for results."""
        local = AsyncMock()
        local.search.return_value = [
            _candidate("n1", 0.9, {"content": "word " * 30}),
        ]
        glob = AsyncMock()
        # Large summary consuming most of the budget
        glob.search.return_value = [
            _community("c1", "word " * 300, 0.9),  # ~400 tokens
        ]

        hs = HybridSearch(local, glob)
        # 450 token budget: ~400 for summary, only ~50 left
        result = await hs.search("query", token_budget=450)

        # The community summary tokens should be counted
        assert result.total_tokens <= 450

    @pytest.mark.asyncio
    async def test_generous_budget_includes_all(self, hybrid):
        result = await hybrid.search("query", token_budget=100000)
        assert len(result.results) > 0

    @pytest.mark.asyncio
    async def test_zero_budget_excludes_results(self):
        """A budget of 0 should still include community summaries but no fused results."""
        local = AsyncMock()
        local.search.return_value = [
            _candidate("n1", 0.9, {"content": "some content"}),
        ]
        glob = AsyncMock()
        glob.search.return_value = []

        hs = HybridSearch(local, glob)
        result = await hs.search("query", token_budget=0)

        assert len(result.results) == 0

    @pytest.mark.asyncio
    async def test_total_tokens_field_set(self, hybrid):
        result = await hybrid.search("query")
        assert isinstance(result.total_tokens, int)
        assert result.total_tokens >= 0


# ---------------------------------------------------------------------------
# Default parameters from Settings
# ---------------------------------------------------------------------------


class TestDefaultParameters:
    """Parameters fall back to Settings values."""

    @pytest.mark.asyncio
    async def test_default_top_k_from_settings(self, mock_local, mock_global):
        with patch("agentic_memory.retrieval.hybrid_search.settings") as mock_settings:
            mock_settings.default_top_k = 7
            mock_settings.token_budget = 4000
            hs = HybridSearch(mock_local, mock_global)
            await hs.search("query")

        assert mock_local.search.call_args.kwargs["top_k"] == 7

    @pytest.mark.asyncio
    async def test_default_token_budget_from_settings(self):
        local = AsyncMock()
        local.search.return_value = [
            _candidate(f"n{i}", 0.9 - i * 0.01, {"content": "word " * 50})
            for i in range(20)
        ]
        glob = AsyncMock()
        glob.search.return_value = []

        with patch("agentic_memory.retrieval.hybrid_search.settings") as mock_settings:
            mock_settings.default_top_k = 20
            mock_settings.token_budget = 200
            hs = HybridSearch(local, glob)
            result = await hs.search("query")

        assert result.total_tokens <= 200

    @pytest.mark.asyncio
    async def test_explicit_top_k_overrides_settings(self, mock_local, mock_global):
        with patch("agentic_memory.retrieval.hybrid_search.settings") as mock_settings:
            mock_settings.default_top_k = 10
            mock_settings.token_budget = 4000
            hs = HybridSearch(mock_local, mock_global)
            await hs.search("query", top_k=3)

        assert mock_local.search.call_args.kwargs["top_k"] == 3


# ---------------------------------------------------------------------------
# Empty results from one or both searches
# ---------------------------------------------------------------------------


class TestEmptyResults:
    """Handle empty results gracefully."""

    @pytest.mark.asyncio
    async def test_empty_local_results(self, mock_global):
        local = AsyncMock()
        local.search.return_value = []

        hs = HybridSearch(local, mock_global)
        result = await hs.search("query")

        assert isinstance(result, HybridResult)
        # Community summaries still present
        assert len(result.community_summaries) > 0

    @pytest.mark.asyncio
    async def test_empty_global_results(self, mock_local):
        glob = AsyncMock()
        glob.search.return_value = []

        hs = HybridSearch(mock_local, glob)
        result = await hs.search("query")

        assert isinstance(result, HybridResult)
        assert result.community_summaries == []
        # Local results should still come through
        assert len(result.results) > 0

    @pytest.mark.asyncio
    async def test_both_empty(self):
        local = AsyncMock()
        local.search.return_value = []
        glob = AsyncMock()
        glob.search.return_value = []

        hs = HybridSearch(local, glob)
        result = await hs.search("query")

        assert isinstance(result, HybridResult)
        assert result.results == []
        assert result.community_summaries == []
        assert result.total_tokens == 0

    @pytest.mark.asyncio
    async def test_global_with_no_members(self, mock_local):
        """Communities without key_members should not contribute to RRF member list."""
        glob = AsyncMock()
        glob.search.return_value = [
            _community("c1", "A summary", 0.9, key_members=[]),
        ]

        hs = HybridSearch(mock_local, glob)
        result = await hs.search("query")

        assert isinstance(result, HybridResult)
        # Local results still present
        assert len(result.results) > 0
        # Community summary still present
        assert len(result.community_summaries) == 1


# ---------------------------------------------------------------------------
# HybridResult dataclass
# ---------------------------------------------------------------------------


class TestHybridResultDataclass:
    """HybridResult has the expected fields and defaults."""

    def test_defaults(self):
        hr = HybridResult()
        assert hr.results == []
        assert hr.community_summaries == []
        assert hr.total_tokens == 0

    def test_with_data(self):
        cand = _candidate("x", 0.5)
        comm = _community("c", "summary", 0.9)
        hr = HybridResult(
            results=[cand],
            community_summaries=[comm],
            total_tokens=42,
        )
        assert len(hr.results) == 1
        assert len(hr.community_summaries) == 1
        assert hr.total_tokens == 42


# ---------------------------------------------------------------------------
# Token estimation helper
# ---------------------------------------------------------------------------


class TestTokenEstimation:
    """_estimate_tokens uses a word-count / 0.75 heuristic."""

    def test_empty_string(self):
        assert _estimate_tokens("") == 0

    def test_single_word(self):
        assert _estimate_tokens("hello") == int(1 / 0.75)

    def test_multiple_words(self):
        text = "the quick brown fox jumps"
        assert _estimate_tokens(text) == int(5 / 0.75)

    def test_longer_text(self):
        words = ["word"] * 75
        text = " ".join(words)
        assert _estimate_tokens(text) == int(75 / 0.75)


# ---------------------------------------------------------------------------
# Flatten community members helper
# ---------------------------------------------------------------------------


class TestFlattenCommunityMembers:
    """_flatten_community_members converts key_members to ScoredCandidates."""

    def test_basic_flatten(self):
        communities = [
            _community("c1", "Summary", 0.9, [_member("A"), _member("B")]),
        ]
        result = _flatten_community_members(communities)
        assert len(result) == 2
        assert result[0].node_id == "A"
        assert result[1].node_id == "B"

    def test_score_from_community(self):
        communities = [
            _community("c1", "S", 0.85, [_member("X")]),
        ]
        result = _flatten_community_members(communities)
        assert result[0].score == pytest.approx(0.85)

    def test_empty_members(self):
        communities = [_community("c1", "S", 0.9, [])]
        result = _flatten_community_members(communities)
        assert result == []

    def test_empty_communities(self):
        result = _flatten_community_members([])
        assert result == []

    def test_multiple_communities(self):
        communities = [
            _community("c1", "S1", 0.9, [_member("A")]),
            _community("c2", "S2", 0.8, [_member("B"), _member("C")]),
        ]
        result = _flatten_community_members(communities)
        assert len(result) == 3
        node_ids = [r.node_id for r in result]
        assert "A" in node_ids
        assert "B" in node_ids
        assert "C" in node_ids


# ---------------------------------------------------------------------------
# Assemble context helper
# ---------------------------------------------------------------------------


class TestAssembleContext:
    """_assemble_context builds HybridResult respecting token budget."""

    def test_all_results_fit(self):
        fused = [_candidate("n1", 0.5, {"content": "short"})]
        summaries = [_community("c1", "brief summary", 0.9)]
        result = _assemble_context(fused, summaries, token_budget=10000)

        assert len(result.results) == 1
        assert len(result.community_summaries) == 1

    def test_budget_exceeded_truncates(self):
        # Each candidate has large content
        fused = [
            _candidate(f"n{i}", 0.9 - i * 0.1, {"content": "word " * 100})
            for i in range(10)
        ]
        result = _assemble_context(fused, [], token_budget=200)

        assert len(result.results) < 10
        assert result.total_tokens <= 200

    def test_community_summaries_always_present(self):
        summaries = [_community("c1", "the summary", 0.9)]
        result = _assemble_context([], summaries, token_budget=10000)

        assert len(result.community_summaries) == 1
        assert result.community_summaries[0].summary == "the summary"

    def test_summary_tokens_counted(self):
        """Summary tokens reduce available budget for results."""
        # Summary uses ~133 tokens (100 words / 0.75)
        summaries = [_community("c1", "word " * 100, 0.9)]
        fused = [_candidate("n1", 0.9, {"content": "word " * 100})]

        result = _assemble_context(fused, summaries, token_budget=150)

        # Summary takes ~133 tokens, candidate content takes ~133 tokens.
        # With budget=150, the candidate should not fit.
        assert len(result.results) == 0
        assert result.total_tokens <= 150


# ---------------------------------------------------------------------------
# Query expansion integration
# ---------------------------------------------------------------------------


class TestQueryExpansion:
    """Hybrid search integrates with QueryExpander when enabled."""

    @pytest.mark.asyncio
    async def test_hybrid_uses_expansion_when_enabled(self, mock_local, mock_global):
        mock_local.search_expanded = AsyncMock(return_value=[
            _candidate("exp-1", 0.9),
        ])
        expander = MagicMock()
        expander.expand.return_value = ["original", "alt1", "alt2"]

        hs = HybridSearch(mock_local, mock_global, query_expander=expander)
        with patch("agentic_memory.retrieval.hybrid_search.settings") as ms:
            ms.query_expansion_enabled = True
            ms.query_expansion_max = 3
            ms.default_top_k = 10
            ms.token_budget = 4000
            await hs.search("original")

        mock_local.search_expanded.assert_awaited_once()
        expander.expand.assert_called_once()

    @pytest.mark.asyncio
    async def test_hybrid_skips_expansion_when_disabled(self, mock_local, mock_global):
        expander = MagicMock()
        hs = HybridSearch(mock_local, mock_global, query_expander=expander)
        with patch("agentic_memory.retrieval.hybrid_search.settings") as ms:
            ms.query_expansion_enabled = False
            ms.default_top_k = 10
            ms.token_budget = 4000
            await hs.search("query")

        mock_local.search.assert_awaited_once()
        expander.expand.assert_not_called()

    @pytest.mark.asyncio
    async def test_hybrid_works_without_expander(self, mock_local, mock_global):
        hs = HybridSearch(mock_local, mock_global, query_expander=None)
        result = await hs.search("query")
        assert isinstance(result, HybridResult)
