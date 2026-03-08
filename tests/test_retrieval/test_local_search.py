"""Tests for the local search pipeline.

All external dependencies (EmbeddingService, GraphOperations) are mocked so
these tests run without a live Neo4j instance or Gemini API key.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agentic_memory.retrieval.local_search import DEFAULT_INDEXES, LocalSearch
from agentic_memory.retrieval.reranker import ScoredCandidate

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

NOW = datetime(2026, 3, 7, 12, 0, 0, tzinfo=UTC)

FAKE_EMBEDDING = [0.1] * 3072  # matches default embedding_dimensions


def _make_vector_result(
    node_id: str = "n1",
    score: float = 0.9,
    labels: list[str] | None = None,
    props: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Simulate a record returned by GraphOperations.vector_search."""
    return {
        "id": node_id,
        "score": score,
        "labels": labels or ["DocChunk"],
        "props": props or {"content": f"content of {node_id}", "created_at": NOW.isoformat()},
    }


def _make_traverse_result(
    node_id: str = "t1",
    distance: int = 1,
    labels: list[str] | None = None,
    props: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Simulate a record returned by GraphOperations.traverse."""
    return {
        "id": node_id,
        "distance": distance,
        "labels": labels or ["Entity"],
        "props": props or {"name": f"entity-{node_id}", "created_at": NOW.isoformat()},
    }


@pytest.fixture
def mock_embedding_service() -> MagicMock:
    svc = MagicMock()
    svc.embed.return_value = FAKE_EMBEDDING
    svc.embed_query.return_value = FAKE_EMBEDDING
    return svc


@pytest.fixture
def mock_graph_ops() -> AsyncMock:
    ops = AsyncMock()
    # By default, vector_search returns one candidate per index,
    # and traverse returns one neighbour.
    ops.vector_search.return_value = [_make_vector_result()]
    ops.traverse.return_value = [_make_traverse_result()]
    return ops


@pytest.fixture
def local_search(mock_graph_ops, mock_embedding_service) -> LocalSearch:
    return LocalSearch(mock_graph_ops, mock_embedding_service)


# ---------------------------------------------------------------------------
# Full pipeline smoke test
# ---------------------------------------------------------------------------


class TestFullPipeline:
    """End-to-end tests for the local search pipeline."""

    @pytest.mark.asyncio
    async def test_search_returns_scored_candidates(self, local_search):
        results = await local_search.search("how to configure logging")
        assert len(results) > 0
        for r in results:
            assert isinstance(r, ScoredCandidate)

    @pytest.mark.asyncio
    async def test_search_returns_at_most_top_k(
        self, mock_graph_ops, mock_embedding_service,
    ):
        """Even if expansion produces many candidates, top_k is respected."""
        # Return many vector results across indexes.
        mock_graph_ops.vector_search.return_value = [
            _make_vector_result(node_id=f"v{i}", score=0.9 - i * 0.01)
            for i in range(20)
        ]
        mock_graph_ops.traverse.return_value = []

        ls = LocalSearch(mock_graph_ops, mock_embedding_service)
        results = await ls.search("query", top_k=5)
        assert len(results) <= 5

    @pytest.mark.asyncio
    async def test_search_respects_default_top_k(
        self, mock_graph_ops, mock_embedding_service,
    ):
        """When top_k is not supplied, settings.default_top_k is used."""
        mock_graph_ops.vector_search.return_value = [
            _make_vector_result(node_id=f"v{i}", score=0.9 - i * 0.01)
            for i in range(50)
        ]
        mock_graph_ops.traverse.return_value = []
        ls = LocalSearch(mock_graph_ops, mock_embedding_service)

        with patch("agentic_memory.retrieval.local_search.settings") as mock_settings:
            mock_settings.default_top_k = 3
            mock_settings.default_hops = 2
            mock_settings.min_edge_confidence = 0.5
            results = await ls.search("query")

        assert len(results) <= 3


# ---------------------------------------------------------------------------
# Embedding step
# ---------------------------------------------------------------------------


class TestEmbedding:
    """The query text must be embedded before vector search."""

    @pytest.mark.asyncio
    async def test_embed_called_with_query(
        self, local_search, mock_embedding_service,
    ):
        await local_search.search("what is dependency injection?")
        mock_embedding_service.embed_query.assert_called_once_with(
            "what is dependency injection?",
        )

    @pytest.mark.asyncio
    async def test_embedding_vector_passed_to_vector_search(
        self, local_search, mock_graph_ops, mock_embedding_service,
    ):
        special_vec = [0.42] * 3072
        mock_embedding_service.embed_query.return_value = special_vec

        await local_search.search("test")

        # Every call to vector_search should use the same embedding.
        for call in mock_graph_ops.vector_search.call_args_list:
            assert call.args[1] == special_vec  # positional arg: query_vector


# ---------------------------------------------------------------------------
# Vector search across indexes
# ---------------------------------------------------------------------------


class TestVectorSearch:
    """Vector search should fan out across all configured indexes."""

    @pytest.mark.asyncio
    async def test_searches_all_default_indexes(
        self, local_search, mock_graph_ops,
    ):
        await local_search.search("query")
        called_indexes = [
            call.args[0] for call in mock_graph_ops.vector_search.call_args_list
        ]
        assert set(called_indexes) == set(DEFAULT_INDEXES)

    @pytest.mark.asyncio
    async def test_custom_indexes(
        self, mock_graph_ops, mock_embedding_service,
    ):
        custom = ["my_index_a", "my_index_b"]
        ls = LocalSearch(mock_graph_ops, mock_embedding_service, indexes=custom)
        await ls.search("query")
        called_indexes = [
            call.args[0] for call in mock_graph_ops.vector_search.call_args_list
        ]
        assert set(called_indexes) == set(custom)

    @pytest.mark.asyncio
    async def test_vector_search_top_k_multiplied_by_3(
        self, local_search, mock_graph_ops,
    ):
        """Vector search requests top_k * 3 candidates per index."""
        await local_search.search("query", top_k=7)
        for call in mock_graph_ops.vector_search.call_args_list:
            assert call.kwargs.get("top_k") == 21 or call.args[2] == 21

    @pytest.mark.asyncio
    async def test_failed_index_does_not_break_search(
        self, mock_graph_ops, mock_embedding_service,
    ):
        """If one index raises, other results are still returned."""
        async def side_effect(index, vector, top_k):
            if index == "entity_embedding":
                raise RuntimeError("index not found")
            return [_make_vector_result(node_id=f"{index}-n1")]

        mock_graph_ops.vector_search.side_effect = side_effect
        mock_graph_ops.traverse.return_value = []

        ls = LocalSearch(mock_graph_ops, mock_embedding_service)
        results = await ls.search("query")
        # Should still return results from the other 4 indexes.
        assert len(results) > 0


# ---------------------------------------------------------------------------
# Graph expansion
# ---------------------------------------------------------------------------


class TestGraphExpansion:
    """Traverse is called for each unique vector candidate."""

    @pytest.mark.asyncio
    async def test_traverse_called_for_each_candidate(
        self, mock_graph_ops, mock_embedding_service,
    ):
        mock_graph_ops.vector_search.return_value = [
            _make_vector_result(node_id="a", score=0.9),
            _make_vector_result(node_id="b", score=0.8),
        ]
        mock_graph_ops.traverse.return_value = []

        ls = LocalSearch(mock_graph_ops, mock_embedding_service)
        await ls.search("query")

        traversed_ids = {
            call.args[0] for call in mock_graph_ops.traverse.call_args_list
        }
        assert "a" in traversed_ids
        assert "b" in traversed_ids

    @pytest.mark.asyncio
    async def test_duplicate_vector_candidates_traversed_once(
        self, mock_graph_ops, mock_embedding_service,
    ):
        """If the same node appears in multiple indexes, traverse it only once."""
        mock_graph_ops.vector_search.return_value = [
            _make_vector_result(node_id="same_node", score=0.9),
        ]
        mock_graph_ops.traverse.return_value = []

        ls = LocalSearch(mock_graph_ops, mock_embedding_service)
        await ls.search("query")

        # vector_search is called 4 times (one per index), each returning "same_node".
        # But traverse should be called only once for "same_node".
        traversed_ids = [
            call.args[0] for call in mock_graph_ops.traverse.call_args_list
        ]
        assert traversed_ids.count("same_node") == 1

    @pytest.mark.asyncio
    async def test_traverse_passes_hops_and_confidence(
        self, mock_graph_ops, mock_embedding_service,
    ):
        mock_graph_ops.vector_search.return_value = [
            _make_vector_result(node_id="x"),
        ]
        mock_graph_ops.traverse.return_value = []

        ls = LocalSearch(mock_graph_ops, mock_embedding_service)
        await ls.search("query", hops=3, min_confidence=0.7)

        call_kwargs = mock_graph_ops.traverse.call_args_list[0]
        assert call_kwargs.kwargs.get("max_hops") == 3 or call_kwargs.args[1] == 3
        assert (
            call_kwargs.kwargs.get("min_confidence") == 0.7
            or call_kwargs.args[2] == 0.7
        )

    @pytest.mark.asyncio
    async def test_neighbours_included_in_results(
        self, mock_graph_ops, mock_embedding_service,
    ):
        """Graph neighbours appear in the final results."""
        mock_graph_ops.vector_search.return_value = [
            _make_vector_result(node_id="seed", score=0.9),
        ]
        mock_graph_ops.traverse.return_value = [
            _make_traverse_result(node_id="neighbour", distance=1),
        ]

        ls = LocalSearch(mock_graph_ops, mock_embedding_service)
        results = await ls.search("query", top_k=50)

        node_ids = {r.node_id for r in results}
        assert "seed" in node_ids
        assert "neighbour" in node_ids

    @pytest.mark.asyncio
    async def test_failed_traversal_does_not_break_search(
        self, mock_graph_ops, mock_embedding_service,
    ):
        """If traversal fails for one node, others still contribute."""
        mock_graph_ops.vector_search.return_value = [
            _make_vector_result(node_id="ok", score=0.9),
            _make_vector_result(node_id="fail", score=0.8),
        ]

        async def traverse_side_effect(start_id, **kwargs):
            if start_id == "fail":
                raise RuntimeError("traversal error")
            return [_make_traverse_result(node_id="ok_nbr")]

        mock_graph_ops.traverse.side_effect = traverse_side_effect

        ls = LocalSearch(mock_graph_ops, mock_embedding_service)
        results = await ls.search("query", top_k=50)
        node_ids = {r.node_id for r in results}
        assert "ok" in node_ids
        assert "ok_nbr" in node_ids


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------


class TestDeduplication:
    """Same node found via multiple paths keeps the best signals."""

    @pytest.mark.asyncio
    async def test_duplicate_node_keeps_best_vector_score(
        self, mock_graph_ops, mock_embedding_service,
    ):
        """Node appearing in two indexes with different scores keeps max."""
        async def vs_side_effect(index, vector, top_k):
            if index == "doc_chunk_embedding":
                return [_make_vector_result(node_id="dup", score=0.6)]
            if index == "entity_embedding":
                return [_make_vector_result(node_id="dup", score=0.9)]
            return []

        mock_graph_ops.vector_search.side_effect = vs_side_effect
        mock_graph_ops.traverse.return_value = []

        ls = LocalSearch(mock_graph_ops, mock_embedding_service)
        results = await ls.search("query", top_k=50)

        # Only one entry for "dup".
        dup_results = [r for r in results if r.node_id == "dup"]
        assert len(dup_results) == 1
        # The vector_similarity_score should reflect the max (0.9).
        assert dup_results[0].vector_similarity_score == pytest.approx(0.9)

    @pytest.mark.asyncio
    async def test_duplicate_node_keeps_min_hop_distance(
        self, mock_graph_ops, mock_embedding_service,
    ):
        """A node found as direct hit (hop=0) and neighbour (hop=1) keeps hop=0."""
        mock_graph_ops.vector_search.return_value = [
            _make_vector_result(node_id="seed", score=0.9),
        ]
        # Traversal returns the seed itself at distance 1 from another path.
        # In practice, a node can show up as both a vector hit and a neighbour
        # of another vector hit.  We simulate by having traversal return a
        # node that is also a vector candidate.
        mock_graph_ops.traverse.return_value = [
            _make_traverse_result(node_id="seed", distance=2),
        ]

        ls = LocalSearch(mock_graph_ops, mock_embedding_service)
        results = await ls.search("query", top_k=50)

        seed_results = [r for r in results if r.node_id == "seed"]
        assert len(seed_results) == 1
        # hop_distance should be 0 (direct vector hit), not 2 (traversal).
        assert seed_results[0].hop_distance_score == pytest.approx(1.0)  # 1/(1+0)

    @pytest.mark.asyncio
    async def test_duplicate_keeps_max_edge_confidence(
        self, mock_graph_ops, mock_embedding_service,
    ):
        """Among duplicates, the highest edge_confidence wins."""
        async def vs_side_effect(index, vector, top_k):
            if index == "doc_chunk_embedding":
                return [_make_vector_result(node_id="dup", score=0.5)]
            return []

        mock_graph_ops.vector_search.side_effect = vs_side_effect
        # Traversal from 'dup' finds a neighbour that is also 'dup' (unlikely
        # but tests dedup logic on edge_confidence).
        mock_graph_ops.traverse.return_value = [
            _make_traverse_result(node_id="dup", distance=1),
        ]

        ls = LocalSearch(mock_graph_ops, mock_embedding_service)
        results = await ls.search("query", top_k=50)

        dup_results = [r for r in results if r.node_id == "dup"]
        assert len(dup_results) == 1
        # Vector candidate has edge_confidence=1.0, neighbour has min_confidence (0.5).
        # Best is 1.0.
        assert dup_results[0].edge_confidence_score == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Reranking
# ---------------------------------------------------------------------------


class TestReranking:
    """Results are reranked by weighted composite score."""

    @pytest.mark.asyncio
    async def test_results_sorted_by_score_descending(
        self, mock_graph_ops, mock_embedding_service,
    ):
        mock_graph_ops.vector_search.return_value = [
            _make_vector_result(node_id="low", score=0.1),
            _make_vector_result(node_id="high", score=0.95),
            _make_vector_result(node_id="mid", score=0.5),
        ]
        mock_graph_ops.traverse.return_value = []

        ls = LocalSearch(mock_graph_ops, mock_embedding_service)
        results = await ls.search("query", top_k=50)

        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    @pytest.mark.asyncio
    async def test_higher_vector_score_ranks_higher(
        self, mock_graph_ops, mock_embedding_service,
    ):
        """With default weights, a node with higher vector_score should rank above."""
        mock_graph_ops.vector_search.return_value = [
            _make_vector_result(
                node_id="low",
                score=0.1,
                props={"created_at": NOW.isoformat()},
            ),
            _make_vector_result(
                node_id="high",
                score=0.99,
                props={"created_at": NOW.isoformat()},
            ),
        ]
        mock_graph_ops.traverse.return_value = []

        ls = LocalSearch(mock_graph_ops, mock_embedding_service)
        results = await ls.search("query", top_k=50)
        assert results[0].node_id == "high"

    @pytest.mark.asyncio
    async def test_custom_weights_passed_to_reranker(
        self, mock_graph_ops, mock_embedding_service,
    ):
        """Custom weights override the defaults in the reranker."""
        mock_graph_ops.vector_search.return_value = [
            _make_vector_result(node_id="a", score=0.9),
        ]
        mock_graph_ops.traverse.return_value = []

        custom_weights = {
            "vector_similarity": 1.0,
            "edge_confidence": 0.0,
            "hop_distance": 0.0,
            "node_freshness": 0.0,
            "explicit_edge_bonus": 0.0,
            "temporal_validity": 0.0,
        }

        ls = LocalSearch(mock_graph_ops, mock_embedding_service)
        results = await ls.search("query", weights=custom_weights)

        assert len(results) > 0
        # With all weight on vector_similarity (0.9), the score should be 0.9.
        assert results[0].score == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# Settings defaults
# ---------------------------------------------------------------------------


class TestSettingsDefaults:
    """Parameters fall back to values from Settings when not provided."""

    @pytest.mark.asyncio
    async def test_default_hops_from_settings(
        self, mock_graph_ops, mock_embedding_service,
    ):
        mock_graph_ops.vector_search.return_value = [
            _make_vector_result(node_id="x"),
        ]
        mock_graph_ops.traverse.return_value = []

        ls = LocalSearch(mock_graph_ops, mock_embedding_service)
        with patch("agentic_memory.retrieval.local_search.settings") as mock_s:
            mock_s.default_top_k = 10
            mock_s.default_hops = 5
            mock_s.min_edge_confidence = 0.3
            await ls.search("query")

        call_kw = mock_graph_ops.traverse.call_args
        assert call_kw.kwargs.get("max_hops") == 5

    @pytest.mark.asyncio
    async def test_default_min_confidence_from_settings(
        self, mock_graph_ops, mock_embedding_service,
    ):
        mock_graph_ops.vector_search.return_value = [
            _make_vector_result(node_id="x"),
        ]
        mock_graph_ops.traverse.return_value = []

        ls = LocalSearch(mock_graph_ops, mock_embedding_service)
        with patch("agentic_memory.retrieval.local_search.settings") as mock_s:
            mock_s.default_top_k = 10
            mock_s.default_hops = 2
            mock_s.min_edge_confidence = 0.8
            await ls.search("query")

        call_kw = mock_graph_ops.traverse.call_args
        assert call_kw.kwargs.get("min_confidence") == 0.8


# ---------------------------------------------------------------------------
# Empty / edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Edge cases and boundary conditions."""

    @pytest.mark.asyncio
    async def test_no_vector_results_returns_empty(
        self, mock_graph_ops, mock_embedding_service,
    ):
        mock_graph_ops.vector_search.return_value = []
        ls = LocalSearch(mock_graph_ops, mock_embedding_service)
        results = await ls.search("query with no matches")
        assert results == []

    @pytest.mark.asyncio
    async def test_no_neighbours_still_returns_vector_hits(
        self, mock_graph_ops, mock_embedding_service,
    ):
        mock_graph_ops.vector_search.return_value = [
            _make_vector_result(node_id="lonely", score=0.8),
        ]
        mock_graph_ops.traverse.return_value = []

        ls = LocalSearch(mock_graph_ops, mock_embedding_service)
        results = await ls.search("query", top_k=50)

        assert len(results) > 0
        assert any(r.node_id == "lonely" for r in results)

    @pytest.mark.asyncio
    async def test_top_k_one(
        self, mock_graph_ops, mock_embedding_service,
    ):
        """top_k=1 returns exactly one result."""
        mock_graph_ops.vector_search.return_value = [
            _make_vector_result(node_id="a", score=0.9),
            _make_vector_result(node_id="b", score=0.8),
        ]
        mock_graph_ops.traverse.return_value = []

        ls = LocalSearch(mock_graph_ops, mock_embedding_service)
        results = await ls.search("query", top_k=1)
        assert len(results) == 1

    @pytest.mark.asyncio
    async def test_all_indexes_fail_returns_empty(
        self, mock_graph_ops, mock_embedding_service,
    ):
        """If every vector search fails, the result should be an empty list."""
        mock_graph_ops.vector_search.side_effect = RuntimeError("all broken")
        ls = LocalSearch(mock_graph_ops, mock_embedding_service)
        results = await ls.search("doomed query")
        assert results == []


# ---------------------------------------------------------------------------
# search_expanded
# ---------------------------------------------------------------------------


class TestSearchExpanded:
    """Tests for the multi-query expansion search method."""

    @pytest.mark.asyncio
    async def test_search_expanded_single_query_delegates(
        self, mock_graph_ops, mock_embedding_service,
    ):
        ls = LocalSearch(mock_graph_ops, mock_embedding_service)
        results = await ls.search_expanded(["single query"])
        # Should delegate to regular search
        assert isinstance(results, list)

    @pytest.mark.asyncio
    async def test_search_expanded_multiple_merges_via_rrf(
        self, mock_graph_ops, mock_embedding_service,
    ):
        mock_graph_ops.traverse.return_value = []
        ls = LocalSearch(mock_graph_ops, mock_embedding_service)
        results = await ls.search_expanded(["query A", "query B"], top_k=5)
        assert isinstance(results, list)
        assert len(results) <= 5

    @pytest.mark.asyncio
    async def test_search_expanded_empty_queries(
        self, mock_graph_ops, mock_embedding_service,
    ):
        mock_graph_ops.vector_search.return_value = []
        ls = LocalSearch(mock_graph_ops, mock_embedding_service)
        results = await ls.search_expanded([])
        assert results == []


# ---------------------------------------------------------------------------
# LLM re-ranking integration
# ---------------------------------------------------------------------------


class TestLLMReranking:
    """Tests for LLM re-ranking integration in LocalSearch."""

    @pytest.mark.asyncio
    async def test_local_search_applies_llm_reranking(
        self, mock_graph_ops, mock_embedding_service,
    ):
        # All candidates have similar scores (low spread)
        mock_graph_ops.vector_search.return_value = [
            _make_vector_result(node_id="a", score=0.80),
            _make_vector_result(node_id="b", score=0.79),
        ]
        mock_graph_ops.traverse.return_value = []

        llm_reranker = MagicMock()
        llm_reranker.score.return_value = [0.3, 0.9]  # b is more relevant

        ls = LocalSearch(
            mock_graph_ops, mock_embedding_service, llm_reranker=llm_reranker,
        )
        with patch("agentic_memory.retrieval.local_search.settings") as ms:
            ms.default_top_k = 10
            ms.default_hops = 2
            ms.min_edge_confidence = 0.5
            ms.llm_reranking_enabled = True
            ms.llm_reranking_spread_threshold = 0.3
            ms.llm_reranking_weight = 0.5
            results = await ls.search("query")

        llm_reranker.score.assert_called_once()

    @pytest.mark.asyncio
    async def test_local_search_skips_reranking_when_disabled(
        self, mock_graph_ops, mock_embedding_service,
    ):
        mock_graph_ops.vector_search.return_value = [
            _make_vector_result(node_id="a", score=0.80),
        ]
        mock_graph_ops.traverse.return_value = []

        llm_reranker = MagicMock()
        ls = LocalSearch(
            mock_graph_ops, mock_embedding_service, llm_reranker=llm_reranker,
        )
        with patch("agentic_memory.retrieval.local_search.settings") as ms:
            ms.default_top_k = 10
            ms.default_hops = 2
            ms.min_edge_confidence = 0.5
            ms.llm_reranking_enabled = False
            await ls.search("query")

        llm_reranker.score.assert_not_called()

    @pytest.mark.asyncio
    async def test_local_search_skips_reranking_high_spread(
        self, mock_graph_ops, mock_embedding_service,
    ):
        # High spread between candidates
        mock_graph_ops.vector_search.return_value = [
            _make_vector_result(node_id="a", score=0.95),
            _make_vector_result(node_id="b", score=0.10),
        ]
        mock_graph_ops.traverse.return_value = []

        llm_reranker = MagicMock()
        ls = LocalSearch(
            mock_graph_ops, mock_embedding_service, llm_reranker=llm_reranker,
        )
        with patch("agentic_memory.retrieval.local_search.settings") as ms:
            ms.default_top_k = 10
            ms.default_hops = 2
            ms.min_edge_confidence = 0.5
            ms.llm_reranking_enabled = True
            ms.llm_reranking_spread_threshold = 0.3  # spread > threshold
            ms.llm_reranking_weight = 0.15
            await ls.search("query")

        llm_reranker.score.assert_not_called()
