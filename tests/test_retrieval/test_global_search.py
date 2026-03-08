"""Tests for the global search pipeline.

All external dependencies (EmbeddingService, GraphOperations, GraphClient) are
mocked so these tests run without a live Neo4j instance or Gemini API key.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agentic_memory.retrieval.global_search import (
    COMMUNITY_INDEX,
    CommunityResult,
    DEFAULT_MEMBERS_PER_COMMUNITY,
    GlobalSearch,
)

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

FAKE_EMBEDDING = [0.1] * 3072  # matches default embedding_dimensions


def _make_community_record(
    community_id: str = "comm-1",
    summary: str = "A community about testing",
    score: float = 0.9,
    member_count: int = 5,
    level: int = 0,
) -> dict[str, Any]:
    """Simulate a record returned by GraphOperations.vector_search for a Community."""
    return {
        "id": f"element-{community_id}",
        "score": score,
        "labels": ["Community"],
        "props": {
            "id": community_id,
            "summary": summary,
            "member_count": member_count,
            "level": level,
        },
    }


def _make_member_record(
    name: str = "SomeEntity",
    labels: list[str] | None = None,
    extra_props: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Simulate a record returned by GraphClient.execute for member lookup."""
    props = {"name": name, **(extra_props or {})}
    return {
        "labels": labels or ["Entity"],
        "properties": props,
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
    ops.vector_search.return_value = [_make_community_record()]
    return ops


@pytest.fixture
def mock_graph_client() -> AsyncMock:
    client = AsyncMock()
    client.execute.return_value = [_make_member_record()]
    return client


@pytest.fixture
def global_search(
    mock_graph_ops, mock_embedding_service, mock_graph_client,
) -> GlobalSearch:
    return GlobalSearch(mock_graph_ops, mock_embedding_service, mock_graph_client)


# ---------------------------------------------------------------------------
# Full pipeline smoke test
# ---------------------------------------------------------------------------


class TestFullPipeline:
    """End-to-end tests for the global search pipeline."""

    @pytest.mark.asyncio
    async def test_search_returns_community_results(self, global_search):
        results = await global_search.search("what is the system architecture")
        assert len(results) > 0
        for r in results:
            assert isinstance(r, CommunityResult)

    @pytest.mark.asyncio
    async def test_search_returns_correct_summary(self, global_search):
        results = await global_search.search("overview of the system")
        assert results[0].summary == "A community about testing"

    @pytest.mark.asyncio
    async def test_search_returns_correct_community_id(self, global_search):
        results = await global_search.search("overview")
        assert results[0].community_id == "comm-1"

    @pytest.mark.asyncio
    async def test_search_returns_score(self, global_search):
        results = await global_search.search("overview")
        assert results[0].score == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# Embedding step
# ---------------------------------------------------------------------------


class TestEmbedding:
    """The query text must be embedded before vector search."""

    @pytest.mark.asyncio
    async def test_embed_called_with_query(
        self, global_search, mock_embedding_service,
    ):
        await global_search.search("what are the main components?")
        mock_embedding_service.embed_query.assert_called_once_with(
            "what are the main components?",
        )

    @pytest.mark.asyncio
    async def test_embedding_vector_passed_to_vector_search(
        self, global_search, mock_graph_ops, mock_embedding_service,
    ):
        special_vec = [0.42] * 3072
        mock_embedding_service.embed_query.return_value = special_vec

        await global_search.search("test")

        mock_graph_ops.vector_search.assert_called_once()
        call_args = mock_graph_ops.vector_search.call_args
        assert call_args.args[1] == special_vec


# ---------------------------------------------------------------------------
# Vector search on community index
# ---------------------------------------------------------------------------


class TestCommunityVectorSearch:
    """Vector search targets the community embedding index."""

    @pytest.mark.asyncio
    async def test_searches_community_index(
        self, global_search, mock_graph_ops,
    ):
        await global_search.search("query")
        call_args = mock_graph_ops.vector_search.call_args
        assert call_args.args[0] == COMMUNITY_INDEX

    @pytest.mark.asyncio
    async def test_top_communities_passed_as_top_k(
        self, global_search, mock_graph_ops,
    ):
        await global_search.search("query", top_communities=3)
        call_args = mock_graph_ops.vector_search.call_args
        assert call_args.kwargs.get("top_k") == 3 or call_args.args[2] == 3

    @pytest.mark.asyncio
    async def test_default_top_communities_from_settings(
        self, mock_graph_ops, mock_embedding_service, mock_graph_client,
    ):
        gs = GlobalSearch(mock_graph_ops, mock_embedding_service, mock_graph_client)
        with patch("agentic_memory.retrieval.global_search.settings") as mock_settings:
            mock_settings.default_top_k = 7
            await gs.search("query")

        call_args = mock_graph_ops.vector_search.call_args
        assert call_args.kwargs.get("top_k") == 7 or call_args.args[2] == 7


# ---------------------------------------------------------------------------
# Member retrieval
# ---------------------------------------------------------------------------


class TestMemberRetrieval:
    """Top member entities are fetched for each community."""

    @pytest.mark.asyncio
    async def test_members_are_fetched_for_each_community(
        self, mock_graph_ops, mock_embedding_service, mock_graph_client,
    ):
        mock_graph_ops.vector_search.return_value = [
            _make_community_record(community_id="c1", score=0.9),
            _make_community_record(community_id="c2", score=0.8),
        ]
        mock_graph_client.execute.return_value = [_make_member_record()]

        gs = GlobalSearch(mock_graph_ops, mock_embedding_service, mock_graph_client)
        results = await gs.search("query")

        # execute should be called once per community for member lookup
        assert mock_graph_client.execute.call_count == 2

    @pytest.mark.asyncio
    async def test_member_names_appear_in_results(
        self, mock_graph_ops, mock_embedding_service, mock_graph_client,
    ):
        mock_graph_ops.vector_search.return_value = [
            _make_community_record(community_id="c1"),
        ]
        mock_graph_client.execute.return_value = [
            _make_member_record(name="EntityA"),
            _make_member_record(name="EntityB"),
        ]

        gs = GlobalSearch(mock_graph_ops, mock_embedding_service, mock_graph_client)
        results = await gs.search("query")

        member_names = [m["name"] for m in results[0].key_members]
        assert "EntityA" in member_names
        assert "EntityB" in member_names

    @pytest.mark.asyncio
    async def test_member_labels_included(
        self, mock_graph_ops, mock_embedding_service, mock_graph_client,
    ):
        mock_graph_ops.vector_search.return_value = [
            _make_community_record(community_id="c1"),
        ]
        mock_graph_client.execute.return_value = [
            _make_member_record(name="Foo", labels=["CodeSymbol"]),
        ]

        gs = GlobalSearch(mock_graph_ops, mock_embedding_service, mock_graph_client)
        results = await gs.search("query")

        assert results[0].key_members[0]["labels"] == ["CodeSymbol"]

    @pytest.mark.asyncio
    async def test_member_properties_included(
        self, mock_graph_ops, mock_embedding_service, mock_graph_client,
    ):
        mock_graph_ops.vector_search.return_value = [
            _make_community_record(community_id="c1"),
        ]
        mock_graph_client.execute.return_value = [
            _make_member_record(name="X", extra_props={"entity_type": "concept"}),
        ]

        gs = GlobalSearch(mock_graph_ops, mock_embedding_service, mock_graph_client)
        results = await gs.search("query")

        member = results[0].key_members[0]
        assert member["properties"]["entity_type"] == "concept"

    @pytest.mark.asyncio
    async def test_members_per_community_param_forwarded(
        self, mock_graph_ops, mock_embedding_service, mock_graph_client,
    ):
        mock_graph_ops.vector_search.return_value = [
            _make_community_record(community_id="c1"),
        ]
        mock_graph_client.execute.return_value = []

        gs = GlobalSearch(mock_graph_ops, mock_embedding_service, mock_graph_client)
        await gs.search("query", members_per_community=3)

        call_args = mock_graph_client.execute.call_args
        assert call_args.args[1]["limit"] == 3

    @pytest.mark.asyncio
    async def test_default_members_per_community(
        self, mock_graph_ops, mock_embedding_service, mock_graph_client,
    ):
        mock_graph_ops.vector_search.return_value = [
            _make_community_record(community_id="c1"),
        ]
        mock_graph_client.execute.return_value = []

        gs = GlobalSearch(mock_graph_ops, mock_embedding_service, mock_graph_client)
        await gs.search("query")

        call_args = mock_graph_client.execute.call_args
        assert call_args.args[1]["limit"] == DEFAULT_MEMBERS_PER_COMMUNITY

    @pytest.mark.asyncio
    async def test_failed_member_fetch_does_not_break_search(
        self, mock_graph_ops, mock_embedding_service, mock_graph_client,
    ):
        """If member lookup fails for one community, others still succeed."""
        mock_graph_ops.vector_search.return_value = [
            _make_community_record(community_id="ok_comm", score=0.9),
            _make_community_record(community_id="fail_comm", score=0.8),
        ]

        async def execute_side_effect(query, params):
            if params.get("community_id") == "fail_comm":
                raise RuntimeError("member lookup failed")
            return [_make_member_record(name="GoodMember")]

        mock_graph_client.execute.side_effect = execute_side_effect

        gs = GlobalSearch(mock_graph_ops, mock_embedding_service, mock_graph_client)
        results = await gs.search("query")

        assert len(results) == 2
        # The OK community should have its members
        ok_result = next(r for r in results if r.community_id == "ok_comm")
        assert len(ok_result.key_members) == 1
        assert ok_result.key_members[0]["name"] == "GoodMember"
        # The failed community should have empty members
        fail_result = next(r for r in results if r.community_id == "fail_comm")
        assert fail_result.key_members == []


# ---------------------------------------------------------------------------
# top_communities limiting
# ---------------------------------------------------------------------------


class TestTopCommunitiesLimiting:
    """The top_communities parameter controls how many results are returned."""

    @pytest.mark.asyncio
    async def test_top_communities_limits_results(
        self, mock_graph_ops, mock_embedding_service, mock_graph_client,
    ):
        """Vector search is called with the correct top_k to limit communities."""
        mock_graph_ops.vector_search.return_value = [
            _make_community_record(community_id=f"c{i}", score=0.9 - i * 0.1)
            for i in range(3)
        ]
        mock_graph_client.execute.return_value = []

        gs = GlobalSearch(mock_graph_ops, mock_embedding_service, mock_graph_client)
        results = await gs.search("query", top_communities=3)

        assert len(results) == 3
        # Verify vector_search was called with top_k=3
        call_args = mock_graph_ops.vector_search.call_args
        assert call_args.kwargs.get("top_k") == 3 or call_args.args[2] == 3

    @pytest.mark.asyncio
    async def test_top_communities_one(
        self, mock_graph_ops, mock_embedding_service, mock_graph_client,
    ):
        mock_graph_ops.vector_search.return_value = [
            _make_community_record(community_id="only", score=0.95),
        ]
        mock_graph_client.execute.return_value = []

        gs = GlobalSearch(mock_graph_ops, mock_embedding_service, mock_graph_client)
        results = await gs.search("query", top_communities=1)

        assert len(results) == 1
        assert results[0].community_id == "only"


# ---------------------------------------------------------------------------
# Sorting
# ---------------------------------------------------------------------------


class TestSorting:
    """Results are sorted by score descending."""

    @pytest.mark.asyncio
    async def test_results_sorted_by_score_descending(
        self, mock_graph_ops, mock_embedding_service, mock_graph_client,
    ):
        mock_graph_ops.vector_search.return_value = [
            _make_community_record(community_id="low", score=0.3),
            _make_community_record(community_id="high", score=0.95),
            _make_community_record(community_id="mid", score=0.6),
        ]
        mock_graph_client.execute.return_value = []

        gs = GlobalSearch(mock_graph_ops, mock_embedding_service, mock_graph_client)
        results = await gs.search("query")

        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    @pytest.mark.asyncio
    async def test_highest_score_community_is_first(
        self, mock_graph_ops, mock_embedding_service, mock_graph_client,
    ):
        mock_graph_ops.vector_search.return_value = [
            _make_community_record(community_id="second", score=0.5),
            _make_community_record(community_id="first", score=0.99),
        ]
        mock_graph_client.execute.return_value = []

        gs = GlobalSearch(mock_graph_ops, mock_embedding_service, mock_graph_client)
        results = await gs.search("query")

        assert results[0].community_id == "first"


# ---------------------------------------------------------------------------
# Empty / edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Edge cases and boundary conditions."""

    @pytest.mark.asyncio
    async def test_no_communities_returns_empty(
        self, mock_graph_ops, mock_embedding_service, mock_graph_client,
    ):
        mock_graph_ops.vector_search.return_value = []
        gs = GlobalSearch(mock_graph_ops, mock_embedding_service, mock_graph_client)
        results = await gs.search("query with no matches")
        assert results == []

    @pytest.mark.asyncio
    async def test_community_with_no_members_returns_empty_key_members(
        self, mock_graph_ops, mock_embedding_service, mock_graph_client,
    ):
        mock_graph_ops.vector_search.return_value = [
            _make_community_record(community_id="lonely"),
        ]
        mock_graph_client.execute.return_value = []

        gs = GlobalSearch(mock_graph_ops, mock_embedding_service, mock_graph_client)
        results = await gs.search("query")

        assert len(results) == 1
        assert results[0].key_members == []

    @pytest.mark.asyncio
    async def test_community_without_summary_defaults_to_empty_string(
        self, mock_graph_ops, mock_embedding_service, mock_graph_client,
    ):
        record = _make_community_record(community_id="no-summary")
        del record["props"]["summary"]
        mock_graph_ops.vector_search.return_value = [record]
        mock_graph_client.execute.return_value = []

        gs = GlobalSearch(mock_graph_ops, mock_embedding_service, mock_graph_client)
        results = await gs.search("query")

        assert results[0].summary == ""

    @pytest.mark.asyncio
    async def test_multiple_communities_with_members(
        self, mock_graph_ops, mock_embedding_service, mock_graph_client,
    ):
        """Multiple communities each get their own member queries."""
        mock_graph_ops.vector_search.return_value = [
            _make_community_record(community_id="c1", summary="First community", score=0.9),
            _make_community_record(community_id="c2", summary="Second community", score=0.8),
            _make_community_record(community_id="c3", summary="Third community", score=0.7),
        ]

        call_count = 0

        async def execute_side_effect(query, params):
            nonlocal call_count
            call_count += 1
            cid = params.get("community_id", "")
            return [_make_member_record(name=f"Member-of-{cid}")]

        mock_graph_client.execute.side_effect = execute_side_effect

        gs = GlobalSearch(mock_graph_ops, mock_embedding_service, mock_graph_client)
        results = await gs.search("broad question")

        assert len(results) == 3
        assert call_count == 3

        # Each community's members should reference the right community
        for result in results:
            assert len(result.key_members) == 1
            assert result.key_members[0]["name"] == f"Member-of-{result.community_id}"

    @pytest.mark.asyncio
    async def test_community_result_dataclass_fields(self):
        """CommunityResult has the expected fields and defaults."""
        cr = CommunityResult(
            community_id="test",
            summary="A summary",
            score=0.85,
        )
        assert cr.community_id == "test"
        assert cr.summary == "A summary"
        assert cr.score == 0.85
        assert cr.key_members == []

    @pytest.mark.asyncio
    async def test_community_result_with_members(self):
        """CommunityResult can hold member data."""
        members = [
            {"name": "Foo", "labels": ["Entity"], "properties": {"name": "Foo"}},
        ]
        cr = CommunityResult(
            community_id="test",
            summary="summary",
            score=0.5,
            key_members=members,
        )
        assert len(cr.key_members) == 1
        assert cr.key_members[0]["name"] == "Foo"
