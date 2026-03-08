"""Tests for conversation-based retrieval through the local search pipeline.

Verifies that ConversationTurn nodes appear in search results, that graph
expansion reaches parent Conversation nodes and PRODUCED/DISCUSSED targets,
and that mixed node type deduplication works correctly.

All external dependencies are mocked — no live Neo4j or Gemini API required.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from agentic_memory.retrieval.local_search import DEFAULT_INDEXES, LocalSearch
from agentic_memory.retrieval.reranker import ScoredCandidate

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

NOW = datetime(2026, 3, 8, 12, 0, 0, tzinfo=UTC)
FAKE_EMBEDDING = [0.1] * 3072


def _make_vector_result(
    node_id: str = "turn-1",
    score: float = 0.85,
    labels: list[str] | None = None,
    props: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": node_id,
        "score": score,
        "labels": labels or ["ConversationTurn"],
        "props": props or {
            "content_summary": f"content of {node_id}",
            "role": "user",
            "session_id": "sess-001",
            "created_at": NOW.isoformat(),
        },
    }


def _make_traverse_result(
    node_id: str = "conv-1",
    distance: int = 1,
    labels: list[str] | None = None,
    props: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": node_id,
        "distance": distance,
        "labels": labels or ["Conversation"],
        "props": props or {
            "session_id": "sess-001",
            "summary": "A conversation about auth",
            "created_at": NOW.isoformat(),
        },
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
    ops.vector_search.return_value = []
    ops.traverse.return_value = []
    return ops


@pytest.fixture
def local_search(mock_graph_ops, mock_embedding_service) -> LocalSearch:
    return LocalSearch(mock_graph_ops, mock_embedding_service)


# ---------------------------------------------------------------------------
# ConversationTurn appears in search results
# ---------------------------------------------------------------------------


class TestConversationTurnInSearch:
    """ConversationTurn nodes should be found via the conversation_turn_embedding index."""

    async def test_conversation_turn_embedding_in_default_indexes(self):
        assert "conversation_turn_embedding" in DEFAULT_INDEXES

    async def test_conversation_turn_appears_in_results(
        self, mock_graph_ops, mock_embedding_service,
    ):
        """A ConversationTurn returned by vector search shows up in final results."""
        async def vs_side_effect(index, vector, top_k):
            if index == "conversation_turn_embedding":
                return [_make_vector_result(node_id="turn-42", score=0.92)]
            return []

        mock_graph_ops.vector_search.side_effect = vs_side_effect
        mock_graph_ops.traverse.return_value = []

        ls = LocalSearch(mock_graph_ops, mock_embedding_service)
        results = await ls.search("how do I authenticate?", top_k=50)

        node_ids = {r.node_id for r in results}
        assert "turn-42" in node_ids

    async def test_conversation_turn_has_scored_candidate_type(
        self, mock_graph_ops, mock_embedding_service,
    ):
        """ConversationTurn results are proper ScoredCandidate objects."""
        async def vs_side_effect(index, vector, top_k):
            if index == "conversation_turn_embedding":
                return [_make_vector_result(node_id="turn-1", score=0.88)]
            return []

        mock_graph_ops.vector_search.side_effect = vs_side_effect
        mock_graph_ops.traverse.return_value = []

        ls = LocalSearch(mock_graph_ops, mock_embedding_service)
        results = await ls.search("query", top_k=50)

        for r in results:
            assert isinstance(r, ScoredCandidate)


# ---------------------------------------------------------------------------
# Graph expansion finds parent Conversation
# ---------------------------------------------------------------------------


class TestGraphExpansionConversation:
    """Traversal from a ConversationTurn should reach the parent Conversation."""

    async def test_parent_conversation_reachable(
        self, mock_graph_ops, mock_embedding_service,
    ):
        """Graph expansion from a turn finds its parent Conversation node."""
        async def vs_side_effect(index, vector, top_k):
            if index == "conversation_turn_embedding":
                return [_make_vector_result(node_id="turn-1", score=0.9)]
            return []

        async def traverse_side_effect(start_id, **kwargs):
            if start_id == "turn-1":
                return [
                    _make_traverse_result(
                        node_id="conv-parent",
                        distance=1,
                        labels=["Conversation"],
                        props={
                            "session_id": "sess-001",
                            "summary": "Auth discussion",
                            "created_at": NOW.isoformat(),
                        },
                    ),
                ]
            return []

        mock_graph_ops.vector_search.side_effect = vs_side_effect
        mock_graph_ops.traverse.side_effect = traverse_side_effect

        ls = LocalSearch(mock_graph_ops, mock_embedding_service)
        results = await ls.search("auth", top_k=50)

        node_ids = {r.node_id for r in results}
        assert "turn-1" in node_ids
        assert "conv-parent" in node_ids

    async def test_produced_nodes_reachable(
        self, mock_graph_ops, mock_embedding_service,
    ):
        """Nodes linked via PRODUCED edges are reachable through graph expansion."""
        async def vs_side_effect(index, vector, top_k):
            if index == "conversation_turn_embedding":
                return [_make_vector_result(node_id="turn-1", score=0.9)]
            return []

        async def traverse_side_effect(start_id, **kwargs):
            if start_id == "turn-1":
                return [
                    _make_traverse_result(
                        node_id="conv-parent",
                        distance=1,
                        labels=["Conversation"],
                    ),
                    _make_traverse_result(
                        node_id="memory-produced",
                        distance=1,
                        labels=["Memory"],
                        props={
                            "key": "auth-setup",
                            "content": "OAuth setup steps",
                            "created_at": NOW.isoformat(),
                        },
                    ),
                ]
            return []

        mock_graph_ops.vector_search.side_effect = vs_side_effect
        mock_graph_ops.traverse.side_effect = traverse_side_effect

        ls = LocalSearch(mock_graph_ops, mock_embedding_service)
        results = await ls.search("auth setup", top_k=50)

        node_ids = {r.node_id for r in results}
        assert "memory-produced" in node_ids


# ---------------------------------------------------------------------------
# Mixed node type deduplication
# ---------------------------------------------------------------------------


class TestMixedNodeTypeDedup:
    """Deduplication works when the same node appears from multiple sources."""

    async def test_turn_found_via_vector_and_traversal(
        self, mock_graph_ops, mock_embedding_service,
    ):
        """A turn found as a vector hit AND as a traversal neighbour is deduplicated."""
        async def vs_side_effect(index, vector, top_k):
            if index == "conversation_turn_embedding":
                return [_make_vector_result(node_id="turn-shared", score=0.85)]
            if index == "entity_embedding":
                return [_make_vector_result(
                    node_id="entity-x", score=0.7,
                    labels=["Entity"],
                    props={"name": "OAuth", "created_at": NOW.isoformat()},
                )]
            return []

        async def traverse_side_effect(start_id, **kwargs):
            if start_id == "entity-x":
                # Traversal from entity reaches the same turn via DISCUSSED edge
                return [_make_traverse_result(
                    node_id="turn-shared",
                    distance=1,
                    labels=["ConversationTurn"],
                    props={
                        "content_summary": "content of turn-shared",
                        "role": "user",
                        "created_at": NOW.isoformat(),
                    },
                )]
            return []

        mock_graph_ops.vector_search.side_effect = vs_side_effect
        mock_graph_ops.traverse.side_effect = traverse_side_effect

        ls = LocalSearch(mock_graph_ops, mock_embedding_service)
        results = await ls.search("OAuth authentication", top_k=50)

        # "turn-shared" should appear exactly once
        shared_results = [r for r in results if r.node_id == "turn-shared"]
        assert len(shared_results) == 1
        # Should keep the better vector score (0.85 from direct hit, not 0.0 from traversal)
        assert shared_results[0].vector_similarity_score == pytest.approx(0.85)

    async def test_mixed_types_all_present(
        self, mock_graph_ops, mock_embedding_service,
    ):
        """Results include ConversationTurn, Entity, and DocChunk nodes together."""
        async def vs_side_effect(index, vector, top_k):
            if index == "conversation_turn_embedding":
                return [_make_vector_result(
                    node_id="turn-1", score=0.9,
                    labels=["ConversationTurn"],
                )]
            if index == "entity_embedding":
                return [_make_vector_result(
                    node_id="entity-1", score=0.8,
                    labels=["Entity"],
                    props={"name": "FastAPI", "created_at": NOW.isoformat()},
                )]
            if index == "doc_chunk_embedding":
                return [_make_vector_result(
                    node_id="chunk-1", score=0.75,
                    labels=["DocChunk"],
                    props={"content": "FastAPI docs", "created_at": NOW.isoformat()},
                )]
            return []

        mock_graph_ops.vector_search.side_effect = vs_side_effect
        mock_graph_ops.traverse.return_value = []

        ls = LocalSearch(mock_graph_ops, mock_embedding_service)
        results = await ls.search("FastAPI", top_k=50)

        node_ids = {r.node_id for r in results}
        assert "turn-1" in node_ids
        assert "entity-1" in node_ids
        assert "chunk-1" in node_ids
