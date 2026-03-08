"""Tests for the edge suggester.

All external dependencies (Neo4j via GraphOperations, LLM client) are mocked
so these tests run without a live Neo4j instance or real Gemini API calls.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from agentic_memory.maintenance.edge_suggester import EdgeSuggester, EdgeSuggestion
from agentic_memory.models.edges import EdgeType


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# A mapping from label to vector index name, must match the edge_suggester code.
LABEL_INDEX_MAP = {
    "Entity": "entity_embedding",
    "DocChunk": "doc_chunk_embedding",
    "Memory": "memory_embedding",
    "Community": "community_embedding",
    "CodeSymbol": "code_symbol_embedding",
}


def _make_lonely_node(
    node_id: str = "4:abc:0",
    labels: list[str] | None = None,
    name: str = "test_node",
    embedding: list[float] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Simulate a lonely node record returned by the Cypher query."""
    props: dict[str, Any] = {"name": name, **extra}
    if embedding is not None:
        props["embedding"] = embedding
    return {
        "id": node_id,
        "labels": labels or ["Entity"],
        "props": props,
    }


def _make_vector_result(
    node_id: str = "4:abc:1",
    labels: list[str] | None = None,
    name: str = "similar_node",
    score: float = 0.9,
    **extra: Any,
) -> dict[str, Any]:
    """Simulate a vector search result."""
    props: dict[str, Any] = {"name": name, **extra}
    return {
        "id": node_id,
        "labels": labels or ["Entity"],
        "props": props,
        "score": score,
    }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_graph_ops() -> AsyncMock:
    """A mock GraphOperations with AsyncMock client methods."""
    ops = AsyncMock()
    ops.client = AsyncMock()
    ops.client.execute = AsyncMock(return_value=[])
    ops.vector_search = AsyncMock(return_value=[])
    return ops


@pytest.fixture
def mock_llm_client() -> MagicMock:
    """A mock LLM client for relationship assessment."""
    client = MagicMock()
    # Support caching methods
    client.caches = MagicMock()
    mock_cache = MagicMock()
    mock_cache.name = "cachedContents/assessment-cache-123"
    client.caches.create.return_value = mock_cache
    return client


@pytest.fixture
def suggester(mock_graph_ops, mock_llm_client) -> EdgeSuggester:
    return EdgeSuggester(mock_graph_ops, llm_client=mock_llm_client)


# ---------------------------------------------------------------------------
# No lonely nodes
# ---------------------------------------------------------------------------


class TestNoLonelyNodes:
    """When there are no lonely nodes, suggest should return empty."""

    async def test_no_lonely_nodes_returns_empty(self, suggester, mock_graph_ops):
        mock_graph_ops.client.execute.return_value = []

        suggestions = await suggester.suggest()

        assert suggestions == []

    async def test_no_lonely_nodes_no_vector_search(self, suggester, mock_graph_ops):
        mock_graph_ops.client.execute.return_value = []

        await suggester.suggest()

        mock_graph_ops.vector_search.assert_not_called()


# ---------------------------------------------------------------------------
# Lonely node found, similar candidate, LLM says yes
# ---------------------------------------------------------------------------


class TestLLMSaysYes:
    """When a lonely node is found, a similar candidate exists, and the LLM says yes."""

    async def test_suggestion_returned(self, suggester, mock_graph_ops, mock_llm_client):
        embedding = [0.1] * 10
        lonely = _make_lonely_node(
            node_id="4:abc:0",
            labels=["Entity"],
            name="Python",
            embedding=embedding,
            description="A programming language",
        )
        mock_graph_ops.client.execute.return_value = [lonely]

        similar = _make_vector_result(
            node_id="4:abc:1",
            labels=["Entity"],
            name="FastAPI",
            score=0.92,
            description="A Python web framework",
        )
        mock_graph_ops.vector_search.return_value = [similar]

        # Mock the LLM response to indicate a relationship
        mock_llm_client.models = MagicMock()
        mock_llm_client.models.generate_content.return_value = MagicMock(
            text='{"edge_type": "RELATED_TO", "confidence": 0.85, "reason": "FastAPI is a web framework built with Python"}'
        )

        suggestions = await suggester.suggest()

        assert len(suggestions) == 1
        s = suggestions[0]
        assert isinstance(s, EdgeSuggestion)
        assert s.source_id == "4:abc:0"
        assert s.target_id == "4:abc:1"
        assert s.edge_type == EdgeType.RELATED_TO
        assert s.confidence == 0.85
        assert "FastAPI" in s.reason or "Python" in s.reason
        assert s.source_label == "Python"
        assert s.target_label == "FastAPI"

    async def test_vector_search_called_with_correct_index(
        self, suggester, mock_graph_ops, mock_llm_client,
    ):
        embedding = [0.1] * 10
        lonely = _make_lonely_node(
            node_id="4:abc:0",
            labels=["Entity"],
            name="Python",
            embedding=embedding,
        )
        mock_graph_ops.client.execute.return_value = [lonely]
        mock_graph_ops.vector_search.return_value = []

        await suggester.suggest()

        mock_graph_ops.vector_search.assert_called_once()
        call_args = mock_graph_ops.vector_search.call_args
        assert call_args[0][0] == "entity_embedding"  # index name
        assert call_args[0][1] == embedding  # query vector


# ---------------------------------------------------------------------------
# Lonely node found, similar candidate, LLM says no (low confidence)
# ---------------------------------------------------------------------------


class TestLLMSaysNo:
    """When the LLM returns low confidence, no suggestion should be returned."""

    async def test_low_confidence_no_suggestion(
        self, suggester, mock_graph_ops, mock_llm_client,
    ):
        embedding = [0.1] * 10
        lonely = _make_lonely_node(
            node_id="4:abc:0",
            labels=["Entity"],
            name="Python",
            embedding=embedding,
        )
        mock_graph_ops.client.execute.return_value = [lonely]

        similar = _make_vector_result(
            node_id="4:abc:1",
            name="Banana",
            score=0.82,
        )
        mock_graph_ops.vector_search.return_value = [similar]

        # LLM says low confidence
        mock_llm_client.models = MagicMock()
        mock_llm_client.models.generate_content.return_value = MagicMock(
            text='{"edge_type": "RELATED_TO", "confidence": 0.3, "reason": "No strong relationship"}'
        )

        suggestions = await suggester.suggest()

        assert suggestions == []

    async def test_llm_says_no_relationship(
        self, suggester, mock_graph_ops, mock_llm_client,
    ):
        embedding = [0.1] * 10
        lonely = _make_lonely_node(
            node_id="4:abc:0",
            labels=["Entity"],
            name="Python",
            embedding=embedding,
        )
        mock_graph_ops.client.execute.return_value = [lonely]

        similar = _make_vector_result(
            node_id="4:abc:1",
            name="Banana",
            score=0.82,
        )
        mock_graph_ops.vector_search.return_value = [similar]

        # LLM says no relationship
        mock_llm_client.models = MagicMock()
        mock_llm_client.models.generate_content.return_value = MagicMock(
            text='{"edge_type": null, "confidence": 0.0, "reason": "No relationship"}'
        )

        suggestions = await suggester.suggest()

        assert suggestions == []


# ---------------------------------------------------------------------------
# Lonely node found, no similar candidates
# ---------------------------------------------------------------------------


class TestNoSimilarCandidates:
    """When a lonely node has no similar candidates from vector search."""

    async def test_no_similar_no_suggestion(
        self, suggester, mock_graph_ops, mock_llm_client,
    ):
        embedding = [0.1] * 10
        lonely = _make_lonely_node(
            node_id="4:abc:0",
            labels=["Entity"],
            name="Orphan",
            embedding=embedding,
        )
        mock_graph_ops.client.execute.return_value = [lonely]
        mock_graph_ops.vector_search.return_value = []

        suggestions = await suggester.suggest()

        assert suggestions == []
        # LLM should not be called if no candidates
        mock_llm_client.models.generate_content.assert_not_called()


# ---------------------------------------------------------------------------
# Multiple lonely nodes
# ---------------------------------------------------------------------------


class TestMultipleLonelyNodes:
    """When multiple lonely nodes are found, each should be processed."""

    async def test_suggestions_for_each_lonely_node(
        self, suggester, mock_graph_ops, mock_llm_client,
    ):
        embedding1 = [0.1] * 10
        embedding2 = [0.2] * 10
        lonely1 = _make_lonely_node(
            node_id="4:abc:0", labels=["Entity"], name="NodeA", embedding=embedding1,
        )
        lonely2 = _make_lonely_node(
            node_id="4:abc:2", labels=["Entity"], name="NodeB", embedding=embedding2,
        )
        mock_graph_ops.client.execute.return_value = [lonely1, lonely2]

        # Each lonely node gets a different similar candidate
        similar1 = _make_vector_result(node_id="4:abc:1", name="CandA", score=0.9)
        similar2 = _make_vector_result(node_id="4:abc:3", name="CandB", score=0.88)
        mock_graph_ops.vector_search.side_effect = [[similar1], [similar2]]

        # LLM says yes for both
        mock_llm_client.models = MagicMock()
        mock_llm_client.models.generate_content.side_effect = [
            MagicMock(text='{"edge_type": "RELATED_TO", "confidence": 0.8, "reason": "Related A"}'),
            MagicMock(text='{"edge_type": "MENTIONS", "confidence": 0.75, "reason": "Mentions B"}'),
        ]

        suggestions = await suggester.suggest()

        assert len(suggestions) == 2
        source_ids = {s.source_id for s in suggestions}
        assert source_ids == {"4:abc:0", "4:abc:2"}


# ---------------------------------------------------------------------------
# LLM returns unparseable response
# ---------------------------------------------------------------------------


class TestUnparseableLLMResponse:
    """When the LLM returns something that can't be parsed, skip gracefully."""

    async def test_unparseable_response_skipped(
        self, suggester, mock_graph_ops, mock_llm_client,
    ):
        embedding = [0.1] * 10
        lonely = _make_lonely_node(
            node_id="4:abc:0", labels=["Entity"], name="Node", embedding=embedding,
        )
        mock_graph_ops.client.execute.return_value = [lonely]

        similar = _make_vector_result(node_id="4:abc:1", name="Candidate", score=0.9)
        mock_graph_ops.vector_search.return_value = [similar]

        # LLM returns garbage
        mock_llm_client.models = MagicMock()
        mock_llm_client.models.generate_content.return_value = MagicMock(
            text="This is not valid JSON at all!"
        )

        suggestions = await suggester.suggest()

        assert suggestions == []

    async def test_invalid_edge_type_skipped(
        self, suggester, mock_graph_ops, mock_llm_client,
    ):
        embedding = [0.1] * 10
        lonely = _make_lonely_node(
            node_id="4:abc:0", labels=["Entity"], name="Node", embedding=embedding,
        )
        mock_graph_ops.client.execute.return_value = [lonely]

        similar = _make_vector_result(node_id="4:abc:1", name="Candidate", score=0.9)
        mock_graph_ops.vector_search.return_value = [similar]

        # LLM returns valid JSON but invalid edge type
        mock_llm_client.models = MagicMock()
        mock_llm_client.models.generate_content.return_value = MagicMock(
            text='{"edge_type": "INVALID_TYPE", "confidence": 0.9, "reason": "Some reason"}'
        )

        suggestions = await suggester.suggest()

        assert suggestions == []

    async def test_llm_exception_skipped(
        self, suggester, mock_graph_ops, mock_llm_client,
    ):
        embedding = [0.1] * 10
        lonely = _make_lonely_node(
            node_id="4:abc:0", labels=["Entity"], name="Node", embedding=embedding,
        )
        mock_graph_ops.client.execute.return_value = [lonely]

        similar = _make_vector_result(node_id="4:abc:1", name="Candidate", score=0.9)
        mock_graph_ops.vector_search.return_value = [similar]

        # LLM call raises an exception
        mock_llm_client.models = MagicMock()
        mock_llm_client.models.generate_content.side_effect = RuntimeError("API error")

        suggestions = await suggester.suggest()

        assert suggestions == []


# ---------------------------------------------------------------------------
# Node with embedding=None
# ---------------------------------------------------------------------------


class TestNodeWithoutEmbedding:
    """When a lonely node has no embedding, it should be skipped."""

    async def test_no_embedding_skipped(
        self, suggester, mock_graph_ops, mock_llm_client,
    ):
        lonely = _make_lonely_node(
            node_id="4:abc:0", labels=["Entity"], name="NoEmbed",
            # No embedding
        )
        mock_graph_ops.client.execute.return_value = [lonely]

        suggestions = await suggester.suggest()

        assert suggestions == []
        mock_graph_ops.vector_search.assert_not_called()

    async def test_mixed_embedding_and_no_embedding(
        self, suggester, mock_graph_ops, mock_llm_client,
    ):
        """Nodes without embeddings are skipped, nodes with are processed."""
        no_embed = _make_lonely_node(
            node_id="4:abc:0", labels=["Entity"], name="NoEmbed",
        )
        with_embed = _make_lonely_node(
            node_id="4:abc:2", labels=["Entity"], name="HasEmbed",
            embedding=[0.5] * 10,
        )
        mock_graph_ops.client.execute.return_value = [no_embed, with_embed]
        mock_graph_ops.vector_search.return_value = []

        suggestions = await suggester.suggest()

        assert suggestions == []
        # vector_search should be called only once (for the node with embedding)
        mock_graph_ops.vector_search.assert_called_once()


# ---------------------------------------------------------------------------
# Self-loop prevention
# ---------------------------------------------------------------------------


class TestSelfLoopPrevention:
    """Vector search may return the lonely node itself; it should be excluded."""

    async def test_self_match_excluded(
        self, suggester, mock_graph_ops, mock_llm_client,
    ):
        embedding = [0.1] * 10
        lonely = _make_lonely_node(
            node_id="4:abc:0", labels=["Entity"], name="Self", embedding=embedding,
        )
        mock_graph_ops.client.execute.return_value = [lonely]

        # Vector search returns the same node (self-match)
        self_match = _make_vector_result(node_id="4:abc:0", name="Self", score=1.0)
        mock_graph_ops.vector_search.return_value = [self_match]

        suggestions = await suggester.suggest()

        assert suggestions == []


# ---------------------------------------------------------------------------
# Similarity threshold filtering
# ---------------------------------------------------------------------------


class TestSimilarityThreshold:
    """Candidates below the similarity threshold should be filtered out."""

    async def test_below_threshold_filtered(
        self, suggester, mock_graph_ops, mock_llm_client,
    ):
        embedding = [0.1] * 10
        lonely = _make_lonely_node(
            node_id="4:abc:0", labels=["Entity"], name="Node", embedding=embedding,
        )
        mock_graph_ops.client.execute.return_value = [lonely]

        # Score below default 0.8 threshold
        low_score = _make_vector_result(
            node_id="4:abc:1", name="LowScore", score=0.5,
        )
        mock_graph_ops.vector_search.return_value = [low_score]

        suggestions = await suggester.suggest()

        assert suggestions == []
        # LLM should not be called for below-threshold candidates
        if hasattr(mock_llm_client, "models"):
            mock_llm_client.models.generate_content.assert_not_called()


# ---------------------------------------------------------------------------
# Label-to-index mapping
# ---------------------------------------------------------------------------


class TestLabelIndexMapping:
    """Different node labels should use the correct vector index."""

    @pytest.mark.parametrize(
        "label, expected_index",
        [
            ("Entity", "entity_embedding"),
            ("DocChunk", "doc_chunk_embedding"),
            ("Memory", "memory_embedding"),
            ("Community", "community_embedding"),
            ("CodeSymbol", "code_symbol_embedding"),
        ],
    )
    async def test_correct_index_used(
        self, mock_graph_ops, mock_llm_client, label, expected_index,
    ):
        suggester = EdgeSuggester(mock_graph_ops, llm_client=mock_llm_client)
        embedding = [0.1] * 10
        lonely = _make_lonely_node(
            node_id="4:abc:0", labels=[label], name="TestNode", embedding=embedding,
        )
        mock_graph_ops.client.execute.return_value = [lonely]
        mock_graph_ops.vector_search.return_value = []

        await suggester.suggest()

        mock_graph_ops.vector_search.assert_called_once()
        call_args = mock_graph_ops.vector_search.call_args
        assert call_args[0][0] == expected_index

    async def test_unknown_label_skipped(
        self, mock_graph_ops, mock_llm_client,
    ):
        """Nodes with labels that have no vector index should be skipped."""
        suggester = EdgeSuggester(mock_graph_ops, llm_client=mock_llm_client)
        embedding = [0.1] * 10
        lonely = _make_lonely_node(
            node_id="4:abc:0", labels=["UnknownLabel"], name="Mystery",
            embedding=embedding,
        )
        mock_graph_ops.client.execute.return_value = [lonely]

        suggestions = await suggester.suggest()

        assert suggestions == []
        mock_graph_ops.vector_search.assert_not_called()


# ---------------------------------------------------------------------------
# Custom parameters
# ---------------------------------------------------------------------------


class TestCustomParameters:
    """Verify that custom parameters are forwarded correctly."""

    async def test_custom_max_age_days(self, suggester, mock_graph_ops):
        mock_graph_ops.client.execute.return_value = []

        await suggester.suggest(max_age_days=30)

        call_args = mock_graph_ops.client.execute.call_args
        params = call_args[0][1] if len(call_args[0]) > 1 else call_args[1]
        # The duration should be passed as a parameter
        assert params.get("age_duration") == "P30D"

    async def test_custom_min_edges(self, suggester, mock_graph_ops):
        mock_graph_ops.client.execute.return_value = []

        await suggester.suggest(min_edges=5)

        call_args = mock_graph_ops.client.execute.call_args
        params = call_args[0][1] if len(call_args[0]) > 1 else call_args[1]
        assert params.get("min_edges") == 5

    async def test_custom_confidence_threshold(
        self, suggester, mock_graph_ops, mock_llm_client,
    ):
        """Confidence threshold of 0.9 should filter out 0.85 confidence."""
        embedding = [0.1] * 10
        lonely = _make_lonely_node(
            node_id="4:abc:0", labels=["Entity"], name="Node", embedding=embedding,
        )
        mock_graph_ops.client.execute.return_value = [lonely]

        similar = _make_vector_result(node_id="4:abc:1", name="Candidate", score=0.9)
        mock_graph_ops.vector_search.return_value = [similar]

        mock_llm_client.models = MagicMock()
        mock_llm_client.models.generate_content.return_value = MagicMock(
            text='{"edge_type": "RELATED_TO", "confidence": 0.85, "reason": "Some reason"}'
        )

        suggestions = await suggester.suggest(confidence_threshold=0.9)

        assert suggestions == []


# ---------------------------------------------------------------------------
# EdgeSuggestion dataclass
# ---------------------------------------------------------------------------


class TestEdgeSuggestion:
    """Verify the EdgeSuggestion dataclass."""

    def test_fields(self):
        s = EdgeSuggestion(
            source_id="a",
            target_id="b",
            edge_type=EdgeType.RELATED_TO,
            confidence=0.8,
            reason="test reason",
            source_label="NodeA",
            target_label="NodeB",
        )
        assert s.source_id == "a"
        assert s.target_id == "b"
        assert s.edge_type == EdgeType.RELATED_TO
        assert s.confidence == 0.8
        assert s.reason == "test reason"
        assert s.source_label == "NodeA"
        assert s.target_label == "NodeB"


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------


class TestCaching:
    """Tests for explicit context caching in EdgeSuggester."""

    async def test_suggest_creates_cache_for_multiple_lonely_nodes(
        self, mock_graph_ops, mock_llm_client,
    ):
        """When 2+ lonely nodes with enough text, caches.create and caches.delete are called."""
        # Build nodes with enough description text to exceed 4096 chars
        embedding = [0.1] * 10
        lonely1 = _make_lonely_node(
            node_id="4:abc:0", labels=["Entity"], name="NodeA",
            embedding=embedding, description="A" * 2500,
        )
        lonely2 = _make_lonely_node(
            node_id="4:abc:1", labels=["Entity"], name="NodeB",
            embedding=embedding, description="B" * 2500,
        )
        mock_graph_ops.client.execute.return_value = [lonely1, lonely2]
        mock_graph_ops.vector_search.return_value = []  # No candidates

        suggester = EdgeSuggester(mock_graph_ops, llm_client=mock_llm_client)
        await suggester.suggest()

        mock_llm_client.caches.create.assert_called_once()
        mock_llm_client.caches.delete.assert_called_once_with(
            name="cachedContents/assessment-cache-123",
        )

    async def test_suggest_skips_cache_for_single_lonely_node(
        self, mock_graph_ops, mock_llm_client,
    ):
        """When only 1 lonely node, caches.create should not be called."""
        embedding = [0.1] * 10
        lonely = _make_lonely_node(
            node_id="4:abc:0", labels=["Entity"], name="Solo",
            embedding=embedding, description="Long description " * 500,
        )
        mock_graph_ops.client.execute.return_value = [lonely]
        mock_graph_ops.vector_search.return_value = []

        suggester = EdgeSuggester(mock_graph_ops, llm_client=mock_llm_client)
        await suggester.suggest()

        mock_llm_client.caches.create.assert_not_called()

    async def test_suggest_falls_back_when_cache_fails(
        self, mock_graph_ops, mock_llm_client,
    ):
        """When caches.create raises, uncached assessment should still work."""
        mock_llm_client.caches.create.side_effect = RuntimeError("Cache API error")

        embedding = [0.1] * 10
        lonely1 = _make_lonely_node(
            node_id="4:abc:0", labels=["Entity"], name="NodeA",
            embedding=embedding, description="A" * 2500,
        )
        lonely2 = _make_lonely_node(
            node_id="4:abc:1", labels=["Entity"], name="NodeB",
            embedding=embedding, description="B" * 2500,
        )
        mock_graph_ops.client.execute.return_value = [lonely1, lonely2]

        similar = _make_vector_result(node_id="4:abc:9", name="Candidate", score=0.95)
        mock_graph_ops.vector_search.return_value = [similar]

        # LLM still works for uncached assessment
        mock_llm_client.models = MagicMock()
        mock_llm_client.models.generate_content.return_value = MagicMock(
            text='{"edge_type": "RELATED_TO", "confidence": 0.8, "reason": "Related"}'
        )

        suggester = EdgeSuggester(mock_graph_ops, llm_client=mock_llm_client)
        suggestions = await suggester.suggest()

        # Should still produce suggestions via uncached path
        assert len(suggestions) >= 1
        mock_llm_client.caches.delete.assert_not_called()

    async def test_assess_relationship_uses_cached_content(
        self, mock_graph_ops, mock_llm_client,
    ):
        """When cache_name is provided, GenerateContentConfig with cached_content should be used."""
        embedding = [0.1] * 10
        lonely1 = _make_lonely_node(
            node_id="4:abc:0", labels=["Entity"], name="NodeA",
            embedding=embedding, description="A" * 2500,
        )
        lonely2 = _make_lonely_node(
            node_id="4:abc:1", labels=["Entity"], name="NodeB",
            embedding=embedding, description="B" * 2500,
        )
        mock_graph_ops.client.execute.return_value = [lonely1, lonely2]

        similar = _make_vector_result(node_id="4:abc:9", name="Candidate", score=0.95)
        mock_graph_ops.vector_search.return_value = [similar]

        mock_llm_client.models = MagicMock()
        mock_llm_client.models.generate_content.return_value = MagicMock(
            text='{"edge_type": "RELATED_TO", "confidence": 0.8, "reason": "Related"}'
        )

        suggester = EdgeSuggester(mock_graph_ops, llm_client=mock_llm_client)
        await suggester.suggest()

        # Verify cached_content was passed in the config
        call_args = mock_llm_client.models.generate_content.call_args
        assert call_args.kwargs["config"].cached_content == "cachedContents/assessment-cache-123"
