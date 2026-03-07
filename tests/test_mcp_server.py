# tests/test_mcp_server.py
"""Tests for the MCP server wrapping the MemoryGraph API."""
import pytest
from dataclasses import asdict
from unittest.mock import AsyncMock, MagicMock, patch

from agentic_memory.api import QueryResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_mock_memory_graph():
    """Create a mock MemoryGraph with all expected async methods."""
    mg = AsyncMock()
    mg.connect = AsyncMock()
    mg.close = AsyncMock()
    mg.query = AsyncMock()
    mg.ingest_document = AsyncMock()
    mg.remember = AsyncMock()
    mg.review_suggestions = AsyncMock()
    mg.feedback = AsyncMock()
    mg.graph_client = MagicMock()
    mg.graph_client.execute = AsyncMock()
    return mg


@pytest.fixture
def mock_mg():
    return _make_mock_memory_graph()


@pytest.fixture
def mcp_server(mock_mg):
    """Import the MCP server module and inject a mock MemoryGraph."""
    import agentic_memory.mcp_server as mod

    # Replace the module-level MemoryGraph instance
    original = mod._mg
    mod._mg = mock_mg
    yield mod
    mod._mg = original


# ---------------------------------------------------------------------------
# memory_query tests
# ---------------------------------------------------------------------------


class TestMemoryQuery:
    async def test_query_returns_results(self, mcp_server, mock_mg):
        """memory_query returns serialized query results."""
        mock_mg.query.return_value = QueryResult(
            results=[
                {"node_id": "n1", "score": 0.9, "properties": {"content": "hello"}},
            ],
            community_summaries=[],
            mode="LOCAL",
        )

        result = await mcp_server.memory_query("what is auth?")

        assert result["mode"] == "LOCAL"
        assert len(result["results"]) == 1
        assert result["results"][0]["node_id"] == "n1"
        mock_mg.query.assert_awaited_once_with("what is auth?", mode=None)

    async def test_query_with_explicit_mode(self, mcp_server, mock_mg):
        """memory_query passes mode through to MemoryGraph.query()."""
        mock_mg.query.return_value = QueryResult(
            results=[], community_summaries=[], mode="GLOBAL",
        )

        result = await mcp_server.memory_query("overview", mode="GLOBAL")

        mock_mg.query.assert_awaited_once_with("overview", mode="GLOBAL")
        assert result["mode"] == "GLOBAL"

    async def test_query_returns_community_summaries(self, mcp_server, mock_mg):
        """memory_query includes community_summaries in response."""
        mock_mg.query.return_value = QueryResult(
            results=[],
            community_summaries=[
                {"community_id": "c1", "summary": "Auth", "score": 0.8,
                 "key_members": []},
            ],
            mode="GLOBAL",
        )

        result = await mcp_server.memory_query("architecture", mode="GLOBAL")

        assert len(result["community_summaries"]) == 1
        assert result["community_summaries"][0]["community_id"] == "c1"

    async def test_query_error_returns_error_dict(self, mcp_server, mock_mg):
        """memory_query returns an error dict when MemoryGraph.query() raises."""
        mock_mg.query.side_effect = RuntimeError("connection failed")

        result = await mcp_server.memory_query("test")

        assert "error" in result
        assert "connection failed" in result["error"]


# ---------------------------------------------------------------------------
# memory_ingest tests
# ---------------------------------------------------------------------------


class TestMemoryIngest:
    async def test_ingest_returns_stats(self, mcp_server, mock_mg):
        """memory_ingest returns ingestion statistics."""
        mock_mg.ingest_document.return_value = {
            "doc_chunks_created": 5,
            "entities_extracted": 3,
            "edges_created": 2,
        }

        result = await mcp_server.memory_ingest("/tmp/doc.md")

        assert result["doc_chunks_created"] == 5
        assert result["entities_extracted"] == 3
        mock_mg.ingest_document.assert_awaited_once_with("/tmp/doc.md")

    async def test_ingest_error_returns_error_dict(self, mcp_server, mock_mg):
        """memory_ingest returns an error dict on failure."""
        mock_mg.ingest_document.side_effect = FileNotFoundError("not found")

        result = await mcp_server.memory_ingest("/tmp/missing.md")

        assert "error" in result
        assert "not found" in result["error"]


# ---------------------------------------------------------------------------
# memory_remember tests
# ---------------------------------------------------------------------------


class TestMemoryRemember:
    async def test_remember_stores_memory(self, mcp_server, mock_mg):
        """memory_remember stores a memory and returns the node ID."""
        mock_mg.remember.return_value = "mem-node-123"

        result = await mcp_server.memory_remember(
            content="User prefers bun",
            key="pkg_manager",
        )

        assert result["node_id"] == "mem-node-123"
        mock_mg.remember.assert_awaited_once_with(
            content="User prefers bun",
            key="pkg_manager",
            scope="project",
            project=None,
        )

    async def test_remember_with_scope_and_project(self, mcp_server, mock_mg):
        """memory_remember passes scope and project to MemoryGraph.remember()."""
        mock_mg.remember.return_value = "mem-node-456"

        result = await mcp_server.memory_remember(
            content="prefers tabs",
            key="indent_style",
            scope="global",
            project="my-project",
        )

        mock_mg.remember.assert_awaited_once_with(
            content="prefers tabs",
            key="indent_style",
            scope="global",
            project="my-project",
        )
        assert result["node_id"] == "mem-node-456"

    async def test_remember_error_returns_error_dict(self, mcp_server, mock_mg):
        """memory_remember returns an error dict on failure."""
        mock_mg.remember.side_effect = ValueError("bad input")

        result = await mcp_server.memory_remember(
            content="bad", key="bad_key",
        )

        assert "error" in result
        assert "bad input" in result["error"]


# ---------------------------------------------------------------------------
# memory_graph_status tests
# ---------------------------------------------------------------------------


class TestMemoryGraphStatus:
    async def test_status_returns_counts(self, mcp_server, mock_mg):
        """memory_graph_status returns node and edge counts."""
        mock_mg.graph_client.execute = AsyncMock(side_effect=[
            # First call: node counts
            [
                {"label": "Entity", "count": 10},
                {"label": "Memory", "count": 3},
                {"label": "DocChunk", "count": 20},
            ],
            # Second call: edge counts
            [
                {"type": "RELATED_TO", "count": 15},
                {"type": "MENTIONS", "count": 8},
            ],
        ])

        result = await mcp_server.memory_graph_status()

        assert result["nodes"]["Entity"] == 10
        assert result["nodes"]["Memory"] == 3
        assert result["nodes"]["DocChunk"] == 20
        assert result["edges"]["RELATED_TO"] == 15
        assert result["edges"]["MENTIONS"] == 8
        assert result["total_nodes"] == 33
        assert result["total_edges"] == 23

    async def test_status_empty_graph(self, mcp_server, mock_mg):
        """memory_graph_status returns zeros for an empty graph."""
        mock_mg.graph_client.execute = AsyncMock(side_effect=[
            [],  # no nodes
            [],  # no edges
        ])

        result = await mcp_server.memory_graph_status()

        assert result["nodes"] == {}
        assert result["edges"] == {}
        assert result["total_nodes"] == 0
        assert result["total_edges"] == 0

    async def test_status_error_returns_error_dict(self, mcp_server, mock_mg):
        """memory_graph_status returns an error dict on failure."""
        mock_mg.graph_client.execute = AsyncMock(
            side_effect=RuntimeError("db unreachable"),
        )

        result = await mcp_server.memory_graph_status()

        assert "error" in result
        assert "db unreachable" in result["error"]


# ---------------------------------------------------------------------------
# memory_review_suggestions tests
# ---------------------------------------------------------------------------


class TestMemoryReviewSuggestions:
    async def test_review_returns_suggestions(self, mcp_server, mock_mg):
        """memory_review_suggestions returns suggestion dicts."""
        mock_mg.review_suggestions.return_value = [
            {
                "source_id": "s1", "target_id": "t1",
                "edge_type": "RELATED_TO", "confidence": 0.9,
                "reason": "similar topics",
                "source_label": "A", "target_label": "B",
            },
        ]

        result = await mcp_server.memory_review_suggestions()

        assert len(result["suggestions"]) == 1
        assert result["suggestions"][0]["source_id"] == "s1"
        assert result["suggestions"][0]["confidence"] == 0.9
        mock_mg.review_suggestions.assert_awaited_once_with(
            max_age_days=7, min_edges=2,
        )

    async def test_review_with_custom_params(self, mcp_server, mock_mg):
        """memory_review_suggestions passes custom params."""
        mock_mg.review_suggestions.return_value = []

        result = await mcp_server.memory_review_suggestions(
            max_age_days=14, min_edges=3,
        )

        mock_mg.review_suggestions.assert_awaited_once_with(
            max_age_days=14, min_edges=3,
        )
        assert result["suggestions"] == []

    async def test_review_error_returns_error_dict(self, mcp_server, mock_mg):
        """memory_review_suggestions returns an error dict on failure."""
        mock_mg.review_suggestions.side_effect = RuntimeError("boom")

        result = await mcp_server.memory_review_suggestions()

        assert "error" in result
        assert "boom" in result["error"]


# ---------------------------------------------------------------------------
# memory_feedback tests
# ---------------------------------------------------------------------------


class TestMemoryFeedback:
    async def test_feedback_accepted(self, mcp_server, mock_mg):
        """memory_feedback records an accepted edge."""
        mock_mg.feedback.return_value = "fb-node-123"

        result = await mcp_server.memory_feedback(
            action="edge_accepted",
            source_id="s1",
            target_id="t1",
            reason="looks correct",
        )

        assert result["feedback_node_id"] == "fb-node-123"
        mock_mg.feedback.assert_awaited_once_with(
            action="edge_accepted",
            source_id="s1",
            target_id="t1",
            reason="looks correct",
        )

    async def test_feedback_rejected_no_reason(self, mcp_server, mock_mg):
        """memory_feedback works without a reason."""
        mock_mg.feedback.return_value = "fb-node-456"

        result = await mcp_server.memory_feedback(
            action="edge_rejected",
            source_id="s1",
            target_id="t1",
        )

        assert result["feedback_node_id"] == "fb-node-456"
        mock_mg.feedback.assert_awaited_once_with(
            action="edge_rejected",
            source_id="s1",
            target_id="t1",
            reason=None,
        )

    async def test_feedback_error_returns_error_dict(self, mcp_server, mock_mg):
        """memory_feedback returns an error dict on failure."""
        mock_mg.feedback.side_effect = RuntimeError("db error")

        result = await mcp_server.memory_feedback(
            action="edge_accepted",
            source_id="s1",
            target_id="t1",
        )

        assert "error" in result
        assert "db error" in result["error"]
