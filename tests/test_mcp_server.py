# tests/test_mcp_server.py
"""Tests for the MCP server wrapping the MemoryGraph API."""
import json

import pytest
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
    mg.graph_status = AsyncMock()
    # graph_client is a sync attribute with async execute method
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
        """memory_graph_status delegates to MemoryGraph.graph_status()."""
        mock_mg.graph_status.return_value = {
            "nodes": {"Entity": 10, "Memory": 3, "DocChunk": 20},
            "edges": {"RELATED_TO": 15, "MENTIONS": 8},
            "total_nodes": 33,
            "total_edges": 23,
        }

        result = await mcp_server.memory_graph_status()

        assert result["nodes"]["Entity"] == 10
        assert result["nodes"]["Memory"] == 3
        assert result["total_nodes"] == 33
        assert result["total_edges"] == 23
        mock_mg.graph_status.assert_awaited_once()

    async def test_status_empty_graph(self, mcp_server, mock_mg):
        """memory_graph_status handles empty graph."""
        mock_mg.graph_status.return_value = {
            "nodes": {},
            "edges": {},
            "total_nodes": 0,
            "total_edges": 0,
        }

        result = await mcp_server.memory_graph_status()

        assert result["nodes"] == {}
        assert result["edges"] == {}
        assert result["total_nodes"] == 0
        assert result["total_edges"] == 0

    async def test_status_error_returns_error_dict(self, mcp_server, mock_mg):
        """memory_graph_status returns an error dict on failure."""
        mock_mg.graph_status.side_effect = RuntimeError("db unreachable")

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


# ---------------------------------------------------------------------------
# resource_graph_stats tests
# ---------------------------------------------------------------------------


class TestResourceGraphStats:
    async def test_returns_json_stats(self, mcp_server, mock_mg):
        """resource_graph_stats returns JSON from graph_status()."""
        mock_mg.graph_status.return_value = {
            "nodes": {"Entity": 10, "Memory": 3},
            "edges": {"RELATED_TO": 15},
            "total_nodes": 13,
            "total_edges": 15,
        }

        result = await mcp_server.resource_graph_stats()
        data = json.loads(result)

        assert data["nodes"]["Entity"] == 10
        assert data["total_nodes"] == 13
        assert data["total_edges"] == 15
        mock_mg.graph_status.assert_awaited_once()

    async def test_empty_graph_returns_zeros(self, mcp_server, mock_mg):
        """resource_graph_stats handles an empty graph."""
        mock_mg.graph_status.return_value = {
            "nodes": {},
            "edges": {},
            "total_nodes": 0,
            "total_edges": 0,
        }

        result = await mcp_server.resource_graph_stats()
        data = json.loads(result)

        assert data["total_nodes"] == 0
        assert data["total_edges"] == 0

    async def test_error_returns_json_error(self, mcp_server, mock_mg):
        """resource_graph_stats returns JSON error on failure."""
        mock_mg.graph_status.side_effect = RuntimeError("db down")

        result = await mcp_server.resource_graph_stats()
        data = json.loads(result)

        assert "error" in data
        assert "db down" in data["error"]


# ---------------------------------------------------------------------------
# resource_community_details tests
# ---------------------------------------------------------------------------


class TestResourceCommunityDetails:
    async def test_returns_community_with_members(self, mcp_server, mock_mg):
        """resource_community_details returns community + members JSON."""
        gc = mock_mg.graph_client
        gc.execute.side_effect = [
            # First call: community node
            [
                {
                    "id": "c1",
                    "summary": "Auth subsystem",
                    "member_count": 3,
                    "generated_at": "2026-03-08T12:00:00",
                },
            ],
            # Second call: members
            [
                {"node_id": "4:abc:0", "labels": ["Entity"], "name": "OAuth"},
                {"node_id": "4:abc:1", "labels": ["Entity"], "name": "JWT"},
            ],
        ]

        result = await mcp_server.resource_community_details("c1")
        data = json.loads(result)

        assert data["id"] == "c1"
        assert data["summary"] == "Auth subsystem"
        assert data["member_count"] == 3
        assert data["generated_at"] == "2026-03-08T12:00:00"
        assert len(data["members"]) == 2
        assert data["members"][0]["name"] == "OAuth"
        assert data["members"][1]["name"] == "JWT"

    async def test_community_not_found(self, mcp_server, mock_mg):
        """resource_community_details returns error when community missing."""
        gc = mock_mg.graph_client
        gc.execute.side_effect = [
            [],  # No community found
        ]

        result = await mcp_server.resource_community_details("nonexistent")
        data = json.loads(result)

        assert "error" in data
        assert "nonexistent" in data["error"]
        assert "not found" in data["error"]

    async def test_community_with_no_members(self, mcp_server, mock_mg):
        """resource_community_details handles community with no members."""
        gc = mock_mg.graph_client
        gc.execute.side_effect = [
            [
                {
                    "id": "c2",
                    "summary": "Empty community",
                    "member_count": 0,
                    "generated_at": None,
                },
            ],
            [],  # No members
        ]

        result = await mcp_server.resource_community_details("c2")
        data = json.loads(result)

        assert data["id"] == "c2"
        assert data["members"] == []
        assert data["generated_at"] is None

    async def test_community_error_returns_json_error(self, mcp_server, mock_mg):
        """resource_community_details returns JSON error on failure."""
        gc = mock_mg.graph_client
        gc.execute.side_effect = RuntimeError("connection lost")

        result = await mcp_server.resource_community_details("c1")
        data = json.loads(result)

        assert "error" in data
        assert "connection lost" in data["error"]


# ---------------------------------------------------------------------------
# resource_node_details tests
# ---------------------------------------------------------------------------


class TestResourceNodeDetails:
    async def test_returns_node_with_relationships(self, mcp_server, mock_mg):
        """resource_node_details returns node properties + relationships."""
        gc = mock_mg.graph_client
        gc.execute.side_effect = [
            # First call: node properties
            [
                {
                    "labels": ["Entity"],
                    "properties": {"name": "FastAPI", "type": "framework"},
                },
            ],
            # Second call: outgoing relationships
            [
                {
                    "rel_type": "RELATED_TO",
                    "target_id": "4:abc:2",
                    "target_labels": ["Entity"],
                    "rel_properties": {"weight": 0.8},
                },
            ],
            # Third call: incoming relationships
            [
                {
                    "rel_type": "MENTIONS",
                    "source_id": "4:abc:3",
                    "source_labels": ["DocChunk"],
                    "rel_properties": {},
                },
            ],
        ]

        result = await mcp_server.resource_node_details("4:abc:1")
        data = json.loads(result)

        assert data["node_id"] == "4:abc:1"
        assert data["labels"] == ["Entity"]
        assert data["properties"]["name"] == "FastAPI"
        assert len(data["outgoing_relationships"]) == 1
        assert data["outgoing_relationships"][0]["rel_type"] == "RELATED_TO"
        assert data["outgoing_relationships"][0]["target_id"] == "4:abc:2"
        assert len(data["incoming_relationships"]) == 1
        assert data["incoming_relationships"][0]["rel_type"] == "MENTIONS"

    async def test_node_not_found(self, mcp_server, mock_mg):
        """resource_node_details returns error when node missing."""
        gc = mock_mg.graph_client
        gc.execute.side_effect = [
            [],  # No node found
        ]

        result = await mcp_server.resource_node_details("4:bad:999")
        data = json.loads(result)

        assert "error" in data
        assert "not found" in data["error"]

    async def test_embedding_sanitized(self, mcp_server, mock_mg):
        """resource_node_details replaces embedding vectors with summary."""
        gc = mock_mg.graph_client
        gc.execute.side_effect = [
            [
                {
                    "labels": ["Entity"],
                    "properties": {
                        "name": "OAuth",
                        "embedding": [0.1] * 3072,
                    },
                },
            ],
            [],  # No outgoing
            [],  # No incoming
        ]

        result = await mcp_server.resource_node_details("4:abc:5")
        data = json.loads(result)

        assert data["properties"]["embedding"] == "<vector dim=3072>"
        assert data["properties"]["name"] == "OAuth"

    async def test_node_no_relationships(self, mcp_server, mock_mg):
        """resource_node_details handles isolated nodes."""
        gc = mock_mg.graph_client
        gc.execute.side_effect = [
            [
                {
                    "labels": ["Memory"],
                    "properties": {"key": "test", "content": "hello"},
                },
            ],
            [],  # No outgoing
            [],  # No incoming
        ]

        result = await mcp_server.resource_node_details("4:abc:6")
        data = json.loads(result)

        assert data["labels"] == ["Memory"]
        assert data["outgoing_relationships"] == []
        assert data["incoming_relationships"] == []

    async def test_node_error_returns_json_error(self, mcp_server, mock_mg):
        """resource_node_details returns JSON error on failure."""
        gc = mock_mg.graph_client
        gc.execute.side_effect = RuntimeError("query failed")

        result = await mcp_server.resource_node_details("4:abc:7")
        data = json.loads(result)

        assert "error" in data
        assert "query failed" in data["error"]


# ---------------------------------------------------------------------------
# memory_ingest_session tests
# ---------------------------------------------------------------------------


class TestMemoryIngestSession:
    async def test_mcp_ingest_session_tool(self, mcp_server, mock_mg):
        mock_mg.ingest_session = AsyncMock(return_value={
            "turns_created": 2, "entities_extracted": 0, "edges_created": 3,
        })

        messages_json = json.dumps([
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
        ])
        result = await mcp_server.memory_ingest_session(
            "sess-1", messages_json, project="test",
        )

        assert result["turns_created"] == 2
        assert result["edges_created"] == 3
        mock_mg.ingest_session.assert_awaited_once()

    async def test_mcp_ingest_session_invalid_json(self, mcp_server, mock_mg):
        result = await mcp_server.memory_ingest_session(
            "sess-bad", "not valid json",
        )
        assert "error" in result
        assert "Invalid JSON" in result["error"]
