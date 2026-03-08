"""Tests for the REST API (FastAPI) wrapping the MemoryGraph API.

All MemoryGraph methods are mocked — no live Neo4j or Gemini API required.
"""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock

from fastapi.testclient import TestClient

from agentic_memory.api import QueryResult
import agentic_memory.rest_api as rest_mod


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_mock_mg() -> MagicMock:
    """Create a mock MemoryGraph with all expected async methods."""
    mg = AsyncMock()
    mg.connect = AsyncMock()
    mg.close = AsyncMock()
    mg.query = AsyncMock()
    mg.ingest_document = AsyncMock()
    mg.remember = AsyncMock()
    mg.ingest_conversation = AsyncMock()
    mg.review_suggestions = AsyncMock()
    mg.feedback = AsyncMock()
    mg.graph_status = AsyncMock()
    mg.graph_client = MagicMock()
    mg.graph_client.execute = AsyncMock()
    return mg


@pytest.fixture
def mock_mg():
    return _make_mock_mg()


@pytest.fixture
def client(mock_mg):
    """Create a test client with mocked MemoryGraph."""
    original = rest_mod._mg
    rest_mod._mg = mock_mg
    # Create a fresh app for testing (bypasses lifespan)
    from fastapi.testclient import TestClient

    app = rest_mod.create_app()
    # Override lifespan by injecting mg directly
    with TestClient(app, raise_server_exceptions=False) as tc:
        yield tc
    rest_mod._mg = original


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------


class TestHealth:
    def test_health_returns_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}


# ---------------------------------------------------------------------------
# GET /status
# ---------------------------------------------------------------------------


class TestStatus:
    def test_status_returns_counts(self, client, mock_mg):
        mock_mg.graph_status.return_value = {
            "nodes": {"Entity": 10, "Memory": 3},
            "edges": {"RELATED_TO": 15},
            "total_nodes": 13,
            "total_edges": 15,
        }

        resp = client.get("/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["nodes"]["Entity"] == 10
        assert data["total_nodes"] == 13

    def test_status_empty_graph(self, client, mock_mg):
        mock_mg.graph_status.return_value = {
            "nodes": {},
            "edges": {},
            "total_nodes": 0,
            "total_edges": 0,
        }

        resp = client.get("/status")
        assert resp.status_code == 200
        assert resp.json()["total_nodes"] == 0


# ---------------------------------------------------------------------------
# POST /query
# ---------------------------------------------------------------------------


class TestQuery:
    def test_query_local_mode(self, client, mock_mg):
        mock_mg.query.return_value = QueryResult(
            results=[{"node_id": "n1", "score": 0.9, "properties": {}}],
            community_summaries=[],
            mode="LOCAL",
        )

        resp = client.post("/query", json={"query_text": "auth", "mode": "LOCAL"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["mode"] == "LOCAL"
        assert len(data["results"]) == 1

    def test_query_global_mode(self, client, mock_mg):
        mock_mg.query.return_value = QueryResult(
            results=[],
            community_summaries=[
                {"community_id": "c1", "summary": "Auth", "score": 0.8, "key_members": []},
            ],
            mode="GLOBAL",
        )

        resp = client.post("/query", json={"query_text": "overview", "mode": "GLOBAL"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["mode"] == "GLOBAL"
        assert len(data["community_summaries"]) == 1

    def test_query_hybrid_mode(self, client, mock_mg):
        mock_mg.query.return_value = QueryResult(
            results=[{"node_id": "n1", "score": 0.85, "properties": {}}],
            community_summaries=[{"community_id": "c1", "summary": "S", "score": 0.7, "key_members": []}],
            mode="HYBRID",
        )

        resp = client.post("/query", json={"query_text": "mixed"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["mode"] == "HYBRID"
        assert len(data["results"]) >= 1
        assert len(data["community_summaries"]) >= 1

    def test_query_auto_classification(self, client, mock_mg):
        mock_mg.query.return_value = QueryResult(
            results=[], community_summaries=[], mode="HYBRID",
        )

        resp = client.post("/query", json={"query_text": "test"})
        assert resp.status_code == 200
        mock_mg.query.assert_awaited_once_with("test", mode=None)


# ---------------------------------------------------------------------------
# POST /ingest
# ---------------------------------------------------------------------------


class TestIngest:
    def test_ingest_returns_stats(self, client, mock_mg):
        mock_mg.ingest_document.return_value = {
            "doc_chunks_created": 5,
            "entities_extracted": 3,
            "edges_created": 2,
        }

        resp = client.post("/ingest", json={"filepath": "/tmp/doc.md"})
        assert resp.status_code == 200
        assert resp.json()["doc_chunks_created"] == 5


# ---------------------------------------------------------------------------
# POST /remember
# ---------------------------------------------------------------------------


class TestRemember:
    def test_remember_stores_memory(self, client, mock_mg):
        mock_mg.remember.return_value = "mem-123"

        resp = client.post("/remember", json={
            "content": "User prefers bun",
            "key": "pkg_manager",
        })
        assert resp.status_code == 200
        assert resp.json()["node_id"] == "mem-123"

    def test_remember_with_scope_and_project(self, client, mock_mg):
        mock_mg.remember.return_value = "mem-456"

        resp = client.post("/remember", json={
            "content": "prefers tabs",
            "key": "indent",
            "scope": "global",
            "project": "my-proj",
        })
        assert resp.status_code == 200
        mock_mg.remember.assert_awaited_once_with(
            content="prefers tabs",
            key="indent",
            scope="global",
            project="my-proj",
        )


# ---------------------------------------------------------------------------
# POST /conversation
# ---------------------------------------------------------------------------


class TestConversation:
    def test_ingest_conversation(self, client, mock_mg):
        mock_mg.ingest_conversation.return_value = {
            "conversation_created": 1,
            "turns_created": 2,
            "edges_created": 3,
        }

        resp = client.post("/conversation", json={
            "session_id": "sess-001",
            "turns": [
                {"role": "user", "content_summary": "Hello"},
                {"role": "assistant", "content_summary": "Hi there"},
            ],
            "project": "test",
            "summary": "Greeting",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["conversation_created"] == 1
        assert data["turns_created"] == 2
        assert data["edges_created"] == 3


# ---------------------------------------------------------------------------
# GET /suggestions + POST /feedback
# ---------------------------------------------------------------------------


class TestSuggestions:
    def test_suggestions_returns_list(self, client, mock_mg):
        mock_mg.review_suggestions.return_value = [
            {
                "source_id": "s1",
                "target_id": "t1",
                "edge_type": "RELATED_TO",
                "confidence": 0.9,
                "reason": "similar",
                "source_label": "A",
                "target_label": "B",
            },
        ]

        resp = client.get("/suggestions")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["suggestions"]) == 1

    def test_suggestions_with_params(self, client, mock_mg):
        mock_mg.review_suggestions.return_value = []

        resp = client.get("/suggestions?max_age_days=14&min_edges=3")
        assert resp.status_code == 200
        mock_mg.review_suggestions.assert_awaited_once_with(
            max_age_days=14, min_edges=3,
        )


class TestFeedback:
    def test_feedback_accepted(self, client, mock_mg):
        mock_mg.feedback.return_value = "fb-123"

        resp = client.post("/feedback", json={
            "action": "edge_accepted",
            "source_id": "s1",
            "target_id": "t1",
            "reason": "correct",
        })
        assert resp.status_code == 200
        assert resp.json()["feedback_node_id"] == "fb-123"

    def test_feedback_rejected(self, client, mock_mg):
        mock_mg.feedback.return_value = "fb-456"

        resp = client.post("/feedback", json={
            "action": "edge_rejected",
            "source_id": "s1",
            "target_id": "t1",
        })
        assert resp.status_code == 200
        assert resp.json()["feedback_node_id"] == "fb-456"


# ---------------------------------------------------------------------------
# GET /nodes/{node_id}
# ---------------------------------------------------------------------------


class TestNodeDetails:
    def test_returns_node_with_relationships(self, client, mock_mg):
        gc = mock_mg.graph_client
        gc.execute.side_effect = [
            [{"labels": ["Entity"], "properties": {"name": "FastAPI"}}],
            [{"rel_type": "RELATED_TO", "target_id": "4:abc:2", "target_labels": ["Entity"], "rel_properties": {}}],
            [{"rel_type": "MENTIONS", "source_id": "4:abc:3", "source_labels": ["DocChunk"], "rel_properties": {}}],
        ]

        resp = client.get("/nodes/4:abc:1")
        assert resp.status_code == 200
        data = resp.json()
        assert data["labels"] == ["Entity"]
        assert len(data["outgoing_relationships"]) == 1
        assert len(data["incoming_relationships"]) == 1

    def test_node_not_found(self, client, mock_mg):
        gc = mock_mg.graph_client
        gc.execute.side_effect = [[]]

        resp = client.get("/nodes/4:bad:999")
        assert resp.status_code == 404

    def test_embedding_sanitized(self, client, mock_mg):
        gc = mock_mg.graph_client
        gc.execute.side_effect = [
            [{"labels": ["Entity"], "properties": {"name": "OAuth", "embedding": [0.1] * 3072}}],
            [],
            [],
        ]

        resp = client.get("/nodes/4:abc:5")
        assert resp.status_code == 200
        assert resp.json()["properties"]["embedding"] == "<vector dim=3072>"


# ---------------------------------------------------------------------------
# GET /communities/{community_id}
# ---------------------------------------------------------------------------


class TestCommunityDetails:
    def test_returns_community_with_members(self, client, mock_mg):
        gc = mock_mg.graph_client
        gc.execute.side_effect = [
            [{"id": "c1", "summary": "Auth", "member_count": 2, "generated_at": "2026-03-08"}],
            [
                {"node_id": "4:abc:0", "labels": ["Entity"], "name": "OAuth"},
                {"node_id": "4:abc:1", "labels": ["Entity"], "name": "JWT"},
            ],
        ]

        resp = client.get("/communities/c1")
        assert resp.status_code == 200
        data = resp.json()
        assert data["id"] == "c1"
        assert len(data["members"]) == 2

    def test_community_not_found(self, client, mock_mg):
        gc = mock_mg.graph_client
        gc.execute.side_effect = [[]]

        resp = client.get("/communities/nonexistent")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


class TestErrorHandling:
    def test_server_error_returns_500(self, client, mock_mg):
        mock_mg.graph_status.side_effect = RuntimeError("db down")

        resp = client.get("/status")
        assert resp.status_code == 500
        assert "db down" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# Session ingestion endpoint
# ---------------------------------------------------------------------------


class TestSessionEndpoint:
    def test_post_session_success(self, client, mock_mg):
        mock_mg.ingest_session = AsyncMock(return_value={
            "turns_created": 2, "entities_extracted": 0, "edges_created": 3,
        })

        resp = client.post("/session", json={
            "session_id": "sess-1",
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi"},
            ],
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["turns_created"] == 2

    def test_post_session_missing_fields(self, client):
        resp = client.post("/session", json={})
        assert resp.status_code == 422
