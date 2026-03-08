"""Live integration tests for the MCP server against a real Neo4j instance.

All tests are marked ``requires_neo4j`` and will be skipped automatically
when Neo4j is unreachable.  Embeddings are mocked with deterministic vectors
so only the database layer is exercised live.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from agentic_memory.api import MemoryGraph

pytestmark = pytest.mark.requires_neo4j

FAKE_EMBEDDING = [0.1] * 3072


def _mock_embedding_service() -> MagicMock:
    svc = MagicMock()
    svc.embed.return_value = FAKE_EMBEDDING
    return svc


@pytest.fixture
async def live_mg(neo4j_uri, neo4j_credentials, clean_db):
    """Create a real MemoryGraph connected to Neo4j with mocked embeddings."""
    with patch("agentic_memory.api.EmbeddingService", return_value=_mock_embedding_service()):
        mg = MemoryGraph(
            neo4j_uri=neo4j_uri,
            neo4j_user=neo4j_credentials["user"],
            neo4j_password=neo4j_credentials["password"],
        )
        await mg.connect()
        yield mg
        await mg.close()


# ---------------------------------------------------------------------------
# Tool tests (Task 37)
# ---------------------------------------------------------------------------


class TestLiveGraphStatus:
    async def test_graph_status_empty_db(self, live_mg):
        """graph_status on an empty DB returns zero counts."""
        status = await live_mg.graph_status()
        assert status["total_nodes"] == 0
        assert status["total_edges"] == 0

    async def test_graph_status_after_remember(self, live_mg):
        """graph_status reflects a stored memory."""
        await live_mg.remember(content="test memory", key="test-key")
        status = await live_mg.graph_status()
        assert status["total_nodes"] >= 1
        assert status["nodes"].get("Memory", 0) >= 1


class TestLiveRememberQuery:
    async def test_remember_and_query_round_trip(self, live_mg):
        """remember() stores a node that query() can find."""
        node_id = await live_mg.remember(
            content="Always use type hints in Python",
            key="typing-preference",
            scope="global",
        )
        assert node_id is not None

        result = await live_mg.query("type hints Python", mode="LOCAL")
        assert result.mode == "LOCAL"
        # With mocked embeddings (all identical), the stored node should appear.
        assert len(result.results) >= 1


class TestLiveIngest:
    async def test_ingest_document(self, live_mg, tmp_path):
        """ingest_document processes a fixture file."""
        doc = tmp_path / "test_doc.md"
        doc.write_text(
            "# Test Document\n\n"
            "## Section One\n\n"
            "This is test content about authentication.\n\n"
            "## Section Two\n\n"
            "This section covers database setup.\n"
        )

        stats = await live_mg.ingest_document(str(doc))
        assert stats.get("doc_chunks_created", 0) >= 1


class TestLiveFeedback:
    async def test_feedback_recording(self, live_mg):
        """feedback() creates a Feedback node."""
        # Create two nodes to reference
        id1 = await live_mg.remember(content="Node A", key="node-a")
        id2 = await live_mg.remember(content="Node B", key="node-b")

        fb_id = await live_mg.feedback(
            action="edge_accepted",
            source_id=id1,
            target_id=id2,
            reason="clearly related",
        )
        assert fb_id is not None

        status = await live_mg.graph_status()
        assert status["nodes"].get("Feedback", 0) >= 1


class TestLiveIngestConversation:
    async def test_ingest_conversation_and_query(self, live_mg):
        """Ingest a conversation, then query for ConversationTurn content."""
        turns = [
            {"role": "user", "content_summary": "How do I set up OAuth?"},
            {"role": "assistant", "content_summary": "First install the OAuth library..."},
        ]

        result = await live_mg.ingest_conversation(
            session_id="live-test-sess-001",
            turns=turns,
            project="test-project",
            summary="OAuth setup discussion",
        )

        assert result["conversation_created"] == 1
        assert result["turns_created"] == 2
        assert result["edges_created"] == 3  # 2 PART_OF + 1 NEXT

        # Verify graph has the nodes
        status = await live_mg.graph_status()
        assert status["nodes"].get("Conversation", 0) >= 1
        assert status["nodes"].get("ConversationTurn", 0) >= 2

        # Query should find ConversationTurn nodes via vector search
        qr = await live_mg.query("OAuth setup", mode="LOCAL")
        assert qr.mode == "LOCAL"
        # With identical embeddings, all vector-indexed nodes match equally
        assert len(qr.results) >= 1


# ---------------------------------------------------------------------------
# Resource tests (Task 38)
# ---------------------------------------------------------------------------


class TestLiveResourceGraphStats:
    async def test_resource_graph_stats_empty(self, live_mg):
        """graph_status resource returns valid data on empty DB."""
        stats = await live_mg.graph_status()
        assert "nodes" in stats
        assert "edges" in stats
        assert "total_nodes" in stats
        assert "total_edges" in stats

    async def test_resource_graph_stats_with_data(self, live_mg):
        """graph_status resource reflects ingested data."""
        await live_mg.remember(content="resource test", key="res-key")
        stats = await live_mg.graph_status()
        assert stats["total_nodes"] >= 1


class TestLiveResourceNodeDetails:
    async def test_node_details(self, live_mg):
        """Node details can be retrieved for a stored node."""
        node_id = await live_mg.remember(content="detail test", key="detail-key")

        gc = live_mg.graph_client
        records = await gc.execute(
            "MATCH (n) WHERE elementId(n) = $nid "
            "RETURN labels(n) AS labels, properties(n) AS properties",
            {"nid": node_id},
        )

        assert len(records) == 1
        assert "Memory" in records[0]["labels"]
        assert records[0]["properties"]["key"] == "detail-key"


class TestLiveResourceCommunityDetails:
    async def test_community_not_found(self, live_mg):
        """Querying a non-existent community returns empty."""
        gc = live_mg.graph_client
        records = await gc.execute(
            "MATCH (c:Community {id: $cid}) RETURN c",
            {"cid": "nonexistent-community"},
        )
        assert len(records) == 0


# ---------------------------------------------------------------------------
# Conversation retrieval end-to-end (Task 39)
# ---------------------------------------------------------------------------


class TestLiveConversationRetrievalE2E:
    async def test_full_chain_conversation_retrieval(self, live_mg):
        """Full chain: ingest -> vector index -> local search -> graph traversal."""
        # 1. Ingest a conversation
        turns = [
            {"role": "user", "content_summary": "What is GraphRAG?"},
            {"role": "assistant", "content_summary": "GraphRAG combines graph databases with RAG retrieval."},
            {"role": "user", "content_summary": "How does community detection work?"},
        ]

        result = await live_mg.ingest_conversation(
            session_id="e2e-conv-001",
            turns=turns,
            project="graphrag-project",
            summary="Discussion about GraphRAG and community detection",
        )

        assert result["conversation_created"] == 1
        assert result["turns_created"] == 3
        # 3 PART_OF + 2 NEXT = 5
        assert result["edges_created"] == 5

        # 2. Verify nodes exist
        status = await live_mg.graph_status()
        assert status["nodes"].get("Conversation", 0) >= 1
        assert status["nodes"].get("ConversationTurn", 0) >= 3

        # 3. Query for conversation content
        qr = await live_mg.query("GraphRAG community detection", mode="LOCAL")
        assert len(qr.results) >= 1

        # 4. Verify graph connectivity: turns are linked to conversation
        gc = live_mg.graph_client
        part_of_records = await gc.execute(
            "MATCH (t:ConversationTurn)-[:PART_OF]->(c:Conversation {session_id: $sid}) "
            "RETURN count(t) AS turn_count",
            {"sid": "e2e-conv-001"},
        )
        assert part_of_records[0]["turn_count"] == 3

        # 5. Verify NEXT chain
        next_records = await gc.execute(
            "MATCH (t1:ConversationTurn)-[:NEXT]->(t2:ConversationTurn) "
            "WHERE t1.session_id = $sid "
            "RETURN count(*) AS next_count",
            {"sid": "e2e-conv-001"},
        )
        assert next_records[0]["next_count"] == 2

    async def test_conversation_with_produced_and_discussed(self, live_mg):
        """Conversations with PRODUCED and DISCUSSED edges are fully traversable."""
        # Create a knowledge node that will be linked
        entity_id = await live_mg.remember(
            content="Neo4j graph database",
            key="neo4j-entity",
        )

        turns = [
            {"role": "user", "content_summary": "Tell me about Neo4j"},
            {"role": "assistant", "content_summary": "Neo4j is a graph database..."},
        ]

        result = await live_mg.ingest_conversation(
            session_id="e2e-conv-002",
            turns=turns,
            project="test",
            discussed_ids={
                "e2e-conv-002_turn_0": [entity_id],
            },
        )

        # 2 PART_OF + 1 NEXT + 1 DISCUSSED = 4
        assert result["edges_created"] == 4

        # Verify DISCUSSED edge exists
        gc = live_mg.graph_client
        discussed = await gc.execute(
            "MATCH (t:ConversationTurn)-[:DISCUSSED]->(m) "
            "WHERE t.turn_id = $tid "
            "RETURN elementId(m) AS target_id",
            {"tid": "e2e-conv-002_turn_0"},
        )
        assert len(discussed) == 1
        assert discussed[0]["target_id"] == entity_id
