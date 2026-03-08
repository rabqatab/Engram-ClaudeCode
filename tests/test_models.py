import pytest
from datetime import datetime
from agentic_memory.models.nodes import (
    CodeSymbol, DocChunk, Entity, Memory, Community,
    Conversation, ConversationTurn, Feedback,
)


class TestCodeSymbol:
    def test_create_code_symbol(self):
        sym = CodeSymbol(
            name="refresh_access_token",
            kind="function",
            file_path="src/auth/service.py",
            signature="def refresh_access_token(token: str) -> str",
        )
        assert sym.name == "refresh_access_token"
        assert sym.kind == "function"
        assert sym.source == "pipeline_b"

    def test_code_symbol_neo4j_properties(self):
        sym = CodeSymbol(name="Foo", kind="class", file_path="src/foo.py")
        props = sym.to_neo4j_properties()
        assert "name" in props
        assert "embedding" not in props


class TestDocChunk:
    def test_create_doc_chunk(self):
        chunk = DocChunk(
            anchor="redis-lock-failure",
            file_path="docs/bugs/retry.md",
            heading="Why Redis lock failed",
            content="Non-atomic SETNX retry collision.",
            chunk_type="bug",
        )
        assert chunk.anchor == "redis-lock-failure"
        assert chunk.chunk_type == "bug"

    def test_doc_chunk_requires_anchor(self):
        with pytest.raises(ValueError):
            DocChunk(
                anchor="",
                file_path="docs/test.md",
                heading="Test",
                content="Test content",
            )


class TestEntity:
    def test_create_entity(self):
        entity = Entity(
            name="Redis",
            entity_type="technology",
            description="In-memory data store",
            confidence=0.9,
        )
        assert entity.confidence == 0.9


class TestMemory:
    def test_create_memory(self):
        mem = Memory(
            key="user_prefers_bun",
            content="User prefers bun over npm",
            scope="global",
        )
        assert mem.scope == "global"
        assert mem.project is None


class TestCommunity:
    def test_create_community(self):
        comm = Community(
            id="community_1",
            level=0,
            summary="Auth-related cluster",
            member_count=5,
        )
        assert comm.level == 0


class TestConversation:
    def test_create_conversation(self):
        conv = Conversation(
            session_id="uuid-1",
            project="agentic-memory",
            summary="Designed memory system",
        )
        assert conv.project == "agentic-memory"


class TestConversationTurn:
    def test_create_turn(self):
        turn = ConversationTurn(
            turn_id="turn-1",
            session_id="uuid-1",
            role="user",
            content_summary="Asked about GraphRAG",
        )
        assert turn.role == "user"


class TestFeedback:
    def test_create_feedback(self):
        fb = Feedback(
            action="edge_rejected",
            target_id="edge-123",
            reason="Unrelated concepts",
        )
        assert fb.action == "edge_rejected"


# --- Edge model tests ---

from agentic_memory.models.edges import GraphEdge, EdgeType


class TestGraphEdge:
    def test_create_explicit_edge(self):
        edge = GraphEdge(
            source_id="chunk-1",
            target_id="chunk-2",
            edge_type=EdgeType.REFERENCES,
            confidence=1.0,
            source="pipeline_b",
        )
        assert edge.confidence == 1.0

    def test_create_extracted_edge(self):
        edge = GraphEdge(
            source_id="entity-1",
            target_id="entity-2",
            edge_type=EdgeType.RELATED_TO,
            confidence=0.7,
            source="pipeline_a",
            relation="uses",
        )
        assert edge.relation == "uses"

    def test_edge_confidence_bounds(self):
        with pytest.raises(ValueError):
            GraphEdge(
                source_id="a",
                target_id="b",
                edge_type=EdgeType.REFERENCES,
                confidence=1.5,
            )

    def test_edge_defaults_valid_from_to_now(self):
        edge = GraphEdge(
            source_id="a", target_id="b", edge_type=EdgeType.REFERENCES,
        )
        assert edge.valid_from is not None
        assert isinstance(edge.valid_from, datetime)

    def test_edge_valid_until_none_by_default(self):
        edge = GraphEdge(
            source_id="a", target_id="b", edge_type=EdgeType.REFERENCES,
        )
        assert edge.valid_until is None

    def test_edge_serialization_includes_valid_from(self):
        edge = GraphEdge(
            source_id="a", target_id="b", edge_type=EdgeType.REFERENCES,
        )
        props = edge.to_neo4j_properties()
        assert "valid_from" in props

    def test_edge_serialization_excludes_valid_until_when_none(self):
        edge = GraphEdge(
            source_id="a", target_id="b", edge_type=EdgeType.REFERENCES,
        )
        props = edge.to_neo4j_properties()
        assert "valid_until" not in props
