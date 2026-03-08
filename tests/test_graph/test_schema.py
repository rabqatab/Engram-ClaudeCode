import pytest
from agentic_memory.graph.client import GraphClient
from agentic_memory.graph.schema import setup_schema

pytestmark = pytest.mark.requires_neo4j


class TestSchema:
    @pytest.fixture
    async def client(self, neo4j_uri, neo4j_credentials):
        c = GraphClient(
            uri=neo4j_uri,
            user=neo4j_credentials["user"],
            password=neo4j_credentials["password"],
        )
        await c.connect()
        yield c
        await c.close()

    async def test_setup_schema_creates_constraints(self, client, clean_db):
        await setup_schema(client)
        records = await client.execute("SHOW CONSTRAINTS")
        constraint_names = [r["name"] for r in records]
        assert any("code_symbol" in n.lower() for n in constraint_names)
        assert any("doc_chunk" in n.lower() for n in constraint_names)

    async def test_setup_schema_creates_vector_index(self, client, clean_db):
        await setup_schema(client)
        records = await client.execute("SHOW INDEXES")
        index_names = [r["name"] for r in records]
        assert any("embedding" in n.lower() for n in index_names)

    async def test_setup_schema_creates_conversation_vector_indexes(
        self, client, clean_db,
    ):
        await setup_schema(client)
        records = await client.execute("SHOW INDEXES")
        index_names = [r["name"] for r in records]
        assert "conversation_turn_embedding" in index_names
        assert "conversation_embedding" in index_names

    async def test_setup_schema_is_idempotent(self, client, clean_db):
        await setup_schema(client)
        await setup_schema(client)  # should not raise
