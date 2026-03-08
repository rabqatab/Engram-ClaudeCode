import pytest
from agentic_memory.graph.client import GraphClient

pytestmark = pytest.mark.requires_neo4j


class TestGraphClient:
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

    async def test_connect_and_verify(self, client):
        result = await client.verify_connectivity()
        assert result is True

    async def test_execute_query(self, client, clean_db):
        await client.execute(
            "CREATE (n:TestNode {name: $name}) RETURN n",
            {"name": "test"},
        )
        records = await client.execute(
            "MATCH (n:TestNode) RETURN n.name AS name"
        )
        assert len(records) == 1
        assert records[0]["name"] == "test"
