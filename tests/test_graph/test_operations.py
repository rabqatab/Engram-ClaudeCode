import pytest
from agentic_memory.graph.client import GraphClient
from agentic_memory.graph.schema import setup_schema
from agentic_memory.graph.operations import GraphOperations
from agentic_memory.models.nodes import DocChunk, CodeSymbol, Entity
from agentic_memory.models.edges import GraphEdge, EdgeType


class TestGraphOperations:
    @pytest.fixture
    async def ops(self, neo4j_uri, neo4j_credentials, clean_db):
        client = GraphClient(
            uri=neo4j_uri,
            user=neo4j_credentials["user"],
            password=neo4j_credentials["password"],
        )
        await client.connect()
        await setup_schema(client)
        ops = GraphOperations(client)
        yield ops
        await client.close()

    async def test_upsert_node(self, ops):
        chunk = DocChunk(
            anchor="test-anchor",
            file_path="docs/test.md",
            heading="Test",
            content="Test content",
        )
        node_id = await ops.upsert_node("DocChunk", chunk)
        assert node_id is not None

    async def test_upsert_node_is_idempotent(self, ops):
        chunk = DocChunk(
            anchor="test-anchor",
            file_path="docs/test.md",
            heading="Test",
            content="Version 1",
        )
        id1 = await ops.upsert_node("DocChunk", chunk)
        chunk.content = "Version 2"
        id2 = await ops.upsert_node("DocChunk", chunk)
        assert id1 == id2

    async def test_create_edge(self, ops):
        chunk = DocChunk(
            anchor="a", file_path="docs/a.md", heading="A", content="A"
        )
        symbol = CodeSymbol(
            name="foo", kind="function", file_path="src/foo.py"
        )
        chunk_id = await ops.upsert_node("DocChunk", chunk)
        symbol_id = await ops.upsert_node("CodeSymbol", symbol)

        edge = GraphEdge(
            source_id=chunk_id,
            target_id=symbol_id,
            edge_type=EdgeType.LINKS_TO_CODE,
        )
        await ops.create_edge(edge)

        records = await ops.client.execute(
            "MATCH (a)-[r:LINKS_TO_CODE]->(b) RETURN r"
        )
        assert len(records) == 1

    async def test_get_node_by_id(self, ops):
        chunk = DocChunk(
            anchor="get-test", file_path="docs/t.md", heading="T", content="T"
        )
        node_id = await ops.upsert_node("DocChunk", chunk)
        result = await ops.get_node(node_id)
        assert result["anchor"] == "get-test"

    async def test_traverse_neighbors(self, ops):
        chunk = DocChunk(
            anchor="center", file_path="docs/c.md", heading="C", content="C"
        )
        related = DocChunk(
            anchor="neighbor", file_path="docs/n.md", heading="N", content="N"
        )
        c_id = await ops.upsert_node("DocChunk", chunk)
        n_id = await ops.upsert_node("DocChunk", related)

        edge = GraphEdge(
            source_id=c_id, target_id=n_id, edge_type=EdgeType.REFERENCES
        )
        await ops.create_edge(edge)

        neighbors = await ops.traverse(c_id, max_hops=1)
        assert len(neighbors) >= 1
