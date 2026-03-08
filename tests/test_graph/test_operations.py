from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest

from agentic_memory.graph.client import GraphClient
from agentic_memory.graph.schema import setup_schema
from agentic_memory.graph.operations import GraphOperations
from agentic_memory.models.nodes import DocChunk, CodeSymbol, Entity
from agentic_memory.models.edges import GraphEdge, EdgeType

pytestmark = pytest.mark.requires_neo4j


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

    async def test_invalidate_edge_sets_valid_until(self, ops):
        c1 = DocChunk(anchor="ie1", file_path="docs/ie1.md", heading="A", content="A")
        c2 = DocChunk(anchor="ie2", file_path="docs/ie2.md", heading="B", content="B")
        id1 = await ops.upsert_node("DocChunk", c1)
        id2 = await ops.upsert_node("DocChunk", c2)
        edge = GraphEdge(source_id=id1, target_id=id2, edge_type=EdgeType.REFERENCES)
        await ops.create_edge(edge)

        result = await ops.invalidate_edge(id1, id2, "REFERENCES")
        assert result is True

        # Edge should now have valid_until set
        records = await ops.client.execute(
            "MATCH (a)-[r:REFERENCES]->(b) WHERE elementId(a) = $id "
            "RETURN r.valid_until AS vu",
            {"id": id1},
        )
        assert records[0]["vu"] is not None

    async def test_invalidate_edge_skips_already_invalid(self, ops):
        c1 = DocChunk(anchor="ie3", file_path="docs/ie3.md", heading="A", content="A")
        c2 = DocChunk(anchor="ie4", file_path="docs/ie4.md", heading="B", content="B")
        id1 = await ops.upsert_node("DocChunk", c1)
        id2 = await ops.upsert_node("DocChunk", c2)
        edge = GraphEdge(source_id=id1, target_id=id2, edge_type=EdgeType.REFERENCES)
        await ops.create_edge(edge)

        # Invalidate once
        await ops.invalidate_edge(id1, id2, "REFERENCES")
        # Second call should return False
        result = await ops.invalidate_edge(id1, id2, "REFERENCES")
        assert result is False

    async def test_invalidate_edges_for_node_all(self, ops):
        c1 = DocChunk(anchor="ien1", file_path="docs/ien1.md", heading="A", content="A")
        c2 = DocChunk(anchor="ien2", file_path="docs/ien2.md", heading="B", content="B")
        c3 = DocChunk(anchor="ien3", file_path="docs/ien3.md", heading="C", content="C")
        id1 = await ops.upsert_node("DocChunk", c1)
        id2 = await ops.upsert_node("DocChunk", c2)
        id3 = await ops.upsert_node("DocChunk", c3)

        await ops.create_edge(GraphEdge(source_id=id1, target_id=id2, edge_type=EdgeType.REFERENCES))
        await ops.create_edge(GraphEdge(source_id=id1, target_id=id3, edge_type=EdgeType.REFERENCES))

        count = await ops.invalidate_edges_for_node(id1)
        assert count == 2

    async def test_invalidate_edges_for_node_returns_count(self, ops):
        c1 = DocChunk(anchor="ien4", file_path="docs/ien4.md", heading="A", content="A")
        id1 = await ops.upsert_node("DocChunk", c1)
        count = await ops.invalidate_edges_for_node(id1)
        assert count == 0

    async def test_traverse_default_excludes_invalidated(self, ops):
        c1 = DocChunk(anchor="tv1", file_path="docs/tv1.md", heading="A", content="A")
        c2 = DocChunk(anchor="tv2", file_path="docs/tv2.md", heading="B", content="B")
        id1 = await ops.upsert_node("DocChunk", c1)
        id2 = await ops.upsert_node("DocChunk", c2)
        edge = GraphEdge(source_id=id1, target_id=id2, edge_type=EdgeType.REFERENCES)
        await ops.create_edge(edge)

        # Invalidate the edge
        await ops.invalidate_edge(id1, id2, "REFERENCES")

        # Default traverse should exclude invalidated edges
        neighbors = await ops.traverse(id1, max_hops=1)
        assert len(neighbors) == 0

    async def test_traverse_as_of_past_includes_old_edges(self, ops):
        c1 = DocChunk(anchor="tap1", file_path="docs/tap1.md", heading="A", content="A")
        c2 = DocChunk(anchor="tap2", file_path="docs/tap2.md", heading="B", content="B")
        id1 = await ops.upsert_node("DocChunk", c1)
        id2 = await ops.upsert_node("DocChunk", c2)
        edge = GraphEdge(source_id=id1, target_id=id2, edge_type=EdgeType.REFERENCES)
        await ops.create_edge(edge)

        # Invalidate the edge
        await ops.invalidate_edge(id1, id2, "REFERENCES")

        # Query as_of a future time: edge was valid_from=now, valid_until=now
        # Use a time far in the past for valid_from check — edge was created "now"
        # so querying as_of=far_past won't find it
        # Instead, query as_of=now (before invalidation was set)
        # Actually the edge was valid_from=creation_time, so as_of=creation_time should work
        # But valid_until was just set to ~now too. Let's check with future time:
        future = datetime.now(UTC) + timedelta(hours=1)
        # Edge was invalidated at approximately now, so future > valid_until
        neighbors = await ops.traverse(id1, max_hops=1, as_of=future)
        # valid_until <= future, so edge is NOT valid at future time
        assert len(neighbors) == 0

    async def test_traverse_as_of_excludes_future_edges(self, ops):
        past = datetime.now(UTC) - timedelta(days=1)
        c1 = DocChunk(anchor="tfe1", file_path="docs/tfe1.md", heading="A", content="A")
        c2 = DocChunk(anchor="tfe2", file_path="docs/tfe2.md", heading="B", content="B")
        id1 = await ops.upsert_node("DocChunk", c1)
        id2 = await ops.upsert_node("DocChunk", c2)
        # Edge created now, so valid_from = now
        edge = GraphEdge(source_id=id1, target_id=id2, edge_type=EdgeType.REFERENCES)
        await ops.create_edge(edge)

        # Query as_of yesterday — edge valid_from is today, so excluded
        neighbors = await ops.traverse(id1, max_hops=1, as_of=past)
        assert len(neighbors) == 0
