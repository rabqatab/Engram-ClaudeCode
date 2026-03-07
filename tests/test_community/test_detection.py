"""Tests for community detection against a live Neo4j instance."""

import pytest

from agentic_memory.graph.client import GraphClient
from agentic_memory.graph.schema import setup_schema
from agentic_memory.community.detection import CommunityDetector


class TestCommunityDetection:
    @pytest.fixture
    async def client(self, neo4j_uri, neo4j_credentials, clean_db):
        client = GraphClient(
            uri=neo4j_uri,
            user=neo4j_credentials["user"],
            password=neo4j_credentials["password"],
        )
        await client.connect()
        await setup_schema(client)
        yield client
        await client.close()

    @pytest.fixture
    async def populated_graph(self, client):
        """Create two clusters of nodes connected within each cluster.

        Cluster A: entity_a1 -- entity_a2 -- entity_a3  (triangle)
        Cluster B: entity_b1 -- entity_b2 -- entity_b3  (triangle)

        One weak inter-cluster edge: entity_a1 -- entity_b1
        """
        # Create cluster A entities
        await client.execute_write(
            "CREATE (n:Entity {name: 'entity_a1', entity_type: 'concept', "
            "description: 'A1', confidence: 1.0, source: 'test'})"
        )
        await client.execute_write(
            "CREATE (n:Entity {name: 'entity_a2', entity_type: 'concept', "
            "description: 'A2', confidence: 1.0, source: 'test'})"
        )
        await client.execute_write(
            "CREATE (n:Entity {name: 'entity_a3', entity_type: 'concept', "
            "description: 'A3', confidence: 1.0, source: 'test'})"
        )
        # Create cluster B entities
        await client.execute_write(
            "CREATE (n:Entity {name: 'entity_b1', entity_type: 'concept', "
            "description: 'B1', confidence: 1.0, source: 'test'})"
        )
        await client.execute_write(
            "CREATE (n:Entity {name: 'entity_b2', entity_type: 'concept', "
            "description: 'B2', confidence: 1.0, source: 'test'})"
        )
        await client.execute_write(
            "CREATE (n:Entity {name: 'entity_b3', entity_type: 'concept', "
            "description: 'B3', confidence: 1.0, source: 'test'})"
        )

        # Cluster A edges (triangle)
        await client.execute_write(
            "MATCH (a:Entity {name: 'entity_a1'}), (b:Entity {name: 'entity_a2'}) "
            "CREATE (a)-[:RELATED_TO]->(b)"
        )
        await client.execute_write(
            "MATCH (a:Entity {name: 'entity_a2'}), (b:Entity {name: 'entity_a3'}) "
            "CREATE (a)-[:RELATED_TO]->(b)"
        )
        await client.execute_write(
            "MATCH (a:Entity {name: 'entity_a1'}), (b:Entity {name: 'entity_a3'}) "
            "CREATE (a)-[:RELATED_TO]->(b)"
        )

        # Cluster B edges (triangle)
        await client.execute_write(
            "MATCH (a:Entity {name: 'entity_b1'}), (b:Entity {name: 'entity_b2'}) "
            "CREATE (a)-[:RELATED_TO]->(b)"
        )
        await client.execute_write(
            "MATCH (a:Entity {name: 'entity_b2'}), (b:Entity {name: 'entity_b3'}) "
            "CREATE (a)-[:RELATED_TO]->(b)"
        )
        await client.execute_write(
            "MATCH (a:Entity {name: 'entity_b1'}), (b:Entity {name: 'entity_b3'}) "
            "CREATE (a)-[:RELATED_TO]->(b)"
        )

        # Weak inter-cluster edge
        await client.execute_write(
            "MATCH (a:Entity {name: 'entity_a1'}), (b:Entity {name: 'entity_b1'}) "
            "CREATE (a)-[:RELATED_TO]->(b)"
        )

        return client

    async def test_detect_creates_community_nodes(self, client, populated_graph):
        """Community detection should create Community nodes in Neo4j."""
        detector = CommunityDetector(client)
        community_ids = await detector.detect(level=0)

        assert len(community_ids) >= 1

        # Verify Community nodes exist in Neo4j
        records = await client.execute(
            "MATCH (c:Community) RETURN c.id AS id, c.level AS level, "
            "c.member_count AS member_count"
        )
        assert len(records) == len(community_ids)
        for r in records:
            assert r["id"] in community_ids
            assert r["level"] == 0
            assert r["member_count"] > 0

    async def test_detect_creates_belongs_to_edges(self, client, populated_graph):
        """Each member node should have a BELONGS_TO edge to its Community."""
        detector = CommunityDetector(client)
        await detector.detect(level=0)

        # Every Entity node should belong to exactly one community
        records = await client.execute(
            "MATCH (n:Entity)-[:BELONGS_TO]->(c:Community) "
            "RETURN n.name AS name, c.id AS community_id"
        )
        entity_names = {r["name"] for r in records}
        expected_names = {
            "entity_a1", "entity_a2", "entity_a3",
            "entity_b1", "entity_b2", "entity_b3",
        }
        assert entity_names == expected_names

    async def test_member_count_matches_actual_members(self, client, populated_graph):
        """Community.member_count should match the actual number of BELONGS_TO edges."""
        detector = CommunityDetector(client)
        await detector.detect(level=0)

        records = await client.execute(
            "MATCH (c:Community) "
            "OPTIONAL MATCH (n)-[:BELONGS_TO]->(c) "
            "RETURN c.id AS id, c.member_count AS declared, count(n) AS actual"
        )
        for r in records:
            assert r["declared"] == r["actual"]

    async def test_detect_with_level(self, client, populated_graph):
        """Communities should be created with the specified level."""
        detector = CommunityDetector(client)
        community_ids = await detector.detect(level=2)

        records = await client.execute(
            "MATCH (c:Community) RETURN c.level AS level"
        )
        for r in records:
            assert r["level"] == 2

    async def test_detect_returns_empty_for_no_edges(self, client, clean_db):
        """If there are no edges, detection should return empty list."""
        # Create isolated nodes with no edges
        await client.execute_write(
            "CREATE (n:Entity {name: 'lone1', entity_type: 'concept', "
            "description: 'alone', confidence: 1.0, source: 'test'})"
        )
        await client.execute_write(
            "CREATE (n:Entity {name: 'lone2', entity_type: 'concept', "
            "description: 'alone', confidence: 1.0, source: 'test'})"
        )

        detector = CommunityDetector(client)
        community_ids = await detector.detect()

        assert community_ids == []

    async def test_detect_returns_empty_for_insufficient_nodes(self, client, clean_db):
        """If there are fewer than 2 nodes, detection should return empty list."""
        await client.execute_write(
            "CREATE (n:Entity {name: 'solo', entity_type: 'concept', "
            "description: 'only one', confidence: 1.0, source: 'test'})"
        )

        detector = CommunityDetector(client)
        community_ids = await detector.detect()

        assert community_ids == []

    async def test_detect_excludes_community_structural_edges(
        self, client, populated_graph
    ):
        """BELONGS_TO and PARENT_OF edges should not influence community detection."""
        detector = CommunityDetector(client)

        # First run creates communities
        first_ids = await detector.detect(level=0)
        assert len(first_ids) >= 1

        # Delete the communities and run again - results should be stable
        # because BELONGS_TO edges from the first run are excluded
        await client.execute_write(
            "MATCH (c:Community) DETACH DELETE c"
        )

        second_ids = await detector.detect(level=0)
        assert len(second_ids) == len(first_ids)

    async def test_detect_with_mixed_node_types(self, client, clean_db):
        """Community detection should work across different node types."""
        await client.execute_write(
            "CREATE (n:Entity {name: 'auth_module', entity_type: 'concept', "
            "description: 'auth', confidence: 1.0, source: 'test'})"
        )
        await client.execute_write(
            "CREATE (n:DocChunk {anchor: 'auth-doc', file_path: 'docs/auth.md', "
            "heading: 'Auth', content: 'Auth docs', source: 'test'})"
        )
        await client.execute_write(
            "CREATE (n:CodeSymbol {name: 'login', kind: 'function', "
            "file_path: 'src/auth.py', source: 'test'})"
        )

        # Connect them
        await client.execute_write(
            "MATCH (a:Entity {name: 'auth_module'}), (b:DocChunk {anchor: 'auth-doc'}) "
            "CREATE (a)-[:MENTIONS]->(b)"
        )
        await client.execute_write(
            "MATCH (a:DocChunk {anchor: 'auth-doc'}), (b:CodeSymbol {name: 'login'}) "
            "CREATE (a)-[:LINKS_TO_CODE]->(b)"
        )
        await client.execute_write(
            "MATCH (a:Entity {name: 'auth_module'}), (b:CodeSymbol {name: 'login'}) "
            "CREATE (a)-[:RELATED_TO]->(b)"
        )

        detector = CommunityDetector(client)
        community_ids = await detector.detect(level=0)

        # All three nodes should be in the same community since they're all connected
        assert len(community_ids) >= 1

        records = await client.execute(
            "MATCH (n)-[:BELONGS_TO]->(c:Community) RETURN count(n) AS total"
        )
        assert records[0]["total"] == 3
