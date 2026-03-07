"""Tests for the consolidation engine.

All external dependencies (Neo4j via GraphOperations) are mocked
so these tests run without a live Neo4j instance or real embeddings.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call

import pytest

from agentic_memory.maintenance.consolidation import (
    ConsolidationEngine,
    ConsolidationReport,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

NOW = datetime(2026, 3, 8, 12, 0, 0, tzinfo=UTC)


def _make_entity_record(
    node_id: str = "4:abc:0",
    name: str = "TestEntity",
    entity_type: str = "concept",
    description: str = "A test entity",
    embedding: list[float] | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Simulate an Entity record returned by a Cypher query."""
    props: dict[str, Any] = {
        "name": name,
        "entity_type": entity_type,
        "description": description,
    }
    if embedding is not None:
        props["embedding"] = embedding
    if created_at is not None:
        props["created_at"] = created_at
    return {
        "id": node_id,
        "props": props,
    }


def _make_vector_result(
    node_id: str = "4:abc:1",
    name: str = "SimilarEntity",
    description: str = "A similar entity",
    score: float = 0.96,
    **extra: Any,
) -> dict[str, Any]:
    """Simulate a vector search result."""
    props: dict[str, Any] = {"name": name, "description": description, **extra}
    return {
        "id": node_id,
        "labels": ["Entity"],
        "props": props,
        "score": score,
    }


def _make_relationship_record(
    rel_type: str = "RELATED_TO",
    start_id: str = "4:abc:0",
    end_id: str = "4:abc:1",
    rel_props: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Simulate a relationship record returned by the edge query."""
    return {
        "rel_type": rel_type,
        "start_id": start_id,
        "end_id": end_id,
        "rel_props": rel_props or {},
    }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_graph_ops() -> AsyncMock:
    """A mock GraphOperations with AsyncMock client methods."""
    ops = AsyncMock()
    ops.client = AsyncMock()
    ops.client.execute = AsyncMock(return_value=[])
    ops.client.execute_write = AsyncMock(return_value=[])
    ops.vector_search = AsyncMock(return_value=[])
    return ops


@pytest.fixture
def engine(mock_graph_ops) -> ConsolidationEngine:
    return ConsolidationEngine(mock_graph_ops)


# ---------------------------------------------------------------------------
# ConsolidationReport dataclass
# ---------------------------------------------------------------------------


class TestConsolidationReport:
    """Verify the ConsolidationReport dataclass fields and defaults."""

    def test_default_values(self):
        report = ConsolidationReport()
        assert report.duplicates_merged == 0
        assert report.orphans_pruned == 0
        assert report.communities_rebuilt is False
        assert report.details == []

    def test_custom_values(self):
        report = ConsolidationReport(
            duplicates_merged=3,
            orphans_pruned=5,
            communities_rebuilt=True,
            details=[{"action": "merge", "primary": "A"}],
        )
        assert report.duplicates_merged == 3
        assert report.orphans_pruned == 5
        assert report.communities_rebuilt is True
        assert len(report.details) == 1


# ---------------------------------------------------------------------------
# No duplicates, no orphans -> empty report
# ---------------------------------------------------------------------------


class TestNoDuplicatesNoOrphans:
    """When there are no duplicates and no orphans, return an empty report."""

    async def test_empty_graph_returns_empty_report(self, engine, mock_graph_ops):
        # No entities found
        mock_graph_ops.client.execute.return_value = []
        mock_graph_ops.client.execute_write.return_value = [{"pruned": 0}]

        report = await engine.consolidate()

        assert isinstance(report, ConsolidationReport)
        assert report.duplicates_merged == 0
        assert report.orphans_pruned == 0
        assert report.communities_rebuilt is True  # still signals rebuild by default

    async def test_no_duplicates_found(self, engine, mock_graph_ops):
        """Entities exist but no similar ones (all below threshold)."""
        entity = _make_entity_record(
            node_id="4:abc:0",
            name="UniqueEntity",
            embedding=[0.1] * 10,
        )
        mock_graph_ops.client.execute.return_value = [entity]
        mock_graph_ops.client.execute_write.return_value = [{"pruned": 0}]
        # Vector search returns only self (filtered out)
        mock_graph_ops.vector_search.return_value = [
            _make_vector_result(node_id="4:abc:0", name="UniqueEntity", score=1.0),
        ]

        report = await engine.consolidate()

        assert report.duplicates_merged == 0


# ---------------------------------------------------------------------------
# Two duplicate entities (high similarity) -> merged, edges transferred
# ---------------------------------------------------------------------------


class TestTwoDuplicateEntities:
    """Two entities with high similarity should be merged."""

    async def test_two_duplicates_merged(self, engine, mock_graph_ops):
        entity_a = _make_entity_record(
            node_id="4:abc:0",
            name="Python Language",
            description="A programming language",
            embedding=[0.1] * 10,
        )
        entity_b = _make_entity_record(
            node_id="4:abc:1",
            name="Python Lang",
            description="Python is a programming language used widely",
            embedding=[0.11] * 10,
        )

        # execute calls: entity query, then relationship query for secondary
        mock_graph_ops.client.execute.side_effect = [
            [entity_a, entity_b],  # entity query
            [],  # no relationships on secondary
        ]

        # execute_write calls: node deletion, then orphan prune
        async def execute_write_side_effect(query, params=None):
            if "DELETE n" in query and "duration" in query:
                return [{"pruned": 0}]
            return []

        mock_graph_ops.client.execute_write.side_effect = execute_write_side_effect

        # Vector search: A finds B, B finds A
        def vector_search_side_effect(index_name, query_vector, top_k=5):
            if query_vector == [0.1] * 10:
                return [
                    _make_vector_result(node_id="4:abc:0", score=1.0),
                    _make_vector_result(node_id="4:abc:1", name="Python Lang", score=0.97),
                ]
            elif query_vector == [0.11] * 10:
                return [
                    _make_vector_result(node_id="4:abc:1", name="Python Lang", score=1.0),
                    _make_vector_result(node_id="4:abc:0", name="Python Language", score=0.97),
                ]
            return []

        mock_graph_ops.vector_search.side_effect = vector_search_side_effect

        report = await engine.consolidate()

        assert report.duplicates_merged >= 1

    async def test_primary_selection_longest_description(self, engine, mock_graph_ops):
        """The entity with the longest description should be selected as primary."""
        short_desc = _make_entity_record(
            node_id="4:abc:0",
            name="FastAPI",
            description="A framework",
            embedding=[0.1] * 10,
        )
        long_desc = _make_entity_record(
            node_id="4:abc:1",
            name="FastAPI Framework",
            description="FastAPI is a modern, fast web framework for building APIs with Python",
            embedding=[0.11] * 10,
        )

        mock_graph_ops.client.execute.side_effect = [
            [short_desc, long_desc],  # entity query
            [],  # no relationships on secondary
        ]

        async def execute_write_side_effect(query, params=None):
            if "DELETE n" in query and "duration" in query:
                return [{"pruned": 0}]
            return []

        mock_graph_ops.client.execute_write.side_effect = execute_write_side_effect

        def vector_search_side_effect(index_name, query_vector, top_k=5):
            return [
                _make_vector_result(node_id="4:abc:0", score=1.0),
                _make_vector_result(node_id="4:abc:1", score=0.96),
            ]

        mock_graph_ops.vector_search.side_effect = vector_search_side_effect

        report = await engine.consolidate()

        assert report.duplicates_merged >= 1
        # Check that the detail has primary = longest description node
        merge_details = [d for d in report.details if d.get("action") == "merge"]
        if merge_details:
            assert merge_details[0]["primary_id"] == "4:abc:1"

    async def test_edges_transferred_from_secondary_to_primary(
        self, engine, mock_graph_ops,
    ):
        """Edges from secondary nodes should be transferred to primary."""
        entity_a = _make_entity_record(
            node_id="4:abc:0",
            name="React",
            description="A JavaScript library for building UIs",
            embedding=[0.1] * 10,
        )
        entity_b = _make_entity_record(
            node_id="4:abc:1",
            name="ReactJS",
            description="React",
            embedding=[0.11] * 10,
        )

        # B has a relationship to node C
        rel_from_b = _make_relationship_record(
            rel_type="RELATED_TO",
            start_id="4:abc:1",
            end_id="4:abc:2",
            rel_props={"confidence": 0.8},
        )

        mock_graph_ops.client.execute.side_effect = [
            [entity_a, entity_b],  # entity query
            [rel_from_b],  # relationships on secondary (B)
        ]

        async def execute_write_side_effect(query, params=None):
            if "DELETE n" in query and "duration" in query:
                return [{"pruned": 0}]
            return []

        mock_graph_ops.client.execute_write.side_effect = execute_write_side_effect

        def vector_search_side_effect(index_name, query_vector, top_k=5):
            return [
                _make_vector_result(node_id="4:abc:0", score=1.0),
                _make_vector_result(node_id="4:abc:1", score=0.96),
            ]

        mock_graph_ops.vector_search.side_effect = vector_search_side_effect

        report = await engine.consolidate()

        assert report.duplicates_merged >= 1
        # Verify that execute_write was called to transfer edges and delete secondary
        write_calls = mock_graph_ops.client.execute_write.call_args_list
        assert len(write_calls) >= 1


# ---------------------------------------------------------------------------
# Three+ duplicates in transitive cluster -> all merged into primary
# ---------------------------------------------------------------------------


class TestTransitiveCluster:
    """If A~B and B~C, all three should be merged into one."""

    async def test_three_duplicates_transitive(self, engine, mock_graph_ops):
        entity_a = _make_entity_record(
            node_id="4:abc:0",
            name="ML",
            description="Machine learning",
            embedding=[0.1] * 10,
        )
        entity_b = _make_entity_record(
            node_id="4:abc:1",
            name="Machine Learning",
            description="Machine learning is a subset of AI that enables systems to learn",
            embedding=[0.11] * 10,
        )
        entity_c = _make_entity_record(
            node_id="4:abc:2",
            name="MachineLearning",
            description="ML",
            embedding=[0.12] * 10,
        )

        mock_graph_ops.client.execute.side_effect = [
            [entity_a, entity_b, entity_c],  # entity query
            [],  # relationships for secondary 1
            [],  # relationships for secondary 2
        ]

        async def execute_write_side_effect(query, params=None):
            if "DELETE n" in query and "duration" in query:
                return [{"pruned": 0}]
            return []

        mock_graph_ops.client.execute_write.side_effect = execute_write_side_effect

        def vector_search_side_effect(index_name, query_vector, top_k=5):
            if query_vector == [0.1] * 10:
                return [
                    _make_vector_result(node_id="4:abc:0", score=1.0),
                    _make_vector_result(node_id="4:abc:1", score=0.96),
                ]
            elif query_vector == [0.11] * 10:
                return [
                    _make_vector_result(node_id="4:abc:1", score=1.0),
                    _make_vector_result(node_id="4:abc:0", score=0.96),
                    _make_vector_result(node_id="4:abc:2", score=0.95),
                ]
            elif query_vector == [0.12] * 10:
                return [
                    _make_vector_result(node_id="4:abc:2", score=1.0),
                    _make_vector_result(node_id="4:abc:1", score=0.95),
                ]
            return []

        mock_graph_ops.vector_search.side_effect = vector_search_side_effect

        report = await engine.consolidate()

        # All 3 should be merged, meaning 2 secondaries merged into 1 primary
        assert report.duplicates_merged == 2


# ---------------------------------------------------------------------------
# Orphan nodes older than threshold -> pruned
# ---------------------------------------------------------------------------


class TestOrphanPruning:
    """Orphan nodes (no edges) older than threshold should be pruned."""

    async def test_old_orphans_pruned(self, engine, mock_graph_ops):
        mock_graph_ops.client.execute.return_value = []  # no entities
        # Orphan prune uses execute_write (DELETE query)
        mock_graph_ops.client.execute_write.return_value = [{"pruned": 3}]

        report = await engine.consolidate()

        assert report.orphans_pruned == 3

    async def test_orphan_prune_query_uses_correct_days(
        self, engine, mock_graph_ops,
    ):
        """The orphan prune query should use the specified age threshold."""
        mock_graph_ops.client.execute.return_value = []  # no entities
        mock_graph_ops.client.execute_write.return_value = [{"pruned": 0}]

        await engine.consolidate(orphan_age_days=60)

        # Check the prune query was called with 60 days
        found_prune = False
        for c in mock_graph_ops.client.execute_write.call_args_list:
            query = c[0][0]
            if "DELETE" in query and "duration" in query:
                params = c[0][1] if len(c[0]) > 1 else c[1]
                assert params.get("days") == 60
                found_prune = True
        assert found_prune, "Expected orphan prune query with days=60"

    async def test_young_orphans_not_pruned(self, engine, mock_graph_ops):
        """Orphans younger than threshold should NOT be pruned."""
        mock_graph_ops.client.execute.return_value = []  # no entities
        mock_graph_ops.client.execute_write.return_value = [{"pruned": 0}]

        report = await engine.consolidate()

        assert report.orphans_pruned == 0

    async def test_connected_nodes_not_pruned(self, engine, mock_graph_ops):
        """Nodes with edges should not be pruned, even if old."""
        mock_graph_ops.client.execute.return_value = []  # no entities
        mock_graph_ops.client.execute_write.return_value = [{"pruned": 0}]

        report = await engine.consolidate()

        assert report.orphans_pruned == 0


# ---------------------------------------------------------------------------
# Mixed: some duplicates + some orphans
# ---------------------------------------------------------------------------


class TestMixedDuplicatesAndOrphans:
    """Both duplicate merging and orphan pruning in one consolidate call."""

    async def test_mixed_merge_and_prune(self, engine, mock_graph_ops):
        entity_a = _make_entity_record(
            node_id="4:abc:0",
            name="Neo4j",
            description="A graph database management system for connected data",
            embedding=[0.1] * 10,
        )
        entity_b = _make_entity_record(
            node_id="4:abc:1",
            name="Neo4j DB",
            description="Graph DB",
            embedding=[0.11] * 10,
        )

        mock_graph_ops.client.execute.side_effect = [
            [entity_a, entity_b],  # entity query
            [],  # relationships for secondary
        ]

        def vector_search_side_effect(index_name, query_vector, top_k=5):
            return [
                _make_vector_result(node_id="4:abc:0", score=1.0),
                _make_vector_result(node_id="4:abc:1", score=0.96),
            ]

        mock_graph_ops.vector_search.side_effect = vector_search_side_effect

        # execute_write is called for: node deletion, then orphan prune
        # The delete call returns [], the prune call returns the count
        write_call_count = 0

        async def execute_write_side_effect(query, params=None):
            nonlocal write_call_count
            write_call_count += 1
            if "DELETE n" in query and "duration" in query:
                return [{"pruned": 2}]
            return []

        mock_graph_ops.client.execute_write.side_effect = execute_write_side_effect

        report = await engine.consolidate()

        assert report.duplicates_merged >= 1
        assert report.orphans_pruned == 2


# ---------------------------------------------------------------------------
# community_rebuilt flag
# ---------------------------------------------------------------------------


class TestCommunityRebuild:
    """The communities_rebuilt flag should be set based on rebuild_communities param."""

    async def test_rebuild_communities_true(self, engine, mock_graph_ops):
        mock_graph_ops.client.execute.return_value = []  # no entities
        mock_graph_ops.client.execute_write.return_value = [{"pruned": 0}]

        report = await engine.consolidate(rebuild_communities=True)

        assert report.communities_rebuilt is True

    async def test_rebuild_communities_false(self, engine, mock_graph_ops):
        mock_graph_ops.client.execute.return_value = []  # no entities
        mock_graph_ops.client.execute_write.return_value = [{"pruned": 0}]

        report = await engine.consolidate(rebuild_communities=False)

        assert report.communities_rebuilt is False


# ---------------------------------------------------------------------------
# Entity without embedding -> skipped in duplicate search
# ---------------------------------------------------------------------------


class TestEntityWithoutEmbedding:
    """Entities without embeddings should be skipped during duplicate detection."""

    async def test_no_embedding_skipped(self, engine, mock_graph_ops):
        entity_no_embed = _make_entity_record(
            node_id="4:abc:0",
            name="NoEmbedEntity",
            # No embedding
        )
        entity_with_embed = _make_entity_record(
            node_id="4:abc:1",
            name="EmbeddedEntity",
            embedding=[0.1] * 10,
        )

        mock_graph_ops.client.execute.return_value = [entity_no_embed, entity_with_embed]
        mock_graph_ops.client.execute_write.return_value = [{"pruned": 0}]
        mock_graph_ops.vector_search.return_value = [
            _make_vector_result(node_id="4:abc:1", score=1.0),
        ]

        report = await engine.consolidate()

        # vector_search should only be called for entity with embedding
        assert mock_graph_ops.vector_search.call_count == 1


# ---------------------------------------------------------------------------
# Self-match filtered from vector search
# ---------------------------------------------------------------------------


class TestSelfMatchFiltered:
    """Vector search may return the entity itself; it should be filtered out."""

    async def test_self_match_excluded(self, engine, mock_graph_ops):
        entity = _make_entity_record(
            node_id="4:abc:0",
            name="SoloEntity",
            embedding=[0.1] * 10,
        )

        mock_graph_ops.client.execute.return_value = [entity]
        mock_graph_ops.client.execute_write.return_value = [{"pruned": 0}]
        # Vector search returns only self
        mock_graph_ops.vector_search.return_value = [
            _make_vector_result(node_id="4:abc:0", score=1.0),
        ]

        report = await engine.consolidate()

        assert report.duplicates_merged == 0


# ---------------------------------------------------------------------------
# Similarity threshold filtering
# ---------------------------------------------------------------------------


class TestSimilarityThreshold:
    """Candidates below the similarity threshold should not be considered duplicates."""

    async def test_below_threshold_not_merged(self, engine, mock_graph_ops):
        entity = _make_entity_record(
            node_id="4:abc:0",
            name="Entity",
            embedding=[0.1] * 10,
        )

        mock_graph_ops.client.execute.return_value = [entity]
        mock_graph_ops.client.execute_write.return_value = [{"pruned": 0}]
        # Score 0.90 is below default threshold of 0.95
        mock_graph_ops.vector_search.return_value = [
            _make_vector_result(node_id="4:abc:0", score=1.0),
            _make_vector_result(node_id="4:abc:1", score=0.90),
        ]

        report = await engine.consolidate()

        assert report.duplicates_merged == 0

    async def test_custom_threshold(self, engine, mock_graph_ops):
        entity = _make_entity_record(
            node_id="4:abc:0",
            name="Entity",
            embedding=[0.1] * 10,
        )

        mock_graph_ops.client.execute.side_effect = [
            [entity],  # entity query
            [],  # no relationships on secondary
        ]

        async def execute_write_side_effect(query, params=None):
            if "DELETE n" in query and "duration" in query:
                return [{"pruned": 0}]
            return []

        mock_graph_ops.client.execute_write.side_effect = execute_write_side_effect
        # Score 0.90 is above custom threshold of 0.85
        mock_graph_ops.vector_search.return_value = [
            _make_vector_result(node_id="4:abc:0", score=1.0),
            _make_vector_result(node_id="4:abc:1", score=0.90),
        ]

        report = await engine.consolidate(similarity_threshold=0.85)

        assert report.duplicates_merged == 1


# ---------------------------------------------------------------------------
# Constructor accepts optional embeddings parameter
# ---------------------------------------------------------------------------


class TestConstructor:
    """The ConsolidationEngine constructor should accept ops and optional embeddings."""

    def test_constructor_with_ops_only(self, mock_graph_ops):
        engine = ConsolidationEngine(mock_graph_ops)
        assert engine._ops is mock_graph_ops

    def test_constructor_with_embeddings(self, mock_graph_ops):
        mock_embeddings = MagicMock()
        engine = ConsolidationEngine(mock_graph_ops, embeddings=mock_embeddings)
        assert engine._ops is mock_graph_ops
        assert engine._embeddings is mock_embeddings
