"""Tests for Pipeline A — LLM-Only Ingestion."""

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agentic_memory.ingestion.llm_extractor import ExtractedData
from agentic_memory.ingestion.pipeline_a import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    PipelineA,
    chunk_text,
    resolve_entities,
)
from agentic_memory.models.edges import EdgeType, GraphEdge
from agentic_memory.models.nodes import Entity


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_entity(name: str, entity_type: str = "concept", description: str = "", confidence: float = 1.0, source: str = "llm_extractor") -> Entity:
    return Entity(name=name, entity_type=entity_type, description=description, confidence=confidence, source=source)


def _make_edge(source_id: str, target_id: str, relation: str = "related_to", confidence: float = 1.0) -> GraphEdge:
    return GraphEdge(
        source_id=source_id,
        target_id=target_id,
        edge_type=EdgeType.RELATED_TO,
        confidence=confidence,
        source="llm_extractor",
        relation=relation,
    )


# ---------------------------------------------------------------------------
# Tests for chunk_text
# ---------------------------------------------------------------------------

class TestChunkText:
    def test_empty_text_returns_empty(self):
        assert chunk_text("") == []
        assert chunk_text("   ") == []
        assert chunk_text(None) == []  # type: ignore[arg-type]

    def test_short_text_single_chunk(self):
        text = "Hello world"
        chunks = chunk_text(text, chunk_size=100, overlap=20)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_exact_chunk_size(self):
        text = "a" * 100
        chunks = chunk_text(text, chunk_size=100, overlap=20)
        # stride=80, so after [0:100] start becomes 80, which is < 100 => second chunk [80:100]
        assert len(chunks) == 2
        assert chunks[0] == text
        assert chunks[1] == "a" * 20

    def test_overlap_produces_correct_chunks(self):
        text = "a" * 180
        chunks = chunk_text(text, chunk_size=100, overlap=20)
        # stride=80: [0:100], [80:180], [160:260->180]
        assert len(chunks) == 3
        assert len(chunks[0]) == 100
        assert len(chunks[1]) == 100
        assert len(chunks[2]) == 20  # trailing overlap portion
        # Verify overlap: last 20 chars of chunk 0 == first 20 chars of chunk 1
        assert chunks[0][-20:] == chunks[1][:20]

    def test_default_parameters(self):
        text = "x" * 2000
        chunks = chunk_text(text)
        # Default: 1000 size, 200 overlap -> stride = 800
        # Chunks: [0:1000], [800:1800], [1600:2600 -> 2000]
        assert len(chunks) == 3
        assert len(chunks[0]) == DEFAULT_CHUNK_SIZE
        assert len(chunks[1]) == DEFAULT_CHUNK_SIZE
        assert len(chunks[2]) == 400  # remaining chars

    def test_many_chunks(self):
        text = "y" * 5000
        chunks = chunk_text(text, chunk_size=1000, overlap=200)
        # stride=800: starts at 0, 800, 1600, 2400, 3200, 4000, 4800 => 7 chunks
        assert len(chunks) == 7
        # All except the last should be full size
        for c in chunks[:-1]:
            assert len(c) == 1000
        # Last chunk is the remainder: 5000 - 4800 = 200
        assert len(chunks[-1]) == 200

    def test_zero_overlap(self):
        text = "z" * 300
        chunks = chunk_text(text, chunk_size=100, overlap=0)
        assert len(chunks) == 3
        assert chunks[0] == "z" * 100
        assert chunks[1] == "z" * 100
        assert chunks[2] == "z" * 100

    def test_overlap_equals_chunk_size_raises(self):
        with pytest.raises(ValueError, match="overlap.*must be less than chunk_size"):
            chunk_text("hello world", chunk_size=10, overlap=10)

    def test_overlap_exceeds_chunk_size_raises(self):
        with pytest.raises(ValueError, match="overlap.*must be less than chunk_size"):
            chunk_text("hello world", chunk_size=10, overlap=15)


# ---------------------------------------------------------------------------
# Tests for resolve_entities
# ---------------------------------------------------------------------------

class TestResolveEntities:
    def test_no_duplicates_unchanged(self):
        entities = [
            _make_entity("Python", "technology", "A programming language"),
            _make_entity("FastAPI", "technology", "Web framework"),
        ]
        resolved = resolve_entities(entities)
        assert len(resolved) == 2

    def test_case_insensitive_dedup(self):
        entities = [
            _make_entity("Python", "technology", "A language", 0.9),
            _make_entity("python", "technology", "A scripting language", 0.8),
            _make_entity("PYTHON", "technology", "An interpreted language", 0.95),
        ]
        resolved = resolve_entities(entities)
        assert len(resolved) == 1
        # First-seen name preserved
        assert resolved[0].name == "Python"

    def test_descriptions_merged(self):
        entities = [
            _make_entity("Redis", "technology", "In-memory store"),
            _make_entity("redis", "technology", "Cache system"),
        ]
        resolved = resolve_entities(entities)
        assert len(resolved) == 1
        assert "In-memory store" in resolved[0].description
        assert "Cache system" in resolved[0].description

    def test_duplicate_description_not_repeated(self):
        entities = [
            _make_entity("Redis", "technology", "Cache"),
            _make_entity("redis", "technology", "Cache"),
        ]
        resolved = resolve_entities(entities)
        assert len(resolved) == 1
        # Should not repeat the same description
        assert resolved[0].description == "Cache"

    def test_highest_confidence_kept(self):
        entities = [
            _make_entity("Neo4j", "technology", "Graph DB", 0.7),
            _make_entity("neo4j", "technology", "Database", 0.95),
        ]
        resolved = resolve_entities(entities)
        assert len(resolved) == 1
        assert resolved[0].confidence == 0.95

    def test_first_entity_type_preserved(self):
        entities = [
            _make_entity("OAuth", "concept", "Auth protocol"),
            _make_entity("oauth", "technology", "Security standard"),
        ]
        resolved = resolve_entities(entities)
        assert len(resolved) == 1
        assert resolved[0].entity_type == "concept"

    def test_source_tagged_pipeline_a(self):
        entities = [
            _make_entity("Test", "concept", "A test", source="llm_extractor"),
        ]
        resolved = resolve_entities(entities)
        assert resolved[0].source == "pipeline_a"

    def test_empty_input(self):
        assert resolve_entities([]) == []

    def test_mixed_duplicates_and_unique(self):
        entities = [
            _make_entity("A", "concept", "desc A1", 0.8),
            _make_entity("B", "technology", "desc B"),
            _make_entity("a", "concept", "desc A2", 0.9),
        ]
        resolved = resolve_entities(entities)
        assert len(resolved) == 2
        names = {e.name for e in resolved}
        assert "A" in names
        assert "B" in names


# ---------------------------------------------------------------------------
# Tests for PipelineA
# ---------------------------------------------------------------------------

class TestPipelineA:
    @pytest.fixture
    def mock_ops(self):
        """Mock GraphOperations with async methods."""
        ops = MagicMock()
        # Return sequential element IDs for upserted nodes
        call_count = {"n": 0}

        async def mock_upsert(label, node):
            call_count["n"] += 1
            return f"elem-{call_count['n']}"

        ops.upsert_node = AsyncMock(side_effect=mock_upsert)
        ops.create_edge = AsyncMock()
        return ops

    @pytest.fixture
    def mock_extractor(self):
        """Mock LLMExtractor that returns predictable entities and edges."""
        extractor = MagicMock()
        extractor.extract.return_value = ExtractedData(
            entities=[
                _make_entity("FastAPI", "technology", "Web framework", 0.9),
                _make_entity("OAuth2", "concept", "Auth protocol", 0.85),
            ],
            edges=[
                _make_edge("FastAPI", "OAuth2", "implements", 0.9),
            ],
        )
        extractor.extract_with_cache.return_value = ExtractedData(
            entities=[
                _make_entity("FastAPI", "technology", "Web framework", 0.9),
                _make_entity("OAuth2", "concept", "Auth protocol", 0.85),
            ],
            edges=[
                _make_edge("FastAPI", "OAuth2", "implements", 0.9),
            ],
        )
        extractor.create_document_cache.return_value = "cachedContents/test-123"
        extractor.delete_cache.return_value = None
        return extractor

    @pytest.fixture
    def mock_embedding_service(self):
        """Mock EmbeddingService."""
        svc = MagicMock()
        svc.embed.return_value = [0.1] * 3072
        svc.embed_batch.return_value = [[0.1] * 3072, [0.2] * 3072]
        return svc

    @pytest.fixture
    def mock_community_detector(self):
        """Mock CommunityDetector."""
        detector = MagicMock()
        detector.detect = AsyncMock(return_value=["comm-1", "comm-2"])
        return detector

    @pytest.fixture
    def mock_community_summarizer(self):
        """Mock CommunitySummarizer."""
        summarizer = MagicMock()
        summarizer.summarize_all = AsyncMock(return_value=2)
        return summarizer

    @pytest.fixture
    def pipeline(
        self,
        mock_ops,
        mock_extractor,
        mock_embedding_service,
        mock_community_detector,
        mock_community_summarizer,
    ):
        """A fully mocked PipelineA instance."""
        return PipelineA(
            ops=mock_ops,
            extractor=mock_extractor,
            embedding_service=mock_embedding_service,
            community_detector=mock_community_detector,
            community_summarizer=mock_community_summarizer,
            chunk_size=100,
            chunk_overlap=20,
        )

    async def test_ingest_text_returns_stats(self, pipeline):
        stats = await pipeline.ingest_text("Some text about FastAPI and OAuth2.")
        assert isinstance(stats, dict)
        assert "chunks" in stats
        assert "entities_extracted" in stats
        assert "entities_resolved" in stats
        assert "edges_created" in stats
        assert "entities_embedded" in stats
        assert "communities_detected" in stats
        assert "communities_summarized" in stats

    async def test_ingest_text_chunks_correctly(self, pipeline):
        # 100 char chunk size, 20 overlap -> 150 chars => 2 chunks
        text = "a" * 150
        stats = await pipeline.ingest_text(text)
        assert stats["chunks"] == 2
        # Multi-chunk uses cached extraction
        assert pipeline.extractor.extract_with_cache.call_count == 2

    async def test_ingest_text_empty_returns_zeros(self, pipeline):
        stats = await pipeline.ingest_text("")
        assert stats["chunks"] == 0
        assert stats["entities_extracted"] == 0
        assert stats["entities_resolved"] == 0
        assert stats["edges_created"] == 0
        pipeline.extractor.extract.assert_not_called()

    async def test_entities_are_upserted_to_neo4j(self, pipeline):
        await pipeline.ingest_text("Some text about FastAPI and OAuth2.")
        # 2 unique entities, single upsert per entity (with embedding)
        assert pipeline.ops.upsert_node.call_count == 2
        # Verify all upsert calls use "Entity" label
        for call in pipeline.ops.upsert_node.call_args_list:
            assert call.args[0] == "Entity"

    async def test_edges_are_created_in_neo4j(self, pipeline):
        await pipeline.ingest_text("Some text about FastAPI and OAuth2.")
        assert pipeline.ops.create_edge.call_count == 1
        edge_arg = pipeline.ops.create_edge.call_args.args[0]
        assert isinstance(edge_arg, GraphEdge)
        assert edge_arg.source == "pipeline_a"

    async def test_entities_tagged_pipeline_a(self, pipeline):
        await pipeline.ingest_text("text")
        first_call = pipeline.ops.upsert_node.call_args_list[0]
        entity = first_call.args[1]
        assert entity.source == "pipeline_a"

    async def test_edges_tagged_pipeline_a(self, pipeline):
        await pipeline.ingest_text("text")
        edge_arg = pipeline.ops.create_edge.call_args.args[0]
        assert edge_arg.source == "pipeline_a"

    async def test_embeddings_generated(self, pipeline):
        await pipeline.ingest_text("text")
        pipeline.embeddings.embed_batch.assert_called_once()
        texts_arg = pipeline.embeddings.embed_batch.call_args.args[0]
        assert len(texts_arg) == 2  # 2 resolved entities

    async def test_community_detection_runs(self, pipeline):
        stats = await pipeline.ingest_text("text")
        pipeline.community_detector.detect.assert_called_once_with(level=0)
        assert stats["communities_detected"] == 2

    async def test_community_summarization_runs(self, pipeline):
        stats = await pipeline.ingest_text("text")
        pipeline.community_summarizer.summarize_all.assert_called_once()
        assert stats["communities_summarized"] == 2

    async def test_no_community_detector_skips_detection(self, mock_ops, mock_extractor, mock_embedding_service):
        pipeline = PipelineA(
            ops=mock_ops,
            extractor=mock_extractor,
            embedding_service=mock_embedding_service,
            community_detector=None,
            community_summarizer=None,
            chunk_size=100,
            chunk_overlap=20,
        )
        stats = await pipeline.ingest_text("text")
        assert stats["communities_detected"] == 0
        assert stats["communities_summarized"] == 0

    async def test_entity_resolution_deduplicates(self, pipeline):
        """When multiple chunks extract the same entity, it should be deduplicated."""
        # Make extractor return the same entity for each chunk (via cached path)
        pipeline.extractor.extract_with_cache.return_value = ExtractedData(
            entities=[_make_entity("Python", "technology", "A language", 0.9)],
            edges=[],
        )
        # Adjust embed_batch to handle single entity
        pipeline.embeddings.embed_batch.return_value = [[0.1] * 3072]

        text = "a" * 150  # 2 chunks
        stats = await pipeline.ingest_text(text)
        assert stats["entities_extracted"] == 2  # 2 raw extractions
        assert stats["entities_resolved"] == 1  # deduplicated to 1

    async def test_edge_with_missing_entity_skipped(self, pipeline):
        """Edges referencing entities not in the resolved set should be skipped."""
        pipeline.extractor.extract.return_value = ExtractedData(
            entities=[_make_entity("A", "concept", "Entity A")],
            edges=[_make_edge("A", "UnknownEntity", "uses")],
        )
        pipeline.embeddings.embed_batch.return_value = [[0.1] * 3072]

        stats = await pipeline.ingest_text("text")
        assert stats["edges_created"] == 0

    async def test_ingest_file(self, pipeline, tmp_path):
        """ingest_file should read the file and delegate to ingest_text."""
        test_file = tmp_path / "test_doc.txt"
        test_file.write_text("FastAPI uses OAuth2 for authentication.", encoding="utf-8")

        stats = await pipeline.ingest_file(test_file)
        assert stats["chunks"] >= 1
        assert stats["entities_extracted"] >= 1

    async def test_ingest_file_with_string_path(self, pipeline, tmp_path):
        """ingest_file should accept string paths as well."""
        test_file = tmp_path / "test.txt"
        test_file.write_text("Some content.", encoding="utf-8")

        stats = await pipeline.ingest_file(str(test_file))
        assert isinstance(stats, dict)
        assert "chunks" in stats

    async def test_large_text_multiple_chunks(self, pipeline):
        """Verify correct chunking and extraction for larger texts."""
        # 500 chars -> with chunk_size=100, overlap=20, stride=80
        # starts at 0, 80, 160, 240, 320, 400, 480 => 7 chunks
        text = "word " * 100  # 500 chars
        stats = await pipeline.ingest_text(text)
        assert stats["chunks"] == 7

    async def test_entity_resolution_merges_descriptions_from_chunks(self, pipeline):
        """Entities from different chunks with different descriptions get merged."""
        call_count = {"n": 0}

        def mock_extract(text, cache_name):
            call_count["n"] += 1
            if call_count["n"] == 1:
                return ExtractedData(
                    entities=[_make_entity("Redis", "technology", "In-memory cache", 0.8)],
                    edges=[],
                )
            else:
                return ExtractedData(
                    entities=[_make_entity("redis", "technology", "Key-value store", 0.95)],
                    edges=[],
                )

        pipeline.extractor.extract_with_cache.side_effect = mock_extract
        pipeline.embeddings.embed_batch.return_value = [[0.1] * 3072]

        text = "a" * 150  # 2 chunks with chunk_size=100, overlap=20
        stats = await pipeline.ingest_text(text)

        assert stats["entities_resolved"] == 1

        # The upserted entity should have merged description and max confidence
        first_upsert = pipeline.ops.upsert_node.call_args_list[0]
        entity = first_upsert.args[1]
        assert entity.name == "Redis"
        assert "In-memory cache" in entity.description
        assert "Key-value store" in entity.description
        assert entity.confidence == 0.95

    async def test_embedding_text_format(self, pipeline):
        """Embedding text should include name, type, and description."""
        await pipeline.ingest_text("text")
        texts = pipeline.embeddings.embed_batch.call_args.args[0]
        # Should be "Name (type): description"
        assert "FastAPI (technology): Web framework" in texts
        assert "OAuth2 (concept): Auth protocol" in texts

    async def test_upsert_with_embedding(self, pipeline):
        """Entities should be upserted with embedding vectors in a single pass."""
        await pipeline.ingest_text("text")

        upsert_calls = pipeline.ops.upsert_node.call_args_list
        # Single upsert per entity (with embedding included)
        assert len(upsert_calls) == 2
        # Both calls should have embeddings
        for call in upsert_calls:
            entity = call.args[1]
            assert entity.embedding is not None
            assert len(entity.embedding) == 3072

    async def test_stats_counts_are_accurate(self, pipeline):
        """All stats counters should reflect actual operations performed."""
        pipeline.extractor.extract.return_value = ExtractedData(
            entities=[
                _make_entity("A", "concept", "Desc A", 0.9),
                _make_entity("B", "concept", "Desc B", 0.8),
                _make_entity("C", "concept", "Desc C", 0.7),
            ],
            edges=[
                _make_edge("A", "B", "uses"),
                _make_edge("B", "C", "uses"),
            ],
        )
        pipeline.embeddings.embed_batch.return_value = [[0.1] * 3072] * 3

        stats = await pipeline.ingest_text("short text")

        assert stats["chunks"] == 1
        assert stats["entities_extracted"] == 3
        assert stats["entities_resolved"] == 3
        assert stats["edges_created"] == 2
        assert stats["entities_embedded"] == 3
        assert stats["communities_detected"] == 2
        assert stats["communities_summarized"] == 2

    async def test_extractor_returns_empty(self, pipeline):
        """Pipeline should handle extractor returning no results gracefully."""
        pipeline.extractor.extract.return_value = ExtractedData()

        stats = await pipeline.ingest_text("some text")
        assert stats["chunks"] == 1
        assert stats["entities_extracted"] == 0
        assert stats["entities_resolved"] == 0
        assert stats["edges_created"] == 0
        assert stats["entities_embedded"] == 0

    async def test_multiple_edges_between_same_entities(self, pipeline):
        """Multiple edges between the same pair of entities should all be created."""
        pipeline.extractor.extract.return_value = ExtractedData(
            entities=[
                _make_entity("A", "concept", "Entity A"),
                _make_entity("B", "concept", "Entity B"),
            ],
            edges=[
                _make_edge("A", "B", "uses"),
                _make_edge("A", "B", "depends_on"),
            ],
        )

        stats = await pipeline.ingest_text("text")
        assert stats["edges_created"] == 2

    async def test_ingest_text_uses_cache_for_multi_chunk(self, pipeline):
        """Multi-chunk documents should use caching for extraction."""
        text = "a" * 150  # 2 chunks with chunk_size=100, overlap=20
        await pipeline.ingest_text(text)

        pipeline.extractor.create_document_cache.assert_called_once_with(text)
        assert pipeline.extractor.extract_with_cache.call_count == 2
        pipeline.extractor.extract.assert_not_called()
        pipeline.extractor.delete_cache.assert_called_once_with(
            "cachedContents/test-123",
        )

    async def test_ingest_text_skips_cache_for_single_chunk(self, pipeline):
        """Single-chunk documents should not attempt caching."""
        text = "short text"  # 1 chunk
        await pipeline.ingest_text(text)

        pipeline.extractor.create_document_cache.assert_not_called()
        pipeline.extractor.extract.assert_called_once()
        pipeline.extractor.extract_with_cache.assert_not_called()

    async def test_ingest_text_falls_back_when_cache_creation_fails(self, pipeline):
        """When cache creation returns None, uncached extract() should be used."""
        pipeline.extractor.create_document_cache.return_value = None
        text = "a" * 150  # 2 chunks
        await pipeline.ingest_text(text)

        pipeline.extractor.create_document_cache.assert_called_once()
        assert pipeline.extractor.extract.call_count == 2
        pipeline.extractor.extract_with_cache.assert_not_called()
        pipeline.extractor.delete_cache.assert_not_called()


# ---------------------------------------------------------------------------
# Memory evolution integration
# ---------------------------------------------------------------------------


class TestEvolutionIntegration:
    """Tests for evolution engine integration in PipelineA."""

    @pytest.fixture
    def pipeline_with_evolution(self):
        ops = AsyncMock()
        ops.upsert_node = AsyncMock(side_effect=lambda label, entity: f"id-{entity.name.lower()}")

        extractor = MagicMock()
        extractor.extract.return_value = ExtractedData(
            entities=[_make_entity("Redis", description="In-memory store")],
            edges=[],
        )
        extractor.create_document_cache.return_value = None

        embeddings = MagicMock()
        embeddings.embed_batch.return_value = [[0.1] * 3072]

        evolution_engine = AsyncMock()
        evolution_engine.evolve_neighbors = AsyncMock(return_value=2)

        return PipelineA(
            ops=ops, extractor=extractor,
            embedding_service=embeddings,
            chunk_size=100, chunk_overlap=10,
            evolution_engine=evolution_engine,
        )

    @pytest.mark.asyncio
    async def test_ingest_text_evolves_when_enabled(self, pipeline_with_evolution):
        with patch("agentic_memory.ingestion.pipeline_a.settings") as ms:
            ms.evolution_enabled = True
            stats = await pipeline_with_evolution.ingest_text("Some text about Redis")

        assert stats.get("neighbors_evolved", 0) == 2
        pipeline_with_evolution.evolution_engine.evolve_neighbors.assert_called_once()

    @pytest.mark.asyncio
    async def test_ingest_text_skips_evolution_when_disabled(self, pipeline_with_evolution):
        with patch("agentic_memory.ingestion.pipeline_a.settings") as ms:
            ms.evolution_enabled = False
            stats = await pipeline_with_evolution.ingest_text("Some text about Redis")

        assert stats.get("neighbors_evolved", 0) == 0
        pipeline_with_evolution.evolution_engine.evolve_neighbors.assert_not_called()

    @pytest.mark.asyncio
    async def test_ingest_text_works_without_evolution_engine(self):
        ops = AsyncMock()
        ops.upsert_node = AsyncMock(return_value="id-1")

        extractor = MagicMock()
        extractor.extract.return_value = ExtractedData(
            entities=[_make_entity("Test")], edges=[],
        )
        extractor.create_document_cache.return_value = None

        embeddings = MagicMock()
        embeddings.embed_batch.return_value = [[0.1] * 3072]

        pipeline = PipelineA(
            ops=ops, extractor=extractor,
            embedding_service=embeddings,
            chunk_size=100, chunk_overlap=10,
            evolution_engine=None,
        )
        stats = await pipeline.ingest_text("text")
        assert "chunks" in stats
