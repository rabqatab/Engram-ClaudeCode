"""Tests for the EvolutionEngine."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agentic_memory.maintenance.evolution import EvolutionEngine


FAKE_EMBEDDING = [0.1] * 3072


@pytest.fixture
def mock_ops() -> AsyncMock:
    ops = AsyncMock()
    ops.client = AsyncMock()
    ops.client.execute_write = AsyncMock(return_value=[])
    return ops


@pytest.fixture
def mock_embeddings() -> MagicMock:
    svc = MagicMock()
    svc.embed_query.return_value = FAKE_EMBEDDING
    return svc


@pytest.fixture
def engine(mock_ops, mock_embeddings) -> EvolutionEngine:
    return EvolutionEngine(mock_ops, mock_embeddings)


class TestEvolveNeighbors:
    @pytest.mark.asyncio
    async def test_evolve_neighbors_updates_similar(self, engine, mock_ops):
        mock_ops.vector_search.return_value = [
            {"id": "neighbor-1", "score": 0.95, "props": {"description": "old desc"}},
        ]

        count = await engine.evolve_neighbors(
            "source-id", "Redis", "In-memory data store",
            similarity_threshold=0.8,
        )

        assert count == 1
        assert mock_ops.client.execute_write.call_count == 2  # append + re-embed

    @pytest.mark.asyncio
    async def test_evolve_neighbors_skips_self(self, engine, mock_ops):
        mock_ops.vector_search.return_value = [
            {"id": "source-id", "score": 1.0, "props": {"description": "self"}},
        ]

        count = await engine.evolve_neighbors(
            "source-id", "Redis", "In-memory data store",
            similarity_threshold=0.8,
        )

        assert count == 0

    @pytest.mark.asyncio
    async def test_evolve_neighbors_skips_below_threshold(self, engine, mock_ops):
        mock_ops.vector_search.return_value = [
            {"id": "low-score", "score": 0.5, "props": {"description": "unrelated"}},
        ]

        count = await engine.evolve_neighbors(
            "source-id", "Redis", "In-memory data store",
            similarity_threshold=0.8,
        )

        assert count == 0

    @pytest.mark.asyncio
    async def test_evolve_neighbors_respects_max(self, engine, mock_ops):
        mock_ops.vector_search.return_value = [
            {"id": f"n{i}", "score": 0.95, "props": {"description": f"desc {i}"}}
            for i in range(10)
        ]

        count = await engine.evolve_neighbors(
            "source-id", "Redis", "In-memory data store",
            max_neighbors=2, similarity_threshold=0.8,
        )

        assert count == 2

    @pytest.mark.asyncio
    async def test_evolve_neighbors_re_embeds(self, engine, mock_ops, mock_embeddings):
        mock_ops.vector_search.return_value = [
            {"id": "n1", "score": 0.95, "props": {"description": "existing"}},
        ]

        await engine.evolve_neighbors(
            "source-id", "Redis", "In-memory data store",
            similarity_threshold=0.8,
        )

        # embed_query called for: source description + re-embed of neighbor
        assert mock_embeddings.embed_query.call_count == 2

    @pytest.mark.asyncio
    async def test_evolve_neighbors_returns_count(self, engine, mock_ops):
        mock_ops.vector_search.return_value = [
            {"id": "n1", "score": 0.9, "props": {"description": "a"}},
            {"id": "n2", "score": 0.92, "props": {"description": "b"}},
        ]

        count = await engine.evolve_neighbors(
            "source-id", "Redis", "In-memory data store",
            similarity_threshold=0.85, max_neighbors=5,
        )

        assert count == 2
