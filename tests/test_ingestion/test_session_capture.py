"""Tests for SessionCapture."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from agentic_memory.ingestion.llm_extractor import ExtractedData
from agentic_memory.ingestion.session_capture import SessionCapture
from agentic_memory.models.nodes import Entity


FAKE_EMBEDDING = [0.1] * 3072


@pytest.fixture
def mock_ops() -> AsyncMock:
    ops = AsyncMock()
    ops.client = AsyncMock()
    ops.client.execute = AsyncMock(return_value=[])
    ops.upsert_node = AsyncMock(side_effect=lambda label, node: f"id-{label.lower()}")
    ops.create_edge = AsyncMock()
    return ops


@pytest.fixture
def mock_embeddings() -> MagicMock:
    svc = MagicMock()
    svc.embed.return_value = FAKE_EMBEDDING
    return svc


@pytest.fixture
def capture(mock_ops, mock_embeddings) -> SessionCapture:
    return SessionCapture(mock_ops, mock_embeddings)


class TestIngestSession:
    @pytest.mark.asyncio
    async def test_ingest_session_creates_conversation_and_turns(self, capture, mock_ops):
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
        ]
        stats = await capture.ingest_session("sess-1", messages)

        assert stats["turns_created"] == 2
        assert stats["edges_created"] == 3  # 2 PART_OF + 1 NEXT
        assert mock_ops.upsert_node.call_count == 3  # 1 conversation + 2 turns

    @pytest.mark.asyncio
    async def test_ingest_session_skips_duplicate(self, capture, mock_ops):
        mock_ops.client.execute.return_value = [{"c": {}}]
        messages = [{"role": "user", "content": "Hello"}]
        stats = await capture.ingest_session("sess-dup", messages)

        assert stats["turns_created"] == 0
        assert stats["edges_created"] == 0
        mock_ops.upsert_node.assert_not_called()

    @pytest.mark.asyncio
    async def test_ingest_session_empty_messages(self, capture, mock_ops):
        stats = await capture.ingest_session("sess-empty", [])
        assert stats["turns_created"] == 0
        mock_ops.upsert_node.assert_not_called()

    @pytest.mark.asyncio
    async def test_ingest_session_extracts_entities(self, mock_ops, mock_embeddings):
        extractor = MagicMock()
        extractor.extract.return_value = ExtractedData(
            entities=[Entity(name="Redis", entity_type="tech", description="store", confidence=0.9)],
            edges=[],
        )
        capture = SessionCapture(mock_ops, mock_embeddings, extractor=extractor)
        messages = [{"role": "user", "content": "We use Redis for caching"}]

        stats = await capture.ingest_session("sess-ext", messages)

        assert stats["entities_extracted"] == 1
        extractor.extract.assert_called_once()

    @pytest.mark.asyncio
    async def test_ingest_session_works_without_extractor(self, capture):
        messages = [{"role": "user", "content": "Simple message"}]
        stats = await capture.ingest_session("sess-no-ext", messages)

        assert stats["entities_extracted"] == 0
        assert stats["turns_created"] == 1
