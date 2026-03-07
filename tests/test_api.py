# tests/test_api.py
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
from agentic_memory.api import MemoryGraph


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "sample_structured_doc.md"


class TestMemoryGraphAPI:
    @pytest.fixture
    async def memory(self, neo4j_uri, neo4j_credentials, clean_db):
        with patch("agentic_memory.api.EmbeddingService") as mock_embed:
            mock_instance = MagicMock()
            mock_instance.embed.return_value = [0.1] * 3072
            mock_instance.embed_batch.return_value = [[0.1] * 3072]
            mock_embed.return_value = mock_instance

            mg = MemoryGraph(
                neo4j_uri=neo4j_uri,
                neo4j_user=neo4j_credentials["user"],
                neo4j_password=neo4j_credentials["password"],
            )
            await mg.connect()
            yield mg
            await mg.close()

    async def test_ingest_document(self, memory):
        stats = await memory.ingest_document(str(FIXTURE_PATH))
        assert stats["doc_chunks_created"] > 0

    async def test_remember_and_recall(self, memory):
        await memory.remember("User prefers bun", key="pkg_manager", scope="global")
        records = await memory.graph_client.execute(
            "MATCH (m:Memory {key: $key}) RETURN m",
            {"key": "pkg_manager"},
        )
        assert len(records) == 1
