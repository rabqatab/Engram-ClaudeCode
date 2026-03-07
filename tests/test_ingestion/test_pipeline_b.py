# tests/test_ingestion/test_pipeline_b.py
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch
from agentic_memory.ingestion.pipeline_b import PipelineB
from agentic_memory.graph.client import GraphClient
from agentic_memory.graph.schema import setup_schema
from agentic_memory.graph.operations import GraphOperations


FIXTURE_PATH = Path(__file__).parent.parent / "fixtures" / "sample_structured_doc.md"


class TestPipelineB:
    @pytest.fixture
    async def pipeline(self, neo4j_uri, neo4j_credentials, clean_db):
        client = GraphClient(
            uri=neo4j_uri,
            user=neo4j_credentials["user"],
            password=neo4j_credentials["password"],
        )
        await client.connect()
        await setup_schema(client)
        ops = GraphOperations(client)

        with patch("agentic_memory.ingestion.pipeline_b.EmbeddingService") as mock_embed:
            mock_instance = MagicMock()
            mock_instance.embed.return_value = [0.1] * 3072
            mock_instance.embed_batch.return_value = [[0.1] * 3072, [0.2] * 3072]
            mock_embed.return_value = mock_instance

            pipeline = PipelineB(ops)
            yield pipeline

        await client.close()

    async def test_ingest_structured_doc(self, pipeline):
        stats = await pipeline.ingest_document(FIXTURE_PATH)
        assert stats["doc_chunks_created"] == 2
        assert stats["code_symbols_created"] >= 2
        assert stats["edges_created"] >= 2

    async def test_ingest_is_idempotent(self, pipeline):
        await pipeline.ingest_document(FIXTURE_PATH)
        stats = await pipeline.ingest_document(FIXTURE_PATH)
        assert stats["doc_chunks_created"] == 2
