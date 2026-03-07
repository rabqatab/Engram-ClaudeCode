# tests/test_ingestion/test_embeddings.py
import pytest
from unittest.mock import patch, MagicMock
from agentic_memory.ingestion.embeddings import EmbeddingService


class TestEmbeddingService:
    @pytest.fixture
    def mock_genai(self):
        with patch("agentic_memory.ingestion.embeddings.genai") as mock:
            mock_client = MagicMock()
            mock.Client.return_value = mock_client

            mock_result = MagicMock()
            mock_embedding = MagicMock()
            mock_embedding.values = [0.1] * 3072
            mock_result.embeddings = [mock_embedding]
            mock_client.models.embed_content.return_value = mock_result

            yield mock_client

    def test_embed_single_text(self, mock_genai):
        service = EmbeddingService(api_key="test-key")
        result = service.embed("Hello world")
        assert len(result) == 3072
        assert all(isinstance(v, float) for v in result)

    def test_embed_batch(self, mock_genai):
        mock_result = MagicMock()
        mock_e1 = MagicMock()
        mock_e1.values = [0.1] * 3072
        mock_e2 = MagicMock()
        mock_e2.values = [0.2] * 3072
        mock_result.embeddings = [mock_e1, mock_e2]
        mock_genai.models.embed_content.return_value = mock_result

        service = EmbeddingService(api_key="test-key")
        results = service.embed_batch(["Hello", "World"])
        assert len(results) == 2
        assert len(results[0]) == 3072
