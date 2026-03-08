# src/agentic_memory/ingestion/embeddings.py
from google import genai
from agentic_memory.config import settings


class EmbeddingService:
    """Generate embeddings using Gemini embedding model."""

    def __init__(self, api_key: str | None = None):
        self._client = genai.Client(api_key=api_key or settings.gemini_api_key)
        self._model = settings.gemini_embedding_model
        self._dimensions = settings.embedding_dimensions

    def embed(
        self, text: str, *, task_type: str = "RETRIEVAL_DOCUMENT"
    ) -> list[float]:
        result = self._client.models.embed_content(
            model=self._model,
            contents=[text],
            config={
                "output_dimensionality": self._dimensions,
                "task_type": task_type,
            },
        )
        return result.embeddings[0].values

    def embed_batch(
        self, texts: list[str], *, task_type: str = "RETRIEVAL_DOCUMENT"
    ) -> list[list[float]]:
        result = self._client.models.embed_content(
            model=self._model,
            contents=texts,
            config={
                "output_dimensionality": self._dimensions,
                "task_type": task_type,
            },
        )
        return [e.values for e in result.embeddings]

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query (uses RETRIEVAL_QUERY task type)."""
        return self.embed(text, task_type="RETRIEVAL_QUERY")
