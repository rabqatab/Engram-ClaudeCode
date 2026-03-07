# src/agentic_memory/api.py
from pathlib import Path
from agentic_memory.config import settings
from agentic_memory.graph.client import GraphClient
from agentic_memory.graph.schema import setup_schema
from agentic_memory.graph.operations import GraphOperations
from agentic_memory.ingestion.embeddings import EmbeddingService
from agentic_memory.ingestion.pipeline_b import PipelineB
from agentic_memory.models.nodes import Memory


class MemoryGraph:
    """Public API for the agentic memory system."""

    def __init__(
        self,
        neo4j_uri: str | None = None,
        neo4j_user: str | None = None,
        neo4j_password: str | None = None,
    ):
        self.graph_client = GraphClient(
            uri=neo4j_uri or settings.neo4j_uri,
            user=neo4j_user or settings.neo4j_user,
            password=neo4j_password or settings.neo4j_password,
        )
        self._ops: GraphOperations | None = None
        self._embeddings: EmbeddingService | None = None
        self._pipeline_b: PipelineB | None = None

    async def connect(self) -> None:
        await self.graph_client.connect()
        await setup_schema(self.graph_client)
        self._embeddings = EmbeddingService()
        self._ops = GraphOperations(self.graph_client)
        self._pipeline_b = PipelineB(self._ops, self._embeddings)

    async def close(self) -> None:
        await self.graph_client.close()

    async def ingest_document(self, filepath: str) -> dict[str, int]:
        assert self._pipeline_b is not None, "Call connect() first"
        return await self._pipeline_b.ingest_document(Path(filepath))

    async def remember(
        self,
        content: str,
        key: str,
        scope: str = "project",
        project: str | None = None,
    ) -> str:
        assert self._ops is not None and self._embeddings is not None
        embedding = self._embeddings.embed(content)
        mem = Memory(
            key=key,
            content=content,
            scope=scope,
            project=project,
            embedding=embedding,
        )
        return await self._ops.upsert_node("Memory", mem)

    async def query(self, query_text: str, mode: str | None = None) -> list[dict]:
        """Query the knowledge graph. (Phase 2 -- placeholder)"""
        return []
