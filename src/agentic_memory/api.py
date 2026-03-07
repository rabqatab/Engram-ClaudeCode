# src/agentic_memory/api.py
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from agentic_memory.config import settings
from agentic_memory.graph.client import GraphClient
from agentic_memory.graph.schema import setup_schema
from agentic_memory.graph.operations import GraphOperations
from agentic_memory.ingestion.embeddings import EmbeddingService
from agentic_memory.ingestion.pipeline_b import PipelineB
from agentic_memory.models.nodes import Memory
from agentic_memory.retrieval.classifier import QueryMode, classify_query
from agentic_memory.retrieval.global_search import CommunityResult, GlobalSearch
from agentic_memory.retrieval.hybrid_search import HybridSearch
from agentic_memory.retrieval.local_search import LocalSearch
from agentic_memory.retrieval.reranker import ScoredCandidate


@dataclass
class QueryResult:
    """Structured response from :meth:`MemoryGraph.query`.

    Attributes
    ----------
    results:
        List of result dicts, each with ``node_id``, ``score``, and
        ``properties`` keys.
    community_summaries:
        Community-level summaries (present only for GLOBAL and HYBRID
        modes).
    mode:
        The :class:`QueryMode` that was used for this query.
    """

    results: list[dict[str, Any]] = field(default_factory=list)
    community_summaries: list[dict[str, Any]] = field(default_factory=list)
    mode: str = "HYBRID"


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
        self._local_search: LocalSearch | None = None
        self._global_search: GlobalSearch | None = None
        self._hybrid_search: HybridSearch | None = None

    async def connect(self) -> None:
        await self.graph_client.connect()
        await setup_schema(self.graph_client)
        self._embeddings = EmbeddingService()
        self._ops = GraphOperations(self.graph_client)
        self._pipeline_b = PipelineB(self._ops, self._embeddings)

        # Initialize retrieval components
        self._local_search = LocalSearch(self._ops, self._embeddings)
        self._global_search = GlobalSearch(
            self._ops, self._embeddings, self.graph_client,
        )
        self._hybrid_search = HybridSearch(self._local_search, self._global_search)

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

    async def query(self, query_text: str, mode: str | None = None) -> QueryResult:
        """Query the knowledge graph using tri-mode retrieval.

        Parameters
        ----------
        query_text:
            Natural-language query string.
        mode:
            Explicit retrieval mode (``"LOCAL"``, ``"GLOBAL"``, or
            ``"HYBRID"``).  When ``None``, the query classifier
            determines the mode automatically.

        Returns
        -------
        QueryResult
            Structured result containing results, optional community
            summaries, and the mode that was used.
        """
        assert self._local_search is not None, "Call connect() first"
        assert self._global_search is not None, "Call connect() first"
        assert self._hybrid_search is not None, "Call connect() first"

        # Determine retrieval mode
        if mode is not None:
            query_mode = QueryMode(mode.upper())
        else:
            query_mode = classify_query(query_text)

        # Route to the appropriate search
        if query_mode == QueryMode.LOCAL:
            local_results = await self._local_search.search(query_text)
            return QueryResult(
                results=_serialize_scored_candidates(local_results),
                community_summaries=[],
                mode=query_mode.value,
            )

        if query_mode == QueryMode.GLOBAL:
            global_results = await self._global_search.search(query_text)
            return QueryResult(
                results=[],
                community_summaries=_serialize_community_results(global_results),
                mode=query_mode.value,
            )

        # HYBRID (default)
        hybrid_result = await self._hybrid_search.search(query_text)
        return QueryResult(
            results=_serialize_scored_candidates(hybrid_result.results),
            community_summaries=_serialize_community_results(
                hybrid_result.community_summaries,
            ),
            mode=query_mode.value,
        )


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def _serialize_scored_candidates(
    candidates: list[ScoredCandidate],
) -> list[dict[str, Any]]:
    """Convert a list of ScoredCandidate dataclasses to plain dicts."""
    return [
        {
            "node_id": c.node_id,
            "score": c.score,
            "properties": c.properties,
        }
        for c in candidates
    ]


def _serialize_community_results(
    results: list[CommunityResult],
) -> list[dict[str, Any]]:
    """Convert a list of CommunityResult dataclasses to plain dicts."""
    return [
        {
            "community_id": cr.community_id,
            "summary": cr.summary,
            "score": cr.score,
            "key_members": cr.key_members,
        }
        for cr in results
    ]
