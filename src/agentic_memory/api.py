# src/agentic_memory/api.py
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentic_memory.config import settings
from agentic_memory.graph.client import GraphClient
from agentic_memory.graph.schema import setup_schema
from agentic_memory.graph.operations import GraphOperations
from agentic_memory.ingestion.embeddings import EmbeddingService
from agentic_memory.ingestion.pipeline_b import PipelineB
from agentic_memory.ingestion.session_capture import SessionCapture
from agentic_memory.maintenance.consolidation import ConsolidationEngine
from agentic_memory.maintenance.edge_suggester import EdgeSuggester
from agentic_memory.maintenance.evolution import EvolutionEngine
from agentic_memory.maintenance.feedback import FeedbackRecorder, RejectionFilter
from agentic_memory.maintenance.staleness import StalenessDetector
from agentic_memory.models.nodes import Conversation, ConversationTurn, Memory
from agentic_memory.models.edges import EdgeType, GraphEdge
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
        self._evolution_engine: EvolutionEngine | None = None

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

        # Initialize evolution engine when enabled
        if settings.evolution_enabled:
            self._evolution_engine = EvolutionEngine(self._ops, self._embeddings)

    async def close(self) -> None:
        await self.graph_client.close()

    async def graph_status(self) -> dict[str, Any]:
        """Return node and edge count statistics for the knowledge graph."""
        node_records = await self.graph_client.execute(
            "MATCH (n) RETURN labels(n)[0] AS label, count(n) AS count",
        )
        edge_records = await self.graph_client.execute(
            "MATCH ()-[r]->() RETURN type(r) AS type, count(r) AS count",
        )
        nodes = {r["label"]: r["count"] for r in node_records}
        edges = {r["type"]: r["count"] for r in edge_records}
        return {
            "nodes": nodes,
            "edges": edges,
            "total_nodes": sum(nodes.values()),
            "total_edges": sum(edges.values()),
        }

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
        node_id = await self._ops.upsert_node("Memory", mem)

        if settings.evolution_enabled and self._evolution_engine:
            await self._evolution_engine.evolve_neighbors(node_id, key, content)

        return node_id

    async def ingest_conversation(
        self,
        session_id: str,
        turns: list[dict[str, str]],
        project: str | None = None,
        summary: str | None = None,
        produced_ids: dict[str, list[str]] | None = None,
        discussed_ids: dict[str, list[str]] | None = None,
    ) -> dict[str, int]:
        """Ingest a conversation into the knowledge graph.

        Creates a :class:`Conversation` node, :class:`ConversationTurn` nodes
        for each turn, and the structural edges between them (``PART_OF``,
        ``NEXT``).  Optionally links turns to knowledge nodes they produced
        (``PRODUCED``) or discussed (``DISCUSSED``).

        Parameters
        ----------
        session_id:
            Unique identifier for the conversation session.
        turns:
            List of dicts, each with ``role`` and ``content_summary`` keys.
            Turn IDs are auto-generated as ``{session_id}_turn_{index}``.
        project:
            Optional project name associated with this conversation.
        summary:
            Optional high-level summary of the conversation.
        produced_ids:
            Mapping of ``turn_id`` to lists of node element IDs for
            ``PRODUCED`` edges.
        discussed_ids:
            Mapping of ``turn_id`` to lists of node element IDs for
            ``DISCUSSED`` edges.

        Returns
        -------
        dict
            Counts: ``conversation_created``, ``turns_created``,
            ``edges_created``.
        """
        assert self._ops is not None and self._embeddings is not None, \
            "Call connect() first"

        produced_ids = produced_ids or {}
        discussed_ids = discussed_ids or {}
        edge_count = 0

        # 1. Create Conversation node
        conv_embedding = self._embeddings.embed(summary) if summary else None
        conversation = Conversation(
            session_id=session_id,
            project=project,
            summary=summary,
            embedding=conv_embedding,
        )
        conv_element_id = await self._ops.upsert_node("Conversation", conversation)

        # 2. Create ConversationTurn nodes
        turn_element_ids: list[str] = []
        for idx, turn_data in enumerate(turns):
            for required_key in ("role", "content_summary"):
                if required_key not in turn_data:
                    raise ValueError(
                        f"Turn {idx} missing required key '{required_key}'"
                    )
            turn_id = f"{session_id}_turn_{idx}"
            embedding = self._embeddings.embed(turn_data["content_summary"])
            turn = ConversationTurn(
                turn_id=turn_id,
                session_id=session_id,
                role=turn_data["role"],
                content_summary=turn_data["content_summary"],
                embedding=embedding,
            )
            turn_eid = await self._ops.upsert_node("ConversationTurn", turn)
            turn_element_ids.append(turn_eid)

            # PART_OF edge: turn -> conversation
            part_of_edge = GraphEdge(
                source_id=turn_eid,
                target_id=conv_element_id,
                edge_type=EdgeType.PART_OF,
                source="conversation_ingestion",
            )
            await self._ops.create_edge(part_of_edge)
            edge_count += 1

            # PRODUCED edges: turn -> knowledge nodes
            for target_id in produced_ids.get(turn_id, []):
                produced_edge = GraphEdge(
                    source_id=turn_eid,
                    target_id=target_id,
                    edge_type=EdgeType.PRODUCED,
                    source="conversation_ingestion",
                )
                await self._ops.create_edge(produced_edge)
                edge_count += 1

            # DISCUSSED edges: turn -> entity / code symbol nodes
            for target_id in discussed_ids.get(turn_id, []):
                discussed_edge = GraphEdge(
                    source_id=turn_eid,
                    target_id=target_id,
                    edge_type=EdgeType.DISCUSSED,
                    source="conversation_ingestion",
                )
                await self._ops.create_edge(discussed_edge)
                edge_count += 1

        # 3. NEXT edges: sequential turns
        for i in range(len(turn_element_ids) - 1):
            next_edge = GraphEdge(
                source_id=turn_element_ids[i],
                target_id=turn_element_ids[i + 1],
                edge_type=EdgeType.NEXT,
                source="conversation_ingestion",
            )
            await self._ops.create_edge(next_edge)
            edge_count += 1

        return {
            "conversation_created": 1,
            "turns_created": len(turns),
            "edges_created": edge_count,
        }

    async def ingest_session(
        self,
        session_id: str,
        messages: list[dict[str, str]],
        project: str | None = None,
    ) -> dict[str, int]:
        """Ingest a Claude Code session transcript."""
        assert self._ops is not None and self._embeddings is not None
        capture = SessionCapture(self._ops, self._embeddings)
        return await capture.ingest_session(session_id, messages, project)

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

    # ------------------------------------------------------------------
    # Maintenance methods
    # ------------------------------------------------------------------

    async def run_maintenance(
        self,
        project_root: str | None = None,
        include_staleness: bool = True,
        include_suggestions: bool = True,
        include_consolidation: bool = True,
    ) -> dict[str, Any]:
        """Run maintenance tasks on the knowledge graph.

        Parameters
        ----------
        project_root:
            Filesystem path used by the staleness detector to verify that
            source files still exist.  Required when *include_staleness* is
            True.
        include_staleness:
            Run the staleness scan (requires *project_root*).
        include_suggestions:
            Run the edge suggester and filter through the rejection filter.
        include_consolidation:
            Run the consolidation engine (duplicate merge, orphan prune).

        Returns
        -------
        dict
            Keys ``staleness_report``, ``suggestions``, and
            ``consolidation_report``.  Each is ``None`` when its
            corresponding flag is ``False``.
        """
        assert self._ops is not None, "Call connect() first"

        result: dict[str, Any] = {
            "staleness_report": None,
            "suggestions": None,
            "consolidation_report": None,
        }

        # 1. Staleness scan
        if include_staleness:
            if project_root is None:
                raise ValueError(
                    "project_root is required when include_staleness is True"
                )
            detector = StalenessDetector(self._ops, Path(project_root))
            result["staleness_report"] = await detector.scan()

        # 2. Edge suggestions (with rejection filtering)
        if include_suggestions:
            rejection_filter = RejectionFilter(self._ops)
            await rejection_filter.load()

            suggester = EdgeSuggester(self._ops)
            raw_suggestions = await suggester.suggest()

            result["suggestions"] = [
                _serialize_edge_suggestion(s)
                for s in raw_suggestions
                if not rejection_filter.would_reject(s.source_id, s.target_id)
            ]

        # 3. Consolidation
        if include_consolidation:
            engine = ConsolidationEngine(self._ops)
            result["consolidation_report"] = await engine.consolidate()

        return result

    async def review_suggestions(
        self,
        max_age_days: int = 7,
        min_edges: int = 2,
    ) -> list[dict[str, Any]]:
        """Get edge suggestions for review.

        Returns a list of suggestion dicts, each containing
        ``source_id``, ``target_id``, ``edge_type``, ``confidence``,
        and ``reason``.  Previously rejected pairs are filtered out.

        Parameters
        ----------
        max_age_days:
            Only consider nodes created in the last *N* days.
        min_edges:
            Nodes with fewer than this many edges are "lonely".
        """
        assert self._ops is not None, "Call connect() first"

        rejection_filter = RejectionFilter(self._ops)
        await rejection_filter.load()

        suggester = EdgeSuggester(self._ops)
        raw = await suggester.suggest(max_age_days=max_age_days, min_edges=min_edges)

        return [
            _serialize_edge_suggestion(s)
            for s in raw
            if not rejection_filter.would_reject(s.source_id, s.target_id)
        ]

    async def feedback(
        self,
        action: str,
        source_id: str,
        target_id: str,
        reason: str | None = None,
    ) -> str:
        """Record feedback on an edge suggestion.

        Parameters
        ----------
        action:
            Feedback action, e.g. ``"edge_accepted"`` or ``"edge_rejected"``.
        source_id:
            Element ID of the source node.
        target_id:
            Element ID of the target node.
        reason:
            Optional user-provided reason for the decision.

        Returns
        -------
        str
            The Neo4j element ID of the created Feedback node.
        """
        assert self._ops is not None, "Call connect() first"

        recorder = FeedbackRecorder(self._ops)
        return await recorder.record(action, source_id, target_id, reason)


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


def _serialize_edge_suggestion(suggestion: Any) -> dict[str, Any]:
    """Convert an EdgeSuggestion dataclass to a plain dict."""
    return {
        "source_id": suggestion.source_id,
        "target_id": suggestion.target_id,
        "edge_type": suggestion.edge_type.value,
        "confidence": suggestion.confidence,
        "reason": suggestion.reason,
        "source_label": suggestion.source_label,
        "target_label": suggestion.target_label,
    }
