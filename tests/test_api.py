# tests/test_api.py
import pytest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from agentic_memory.api import MemoryGraph, QueryResult
from agentic_memory.retrieval.classifier import QueryMode
from agentic_memory.retrieval.global_search import CommunityResult
from agentic_memory.retrieval.hybrid_search import HybridResult
from agentic_memory.retrieval.reranker import ScoredCandidate


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "sample_structured_doc.md"


class TestMemoryGraphAPI:
    @pytest.fixture
    async def memory(self, neo4j_uri, neo4j_credentials, clean_db):
        with patch("agentic_memory.api.EmbeddingService") as mock_embed:
            mock_instance = MagicMock()
            mock_instance.embed.return_value = [0.1] * 3072
            mock_instance.embed_query.return_value = [0.1] * 3072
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


# ---------------------------------------------------------------------------
# Query method tests (unit tests with mocked search components)
# ---------------------------------------------------------------------------


FAKE_EMBEDDING = [0.1] * 3072


def _make_scored_candidate(
    node_id: str = "n1",
    score: float = 0.85,
    properties: dict | None = None,
) -> ScoredCandidate:
    return ScoredCandidate(
        node_id=node_id,
        score=score,
        properties=properties or {"content": f"content of {node_id}"},
    )


def _make_community_result(
    community_id: str = "c1",
    summary: str = "Community about authentication",
    score: float = 0.9,
) -> CommunityResult:
    return CommunityResult(
        community_id=community_id,
        summary=summary,
        score=score,
        key_members=[{"name": "AuthService", "labels": ["Entity"], "properties": {}}],
    )


class TestQueryMethod:
    """Tests for MemoryGraph.query() wiring to retrieval components."""

    @pytest.fixture
    async def memory_with_mocks(self, neo4j_uri, neo4j_credentials, clean_db):
        """Create a MemoryGraph with mocked search components."""
        with patch("agentic_memory.api.EmbeddingService") as mock_embed:
            mock_instance = MagicMock()
            mock_instance.embed.return_value = FAKE_EMBEDDING
            mock_instance.embed_query.return_value = FAKE_EMBEDDING
            mock_instance.embed_batch.return_value = [FAKE_EMBEDDING]
            mock_embed.return_value = mock_instance

            mg = MemoryGraph(
                neo4j_uri=neo4j_uri,
                neo4j_user=neo4j_credentials["user"],
                neo4j_password=neo4j_credentials["password"],
            )
            await mg.connect()

            # Replace search components with mocks
            mg._local_search = AsyncMock()
            mg._local_search.search = AsyncMock(
                return_value=[
                    _make_scored_candidate("local1", 0.9),
                    _make_scored_candidate("local2", 0.7),
                ],
            )

            mg._global_search = AsyncMock()
            mg._global_search.search = AsyncMock(
                return_value=[
                    _make_community_result("c1", "Auth overview", 0.85),
                ],
            )

            mg._hybrid_search = AsyncMock()
            mg._hybrid_search.search = AsyncMock(
                return_value=HybridResult(
                    results=[
                        _make_scored_candidate("hybrid1", 0.88),
                        _make_scored_candidate("hybrid2", 0.72),
                    ],
                    community_summaries=[
                        _make_community_result("c1", "Auth overview", 0.85),
                    ],
                    total_tokens=150,
                ),
            )

            yield mg
            await mg.close()

    # -----------------------------------------------------------------------
    # Explicit mode tests
    # -----------------------------------------------------------------------

    async def test_query_local_mode(self, memory_with_mocks):
        """Explicit mode='LOCAL' routes to LocalSearch."""
        result = await memory_with_mocks.query("refresh_token()", mode="LOCAL")

        assert isinstance(result, QueryResult)
        assert result.mode == "LOCAL"
        assert len(result.results) == 2
        assert result.results[0]["node_id"] == "local1"
        assert result.results[0]["score"] == 0.9
        assert "properties" in result.results[0]
        assert result.community_summaries == []
        memory_with_mocks._local_search.search.assert_awaited_once_with(
            "refresh_token()",
        )

    async def test_query_global_mode(self, memory_with_mocks):
        """Explicit mode='GLOBAL' routes to GlobalSearch."""
        result = await memory_with_mocks.query(
            "summarize the architecture", mode="GLOBAL",
        )

        assert isinstance(result, QueryResult)
        assert result.mode == "GLOBAL"
        assert result.results == []
        assert len(result.community_summaries) == 1
        assert result.community_summaries[0]["community_id"] == "c1"
        assert result.community_summaries[0]["summary"] == "Auth overview"
        assert result.community_summaries[0]["score"] == 0.85
        assert "key_members" in result.community_summaries[0]
        memory_with_mocks._global_search.search.assert_awaited_once_with(
            "summarize the architecture",
        )

    async def test_query_hybrid_mode(self, memory_with_mocks):
        """Explicit mode='HYBRID' routes to HybridSearch."""
        result = await memory_with_mocks.query("token refresh", mode="HYBRID")

        assert isinstance(result, QueryResult)
        assert result.mode == "HYBRID"
        assert len(result.results) == 2
        assert result.results[0]["node_id"] == "hybrid1"
        assert len(result.community_summaries) == 1
        memory_with_mocks._hybrid_search.search.assert_awaited_once_with(
            "token refresh",
        )

    async def test_query_mode_case_insensitive(self, memory_with_mocks):
        """Mode string is case-insensitive."""
        result = await memory_with_mocks.query("test", mode="local")
        assert result.mode == "LOCAL"
        memory_with_mocks._local_search.search.assert_awaited_once()

    # -----------------------------------------------------------------------
    # Auto-classification tests
    # -----------------------------------------------------------------------

    async def test_query_auto_classifies_local(self, memory_with_mocks):
        """Query with code symbols auto-classifies to LOCAL."""
        # "refresh_token()" contains a function call pattern -> LOCAL
        result = await memory_with_mocks.query("refresh_token()")

        assert result.mode == "LOCAL"
        memory_with_mocks._local_search.search.assert_awaited_once()

    async def test_query_auto_classifies_global(self, memory_with_mocks):
        """Query asking for overview auto-classifies to GLOBAL."""
        # "summarize the architecture" matches broad phrases -> GLOBAL
        result = await memory_with_mocks.query("summarize the architecture")

        assert result.mode == "GLOBAL"
        memory_with_mocks._global_search.search.assert_awaited_once()

    async def test_query_auto_classifies_hybrid(self, memory_with_mocks):
        """Ambiguous query auto-classifies to HYBRID."""
        # "how does it work" is neither code-specific nor broad-enough -> HYBRID
        result = await memory_with_mocks.query("what about errors")

        assert result.mode == "HYBRID"
        memory_with_mocks._hybrid_search.search.assert_awaited_once()

    # -----------------------------------------------------------------------
    # Structured result tests
    # -----------------------------------------------------------------------

    async def test_query_returns_query_result(self, memory_with_mocks):
        """query() returns a QueryResult dataclass."""
        result = await memory_with_mocks.query("test query", mode="LOCAL")
        assert isinstance(result, QueryResult)
        assert hasattr(result, "results")
        assert hasattr(result, "community_summaries")
        assert hasattr(result, "mode")

    async def test_local_results_serialized_as_dicts(self, memory_with_mocks):
        """LOCAL results are serialized to dicts with expected keys."""
        result = await memory_with_mocks.query("refresh_token()", mode="LOCAL")

        for item in result.results:
            assert isinstance(item, dict)
            assert "node_id" in item
            assert "score" in item
            assert "properties" in item
            assert isinstance(item["node_id"], str)
            assert isinstance(item["score"], float)
            assert isinstance(item["properties"], dict)

    async def test_global_results_serialized_as_dicts(self, memory_with_mocks):
        """GLOBAL community_summaries are serialized to dicts with expected keys."""
        result = await memory_with_mocks.query(
            "give me an overview", mode="GLOBAL",
        )

        for item in result.community_summaries:
            assert isinstance(item, dict)
            assert "community_id" in item
            assert "summary" in item
            assert "score" in item
            assert "key_members" in item

    async def test_hybrid_results_contain_both(self, memory_with_mocks):
        """HYBRID results contain both results and community_summaries."""
        result = await memory_with_mocks.query("token refresh", mode="HYBRID")

        assert len(result.results) > 0
        assert len(result.community_summaries) > 0

    # -----------------------------------------------------------------------
    # Edge cases
    # -----------------------------------------------------------------------

    async def test_query_before_connect_raises(self):
        """Calling query() before connect() raises AssertionError."""
        mg = MemoryGraph()
        with pytest.raises(AssertionError, match="Call connect\\(\\) first"):
            await mg.query("test")

    async def test_query_invalid_mode_raises(self, memory_with_mocks):
        """Passing an invalid mode string raises ValueError."""
        with pytest.raises(ValueError):
            await memory_with_mocks.query("test", mode="INVALID")

    async def test_query_empty_local_results(self, memory_with_mocks):
        """Query returning empty local results produces empty results list."""
        memory_with_mocks._local_search.search = AsyncMock(return_value=[])
        result = await memory_with_mocks.query("nothing here", mode="LOCAL")

        assert result.results == []
        assert result.mode == "LOCAL"

    async def test_query_empty_global_results(self, memory_with_mocks):
        """Query returning empty global results produces empty community_summaries."""
        memory_with_mocks._global_search.search = AsyncMock(return_value=[])
        result = await memory_with_mocks.query("nothing here", mode="GLOBAL")

        assert result.community_summaries == []
        assert result.mode == "GLOBAL"


# ---------------------------------------------------------------------------
# Maintenance method tests (unit tests with fully mocked components)
# ---------------------------------------------------------------------------


class TestMaintenanceMethods:
    """Tests for MemoryGraph maintenance wiring: run_maintenance,
    review_suggestions, and feedback."""

    @pytest.fixture
    def memory_graph(self):
        """Create a MemoryGraph with mocked _ops (simulates post-connect state)."""
        with patch("agentic_memory.api.EmbeddingService"):
            mg = MemoryGraph()
            mg._ops = MagicMock()  # simulate connect() having been called
            mg._embeddings = MagicMock()
            return mg

    # -----------------------------------------------------------------------
    # run_maintenance() tests
    # -----------------------------------------------------------------------

    async def test_run_maintenance_all_enabled(self, memory_graph):
        """run_maintenance() with all flags enabled returns all three reports."""
        from agentic_memory.maintenance.edge_suggester import EdgeSuggestion
        from agentic_memory.models.edges import EdgeType

        fake_staleness_report = MagicMock()
        fake_staleness_report.total_scanned = 5
        fake_suggestion = EdgeSuggestion(
            source_id="s1", target_id="t1", edge_type=EdgeType.RELATED_TO,
            confidence=0.9, reason="related", source_label="A", target_label="B",
        )
        fake_consolidation_report = MagicMock()
        fake_consolidation_report.duplicates_merged = 2

        with (
            patch(
                "agentic_memory.api.StalenessDetector"
            ) as mock_sd_cls,
            patch(
                "agentic_memory.api.EdgeSuggester"
            ) as mock_es_cls,
            patch(
                "agentic_memory.api.RejectionFilter"
            ) as mock_rf_cls,
            patch(
                "agentic_memory.api.ConsolidationEngine"
            ) as mock_ce_cls,
        ):
            # StalenessDetector mock
            mock_sd = AsyncMock()
            mock_sd.scan.return_value = fake_staleness_report
            mock_sd_cls.return_value = mock_sd

            # EdgeSuggester mock
            mock_es = AsyncMock()
            mock_es.suggest.return_value = [fake_suggestion]
            mock_es_cls.return_value = mock_es

            # RejectionFilter mock (would_reject is sync, load is async)
            mock_rf = MagicMock()
            mock_rf.load = AsyncMock()
            mock_rf.would_reject.return_value = False
            mock_rf_cls.return_value = mock_rf

            # ConsolidationEngine mock
            mock_ce = AsyncMock()
            mock_ce.consolidate.return_value = fake_consolidation_report
            mock_ce_cls.return_value = mock_ce

            result = await memory_graph.run_maintenance(
                project_root="/tmp/project",
            )

            assert result["staleness_report"] is fake_staleness_report
            assert len(result["suggestions"]) == 1
            assert isinstance(result["suggestions"][0], dict)
            assert result["suggestions"][0]["source_id"] == "s1"
            assert result["consolidation_report"] is fake_consolidation_report

            mock_sd_cls.assert_called_once()
            mock_es_cls.assert_called_once()
            mock_ce_cls.assert_called_once()

    async def test_run_maintenance_staleness_disabled(self, memory_graph):
        """run_maintenance() with include_staleness=False skips staleness."""
        with (
            patch(
                "agentic_memory.api.StalenessDetector"
            ) as mock_sd_cls,
            patch(
                "agentic_memory.api.EdgeSuggester"
            ) as mock_es_cls,
            patch(
                "agentic_memory.api.RejectionFilter"
            ) as mock_rf_cls,
            patch(
                "agentic_memory.api.ConsolidationEngine"
            ) as mock_ce_cls,
        ):
            mock_es = AsyncMock()
            mock_es.suggest.return_value = []
            mock_es_cls.return_value = mock_es

            mock_rf = AsyncMock()
            mock_rf.load = AsyncMock()
            mock_rf_cls.return_value = mock_rf

            mock_ce = AsyncMock()
            mock_ce.consolidate.return_value = MagicMock()
            mock_ce_cls.return_value = mock_ce

            result = await memory_graph.run_maintenance(
                include_staleness=False,
            )

            assert result["staleness_report"] is None
            mock_sd_cls.assert_not_called()

    async def test_run_maintenance_suggestions_disabled(self, memory_graph):
        """run_maintenance() with include_suggestions=False skips edge suggestions."""
        with (
            patch(
                "agentic_memory.api.StalenessDetector"
            ) as mock_sd_cls,
            patch(
                "agentic_memory.api.EdgeSuggester"
            ) as mock_es_cls,
            patch(
                "agentic_memory.api.RejectionFilter"
            ) as mock_rf_cls,
            patch(
                "agentic_memory.api.ConsolidationEngine"
            ) as mock_ce_cls,
        ):
            mock_sd = AsyncMock()
            mock_sd.scan.return_value = MagicMock()
            mock_sd_cls.return_value = mock_sd

            mock_ce = AsyncMock()
            mock_ce.consolidate.return_value = MagicMock()
            mock_ce_cls.return_value = mock_ce

            result = await memory_graph.run_maintenance(
                project_root="/tmp/project",
                include_suggestions=False,
            )

            assert result["suggestions"] is None
            mock_es_cls.assert_not_called()
            mock_rf_cls.assert_not_called()

    async def test_run_maintenance_consolidation_disabled(self, memory_graph):
        """run_maintenance() with include_consolidation=False skips consolidation."""
        with (
            patch(
                "agentic_memory.api.StalenessDetector"
            ) as mock_sd_cls,
            patch(
                "agentic_memory.api.EdgeSuggester"
            ) as mock_es_cls,
            patch(
                "agentic_memory.api.RejectionFilter"
            ) as mock_rf_cls,
            patch(
                "agentic_memory.api.ConsolidationEngine"
            ) as mock_ce_cls,
        ):
            mock_sd = AsyncMock()
            mock_sd.scan.return_value = MagicMock()
            mock_sd_cls.return_value = mock_sd

            mock_es = AsyncMock()
            mock_es.suggest.return_value = []
            mock_es_cls.return_value = mock_es

            mock_rf = AsyncMock()
            mock_rf.load = AsyncMock()
            mock_rf_cls.return_value = mock_rf

            result = await memory_graph.run_maintenance(
                project_root="/tmp/project",
                include_consolidation=False,
            )

            assert result["consolidation_report"] is None
            mock_ce_cls.assert_not_called()

    async def test_run_maintenance_filters_rejected_suggestions(self, memory_graph):
        """run_maintenance() filters out previously rejected edge suggestions."""
        from agentic_memory.maintenance.edge_suggester import EdgeSuggestion
        from agentic_memory.models.edges import EdgeType

        suggestion_keep = EdgeSuggestion(
            source_id="s1", target_id="t1", edge_type=EdgeType.RELATED_TO,
            confidence=0.9, reason="related", source_label="A", target_label="B",
        )
        suggestion_reject = EdgeSuggestion(
            source_id="s2", target_id="t2", edge_type=EdgeType.RELATED_TO,
            confidence=0.8, reason="also related", source_label="C", target_label="D",
        )

        with (
            patch(
                "agentic_memory.api.StalenessDetector"
            ) as mock_sd_cls,
            patch(
                "agentic_memory.api.EdgeSuggester"
            ) as mock_es_cls,
            patch(
                "agentic_memory.api.RejectionFilter"
            ) as mock_rf_cls,
            patch(
                "agentic_memory.api.ConsolidationEngine"
            ) as mock_ce_cls,
        ):
            mock_sd = AsyncMock()
            mock_sd.scan.return_value = MagicMock()
            mock_sd_cls.return_value = mock_sd

            mock_es = AsyncMock()
            mock_es.suggest.return_value = [suggestion_keep, suggestion_reject]
            mock_es_cls.return_value = mock_es

            mock_rf = MagicMock()
            mock_rf.load = AsyncMock()
            # Reject the second suggestion
            mock_rf.would_reject.side_effect = lambda s, t: (s == "s2" and t == "t2")
            mock_rf_cls.return_value = mock_rf

            mock_ce = AsyncMock()
            mock_ce.consolidate.return_value = MagicMock()
            mock_ce_cls.return_value = mock_ce

            result = await memory_graph.run_maintenance(
                project_root="/tmp/project",
            )

            assert len(result["suggestions"]) == 1
            assert isinstance(result["suggestions"][0], dict)
            assert result["suggestions"][0]["source_id"] == "s1"

    async def test_run_maintenance_staleness_requires_project_root(self, memory_graph):
        """run_maintenance() raises ValueError if staleness enabled but no project_root."""
        with pytest.raises(ValueError, match="project_root is required"):
            await memory_graph.run_maintenance(include_staleness=True)

    async def test_run_maintenance_before_connect(self):
        """run_maintenance() before connect() raises AssertionError."""
        mg = MemoryGraph()
        with pytest.raises(AssertionError, match="Call connect\\(\\) first"):
            await mg.run_maintenance()

    # -----------------------------------------------------------------------
    # review_suggestions() tests
    # -----------------------------------------------------------------------

    async def test_review_suggestions_returns_dicts(self, memory_graph):
        """review_suggestions() returns serialized dicts."""
        from agentic_memory.maintenance.edge_suggester import EdgeSuggestion
        from agentic_memory.models.edges import EdgeType

        suggestion = EdgeSuggestion(
            source_id="s1", target_id="t1", edge_type=EdgeType.RELATED_TO,
            confidence=0.9, reason="related", source_label="A", target_label="B",
        )

        with (
            patch("agentic_memory.api.EdgeSuggester") as mock_es_cls,
            patch("agentic_memory.api.RejectionFilter") as mock_rf_cls,
        ):
            mock_es = AsyncMock()
            mock_es.suggest.return_value = [suggestion]
            mock_es_cls.return_value = mock_es

            mock_rf = MagicMock()
            mock_rf.load = AsyncMock()
            mock_rf.would_reject.return_value = False
            mock_rf_cls.return_value = mock_rf

            result = await memory_graph.review_suggestions()

            assert len(result) == 1
            assert isinstance(result[0], dict)
            assert result[0]["source_id"] == "s1"
            assert result[0]["target_id"] == "t1"
            assert result[0]["edge_type"] == "RELATED_TO"
            assert result[0]["confidence"] == 0.9
            assert result[0]["reason"] == "related"

    async def test_review_suggestions_filters_rejected(self, memory_graph):
        """review_suggestions() filters out rejected pairs."""
        from agentic_memory.maintenance.edge_suggester import EdgeSuggestion
        from agentic_memory.models.edges import EdgeType

        s1 = EdgeSuggestion(
            source_id="s1", target_id="t1", edge_type=EdgeType.RELATED_TO,
            confidence=0.9, reason="good", source_label="A", target_label="B",
        )
        s2 = EdgeSuggestion(
            source_id="s2", target_id="t2", edge_type=EdgeType.RELATED_TO,
            confidence=0.8, reason="bad", source_label="C", target_label="D",
        )

        with (
            patch("agentic_memory.api.EdgeSuggester") as mock_es_cls,
            patch("agentic_memory.api.RejectionFilter") as mock_rf_cls,
        ):
            mock_es = AsyncMock()
            mock_es.suggest.return_value = [s1, s2]
            mock_es_cls.return_value = mock_es

            mock_rf = MagicMock()
            mock_rf.load = AsyncMock()
            mock_rf.would_reject.side_effect = lambda s, t: (s == "s2" and t == "t2")
            mock_rf_cls.return_value = mock_rf

            result = await memory_graph.review_suggestions()

            assert len(result) == 1
            assert result[0]["source_id"] == "s1"

    async def test_review_suggestions_passes_params(self, memory_graph):
        """review_suggestions() passes max_age_days and min_edges to EdgeSuggester."""
        with (
            patch("agentic_memory.api.EdgeSuggester") as mock_es_cls,
            patch("agentic_memory.api.RejectionFilter") as mock_rf_cls,
        ):
            mock_es = AsyncMock()
            mock_es.suggest.return_value = []
            mock_es_cls.return_value = mock_es

            mock_rf = MagicMock()
            mock_rf.load = AsyncMock()
            mock_rf_cls.return_value = mock_rf

            await memory_graph.review_suggestions(max_age_days=14, min_edges=3)

            mock_es.suggest.assert_awaited_once_with(
                max_age_days=14, min_edges=3,
            )

    async def test_review_suggestions_before_connect(self):
        """review_suggestions() before connect() raises AssertionError."""
        mg = MemoryGraph()
        with pytest.raises(AssertionError, match="Call connect\\(\\) first"):
            await mg.review_suggestions()

    # -----------------------------------------------------------------------
    # feedback() tests
    # -----------------------------------------------------------------------

    async def test_feedback_records_accepted(self, memory_graph):
        """feedback() records an accepted edge."""
        with patch("agentic_memory.api.FeedbackRecorder") as mock_fr_cls:
            mock_fr = AsyncMock()
            mock_fr.record.return_value = "feedback-node-123"
            mock_fr_cls.return_value = mock_fr

            node_id = await memory_graph.feedback(
                action="edge_accepted",
                source_id="s1",
                target_id="t1",
                reason="looks correct",
            )

            assert node_id == "feedback-node-123"
            mock_fr.record.assert_awaited_once_with(
                "edge_accepted", "s1", "t1", "looks correct",
            )

    async def test_feedback_records_rejected(self, memory_graph):
        """feedback() records a rejected edge."""
        with patch("agentic_memory.api.FeedbackRecorder") as mock_fr_cls:
            mock_fr = AsyncMock()
            mock_fr.record.return_value = "feedback-node-456"
            mock_fr_cls.return_value = mock_fr

            node_id = await memory_graph.feedback(
                action="edge_rejected",
                source_id="s1",
                target_id="t1",
            )

            assert node_id == "feedback-node-456"
            mock_fr.record.assert_awaited_once_with(
                "edge_rejected", "s1", "t1", None,
            )

    async def test_feedback_before_connect(self):
        """feedback() before connect() raises AssertionError."""
        mg = MemoryGraph()
        with pytest.raises(AssertionError, match="Call connect\\(\\) first"):
            await mg.feedback("edge_accepted", "s1", "t1")


# ---------------------------------------------------------------------------
# Conversation ingestion tests (unit tests with mocked components)
# ---------------------------------------------------------------------------


class TestConversationIngestion:
    """Tests for MemoryGraph.ingest_conversation()."""

    @pytest.fixture
    def memory_graph(self):
        """Create a MemoryGraph with mocked _ops and _embeddings."""
        with patch("agentic_memory.api.EmbeddingService"):
            mg = MemoryGraph()
            mg._ops = AsyncMock()
            def _mock_upsert(label, model):
                if label == "ConversationTurn":
                    return f"eid_{label}_{model.turn_id}"
                return f"eid_{label}_{getattr(model, 'session_id', 'x')}"
            mg._ops.upsert_node = AsyncMock(side_effect=_mock_upsert)
            mg._ops.create_edge = AsyncMock()
            mg._embeddings = MagicMock()
            mg._embeddings.embed = MagicMock(return_value=[0.1] * 3072)
            mg._embeddings.embed_query = MagicMock(return_value=[0.1] * 3072)
            return mg

    # -----------------------------------------------------------------------
    # Basic ingestion
    # -----------------------------------------------------------------------

    async def test_ingest_conversation_basic(self, memory_graph):
        """Basic ingestion creates conversation node and turn nodes."""
        turns = [
            {"role": "user", "content_summary": "How do I use the API?"},
            {"role": "assistant", "content_summary": "Here is how to use the API."},
        ]
        result = await memory_graph.ingest_conversation(
            session_id="sess-001",
            turns=turns,
            project="my-project",
            summary="User asked about API usage",
        )

        assert result["conversation_created"] == 1
        assert result["turns_created"] == 2
        # PART_OF (2) + NEXT (1) = 3 edges
        assert result["edges_created"] == 3

    async def test_ingest_conversation_creates_conversation_node(self, memory_graph):
        """Verifies upsert_node is called with Conversation label and model."""
        from agentic_memory.models.nodes import Conversation

        turns = [{"role": "user", "content_summary": "Hello"}]
        await memory_graph.ingest_conversation(
            session_id="sess-002",
            turns=turns,
            project="proj",
            summary="Greeting",
        )

        # First upsert_node call should be for the Conversation
        call_args = memory_graph._ops.upsert_node.call_args_list[0]
        assert call_args[0][0] == "Conversation"
        conv_model = call_args[0][1]
        assert isinstance(conv_model, Conversation)
        assert conv_model.session_id == "sess-002"
        assert conv_model.project == "proj"
        assert conv_model.summary == "Greeting"
        assert conv_model.embedding == [0.1] * 3072

    async def test_ingest_conversation_creates_turn_nodes(self, memory_graph):
        """Verifies upsert_node is called for each ConversationTurn."""
        from agentic_memory.models.nodes import ConversationTurn

        turns = [
            {"role": "user", "content_summary": "Q1"},
            {"role": "assistant", "content_summary": "A1"},
        ]
        await memory_graph.ingest_conversation(
            session_id="sess-003",
            turns=turns,
        )

        # upsert_node calls: 1 Conversation + 2 ConversationTurn = 3
        assert memory_graph._ops.upsert_node.call_count == 3

        # Check turn nodes
        turn_calls = [
            c for c in memory_graph._ops.upsert_node.call_args_list
            if c[0][0] == "ConversationTurn"
        ]
        assert len(turn_calls) == 2

        turn0 = turn_calls[0][0][1]
        assert isinstance(turn0, ConversationTurn)
        assert turn0.turn_id == "sess-003_turn_0"
        assert turn0.session_id == "sess-003"
        assert turn0.role == "user"
        assert turn0.content_summary == "Q1"
        assert turn0.embedding == [0.1] * 3072

        turn1 = turn_calls[1][0][1]
        assert turn1.turn_id == "sess-003_turn_1"
        assert turn1.role == "assistant"
        assert turn1.content_summary == "A1"

    # -----------------------------------------------------------------------
    # Edge creation
    # -----------------------------------------------------------------------

    async def test_ingest_conversation_part_of_edges(self, memory_graph):
        """Each turn gets a PART_OF edge to the conversation."""
        from agentic_memory.models.edges import EdgeType

        turns = [
            {"role": "user", "content_summary": "Q"},
            {"role": "assistant", "content_summary": "A"},
        ]
        await memory_graph.ingest_conversation(session_id="s1", turns=turns)

        part_of_calls = [
            c for c in memory_graph._ops.create_edge.call_args_list
            if c[0][0].edge_type == EdgeType.PART_OF
        ]
        assert len(part_of_calls) == 2

    async def test_ingest_conversation_next_edges(self, memory_graph):
        """Sequential NEXT edges connect turns in order."""
        from agentic_memory.models.edges import EdgeType

        turns = [
            {"role": "user", "content_summary": "Q1"},
            {"role": "assistant", "content_summary": "A1"},
            {"role": "user", "content_summary": "Q2"},
        ]
        await memory_graph.ingest_conversation(session_id="s2", turns=turns)

        next_calls = [
            c for c in memory_graph._ops.create_edge.call_args_list
            if c[0][0].edge_type == EdgeType.NEXT
        ]
        # 3 turns => 2 NEXT edges
        assert len(next_calls) == 2

    async def test_ingest_conversation_single_turn_no_next_edge(self, memory_graph):
        """A single turn produces no NEXT edge."""
        from agentic_memory.models.edges import EdgeType

        turns = [{"role": "user", "content_summary": "Only turn"}]
        result = await memory_graph.ingest_conversation(session_id="s3", turns=turns)

        next_calls = [
            c for c in memory_graph._ops.create_edge.call_args_list
            if c[0][0].edge_type == EdgeType.NEXT
        ]
        assert len(next_calls) == 0
        # 1 PART_OF, 0 NEXT
        assert result["edges_created"] == 1

    # -----------------------------------------------------------------------
    # PRODUCED and DISCUSSED edges
    # -----------------------------------------------------------------------

    async def test_ingest_conversation_produced_edges(self, memory_graph):
        """produced_ids creates PRODUCED edges from turns to knowledge nodes."""
        from agentic_memory.models.edges import EdgeType

        turns = [
            {"role": "user", "content_summary": "Q1"},
            {"role": "assistant", "content_summary": "A1"},
        ]
        produced_ids = {
            "sess-p_turn_1": ["mem-node-1", "mem-node-2"],
        }
        result = await memory_graph.ingest_conversation(
            session_id="sess-p",
            turns=turns,
            produced_ids=produced_ids,
        )

        produced_calls = [
            c for c in memory_graph._ops.create_edge.call_args_list
            if c[0][0].edge_type == EdgeType.PRODUCED
        ]
        assert len(produced_calls) == 2
        # 2 PART_OF + 1 NEXT + 2 PRODUCED = 5
        assert result["edges_created"] == 5

    async def test_ingest_conversation_discussed_edges(self, memory_graph):
        """discussed_ids creates DISCUSSED edges from turns to entity nodes."""
        from agentic_memory.models.edges import EdgeType

        turns = [
            {"role": "user", "content_summary": "Tell me about Neo4j"},
        ]
        discussed_ids = {
            "sess-d_turn_0": ["entity-neo4j"],
        }
        result = await memory_graph.ingest_conversation(
            session_id="sess-d",
            turns=turns,
            discussed_ids=discussed_ids,
        )

        discussed_calls = [
            c for c in memory_graph._ops.create_edge.call_args_list
            if c[0][0].edge_type == EdgeType.DISCUSSED
        ]
        assert len(discussed_calls) == 1
        # 1 PART_OF + 0 NEXT + 1 DISCUSSED = 2
        assert result["edges_created"] == 2

    # -----------------------------------------------------------------------
    # Embedding generation
    # -----------------------------------------------------------------------

    async def test_ingest_conversation_embeds_summary(self, memory_graph):
        """Summary embedding is generated for the Conversation node."""
        turns = [{"role": "user", "content_summary": "Test"}]
        await memory_graph.ingest_conversation(
            session_id="s-emb",
            turns=turns,
            summary="A test conversation",
        )

        # embed() should be called: 1 for summary + 1 for the turn
        assert memory_graph._embeddings.embed.call_count == 2
        memory_graph._embeddings.embed.assert_any_call("A test conversation")
        memory_graph._embeddings.embed.assert_any_call("Test")

    async def test_ingest_conversation_no_summary_no_conv_embedding(self, memory_graph):
        """Without a summary, conversation node has no embedding."""
        from agentic_memory.models.nodes import Conversation

        turns = [{"role": "user", "content_summary": "Test"}]
        await memory_graph.ingest_conversation(
            session_id="s-noemb",
            turns=turns,
        )

        # embed() called only for the 1 turn (not for conversation summary)
        assert memory_graph._embeddings.embed.call_count == 1

        conv_call = memory_graph._ops.upsert_node.call_args_list[0]
        conv_model = conv_call[0][1]
        assert isinstance(conv_model, Conversation)
        assert conv_model.embedding is None

    # -----------------------------------------------------------------------
    # Edge cases
    # -----------------------------------------------------------------------

    async def test_ingest_conversation_empty_turns(self, memory_graph):
        """Empty turns list creates only the conversation node."""
        result = await memory_graph.ingest_conversation(
            session_id="s-empty",
            turns=[],
        )

        assert result["conversation_created"] == 1
        assert result["turns_created"] == 0
        assert result["edges_created"] == 0

    async def test_ingest_conversation_missing_turn_key(self, memory_graph):
        """Turns missing required keys raise ValueError with index info."""
        with pytest.raises(ValueError, match="Turn 0 missing required key 'content_summary'"):
            await memory_graph.ingest_conversation(
                session_id="s-bad",
                turns=[{"role": "user"}],
            )

        with pytest.raises(ValueError, match="Turn 1 missing required key 'role'"):
            await memory_graph.ingest_conversation(
                session_id="s-bad2",
                turns=[
                    {"role": "user", "content_summary": "Ok"},
                    {"content_summary": "Missing role"},
                ],
            )

    async def test_ingest_conversation_before_connect(self):
        """ingest_conversation() before connect() raises AssertionError."""
        mg = MemoryGraph()
        with pytest.raises(AssertionError, match="Call connect\\(\\) first"):
            await mg.ingest_conversation(session_id="s1", turns=[])

    async def test_ingest_conversation_return_type(self, memory_graph):
        """Return value is a dict with expected keys."""
        turns = [{"role": "user", "content_summary": "Hello"}]
        result = await memory_graph.ingest_conversation(
            session_id="s-ret",
            turns=turns,
        )
        assert isinstance(result, dict)
        assert "conversation_created" in result
        assert "turns_created" in result
        assert "edges_created" in result


# ---------------------------------------------------------------------------
# Evolution in remember() and ingest_session()
# ---------------------------------------------------------------------------


class TestEvolutionAndSessionAPI:
    """Tests for evolution in remember() and ingest_session() delegation."""

    @pytest.fixture
    def mg_with_mocks(self):
        """Create a MemoryGraph with mocked internals."""
        mg = MemoryGraph()
        mg._ops = AsyncMock()
        mg._ops.upsert_node = AsyncMock(return_value="id-mem")
        mg._embeddings = MagicMock()
        mg._embeddings.embed.return_value = [0.1] * 3072
        mg._embeddings.embed_query.return_value = [0.1] * 3072
        return mg

    @pytest.mark.asyncio
    async def test_remember_evolves_neighbors(self, mg_with_mocks):
        mg = mg_with_mocks
        mg._evolution_engine = AsyncMock()
        mg._evolution_engine.evolve_neighbors = AsyncMock(return_value=1)

        with patch("agentic_memory.api.settings") as ms:
            ms.evolution_enabled = True
            await mg.remember("User prefers bun", key="pkg_manager")

        mg._evolution_engine.evolve_neighbors.assert_called_once_with(
            "id-mem", "pkg_manager", "User prefers bun",
        )

    @pytest.mark.asyncio
    async def test_remember_works_without_evolution(self, mg_with_mocks):
        mg = mg_with_mocks
        mg._evolution_engine = None

        with patch("agentic_memory.api.settings") as ms:
            ms.evolution_enabled = False
            node_id = await mg.remember("content", key="k")

        assert node_id == "id-mem"

    @pytest.mark.asyncio
    async def test_ingest_session_delegates_to_capture(self, mg_with_mocks):
        mg = mg_with_mocks
        mg._ops.client = AsyncMock()
        mg._ops.client.execute = AsyncMock(return_value=[])
        mg._ops.create_edge = AsyncMock()

        messages = [{"role": "user", "content": "Hi"}]
        result = await mg.ingest_session("sess-1", messages, project="test")

        assert isinstance(result, dict)
        assert "turns_created" in result

    @pytest.mark.asyncio
    async def test_ingest_session_requires_connect(self):
        mg = MemoryGraph()
        with pytest.raises(AssertionError):
            await mg.ingest_session("s1", [])
