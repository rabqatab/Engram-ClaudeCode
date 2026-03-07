# tests/test_integration.py
"""End-to-end integration test for the MemoryGraph API.

Exercises the full API surface through a realistic workflow with mocked
internal components (no live Neo4j required).  Validates that the API
methods compose correctly end-to-end:

    ingest_document -> query (LOCAL, GLOBAL, HYBRID) -> remember
    -> ingest_conversation -> graph_status -> feedback
    -> review_suggestions -> run_maintenance
"""

import pytest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from agentic_memory.api import MemoryGraph, QueryResult
from agentic_memory.maintenance.edge_suggester import EdgeSuggestion
from agentic_memory.models.edges import EdgeType
from agentic_memory.retrieval.global_search import CommunityResult
from agentic_memory.retrieval.hybrid_search import HybridResult
from agentic_memory.retrieval.reranker import ScoredCandidate


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "sample_structured_doc.md"
FAKE_EMBEDDING = [0.1] * 3072


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# End-to-end integration test
# ---------------------------------------------------------------------------


class TestEndToEndFlow:
    """Sequential workflow test exercising the full MemoryGraph API surface."""

    @pytest.fixture
    def mg(self):
        """Create a MemoryGraph with fully mocked internals (post-connect state).

        Instead of calling connect() against a real Neo4j, we manually wire
        up all internal components as mocks.  This mirrors the approach used
        in TestMaintenanceMethods and TestConversationIngestion in test_api.py.
        """
        with patch("agentic_memory.api.EmbeddingService"):
            memory = MemoryGraph()

            # Simulate post-connect state
            memory._ops = AsyncMock()
            memory._embeddings = MagicMock()
            memory._embeddings.embed = MagicMock(return_value=FAKE_EMBEDDING)

            # Pipeline B mock
            memory._pipeline_b = AsyncMock()
            memory._pipeline_b.ingest_document = AsyncMock(
                return_value={
                    "doc_chunks_created": 5,
                    "code_symbols_created": 3,
                    "edges_created": 7,
                },
            )

            # Search component mocks
            memory._local_search = AsyncMock()
            memory._local_search.search = AsyncMock(
                return_value=[
                    _make_scored_candidate("local1", 0.92),
                    _make_scored_candidate("local2", 0.71),
                ],
            )

            memory._global_search = AsyncMock()
            memory._global_search.search = AsyncMock(
                return_value=[
                    _make_community_result("c1", "Auth system overview", 0.88),
                ],
            )

            memory._hybrid_search = AsyncMock()
            memory._hybrid_search.search = AsyncMock(
                return_value=HybridResult(
                    results=[
                        _make_scored_candidate("hybrid1", 0.90),
                        _make_scored_candidate("hybrid2", 0.75),
                    ],
                    community_summaries=[
                        _make_community_result("c1", "Auth system overview", 0.88),
                    ],
                    total_tokens=200,
                ),
            )

            # graph_client mock for graph_status()
            memory.graph_client = AsyncMock()

            # upsert_node returns predictable element IDs
            def _mock_upsert(label, model):
                if label == "Memory":
                    return f"eid_memory_{model.key}"
                if label == "ConversationTurn":
                    return f"eid_turn_{model.turn_id}"
                if label == "Conversation":
                    return f"eid_conv_{model.session_id}"
                return f"eid_{label}"

            memory._ops.upsert_node = AsyncMock(side_effect=_mock_upsert)
            memory._ops.create_edge = AsyncMock()

            return memory

    # -------------------------------------------------------------------
    # Step 1: Ingest a document via Pipeline B
    # -------------------------------------------------------------------

    async def test_step1_ingest_document(self, mg):
        """Ingest a structured document and verify stats are returned."""
        stats = await mg.ingest_document(str(FIXTURE_PATH))

        assert isinstance(stats, dict)
        assert stats["doc_chunks_created"] == 5
        assert stats["code_symbols_created"] == 3
        assert stats["edges_created"] == 7
        mg._pipeline_b.ingest_document.assert_awaited_once()

    # -------------------------------------------------------------------
    # Step 2: Query in all three modes
    # -------------------------------------------------------------------

    async def test_step2a_query_local(self, mg):
        """LOCAL query returns scored candidates, no community summaries."""
        result = await mg.query("refresh_token()", mode="LOCAL")

        assert isinstance(result, QueryResult)
        assert result.mode == "LOCAL"
        assert len(result.results) == 2
        assert result.results[0]["node_id"] == "local1"
        assert result.results[0]["score"] == 0.92
        assert "properties" in result.results[0]
        assert result.community_summaries == []
        mg._local_search.search.assert_awaited_once_with("refresh_token()")

    async def test_step2b_query_global(self, mg):
        """GLOBAL query returns community summaries, no local results."""
        result = await mg.query("summarize the architecture", mode="GLOBAL")

        assert isinstance(result, QueryResult)
        assert result.mode == "GLOBAL"
        assert result.results == []
        assert len(result.community_summaries) == 1
        assert result.community_summaries[0]["community_id"] == "c1"
        assert result.community_summaries[0]["summary"] == "Auth system overview"
        assert result.community_summaries[0]["score"] == 0.88
        mg._global_search.search.assert_awaited_once_with(
            "summarize the architecture",
        )

    async def test_step2c_query_hybrid(self, mg):
        """HYBRID query returns both local results and community summaries."""
        result = await mg.query("token refresh flow", mode="HYBRID")

        assert isinstance(result, QueryResult)
        assert result.mode == "HYBRID"
        assert len(result.results) == 2
        assert result.results[0]["node_id"] == "hybrid1"
        assert len(result.community_summaries) == 1
        assert result.community_summaries[0]["community_id"] == "c1"
        mg._hybrid_search.search.assert_awaited_once_with("token refresh flow")

    # -------------------------------------------------------------------
    # Step 3: Store a memory via remember()
    # -------------------------------------------------------------------

    async def test_step3_remember(self, mg):
        """remember() creates a Memory node and returns its element ID."""
        node_id = await mg.remember(
            content="User prefers bun over npm",
            key="pkg_manager",
            scope="project",
            project="my-app",
        )

        assert node_id == "eid_memory_pkg_manager"
        mg._embeddings.embed.assert_called_with("User prefers bun over npm")
        mg._ops.upsert_node.assert_awaited_once()

        # Verify the Memory model was constructed correctly
        call_args = mg._ops.upsert_node.call_args
        assert call_args[0][0] == "Memory"
        memory_model = call_args[0][1]
        assert memory_model.key == "pkg_manager"
        assert memory_model.content == "User prefers bun over npm"
        assert memory_model.scope == "project"
        assert memory_model.project == "my-app"
        assert memory_model.embedding == FAKE_EMBEDDING

    # -------------------------------------------------------------------
    # Step 4: Ingest a conversation
    # -------------------------------------------------------------------

    async def test_step4_ingest_conversation(self, mg):
        """ingest_conversation() creates conversation, turn, and edge nodes."""
        turns = [
            {"role": "user", "content_summary": "How do I set up auth?"},
            {"role": "assistant", "content_summary": "Use OAuth2 with PKCE flow."},
            {"role": "user", "content_summary": "Can you show me the code?"},
        ]
        result = await mg.ingest_conversation(
            session_id="sess-42",
            turns=turns,
            project="my-app",
            summary="Discussion about auth setup",
        )

        assert isinstance(result, dict)
        assert result["conversation_created"] == 1
        assert result["turns_created"] == 3
        # 3 PART_OF edges + 2 NEXT edges = 5
        assert result["edges_created"] == 5

        # Verify upsert_node was called: 1 Conversation + 3 ConversationTurns
        assert mg._ops.upsert_node.call_count == 4

        # Verify embedding was generated for summary and each turn
        assert mg._embeddings.embed.call_count == 4  # 1 summary + 3 turns

    # -------------------------------------------------------------------
    # Step 5: graph_status()
    # -------------------------------------------------------------------

    async def test_step5_graph_status(self, mg):
        """graph_status() returns node and edge counts from the graph."""
        mg.graph_client.execute = AsyncMock(
            side_effect=[
                # First call: node counts
                [
                    {"label": "Memory", "count": 1},
                    {"label": "Conversation", "count": 1},
                    {"label": "ConversationTurn", "count": 3},
                    {"label": "DocChunk", "count": 5},
                ],
                # Second call: edge counts
                [
                    {"type": "PART_OF", "count": 3},
                    {"type": "NEXT", "count": 2},
                    {"type": "REFERENCES", "count": 7},
                ],
            ],
        )

        status = await mg.graph_status()

        assert isinstance(status, dict)
        assert status["nodes"]["Memory"] == 1
        assert status["nodes"]["Conversation"] == 1
        assert status["nodes"]["ConversationTurn"] == 3
        assert status["nodes"]["DocChunk"] == 5
        assert status["total_nodes"] == 10
        assert status["edges"]["PART_OF"] == 3
        assert status["edges"]["NEXT"] == 2
        assert status["edges"]["REFERENCES"] == 7
        assert status["total_edges"] == 12

    # -------------------------------------------------------------------
    # Step 6: feedback()
    # -------------------------------------------------------------------

    async def test_step6_feedback(self, mg):
        """feedback() records an accept/reject decision and returns a node ID."""
        with patch("agentic_memory.api.FeedbackRecorder") as mock_fr_cls:
            mock_fr = AsyncMock()
            mock_fr.record.return_value = "feedback-node-abc"
            mock_fr_cls.return_value = mock_fr

            feedback_id = await mg.feedback(
                action="edge_accepted",
                source_id="s1",
                target_id="t1",
                reason="These entities are clearly related",
            )

            assert feedback_id == "feedback-node-abc"
            mock_fr.record.assert_awaited_once_with(
                "edge_accepted", "s1", "t1", "These entities are clearly related",
            )

    # -------------------------------------------------------------------
    # Step 7: review_suggestions()
    # -------------------------------------------------------------------

    async def test_step7_review_suggestions(self, mg):
        """review_suggestions() returns filtered edge suggestions as dicts."""
        suggestion_good = EdgeSuggestion(
            source_id="s1",
            target_id="t1",
            edge_type=EdgeType.RELATED_TO,
            confidence=0.9,
            reason="related concepts",
            source_label="AuthService",
            target_label="TokenManager",
        )
        suggestion_rejected = EdgeSuggestion(
            source_id="s2",
            target_id="t2",
            edge_type=EdgeType.RELATED_TO,
            confidence=0.8,
            reason="maybe related",
            source_label="Logger",
            target_label="Config",
        )

        with (
            patch("agentic_memory.api.EdgeSuggester") as mock_es_cls,
            patch("agentic_memory.api.RejectionFilter") as mock_rf_cls,
        ):
            mock_es = AsyncMock()
            mock_es.suggest.return_value = [suggestion_good, suggestion_rejected]
            mock_es_cls.return_value = mock_es

            mock_rf = MagicMock()
            mock_rf.load = AsyncMock()
            # Reject the second suggestion
            mock_rf.would_reject.side_effect = (
                lambda s, t: s == "s2" and t == "t2"
            )
            mock_rf_cls.return_value = mock_rf

            suggestions = await mg.review_suggestions()

            assert len(suggestions) == 1
            assert isinstance(suggestions[0], dict)
            assert suggestions[0]["source_id"] == "s1"
            assert suggestions[0]["target_id"] == "t1"
            assert suggestions[0]["edge_type"] == "RELATED_TO"
            assert suggestions[0]["confidence"] == 0.9
            assert suggestions[0]["reason"] == "related concepts"
            assert suggestions[0]["source_label"] == "AuthService"
            assert suggestions[0]["target_label"] == "TokenManager"

    # -------------------------------------------------------------------
    # Step 8: run_maintenance()
    # -------------------------------------------------------------------

    async def test_step8_run_maintenance(self, mg):
        """run_maintenance() orchestrates staleness, suggestions, and consolidation."""
        fake_staleness_report = MagicMock()
        fake_staleness_report.total_scanned = 10
        fake_staleness_report.stale = 2

        fake_suggestion = EdgeSuggestion(
            source_id="s1",
            target_id="t1",
            edge_type=EdgeType.RELATED_TO,
            confidence=0.85,
            reason="related",
            source_label="A",
            target_label="B",
        )

        fake_consolidation_report = MagicMock()
        fake_consolidation_report.duplicates_merged = 1
        fake_consolidation_report.orphans_pruned = 3

        with (
            patch("agentic_memory.api.StalenessDetector") as mock_sd_cls,
            patch("agentic_memory.api.EdgeSuggester") as mock_es_cls,
            patch("agentic_memory.api.RejectionFilter") as mock_rf_cls,
            patch("agentic_memory.api.ConsolidationEngine") as mock_ce_cls,
        ):
            mock_sd = AsyncMock()
            mock_sd.scan.return_value = fake_staleness_report
            mock_sd_cls.return_value = mock_sd

            mock_es = AsyncMock()
            mock_es.suggest.return_value = [fake_suggestion]
            mock_es_cls.return_value = mock_es

            mock_rf = MagicMock()
            mock_rf.load = AsyncMock()
            mock_rf.would_reject.return_value = False
            mock_rf_cls.return_value = mock_rf

            mock_ce = AsyncMock()
            mock_ce.consolidate.return_value = fake_consolidation_report
            mock_ce_cls.return_value = mock_ce

            result = await mg.run_maintenance(project_root="/tmp/project")

            # Staleness report
            assert result["staleness_report"] is fake_staleness_report
            assert result["staleness_report"].total_scanned == 10
            assert result["staleness_report"].stale == 2

            # Edge suggestions (filtered)
            assert len(result["suggestions"]) == 1
            assert isinstance(result["suggestions"][0], dict)
            assert result["suggestions"][0]["source_id"] == "s1"

            # Consolidation report
            assert result["consolidation_report"] is fake_consolidation_report
            assert result["consolidation_report"].duplicates_merged == 1
            assert result["consolidation_report"].orphans_pruned == 3

            # Verify all three subsystems were invoked
            mock_sd_cls.assert_called_once()
            mock_es_cls.assert_called_once()
            mock_ce_cls.assert_called_once()

    # -------------------------------------------------------------------
    # Full sequential workflow in a single test
    # -------------------------------------------------------------------

    async def test_full_workflow_sequential(self, mg):
        """Run the entire workflow in sequence within one test.

        This verifies that all API methods can be called in a realistic
        order without interfering with each other.
        """
        # 1. Ingest a document
        ingest_stats = await mg.ingest_document(str(FIXTURE_PATH))
        assert ingest_stats["doc_chunks_created"] > 0

        # 2. Query in LOCAL mode
        local_result = await mg.query("refresh_token()", mode="LOCAL")
        assert local_result.mode == "LOCAL"
        assert len(local_result.results) > 0

        # 3. Query in GLOBAL mode
        global_result = await mg.query("summarize the architecture", mode="GLOBAL")
        assert global_result.mode == "GLOBAL"
        assert len(global_result.community_summaries) > 0

        # 4. Query in HYBRID mode
        hybrid_result = await mg.query("token refresh", mode="HYBRID")
        assert hybrid_result.mode == "HYBRID"
        assert len(hybrid_result.results) > 0
        assert len(hybrid_result.community_summaries) > 0

        # 5. Store a memory
        mem_id = await mg.remember(
            content="Use bun for package management",
            key="pkg_tool",
        )
        assert isinstance(mem_id, str)
        assert "memory" in mem_id

        # 6. Ingest a conversation
        conv_result = await mg.ingest_conversation(
            session_id="sess-e2e",
            turns=[
                {"role": "user", "content_summary": "Set up CI/CD"},
                {"role": "assistant", "content_summary": "Use GitHub Actions"},
            ],
            project="my-app",
            summary="CI/CD discussion",
        )
        assert conv_result["conversation_created"] == 1
        assert conv_result["turns_created"] == 2
        assert conv_result["edges_created"] == 3  # 2 PART_OF + 1 NEXT

        # 7. Check graph status
        mg.graph_client.execute = AsyncMock(
            side_effect=[
                [{"label": "Memory", "count": 1}],
                [{"type": "PART_OF", "count": 2}],
            ],
        )
        status = await mg.graph_status()
        assert status["total_nodes"] == 1
        assert status["total_edges"] == 2

        # 8. Record feedback
        with patch("agentic_memory.api.FeedbackRecorder") as mock_fr_cls:
            mock_fr = AsyncMock()
            mock_fr.record.return_value = "fb-001"
            mock_fr_cls.return_value = mock_fr

            fb_id = await mg.feedback("edge_accepted", "s1", "t1")
            assert fb_id == "fb-001"

        # 9. Review suggestions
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

            suggestions = await mg.review_suggestions()
            assert suggestions == []

        # 10. Run maintenance
        with (
            patch("agentic_memory.api.StalenessDetector") as mock_sd_cls,
            patch("agentic_memory.api.EdgeSuggester") as mock_es_cls,
            patch("agentic_memory.api.RejectionFilter") as mock_rf_cls,
            patch("agentic_memory.api.ConsolidationEngine") as mock_ce_cls,
        ):
            mock_sd = AsyncMock()
            mock_sd.scan.return_value = MagicMock(total_scanned=5)
            mock_sd_cls.return_value = mock_sd

            mock_es = AsyncMock()
            mock_es.suggest.return_value = []
            mock_es_cls.return_value = mock_es

            mock_rf = MagicMock()
            mock_rf.load = AsyncMock()
            mock_rf_cls.return_value = mock_rf

            mock_ce = AsyncMock()
            mock_ce.consolidate.return_value = MagicMock(duplicates_merged=0)
            mock_ce_cls.return_value = mock_ce

            maint_result = await mg.run_maintenance(project_root="/tmp/proj")
            assert maint_result["staleness_report"] is not None
            assert maint_result["suggestions"] is not None
            assert maint_result["consolidation_report"] is not None
