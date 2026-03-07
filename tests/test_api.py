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
