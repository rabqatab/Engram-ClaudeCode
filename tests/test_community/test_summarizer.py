"""Tests for community summarizer against a live Neo4j instance."""

from unittest.mock import MagicMock, patch

import pytest

from agentic_memory.community.summarizer import CommunitySummarizer
from agentic_memory.graph.client import GraphClient
from agentic_memory.graph.schema import setup_schema


FAKE_SUMMARY = "This community covers authentication and security concepts."
FAKE_EMBEDDING = [0.1, 0.2, 0.3]


class TestCommunitySummarizer:
    @pytest.fixture
    async def client(self, neo4j_uri, neo4j_credentials, clean_db):
        client = GraphClient(
            uri=neo4j_uri,
            user=neo4j_credentials["user"],
            password=neo4j_credentials["password"],
        )
        await client.connect()
        await setup_schema(client)
        yield client
        await client.close()

    @pytest.fixture
    def mock_genai(self):
        """Patch google.genai so CommunitySummarizer doesn't call real API."""
        with patch("agentic_memory.community.summarizer.genai") as mock:
            mock_client = MagicMock()
            mock.Client.return_value = mock_client

            mock_response = MagicMock()
            mock_response.text = FAKE_SUMMARY
            mock_client.models.generate_content.return_value = mock_response

            yield mock_client

    @pytest.fixture
    def mock_embedding_service(self):
        """Create a mock EmbeddingService."""
        service = MagicMock()
        service.embed.return_value = FAKE_EMBEDDING
        return service

    @pytest.fixture
    async def community_with_entities(self, client):
        """Create a community with Entity members."""
        # Create entities
        await client.execute_write(
            "CREATE (n:Entity {name: 'OAuth2', entity_type: 'concept', "
            "description: 'Authorization protocol', confidence: 1.0, source: 'test'})"
        )
        await client.execute_write(
            "CREATE (n:Entity {name: 'JWT', entity_type: 'technology', "
            "description: 'JSON Web Token for auth', confidence: 1.0, source: 'test'})"
        )
        # Create community
        await client.execute_write(
            "CREATE (c:Community {id: 'comm-1', level: 0, summary: '', member_count: 2})"
        )
        # Create BELONGS_TO edges
        await client.execute_write(
            "MATCH (n:Entity {name: 'OAuth2'}), (c:Community {id: 'comm-1'}) "
            "CREATE (n)-[:BELONGS_TO]->(c)"
        )
        await client.execute_write(
            "MATCH (n:Entity {name: 'JWT'}), (c:Community {id: 'comm-1'}) "
            "CREATE (n)-[:BELONGS_TO]->(c)"
        )
        return client

    @pytest.fixture
    async def community_with_mixed_types(self, client):
        """Create a community with mixed node types."""
        # Entity
        await client.execute_write(
            "CREATE (n:Entity {name: 'auth_module', entity_type: 'concept', "
            "description: 'Authentication module', confidence: 1.0, source: 'test'})"
        )
        # DocChunk
        await client.execute_write(
            "CREATE (n:DocChunk {anchor: 'auth-doc', file_path: 'docs/auth.md', "
            "heading: 'Authentication Guide', content: 'How to set up auth', source: 'test'})"
        )
        # CodeSymbol
        await client.execute_write(
            "CREATE (n:CodeSymbol {name: 'login', kind: 'function', "
            "file_path: 'src/auth.py', source: 'test'})"
        )
        # Community
        await client.execute_write(
            "CREATE (c:Community {id: 'comm-mixed', level: 0, summary: '', member_count: 3})"
        )
        # BELONGS_TO edges
        await client.execute_write(
            "MATCH (n:Entity {name: 'auth_module'}), (c:Community {id: 'comm-mixed'}) "
            "CREATE (n)-[:BELONGS_TO]->(c)"
        )
        await client.execute_write(
            "MATCH (n:DocChunk {anchor: 'auth-doc'}), (c:Community {id: 'comm-mixed'}) "
            "CREATE (n)-[:BELONGS_TO]->(c)"
        )
        await client.execute_write(
            "MATCH (n:CodeSymbol {name: 'login'}), (c:Community {id: 'comm-mixed'}) "
            "CREATE (n)-[:BELONGS_TO]->(c)"
        )
        return client

    async def test_summarize_updates_community_node(
        self, client, community_with_entities, mock_genai, mock_embedding_service
    ):
        """summarize_all should set summary and embedding on the Community node."""
        summarizer = CommunitySummarizer(
            client=client,
            embedding_service=mock_embedding_service,
            api_key="test-key",
        )
        count = await summarizer.summarize_all()

        assert count == 1

        records = await client.execute(
            "MATCH (c:Community {id: 'comm-1'}) "
            "RETURN c.summary AS summary, c.embedding AS embedding"
        )
        assert len(records) == 1
        assert records[0]["summary"] == FAKE_SUMMARY
        assert records[0]["embedding"] == FAKE_EMBEDDING

    async def test_member_content_is_concatenated_and_sent_to_llm(
        self, client, community_with_entities, mock_genai, mock_embedding_service
    ):
        """The LLM should receive concatenated content from all members."""
        summarizer = CommunitySummarizer(
            client=client,
            embedding_service=mock_embedding_service,
            api_key="test-key",
        )
        await summarizer.summarize_all()

        # Verify the LLM was called once
        assert mock_genai.models.generate_content.call_count == 1

        call_args = mock_genai.models.generate_content.call_args
        prompt = call_args.kwargs["contents"]

        # Both entities should appear in the prompt
        assert "OAuth2" in prompt
        assert "JWT" in prompt
        assert "Authorization protocol" in prompt
        assert "JSON Web Token for auth" in prompt

    async def test_summary_is_embedded(
        self, client, community_with_entities, mock_genai, mock_embedding_service
    ):
        """The generated summary should be passed to the embedding service."""
        summarizer = CommunitySummarizer(
            client=client,
            embedding_service=mock_embedding_service,
            api_key="test-key",
        )
        await summarizer.summarize_all()

        mock_embedding_service.embed.assert_called_once_with(FAKE_SUMMARY)

    async def test_uses_judge_model(
        self, client, community_with_entities, mock_genai, mock_embedding_service
    ):
        """The summarizer should use the gemini_judge_model setting."""
        summarizer = CommunitySummarizer(
            client=client,
            embedding_service=mock_embedding_service,
            api_key="test-key",
        )
        await summarizer.summarize_all()

        call_args = mock_genai.models.generate_content.call_args
        assert call_args.kwargs["model"] == "gemini-3.1-pro"

    async def test_mixed_node_types_content_gathered(
        self, client, community_with_mixed_types, mock_genai, mock_embedding_service
    ):
        """Members of different types should all contribute content."""
        summarizer = CommunitySummarizer(
            client=client,
            embedding_service=mock_embedding_service,
            api_key="test-key",
        )
        await summarizer.summarize_all()

        call_args = mock_genai.models.generate_content.call_args
        prompt = call_args.kwargs["contents"]

        # Entity content
        assert "auth_module" in prompt
        assert "Authentication module" in prompt
        # DocChunk content
        assert "Authentication Guide" in prompt
        assert "How to set up auth" in prompt
        # CodeSymbol content
        assert "login" in prompt
        assert "function" in prompt
        assert "src/auth.py" in prompt

    async def test_multiple_communities(
        self, client, clean_db, mock_genai, mock_embedding_service
    ):
        """summarize_all should process all communities."""
        # Create two communities with members
        await client.execute_write(
            "CREATE (n:Entity {name: 'e1', entity_type: 'concept', "
            "description: 'desc1', confidence: 1.0, source: 'test'})"
        )
        await client.execute_write(
            "CREATE (n:Entity {name: 'e2', entity_type: 'concept', "
            "description: 'desc2', confidence: 1.0, source: 'test'})"
        )
        await client.execute_write(
            "CREATE (c:Community {id: 'c1', level: 0, summary: '', member_count: 1})"
        )
        await client.execute_write(
            "CREATE (c:Community {id: 'c2', level: 0, summary: '', member_count: 1})"
        )
        await client.execute_write(
            "MATCH (n:Entity {name: 'e1'}), (c:Community {id: 'c1'}) "
            "CREATE (n)-[:BELONGS_TO]->(c)"
        )
        await client.execute_write(
            "MATCH (n:Entity {name: 'e2'}), (c:Community {id: 'c2'}) "
            "CREATE (n)-[:BELONGS_TO]->(c)"
        )

        summarizer = CommunitySummarizer(
            client=client,
            embedding_service=mock_embedding_service,
            api_key="test-key",
        )
        count = await summarizer.summarize_all()

        assert count == 2
        assert mock_genai.models.generate_content.call_count == 2
        assert mock_embedding_service.embed.call_count == 2

        # Both communities should have summaries
        records = await client.execute(
            "MATCH (c:Community) WHERE c.summary <> '' RETURN count(c) AS cnt"
        )
        assert records[0]["cnt"] == 2

    async def test_no_communities_returns_zero(
        self, client, clean_db, mock_genai, mock_embedding_service
    ):
        """If there are no Community nodes, summarize_all returns 0."""
        summarizer = CommunitySummarizer(
            client=client,
            embedding_service=mock_embedding_service,
            api_key="test-key",
        )
        count = await summarizer.summarize_all()

        assert count == 0
        mock_genai.models.generate_content.assert_not_called()

    async def test_community_with_no_members_skipped(
        self, client, clean_db, mock_genai, mock_embedding_service
    ):
        """A community with no BELONGS_TO edges should be skipped."""
        await client.execute_write(
            "CREATE (c:Community {id: 'empty-comm', level: 0, summary: '', member_count: 0})"
        )

        summarizer = CommunitySummarizer(
            client=client,
            embedding_service=mock_embedding_service,
            api_key="test-key",
        )
        count = await summarizer.summarize_all()

        assert count == 0
        mock_genai.models.generate_content.assert_not_called()

        # summary should remain empty
        records = await client.execute(
            "MATCH (c:Community {id: 'empty-comm'}) RETURN c.summary AS summary"
        )
        assert records[0]["summary"] == ""

    async def test_llm_failure_skips_community(
        self, client, community_with_entities, mock_genai, mock_embedding_service
    ):
        """If the LLM fails, the community should be skipped (not crash)."""
        mock_genai.models.generate_content.side_effect = RuntimeError("API down")

        summarizer = CommunitySummarizer(
            client=client,
            embedding_service=mock_embedding_service,
            api_key="test-key",
        )
        count = await summarizer.summarize_all()

        assert count == 0
        mock_embedding_service.embed.assert_not_called()

    async def test_empty_llm_response_skips_community(
        self, client, community_with_entities, mock_genai, mock_embedding_service
    ):
        """If the LLM returns empty text, the community should be skipped."""
        mock_response = MagicMock()
        mock_response.text = ""
        mock_genai.models.generate_content.return_value = mock_response

        summarizer = CommunitySummarizer(
            client=client,
            embedding_service=mock_embedding_service,
            api_key="test-key",
        )
        count = await summarizer.summarize_all()

        assert count == 0
        mock_embedding_service.embed.assert_not_called()

    async def test_memory_node_content_gathered(
        self, client, clean_db, mock_genai, mock_embedding_service
    ):
        """Memory nodes should contribute their key and content."""
        await client.execute_write(
            "CREATE (n:Memory {key: 'prefers-dark-mode', content: 'User likes dark theme', "
            "scope: 'project', source: 'test'})"
        )
        await client.execute_write(
            "CREATE (c:Community {id: 'mem-comm', level: 0, summary: '', member_count: 1})"
        )
        await client.execute_write(
            "MATCH (n:Memory {key: 'prefers-dark-mode'}), (c:Community {id: 'mem-comm'}) "
            "CREATE (n)-[:BELONGS_TO]->(c)"
        )

        summarizer = CommunitySummarizer(
            client=client,
            embedding_service=mock_embedding_service,
            api_key="test-key",
        )
        count = await summarizer.summarize_all()

        assert count == 1
        call_args = mock_genai.models.generate_content.call_args
        prompt = call_args.kwargs["contents"]
        assert "prefers-dark-mode" in prompt
        assert "User likes dark theme" in prompt
