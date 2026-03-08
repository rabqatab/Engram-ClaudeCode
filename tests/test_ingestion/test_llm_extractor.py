"""Tests for the LLM entity extractor."""

import json

import pytest
from unittest.mock import MagicMock, patch

from agentic_memory.ingestion.llm_extractor import (
    ExtractedData,
    LLMExtractor,
    _map_relation,
    _parse_response,
    _strip_code_fence,
)
from agentic_memory.models.edges import EdgeType


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

WELL_FORMED_RESPONSE = json.dumps(
    {
        "entities": [
            {
                "name": "FastAPI",
                "type": "technology",
                "description": "A modern Python web framework",
            },
            {
                "name": "OAuth2",
                "type": "concept",
                "description": "Authorization protocol",
            },
        ],
        "relationships": [
            {
                "source": "FastAPI",
                "target": "OAuth2",
                "relation": "implements",
                "confidence": 0.9,
            },
        ],
    }
)


@pytest.fixture
def mock_genai():
    """Patch google.genai so that LLMExtractor can be constructed without a real key."""
    with patch("agentic_memory.ingestion.llm_extractor.genai") as mock:
        mock_client = MagicMock()
        mock.Client.return_value = mock_client

        mock_response = MagicMock()
        mock_response.text = WELL_FORMED_RESPONSE
        mock_client.models.generate_content.return_value = mock_response

        # Support caching methods
        mock_client.caches = MagicMock()
        mock_cache = MagicMock()
        mock_cache.name = "cachedContents/test-cache-123"
        mock_client.caches.create.return_value = mock_cache

        yield mock_client


# ---------------------------------------------------------------------------
# Unit tests for _parse_response
# ---------------------------------------------------------------------------


class TestParseResponse:
    def test_well_formed_response(self):
        result = _parse_response(WELL_FORMED_RESPONSE)

        assert len(result.entities) == 2
        assert result.entities[0].name == "FastAPI"
        assert result.entities[0].entity_type == "technology"
        assert result.entities[0].description == "A modern Python web framework"
        assert result.entities[1].name == "OAuth2"

        assert len(result.edges) == 1
        assert result.edges[0].source_id == "FastAPI"
        assert result.edges[0].target_id == "OAuth2"
        assert result.edges[0].edge_type == EdgeType.IMPLEMENTS
        assert result.edges[0].confidence == 0.9

    def test_malformed_json_returns_empty(self):
        result = _parse_response("this is not json at all {{{")
        assert result.entities == []
        assert result.edges == []

    def test_non_object_json_returns_empty(self):
        result = _parse_response('"just a string"')
        assert result.entities == []
        assert result.edges == []

    def test_missing_entities_key(self):
        result = _parse_response(json.dumps({"relationships": []}))
        assert result.entities == []
        assert result.edges == []

    def test_missing_relationships_key(self):
        result = _parse_response(
            json.dumps(
                {
                    "entities": [
                        {"name": "Python", "type": "technology", "description": "A language"}
                    ]
                }
            )
        )
        assert len(result.entities) == 1
        assert result.edges == []

    def test_skips_entities_without_name(self):
        result = _parse_response(
            json.dumps(
                {
                    "entities": [
                        {"name": "", "type": "concept", "description": "empty"},
                        {"type": "concept", "description": "no name key"},
                        {"name": "Valid", "type": "concept", "description": "ok"},
                    ],
                    "relationships": [],
                }
            )
        )
        assert len(result.entities) == 1
        assert result.entities[0].name == "Valid"

    def test_skips_edges_without_source_or_target(self):
        result = _parse_response(
            json.dumps(
                {
                    "entities": [],
                    "relationships": [
                        {"source": "", "target": "B", "relation": "uses", "confidence": 0.8},
                        {"source": "A", "target": "", "relation": "uses", "confidence": 0.8},
                        {"source": "A", "target": "B", "relation": "uses", "confidence": 0.8},
                    ],
                }
            )
        )
        assert len(result.edges) == 1

    def test_default_entity_type_is_concept(self):
        result = _parse_response(
            json.dumps(
                {
                    "entities": [{"name": "Foo", "description": "bar"}],
                    "relationships": [],
                }
            )
        )
        assert result.entities[0].entity_type == "concept"

    def test_confidence_clamping(self):
        result = _parse_response(
            json.dumps(
                {
                    "entities": [
                        {"name": "Over", "type": "t", "description": "", "confidence": 5.0},
                        {"name": "Under", "type": "t", "description": "", "confidence": -0.5},
                        {"name": "Bad", "type": "t", "description": "", "confidence": "garbage"},
                    ],
                    "relationships": [
                        {"source": "A", "target": "B", "relation": "uses", "confidence": 1.5},
                    ],
                }
            )
        )
        assert result.entities[0].confidence == 1.0
        assert result.entities[1].confidence == 0.0
        assert result.entities[2].confidence == 1.0  # fallback for non-numeric
        assert result.edges[0].confidence == 1.0

    def test_entity_source_is_llm_extractor(self):
        result = _parse_response(WELL_FORMED_RESPONSE)
        for entity in result.entities:
            assert entity.source == "llm_extractor"

    def test_edge_source_is_llm_extractor(self):
        result = _parse_response(WELL_FORMED_RESPONSE)
        for edge in result.edges:
            assert edge.source == "llm_extractor"

    def test_non_list_entities_treated_as_empty(self):
        result = _parse_response(json.dumps({"entities": "not a list", "relationships": []}))
        assert result.entities == []

    def test_non_list_relationships_treated_as_empty(self):
        result = _parse_response(json.dumps({"entities": [], "relationships": "not a list"}))
        assert result.edges == []

    def test_handles_code_fenced_json(self):
        fenced = '```json\n' + WELL_FORMED_RESPONSE + '\n```'
        result = _parse_response(fenced)
        assert len(result.entities) == 2
        assert len(result.edges) == 1

    def test_handles_code_fence_without_language(self):
        fenced = '```\n' + WELL_FORMED_RESPONSE + '\n```'
        result = _parse_response(fenced)
        assert len(result.entities) == 2


# ---------------------------------------------------------------------------
# Unit tests for _strip_code_fence
# ---------------------------------------------------------------------------


class TestStripCodeFence:
    def test_plain_json_unchanged(self):
        assert _strip_code_fence('{"a": 1}') == '{"a": 1}'

    def test_strips_json_fence(self):
        assert _strip_code_fence('```json\n{"a": 1}\n```') == '{"a": 1}'

    def test_strips_plain_fence(self):
        assert _strip_code_fence('```\n{"a": 1}\n```') == '{"a": 1}'

    def test_strips_with_surrounding_whitespace(self):
        assert _strip_code_fence('  ```json\n{"a": 1}\n```  ') == '{"a": 1}'


# ---------------------------------------------------------------------------
# Unit tests for _map_relation
# ---------------------------------------------------------------------------


class TestMapRelation:
    @pytest.mark.parametrize(
        "relation,expected",
        [
            ("uses", EdgeType.CALLS),
            ("implements", EdgeType.IMPLEMENTS),
            ("caused_by", EdgeType.CAUSED_BY),
            ("solved_by", EdgeType.SOLVED_BY),
            ("related_to", EdgeType.RELATED_TO),
            ("depends_on", EdgeType.IMPORTS),
            ("references", EdgeType.REFERENCES),
            ("mentions", EdgeType.MENTIONS),
        ],
    )
    def test_known_relations(self, relation: str, expected: EdgeType):
        assert _map_relation(relation) == expected

    def test_unknown_relation_falls_back_to_related_to(self):
        assert _map_relation("completely_unknown") == EdgeType.RELATED_TO

    def test_case_insensitive(self):
        assert _map_relation("USES") == EdgeType.CALLS
        assert _map_relation("Implements") == EdgeType.IMPLEMENTS

    def test_strips_whitespace(self):
        assert _map_relation("  caused_by  ") == EdgeType.CAUSED_BY


# ---------------------------------------------------------------------------
# Integration-level tests with mocked Gemini client
# ---------------------------------------------------------------------------


class TestLLMExtractor:
    def test_extract_success(self, mock_genai):
        extractor = LLMExtractor(api_key="test-key")
        result = extractor.extract("FastAPI uses OAuth2 for authentication.")

        assert isinstance(result, ExtractedData)
        assert len(result.entities) == 2
        assert len(result.edges) == 1
        assert result.entities[0].name == "FastAPI"
        assert result.edges[0].edge_type == EdgeType.IMPLEMENTS

        # Verify the prompt was passed to the API
        call_args = mock_genai.models.generate_content.call_args
        assert "FastAPI uses OAuth2" in call_args.kwargs["contents"]

    def test_extract_empty_text_returns_empty(self, mock_genai):
        extractor = LLMExtractor(api_key="test-key")

        assert extractor.extract("") == ExtractedData()
        assert extractor.extract("   ") == ExtractedData()
        assert extractor.extract(None) == ExtractedData()  # type: ignore[arg-type]

        # API should not have been called
        mock_genai.models.generate_content.assert_not_called()

    def test_extract_handles_api_error(self, mock_genai):
        mock_genai.models.generate_content.side_effect = RuntimeError("API down")

        extractor = LLMExtractor(api_key="test-key")
        result = extractor.extract("some text")

        assert result.entities == []
        assert result.edges == []

    def test_extract_handles_empty_api_response(self, mock_genai):
        mock_response = MagicMock()
        mock_response.text = None
        mock_genai.models.generate_content.return_value = mock_response

        extractor = LLMExtractor(api_key="test-key")
        result = extractor.extract("some text")

        assert result.entities == []
        assert result.edges == []

    def test_extract_handles_malformed_api_response(self, mock_genai):
        mock_response = MagicMock()
        mock_response.text = "Sure! Here are the entities: ..."
        mock_genai.models.generate_content.return_value = mock_response

        extractor = LLMExtractor(api_key="test-key")
        result = extractor.extract("some text")

        assert result.entities == []
        assert result.edges == []

    def test_confidence_propagation(self, mock_genai):
        """Confidence scores from the LLM should propagate to the models."""
        mock_response = MagicMock()
        mock_response.text = json.dumps(
            {
                "entities": [
                    {"name": "Redis", "type": "technology", "description": "Cache", "confidence": 0.75},
                ],
                "relationships": [
                    {"source": "App", "target": "Redis", "relation": "uses", "confidence": 0.6},
                ],
            }
        )
        mock_genai.models.generate_content.return_value = mock_response

        extractor = LLMExtractor(api_key="test-key")
        result = extractor.extract("The app uses Redis for caching.")

        assert result.entities[0].confidence == 0.75
        assert result.edges[0].confidence == 0.6

    def test_uses_correct_model(self, mock_genai):
        extractor = LLMExtractor(api_key="test-key")
        extractor.extract("some text")

        call_args = mock_genai.models.generate_content.call_args
        assert call_args.kwargs["model"] == "gemini-3.1-flash-lite"

    def test_edge_relation_string_preserved(self, mock_genai):
        """The original relation string from the LLM is stored in edge.relation."""
        extractor = LLMExtractor(api_key="test-key")
        result = extractor.extract("text")

        assert result.edges[0].relation == "implements"


# ---------------------------------------------------------------------------
# Unit tests for caching methods
# ---------------------------------------------------------------------------


class TestLLMExtractorCaching:
    def test_create_document_cache_success(self, mock_genai):
        extractor = LLMExtractor(api_key="test-key")
        document = "x" * 5000  # Above 4096 threshold

        result = extractor.create_document_cache(document)

        assert result == "cachedContents/test-cache-123"
        mock_genai.caches.create.assert_called_once()

    def test_create_document_cache_too_small(self, mock_genai):
        extractor = LLMExtractor(api_key="test-key")
        document = "short text"  # Well below 4096

        result = extractor.create_document_cache(document)

        assert result is None
        mock_genai.caches.create.assert_not_called()

    def test_create_document_cache_api_failure(self, mock_genai):
        mock_genai.caches.create.side_effect = RuntimeError("API error")
        extractor = LLMExtractor(api_key="test-key")
        document = "x" * 5000

        result = extractor.create_document_cache(document)

        assert result is None

    def test_extract_with_cache_success(self, mock_genai):
        extractor = LLMExtractor(api_key="test-key")
        cache_name = "cachedContents/test-cache-123"

        result = extractor.extract_with_cache("some chunk text", cache_name)

        assert isinstance(result, ExtractedData)
        assert len(result.entities) == 2
        call_args = mock_genai.models.generate_content.call_args
        assert call_args.kwargs["config"].cached_content == cache_name

    def test_extract_with_cache_empty_chunk(self, mock_genai):
        extractor = LLMExtractor(api_key="test-key")

        assert extractor.extract_with_cache("", "cache-name") == ExtractedData()
        assert extractor.extract_with_cache("   ", "cache-name") == ExtractedData()
        mock_genai.models.generate_content.assert_not_called()

    def test_extract_with_cache_api_failure(self, mock_genai):
        mock_genai.models.generate_content.side_effect = RuntimeError("API down")
        extractor = LLMExtractor(api_key="test-key")

        result = extractor.extract_with_cache("chunk", "cache-name")

        assert result == ExtractedData()

    def test_delete_cache_success(self, mock_genai):
        extractor = LLMExtractor(api_key="test-key")
        extractor.delete_cache("cachedContents/test-cache-123")

        mock_genai.caches.delete.assert_called_once_with(
            name="cachedContents/test-cache-123",
        )

    def test_delete_cache_failure_silent(self, mock_genai):
        mock_genai.caches.delete.side_effect = RuntimeError("Not found")
        extractor = LLMExtractor(api_key="test-key")

        # Should not raise
        extractor.delete_cache("cachedContents/expired")
