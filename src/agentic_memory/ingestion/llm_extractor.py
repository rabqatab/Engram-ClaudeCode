"""LLM-based entity and relationship extraction using Gemini.

Complements the deterministic structured parser by handling unstructured text.
Uses Gemini 3.1 Flash Lite to extract entities and relationships, then maps
them onto the project's Entity and GraphEdge models.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

from google import genai
from google.genai import types

from agentic_memory.config import settings
from agentic_memory.models.edges import EdgeType, GraphEdge
from agentic_memory.models.nodes import Entity

logger = logging.getLogger(__name__)

EXTRACTION_PROMPT = """
Given the following text, extract all entities and relationships.

Entities: people, technologies, concepts, patterns, decisions, bugs
Relationships: uses, implements, caused_by, solved_by, related_to, depends_on, references, mentions

Return ONLY raw JSON with no markdown formatting, no code fences, and no explanation.
{
  "entities": [{"name": "...", "type": "...", "description": "..."}],
  "relationships": [
    {"source": "...", "target": "...", "relation": "...", "confidence": 0.0-1.0}
  ]
}
"""

# Map free-form relation strings from the LLM to our EdgeType enum.
_RELATION_MAP: dict[str, EdgeType] = {
    "uses": EdgeType.CALLS,
    "implements": EdgeType.IMPLEMENTS,
    "caused_by": EdgeType.CAUSED_BY,
    "solved_by": EdgeType.SOLVED_BY,
    "related_to": EdgeType.RELATED_TO,
    "depends_on": EdgeType.IMPORTS,
    "references": EdgeType.REFERENCES,
    "mentions": EdgeType.MENTIONS,
}


@dataclass
class ExtractedData:
    """Container for entities and edges extracted by the LLM."""

    entities: list[Entity] = field(default_factory=list)
    edges: list[GraphEdge] = field(default_factory=list)


def _map_relation(relation: str) -> EdgeType:
    """Convert a free-form relation string to an EdgeType enum value.

    Falls back to RELATED_TO for unrecognised relation strings.
    """
    key = relation.strip().lower().replace(" ", "_")
    return _RELATION_MAP.get(key, EdgeType.RELATED_TO)


def _strip_code_fence(text: str) -> str:
    """Remove markdown code fences if the LLM wraps its JSON response."""
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        # Drop the opening fence line (e.g. ```json)
        inner = lines[1:] if len(lines) > 1 else lines
        # Drop trailing ``` if present
        if inner and inner[-1].strip() == "```":
            inner = inner[:-1]
        return "\n".join(inner)
    return stripped


def _parse_response(text: str) -> ExtractedData:
    """Parse the JSON response from the LLM into ExtractedData.

    Handles malformed JSON gracefully by returning empty results.
    """
    try:
        data = json.loads(_strip_code_fence(text))
    except json.JSONDecodeError:
        logger.warning("LLM returned malformed JSON, returning empty results")
        return ExtractedData()

    if not isinstance(data, dict):
        logger.warning("LLM response is not a JSON object, returning empty results")
        return ExtractedData()

    entities: list[Entity] = []
    raw_entities = data.get("entities", [])
    if not isinstance(raw_entities, list):
        raw_entities = []

    for raw in raw_entities:
        if not isinstance(raw, dict):
            continue
        name = raw.get("name", "").strip()
        if not name:
            continue
        entities.append(
            Entity(
                name=name,
                entity_type=raw.get("type", "concept"),
                description=raw.get("description", ""),
                confidence=_clamp_confidence(raw.get("confidence", 1.0)),
                source="llm_extractor",
            )
        )

    edges: list[GraphEdge] = []
    raw_relationships = data.get("relationships", [])
    if not isinstance(raw_relationships, list):
        raw_relationships = []

    for raw in raw_relationships:
        if not isinstance(raw, dict):
            continue
        source_name = raw.get("source", "").strip()
        target_name = raw.get("target", "").strip()
        if not source_name or not target_name:
            continue
        edges.append(
            GraphEdge(
                source_id=source_name,
                target_id=target_name,
                edge_type=_map_relation(raw.get("relation", "related_to")),
                confidence=_clamp_confidence(raw.get("confidence", 1.0)),
                source="llm_extractor",
                relation=raw.get("relation"),
            )
        )

    return ExtractedData(entities=entities, edges=edges)


def _clamp_confidence(value: object) -> float:
    """Clamp a confidence value to [0.0, 1.0], defaulting to 1.0 on failure."""
    try:
        f = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 1.0
    return max(0.0, min(1.0, f))


class LLMExtractor:
    """Extract entities and relationships from unstructured text using Gemini."""

    def __init__(self, api_key: str | None = None):
        self._client = genai.Client(api_key=api_key or settings.gemini_api_key)
        self._model = settings.gemini_extraction_model

    def extract(self, text: str) -> ExtractedData:
        """Call Gemini to extract entities and relationships from *text*.

        Returns an ExtractedData instance.  On empty input or API errors the
        result will contain empty lists rather than raising.
        """
        if not text or not text.strip():
            return ExtractedData()

        prompt = EXTRACTION_PROMPT + "\n\nText:\n" + text

        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=prompt,
            )
        except Exception:
            logger.exception("Gemini API call failed")
            return ExtractedData()

        raw_text = response.text
        if not raw_text:
            logger.warning("Gemini returned empty response")
            return ExtractedData()

        return _parse_response(raw_text)

    def create_document_cache(
        self, document_text: str, *, ttl: str = "300s",
    ) -> str | None:
        """Cache EXTRACTION_PROMPT + full document for multi-chunk extraction.

        Returns cache name on success, None if document is too small (<4096 chars)
        or cache creation fails.
        """
        if len(document_text) < 4096:
            return None
        try:
            cache = self._client.caches.create(
                model=self._model,
                config=types.CreateCachedContentConfig(
                    contents=[document_text],
                    system_instruction=EXTRACTION_PROMPT,
                    ttl=ttl,
                ),
            )
            return cache.name
        except Exception:
            logger.warning("Failed to create document cache, falling back to uncached")
            return None

    def extract_with_cache(self, chunk: str, cache_name: str) -> ExtractedData:
        """Extract entities from a chunk using a cached document context."""
        if not chunk or not chunk.strip():
            return ExtractedData()
        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=f"Extract entities and relationships from this chunk:\n\n{chunk}",
                config=types.GenerateContentConfig(
                    cached_content=cache_name,
                ),
            )
        except Exception:
            logger.exception("Cached Gemini API call failed")
            return ExtractedData()
        raw_text = response.text
        if not raw_text:
            return ExtractedData()
        return _parse_response(raw_text)

    def delete_cache(self, cache_name: str) -> None:
        """Delete an explicit cache after use."""
        try:
            self._client.caches.delete(name=cache_name)
        except Exception:
            logger.debug("Cache deletion failed (may have expired): %s", cache_name)
