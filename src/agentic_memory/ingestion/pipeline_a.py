"""LLM-Only ingestion pipeline (Pipeline A).

Processes ALL content through LLM extraction, following the MS-GraphRAG
approach. This contrasts with Pipeline B which uses a deterministic parser
for structured documents.

Pipeline flow:
1. Chunk text (fixed-size with overlap)
2. LLM extraction (entities + relationships per chunk)
3. Entity resolution (deduplicate by case-insensitive name match)
4. Neo4j upsert (entities + edges tagged with source="pipeline_a")
5. Embed entities
6. Community detection (Leiden algorithm)
7. Community summarization
"""

from __future__ import annotations

import logging
from pathlib import Path

from agentic_memory.community.detection import CommunityDetector
from agentic_memory.community.summarizer import CommunitySummarizer
from agentic_memory.config import settings
from agentic_memory.graph.operations import GraphOperations
from agentic_memory.ingestion.embeddings import EmbeddingService
from agentic_memory.ingestion.llm_extractor import ExtractedData, LLMExtractor
from agentic_memory.maintenance.evolution import EvolutionEngine
from agentic_memory.models.edges import GraphEdge
from agentic_memory.models.nodes import Entity

logger = logging.getLogger(__name__)

# Default chunking parameters
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split *text* into fixed-size chunks with overlap.

    Args:
        text: The input text to chunk.
        chunk_size: Maximum number of characters per chunk.
        overlap: Number of overlapping characters between consecutive chunks.

    Returns:
        A list of text chunks.  Empty input yields an empty list.

    Raises:
        ValueError: If *overlap* >= *chunk_size* (would cause zero/negative stride).
    """
    if not text or not text.strip():
        return []

    if overlap >= chunk_size:
        raise ValueError(
            f"overlap ({overlap}) must be less than chunk_size ({chunk_size})"
        )

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def resolve_entities(
    entities: list[Entity],
) -> list[Entity]:
    """Deduplicate entities by case-insensitive name match.

    When two entities share the same name (ignoring case):
    - Descriptions are concatenated (separated by a space)
    - The highest confidence score is kept
    - The first-seen entity_type is preserved

    Args:
        entities: The raw list of entities (may contain duplicates).

    Returns:
        A deduplicated list of Entity objects with ``source="pipeline_a"``.
    """
    seen: dict[str, Entity] = {}

    for entity in entities:
        key = entity.name.lower()
        if key in seen:
            existing = seen[key]
            # Merge descriptions
            merged_desc = existing.description
            if entity.description and entity.description not in merged_desc:
                merged_desc = f"{merged_desc} {entity.description}".strip()
            # Keep highest confidence
            merged_confidence = max(existing.confidence, entity.confidence)
            seen[key] = Entity(
                name=existing.name,
                entity_type=existing.entity_type,
                description=merged_desc,
                confidence=merged_confidence,
                source="pipeline_a",
            )
        else:
            seen[key] = Entity(
                name=entity.name,
                entity_type=entity.entity_type,
                description=entity.description,
                confidence=entity.confidence,
                source="pipeline_a",
            )

    return list(seen.values())


class PipelineA:
    """LLM-Only ingestion pipeline.

    Composes existing components to process text through LLM extraction,
    entity resolution, graph upsert, embedding, community detection,
    and community summarization.
    """

    def __init__(
        self,
        ops: GraphOperations,
        extractor: LLMExtractor,
        embedding_service: EmbeddingService | None = None,
        community_detector: CommunityDetector | None = None,
        community_summarizer: CommunitySummarizer | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        evolution_engine: EvolutionEngine | None = None,
    ):
        self.ops = ops
        self.extractor = extractor
        self.embeddings = embedding_service or EmbeddingService()
        self.community_detector = community_detector
        self.community_summarizer = community_summarizer
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.evolution_engine = evolution_engine

    async def ingest_text(self, text: str) -> dict[str, int]:
        """Ingest raw text through the full LLM-only pipeline.

        Args:
            text: The raw text to ingest.

        Returns:
            A stats dict with counts for each pipeline stage.
        """
        stats: dict[str, int] = {
            "chunks": 0,
            "entities_extracted": 0,
            "entities_resolved": 0,
            "edges_created": 0,
            "entities_embedded": 0,
            "communities_detected": 0,
            "communities_summarized": 0,
        }

        # Step 1: Chunk text
        chunks = chunk_text(text, self.chunk_size, self.chunk_overlap)
        stats["chunks"] = len(chunks)
        logger.info("Split text into %d chunks", len(chunks))

        if not chunks:
            return stats

        # Step 2: LLM extraction per chunk (with caching for multi-chunk documents)
        all_entities: list[Entity] = []
        all_edges: list[GraphEdge] = []

        cache_name = (
            self.extractor.create_document_cache(text) if len(chunks) > 1 else None
        )

        try:
            for i, chunk in enumerate(chunks):
                logger.debug("Extracting from chunk %d/%d", i + 1, len(chunks))
                if cache_name:
                    extracted = self.extractor.extract_with_cache(chunk, cache_name)
                else:
                    extracted = self.extractor.extract(chunk)
                all_entities.extend(extracted.entities)
                all_edges.extend(extracted.edges)
        finally:
            if cache_name:
                self.extractor.delete_cache(cache_name)

        stats["entities_extracted"] = len(all_entities)
        logger.info(
            "Extracted %d entities and %d edges from %d chunks",
            len(all_entities),
            len(all_edges),
            len(chunks),
        )

        # Step 3: Entity resolution
        resolved = resolve_entities(all_entities)
        stats["entities_resolved"] = len(resolved)
        logger.info(
            "Resolved %d entities down to %d",
            len(all_entities),
            len(resolved),
        )

        # Steps 4+5: Embed entities, then upsert with embeddings in one pass
        name_to_id: dict[str, str] = {}

        if resolved:
            texts = [
                f"{e.name} ({e.entity_type}): {e.description}" for e in resolved
            ]
            embeddings = self.embeddings.embed_batch(texts)

            for entity, embedding in zip(resolved, embeddings):
                entity_with_emb = Entity(
                    name=entity.name,
                    entity_type=entity.entity_type,
                    description=entity.description,
                    confidence=entity.confidence,
                    source="pipeline_a",
                    embedding=embedding,
                )
                node_id = await self.ops.upsert_node("Entity", entity_with_emb)
                name_to_id[entity.name.lower()] = node_id
                stats["entities_embedded"] += 1

        logger.info("Upserted and embedded %d entities", stats["entities_embedded"])

        # Step 5b: Memory evolution (enrich neighbors of newly ingested entities)
        if self.evolution_engine and settings.evolution_enabled:
            for entity in resolved:
                node_id = name_to_id.get(entity.name.lower())
                if node_id:
                    evolved = await self.evolution_engine.evolve_neighbors(
                        node_id, entity.name, entity.description or "",
                    )
                    stats["neighbors_evolved"] = stats.get("neighbors_evolved", 0) + evolved

        # Upsert edges, remapping source/target names to element IDs
        for edge in all_edges:
            source_id = name_to_id.get(edge.source_id.lower())
            target_id = name_to_id.get(edge.target_id.lower())
            if source_id and target_id:
                tagged_edge = GraphEdge(
                    source_id=source_id,
                    target_id=target_id,
                    edge_type=edge.edge_type,
                    confidence=edge.confidence,
                    source="pipeline_a",
                    relation=edge.relation,
                )
                await self.ops.create_edge(tagged_edge)
                stats["edges_created"] += 1
            else:
                logger.debug(
                    "Skipping edge %s -> %s: entity not found in resolved set",
                    edge.source_id,
                    edge.target_id,
                )

        # Step 6: Community detection
        if self.community_detector:
            community_ids = await self.community_detector.detect(level=0)
            stats["communities_detected"] = len(community_ids)
            logger.info("Detected %d communities", len(community_ids))

        # Step 7: Community summarization
        if self.community_summarizer:
            count = await self.community_summarizer.summarize_all()
            stats["communities_summarized"] = count
            logger.info("Summarized %d communities", count)

        return stats

    async def ingest_file(self, filepath: str | Path) -> dict[str, int]:
        """Read a file and ingest its contents through the LLM-only pipeline.

        Args:
            filepath: Path to the file to ingest.

        Returns:
            A stats dict with counts for each pipeline stage.
        """
        filepath = Path(filepath)
        logger.info("Ingesting file: %s", filepath)
        text = filepath.read_text(encoding="utf-8")
        return await self.ingest_text(text)
