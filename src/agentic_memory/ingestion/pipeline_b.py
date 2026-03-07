# src/agentic_memory/ingestion/pipeline_b.py
from pathlib import Path
from agentic_memory.graph.operations import GraphOperations
from agentic_memory.ingestion.embeddings import EmbeddingService
from agentic_memory.ingestion.structured_parser import parse_structured_doc
from agentic_memory.models.nodes import DocChunk, CodeSymbol
from agentic_memory.models.edges import GraphEdge, EdgeType


def _infer_kind(symbol_name: str) -> str:
    """Infer the kind of a code symbol from its name."""
    if symbol_name.endswith("()"):
        return "function"
    return "class"


class PipelineB:
    """Structure-First ingestion pipeline."""

    def __init__(self, ops: GraphOperations, embedding_service: EmbeddingService | None = None):
        self.ops = ops
        self.embeddings = embedding_service or EmbeddingService()

    async def ingest_document(self, filepath: str | Path) -> dict[str, int]:
        filepath = Path(filepath)
        parsed = parse_structured_doc(filepath)
        stats = {"doc_chunks_created": 0, "code_symbols_created": 0, "edges_created": 0}
        node_id_map: dict[str, str] = {}

        file_path_str = str(filepath)

        # Pass 1: Create nodes
        for item in parsed:
            if item["type"] == "DocChunk":
                embedding = self.embeddings.embed(item["body"])
                chunk = DocChunk(
                    anchor=item["anchor"],
                    file_path=file_path_str,
                    heading=item["heading"],
                    content=item["body"],
                    embedding=embedding,
                    source="pipeline_b",
                )
                node_id = await self.ops.upsert_node("DocChunk", chunk)
                node_id_map[item["anchor"]] = node_id
                stats["doc_chunks_created"] += 1
            elif item["type"] == "CodeSymbol":
                symbol = CodeSymbol(
                    name=item["symbol"],
                    kind=_infer_kind(item["symbol"]),
                    file_path=item["file"],
                    source="pipeline_b",
                )
                node_id = await self.ops.upsert_node("CodeSymbol", symbol)
                node_id_map[item["id"]] = node_id
                stats["code_symbols_created"] += 1

        # Pass 2: Create edges
        for item in parsed:
            if item["type"] != "Edge":
                continue
            source_id = node_id_map.get(item["source"])
            target_id = node_id_map.get(item["target"])
            if source_id and target_id:
                edge = GraphEdge(
                    source_id=source_id,
                    target_id=target_id,
                    edge_type=EdgeType(item["edge_type"]),
                    confidence=1.0,
                    source="pipeline_b",
                )
                await self.ops.create_edge(edge)
                stats["edges_created"] += 1

        return stats
