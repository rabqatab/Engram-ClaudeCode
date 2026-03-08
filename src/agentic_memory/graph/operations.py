"""CRUD operations for the knowledge graph."""

from datetime import UTC, datetime
from typing import Any

from agentic_memory.graph.client import GraphClient
from agentic_memory.models.nodes import NodeBase
from agentic_memory.models.edges import GraphEdge

LABEL_KEYS: dict[str, list[str]] = {
    "CodeSymbol": ["file_path", "name"],
    "DocChunk": ["file_path", "anchor"],
    "Entity": ["name"],
    "Memory": ["key"],
    "Community": ["id"],
    "Conversation": ["session_id"],
    "ConversationTurn": ["turn_id"],
    "Feedback": ["target_id", "action"],
}


class GraphOperations:
    def __init__(self, client: GraphClient):
        self.client = client

    async def upsert_node(self, label: str, node: NodeBase | Any) -> str:
        """Insert or update a node, returning its element ID."""
        props = node.to_neo4j_properties()
        keys = LABEL_KEYS.get(label, [])
        if not keys:
            raise ValueError(f"Unknown label: {label}")

        merge_clause = ", ".join(f"{k}: $props.{k}" for k in keys)
        query = f"""
            MERGE (n:{label} {{{merge_clause}}})
            SET n += $props
            RETURN elementId(n) AS id
        """
        records = await self.client.execute_write(query, {"props": props})
        return records[0]["id"]

    async def create_edge(self, edge: GraphEdge) -> None:
        """Create or update an edge between two nodes."""
        props = edge.to_neo4j_properties()
        edge_type = edge.edge_type.value
        query = f"""
            MATCH (a) WHERE elementId(a) = $source_id
            MATCH (b) WHERE elementId(b) = $target_id
            MERGE (a)-[r:{edge_type}]->(b)
            SET r += $props
        """
        await self.client.execute_write(query, {
            "source_id": edge.source_id,
            "target_id": edge.target_id,
            "props": props,
        })

    async def get_node(self, node_id: str) -> dict[str, Any] | None:
        """Retrieve a node's properties by its element ID."""
        records = await self.client.execute(
            "MATCH (n) WHERE elementId(n) = $id RETURN properties(n) AS props",
            {"id": node_id},
        )
        return records[0]["props"] if records else None

    async def traverse(
        self, start_id: str, max_hops: int = 2, min_confidence: float = 0.0,
        as_of: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Traverse neighbors up to max_hops away, filtering by edge confidence.

        Parameters
        ----------
        as_of:
            When provided, include only edges valid at this point in time.
            When ``None`` (default), include only currently-valid edges
            (``valid_until IS NULL``).
        """
        if as_of is not None:
            temporal_filter = """
            AND ALL(r IN rels WHERE
                coalesce(r.confidence, 1.0) >= $min_conf
                AND (r.valid_until IS NULL OR r.valid_until > $as_of)
                AND r.valid_from <= $as_of
            )"""
            params: dict[str, Any] = {
                "start_id": start_id,
                "min_conf": min_confidence,
                "as_of": as_of.isoformat(),
            }
        else:
            temporal_filter = """
            AND ALL(r IN rels WHERE
                coalesce(r.confidence, 1.0) >= $min_conf
                AND r.valid_until IS NULL
            )"""
            params = {"start_id": start_id, "min_conf": min_confidence}

        query = f"""
            MATCH path = (start)-[rels*1..{max_hops}]-(neighbor)
            WHERE elementId(start) = $start_id
            {temporal_filter}
            WITH DISTINCT neighbor, min(length(path)) AS distance
            RETURN elementId(neighbor) AS id,
                   labels(neighbor) AS labels,
                   properties(neighbor) AS props,
                   distance
            ORDER BY distance
        """
        return await self.client.execute(query, params)

    async def vector_search(
        self, index_name: str, query_vector: list[float], top_k: int = 10,
    ) -> list[dict[str, Any]]:
        """Perform a vector similarity search on the given index."""
        query = """
            CALL db.index.vector.queryNodes($index, $k, $vector)
            YIELD node, score
            RETURN elementId(node) AS id,
                   labels(node) AS labels,
                   properties(node) AS props,
                   score
            ORDER BY score DESC
        """
        return await self.client.execute(
            query, {"index": index_name, "k": top_k, "vector": query_vector}
        )

    async def invalidate_edge(
        self, source_id: str, target_id: str, edge_type: str,
    ) -> bool:
        """Set valid_until=now() on a specific edge. Returns True if matched."""
        now_iso = datetime.now(UTC).isoformat()
        query = f"""
            MATCH (a)-[r:{edge_type}]->(b)
            WHERE elementId(a) = $source_id AND elementId(b) = $target_id
              AND r.valid_until IS NULL
            SET r.valid_until = $now
            RETURN count(r) AS updated
        """
        records = await self.client.execute_write(query, {
            "source_id": source_id,
            "target_id": target_id,
            "now": now_iso,
        })
        return records[0]["updated"] > 0

    async def invalidate_edges_for_node(self, node_id: str) -> int:
        """Invalidate all currently-valid edges touching a node. Returns count."""
        now_iso = datetime.now(UTC).isoformat()
        query = """
            MATCH (n)-[r]-()
            WHERE elementId(n) = $node_id AND r.valid_until IS NULL
            SET r.valid_until = $now
            RETURN count(r) AS updated
        """
        records = await self.client.execute_write(query, {
            "node_id": node_id,
            "now": now_iso,
        })
        return records[0]["updated"]
