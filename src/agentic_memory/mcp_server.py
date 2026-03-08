# src/agentic_memory/mcp_server.py
"""MCP server exposing the MemoryGraph API as tools.

Start with:
    uv run python -m agentic_memory.mcp_server
"""
from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import Any, Literal

from mcp.server.fastmcp import FastMCP

from agentic_memory.api import MemoryGraph

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level MemoryGraph instance (replaced in tests)
# ---------------------------------------------------------------------------
_mg: MemoryGraph | None = None


def _get_mg() -> MemoryGraph:
    global _mg
    if _mg is None:
        _mg = MemoryGraph()
    return _mg


# ---------------------------------------------------------------------------
# Lifespan: connect on startup, close on shutdown
# ---------------------------------------------------------------------------
@asynccontextmanager
async def _lifespan(server: FastMCP):
    mg = _get_mg()
    await mg.connect()
    try:
        yield {}
    finally:
        await mg.close()


mcp = FastMCP(
    name="agentic-memory",
    instructions="GraphRAG-based agentic memory system. Query, ingest, and manage a knowledge graph.",
    lifespan=_lifespan,
)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@mcp.tool()
async def memory_query(
    query_text: str,
    mode: Literal["LOCAL", "GLOBAL", "HYBRID"] | None = None,
) -> dict[str, Any]:
    """Query the knowledge graph.

    Args:
        query_text: Natural-language query string.
        mode: Retrieval mode — "LOCAL", "GLOBAL", or "HYBRID".
              When omitted the system auto-classifies.

    Returns:
        Dict with keys: results, community_summaries, mode.
    """
    try:
        qr = await _get_mg().query(query_text, mode=mode)
        return {
            "results": qr.results,
            "community_summaries": qr.community_summaries,
            "mode": qr.mode,
        }
    except Exception as exc:
        logger.exception("memory_query failed")
        return {"error": f"{type(exc).__name__}: {exc}"}


@mcp.tool()
async def memory_ingest(filepath: str) -> dict[str, Any]:
    """Ingest a document into the knowledge graph.

    Args:
        filepath: Absolute path to the document to ingest.

    Returns:
        Dict with ingestion statistics (doc_chunks_created, etc.).
    """
    try:
        return await _get_mg().ingest_document(filepath)
    except Exception as exc:
        logger.exception("memory_ingest failed")
        return {"error": f"{type(exc).__name__}: {exc}"}


@mcp.tool()
async def memory_remember(
    content: str,
    key: str,
    scope: str = "project",
    project: str | None = None,
) -> dict[str, Any]:
    """Store a memory in the knowledge graph.

    Args:
        content: The memory content to store.
        key: A unique key for the memory (used for upsert).
        scope: Scope of the memory — "project" or "global".
        project: Optional project name for project-scoped memories.

    Returns:
        Dict with the node_id of the created/updated Memory node.
    """
    try:
        node_id = await _get_mg().remember(
            content=content, key=key, scope=scope, project=project,
        )
        return {"node_id": node_id}
    except Exception as exc:
        logger.exception("memory_remember failed")
        return {"error": f"{type(exc).__name__}: {exc}"}


@mcp.tool()
async def memory_graph_status() -> dict[str, Any]:
    """Return graph statistics (node counts, edge counts).

    Returns:
        Dict with keys: nodes (label->count), edges (type->count),
        total_nodes, total_edges.
    """
    try:
        return await _get_mg().graph_status()
    except Exception as exc:
        logger.exception("memory_graph_status failed")
        return {"error": f"{type(exc).__name__}: {exc}"}


@mcp.tool()
async def memory_review_suggestions(
    max_age_days: int = 7,
    min_edges: int = 2,
) -> dict[str, Any]:
    """Return edge suggestions for human review.

    Args:
        max_age_days: Only consider nodes created in the last N days.
        min_edges: Nodes with fewer than this many edges are "lonely".

    Returns:
        Dict with a "suggestions" list of suggestion dicts.
    """
    try:
        suggestions = await _get_mg().review_suggestions(
            max_age_days=max_age_days, min_edges=min_edges,
        )
        return {"suggestions": suggestions}
    except Exception as exc:
        logger.exception("memory_review_suggestions failed")
        return {"error": f"{type(exc).__name__}: {exc}"}


@mcp.tool()
async def memory_ingest_session(
    session_id: str,
    messages: str,  # JSON-encoded list of {role, content}
    project: str | None = None,
) -> dict[str, Any]:
    """Ingest a Claude Code session transcript into the knowledge graph.

    Args:
        session_id: Unique session identifier.
        messages: JSON-encoded list of dicts with "role" and "content" keys.
        project: Optional project name.

    Returns:
        Dict with counts: turns_created, entities_extracted, edges_created.
    """
    try:
        parsed = json.loads(messages)
        result = await _get_mg().ingest_session(session_id, parsed, project)
        return result
    except json.JSONDecodeError as exc:
        return {"error": f"Invalid JSON: {exc}"}
    except Exception as exc:
        logger.exception("memory_ingest_session failed")
        return {"error": f"{type(exc).__name__}: {exc}"}


@mcp.tool()
async def memory_feedback(
    action: Literal["edge_accepted", "edge_rejected"],
    source_id: str,
    target_id: str,
    reason: str | None = None,
) -> dict[str, Any]:
    """Record feedback on an edge suggestion.

    Args:
        action: Feedback action — "edge_accepted" or "edge_rejected".
        source_id: Element ID of the source node.
        target_id: Element ID of the target node.
        reason: Optional reason for the decision.

    Returns:
        Dict with the feedback_node_id.
    """
    try:
        fb_id = await _get_mg().feedback(
            action=action,
            source_id=source_id,
            target_id=target_id,
            reason=reason,
        )
        return {"feedback_node_id": fb_id}
    except Exception as exc:
        logger.exception("memory_feedback failed")
        return {"error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# Resources
# ---------------------------------------------------------------------------


@mcp.resource(
    "memory://graph/stats",
    name="graph_stats",
    description="Graph statistics — node counts and edge counts by label/type.",
    mime_type="application/json",
)
async def resource_graph_stats() -> str:
    """Return graph statistics as JSON."""
    try:
        stats = await _get_mg().graph_status()
        return json.dumps(stats, default=str)
    except Exception as exc:
        logger.exception("resource_graph_stats failed")
        return json.dumps({"error": f"{type(exc).__name__}: {exc}"})


@mcp.resource(
    "memory://communities/{community_id}",
    name="community_details",
    description="Community details by ID — summary, member count, and member nodes.",
    mime_type="application/json",
)
async def resource_community_details(community_id: str) -> str:
    """Return community details and its members as JSON."""
    try:
        gc = _get_mg().graph_client
        # Fetch the community node
        community_records = await gc.execute(
            "MATCH (c:Community {id: $cid}) "
            "RETURN c.id AS id, c.summary AS summary, "
            "c.member_count AS member_count, c.generated_at AS generated_at",
            {"cid": community_id},
        )
        if not community_records:
            return json.dumps({"error": f"Community '{community_id}' not found"})

        community = community_records[0]

        # Fetch members connected via BELONGS_TO
        member_records = await gc.execute(
            "MATCH (m)-[:BELONGS_TO]->(c:Community {id: $cid}) "
            "RETURN elementId(m) AS node_id, labels(m) AS labels, "
            "m.name AS name",
            {"cid": community_id},
        )
        members = [
            {"node_id": r["node_id"], "labels": r["labels"], "name": r["name"]}
            for r in member_records
        ]

        result = {
            "id": community["id"],
            "summary": community["summary"],
            "member_count": community["member_count"],
            "generated_at": str(community["generated_at"])
            if community["generated_at"] is not None
            else None,
            "members": members,
        }
        return json.dumps(result, default=str)
    except Exception as exc:
        logger.exception("resource_community_details failed")
        return json.dumps({"error": f"{type(exc).__name__}: {exc}"})


@mcp.resource(
    "memory://nodes/{node_id}",
    name="node_details",
    description="Node details by element ID — labels, properties, and relationships.",
    mime_type="application/json",
)
async def resource_node_details(node_id: str) -> str:
    """Return node details and its relationships as JSON."""
    try:
        gc = _get_mg().graph_client
        # Fetch node properties
        node_records = await gc.execute(
            "MATCH (n) WHERE elementId(n) = $nid "
            "RETURN labels(n) AS labels, properties(n) AS properties",
            {"nid": node_id},
        )
        if not node_records:
            return json.dumps({"error": f"Node '{node_id}' not found"})

        node = node_records[0]

        # Fetch outgoing relationships
        out_records = await gc.execute(
            "MATCH (n)-[r]->(m) WHERE elementId(n) = $nid "
            "RETURN type(r) AS rel_type, elementId(m) AS target_id, "
            "labels(m) AS target_labels, properties(r) AS rel_properties",
            {"nid": node_id},
        )
        # Fetch incoming relationships
        in_records = await gc.execute(
            "MATCH (m)-[r]->(n) WHERE elementId(n) = $nid "
            "RETURN type(r) AS rel_type, elementId(m) AS source_id, "
            "labels(m) AS source_labels, properties(r) AS rel_properties",
            {"nid": node_id},
        )

        outgoing = [
            {
                "rel_type": r["rel_type"],
                "target_id": r["target_id"],
                "target_labels": r["target_labels"],
                "rel_properties": r["rel_properties"],
            }
            for r in out_records
        ]
        incoming = [
            {
                "rel_type": r["rel_type"],
                "source_id": r["source_id"],
                "source_labels": r["source_labels"],
                "rel_properties": r["rel_properties"],
            }
            for r in in_records
        ]

        # Sanitize properties — remove embedding vectors (large float lists)
        props = dict(node["properties"])
        for key in list(props.keys()):
            if key == "embedding" and isinstance(props[key], list):
                props[key] = f"<vector dim={len(props[key])}>"

        result = {
            "node_id": node_id,
            "labels": node["labels"],
            "properties": props,
            "outgoing_relationships": outgoing,
            "incoming_relationships": incoming,
        }
        return json.dumps(result, default=str)
    except Exception as exc:
        logger.exception("resource_node_details failed")
        return json.dumps({"error": f"{type(exc).__name__}: {exc}"})


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    mcp.run()
