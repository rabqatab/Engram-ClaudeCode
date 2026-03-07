# src/agentic_memory/mcp_server.py
"""MCP server exposing the MemoryGraph API as tools.

Start with:
    uv run python -m agentic_memory.mcp_server
"""
from __future__ import annotations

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
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    mcp.run()
