"""REST API exposing the MemoryGraph API via FastAPI.

Start with:
    uv run python -m agentic_memory.rest_api
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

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
async def _lifespan(app: FastAPI):
    mg = _get_mg()
    await mg.connect()
    try:
        yield
    finally:
        await mg.close()


# ---------------------------------------------------------------------------
# Request/Response models
# ---------------------------------------------------------------------------


class GraphStatusResponse(BaseModel):
    nodes: dict[str, int]
    edges: dict[str, int]
    total_nodes: int
    total_edges: int


class QueryRequest(BaseModel):
    query_text: str
    mode: Literal["LOCAL", "GLOBAL", "HYBRID"] | None = None


class QueryResponse(BaseModel):
    results: list[dict[str, Any]]
    community_summaries: list[dict[str, Any]]
    mode: str


class IngestRequest(BaseModel):
    filepath: str


class RememberRequest(BaseModel):
    content: str
    key: str
    scope: str = "project"
    project: str | None = None


class ConversationRequest(BaseModel):
    session_id: str
    turns: list[dict[str, str]]
    project: str | None = None
    summary: str | None = None
    produced_ids: dict[str, list[str]] | None = None
    discussed_ids: dict[str, list[str]] | None = None


class SessionRequest(BaseModel):
    session_id: str
    messages: list[dict[str, str]]
    project: str | None = None


class FeedbackRequest(BaseModel):
    action: Literal["edge_accepted", "edge_rejected"]
    source_id: str
    target_id: str
    reason: str | None = None


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Agentic Memory",
        description="GraphRAG-based agentic memory system REST API",
        version="0.1.0",
        lifespan=_lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # -----------------------------------------------------------------------
    # Endpoints
    # -----------------------------------------------------------------------

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/status", response_model=GraphStatusResponse)
    async def status():
        return await _get_mg().graph_status()

    @app.post("/query", response_model=QueryResponse)
    async def query(req: QueryRequest):
        qr = await _get_mg().query(req.query_text, mode=req.mode)
        return QueryResponse(
            results=qr.results,
            community_summaries=qr.community_summaries,
            mode=qr.mode,
        )

    @app.post("/ingest")
    async def ingest(req: IngestRequest):
        return await _get_mg().ingest_document(req.filepath)

    @app.post("/remember")
    async def remember(req: RememberRequest):
        node_id = await _get_mg().remember(
            content=req.content,
            key=req.key,
            scope=req.scope,
            project=req.project,
        )
        return {"node_id": node_id}

    @app.post("/session")
    async def ingest_session(req: SessionRequest):
        return await _get_mg().ingest_session(
            req.session_id, req.messages, req.project,
        )

    @app.post("/conversation")
    async def conversation(req: ConversationRequest):
        return await _get_mg().ingest_conversation(
            session_id=req.session_id,
            turns=req.turns,
            project=req.project,
            summary=req.summary,
            produced_ids=req.produced_ids,
            discussed_ids=req.discussed_ids,
        )

    @app.get("/suggestions")
    async def suggestions(max_age_days: int = 7, min_edges: int = 2):
        result = await _get_mg().review_suggestions(
            max_age_days=max_age_days, min_edges=min_edges,
        )
        return {"suggestions": result}

    @app.post("/feedback")
    async def feedback(req: FeedbackRequest):
        fb_id = await _get_mg().feedback(
            action=req.action,
            source_id=req.source_id,
            target_id=req.target_id,
            reason=req.reason,
        )
        return {"feedback_node_id": fb_id}

    @app.get("/nodes/{node_id:path}")
    async def node_details(node_id: str):
        gc = _get_mg().graph_client
        node_records = await gc.execute(
            "MATCH (n) WHERE elementId(n) = $nid "
            "RETURN labels(n) AS labels, properties(n) AS properties",
            {"nid": node_id},
        )
        if not node_records:
            raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found")

        node = node_records[0]

        out_records = await gc.execute(
            "MATCH (n)-[r]->(m) WHERE elementId(n) = $nid "
            "RETURN type(r) AS rel_type, elementId(m) AS target_id, "
            "labels(m) AS target_labels, properties(r) AS rel_properties",
            {"nid": node_id},
        )
        in_records = await gc.execute(
            "MATCH (m)-[r]->(n) WHERE elementId(n) = $nid "
            "RETURN type(r) AS rel_type, elementId(m) AS source_id, "
            "labels(m) AS source_labels, properties(r) AS rel_properties",
            {"nid": node_id},
        )

        # Sanitize embedding vectors
        props = dict(node["properties"])
        for key in list(props.keys()):
            if key == "embedding" and isinstance(props[key], list):
                props[key] = f"<vector dim={len(props[key])}>"

        return {
            "node_id": node_id,
            "labels": node["labels"],
            "properties": props,
            "outgoing_relationships": [
                {
                    "rel_type": r["rel_type"],
                    "target_id": r["target_id"],
                    "target_labels": r["target_labels"],
                    "rel_properties": r["rel_properties"],
                }
                for r in out_records
            ],
            "incoming_relationships": [
                {
                    "rel_type": r["rel_type"],
                    "source_id": r["source_id"],
                    "source_labels": r["source_labels"],
                    "rel_properties": r["rel_properties"],
                }
                for r in in_records
            ],
        }

    @app.get("/communities/{community_id}")
    async def community_details(community_id: str):
        gc = _get_mg().graph_client
        community_records = await gc.execute(
            "MATCH (c:Community {id: $cid}) "
            "RETURN c.id AS id, c.summary AS summary, "
            "c.member_count AS member_count, c.generated_at AS generated_at",
            {"cid": community_id},
        )
        if not community_records:
            raise HTTPException(
                status_code=404,
                detail=f"Community '{community_id}' not found",
            )

        community = community_records[0]

        member_records = await gc.execute(
            "MATCH (m)-[:BELONGS_TO]->(c:Community {id: $cid}) "
            "RETURN elementId(m) AS node_id, labels(m) AS labels, "
            "m.name AS name",
            {"cid": community_id},
        )

        return {
            "id": community["id"],
            "summary": community["summary"],
            "member_count": community["member_count"],
            "generated_at": (
                str(community["generated_at"])
                if community["generated_at"] is not None
                else None
            ),
            "members": [
                {
                    "node_id": r["node_id"],
                    "labels": r["labels"],
                    "name": r["name"],
                }
                for r in member_records
            ],
        }

    # -----------------------------------------------------------------------
    # Global exception handler
    # -----------------------------------------------------------------------

    @app.exception_handler(Exception)
    async def global_exception_handler(request, exc):
        logger.exception("Unhandled exception in %s %s", request.method, request.url.path)
        from fastapi.responses import JSONResponse
        return JSONResponse(
            status_code=500,
            content={"detail": f"{type(exc).__name__}: {exc}"},
        )

    return app


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("agentic_memory.rest_api:app", host="0.0.0.0", port=8000, reload=True)
