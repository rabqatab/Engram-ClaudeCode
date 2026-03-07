"""Pydantic models for knowledge graph node types."""

from datetime import UTC, datetime
from typing import Optional


def _utcnow() -> datetime:
    """Return current UTC time (timezone-aware)."""
    return datetime.now(UTC)

from pydantic import BaseModel, Field, field_validator


class NodeBase(BaseModel):
    """Base model for all graph nodes ingested via pipelines."""

    embedding: Optional[list[float]] = None
    source: str = "pipeline_b"
    created_at: datetime = Field(default_factory=_utcnow)

    def to_neo4j_properties(self) -> dict:
        """Serialize to a dict suitable for Neo4j, excluding None values."""
        data = self.model_dump(exclude_none=True)
        for key, val in data.items():
            if isinstance(val, datetime):
                data[key] = val.isoformat()
        return data


class CodeSymbol(NodeBase):
    """A code symbol extracted from the codebase (function, class, etc.)."""

    name: str
    kind: str
    file_path: str
    signature: Optional[str] = None
    last_verified: Optional[datetime] = None
    status: Optional[str] = None


class DocChunk(NodeBase):
    """A chunk of documentation with a unique anchor."""

    anchor: str
    file_path: str
    heading: str
    content: str
    chunk_type: Optional[str] = None

    @field_validator("anchor")
    @classmethod
    def anchor_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("anchor must not be empty")
        return v


class Entity(NodeBase):
    """A named entity extracted from text (technology, person, concept, etc.)."""

    name: str
    entity_type: str
    description: str
    confidence: float = Field(ge=0.0, le=1.0)


class Memory(NodeBase):
    """A user preference or learned fact persisted across sessions."""

    key: str
    content: str
    scope: str = "project"
    project: Optional[str] = None
    last_accessed: Optional[datetime] = None


class Community(BaseModel):
    """A community detected via graph clustering (e.g., Leiden algorithm)."""

    id: str
    level: int = 0
    summary: str
    member_count: int
    embedding: Optional[list[float]] = None
    generated_at: datetime = Field(default_factory=_utcnow)

    def to_neo4j_properties(self) -> dict:
        """Serialize to a dict suitable for Neo4j, excluding None values."""
        data = self.model_dump(exclude_none=True)
        for key, val in data.items():
            if isinstance(val, datetime):
                data[key] = val.isoformat()
        return data


class Conversation(BaseModel):
    """A conversation session with the user."""

    session_id: str
    project: Optional[str] = None
    started_at: datetime = Field(default_factory=_utcnow)
    summary: Optional[str] = None
    embedding: Optional[list[float]] = None

    def to_neo4j_properties(self) -> dict:
        """Serialize to a dict suitable for Neo4j, excluding None values."""
        data = self.model_dump(exclude_none=True)
        for key, val in data.items():
            if isinstance(val, datetime):
                data[key] = val.isoformat()
        return data


class ConversationTurn(BaseModel):
    """A single turn (message) within a conversation."""

    turn_id: str
    session_id: str
    role: str
    content_summary: str
    embedding: Optional[list[float]] = None
    timestamp: datetime = Field(default_factory=_utcnow)

    def to_neo4j_properties(self) -> dict:
        """Serialize to a dict suitable for Neo4j, excluding None values."""
        data = self.model_dump(exclude_none=True)
        for key, val in data.items():
            if isinstance(val, datetime):
                data[key] = val.isoformat()
        return data


class Feedback(BaseModel):
    """User feedback on a graph element (edge, node, retrieval result)."""

    action: str
    target_id: str
    reason: Optional[str] = None
    created_at: datetime = Field(default_factory=_utcnow)

    def to_neo4j_properties(self) -> dict:
        """Serialize to a dict suitable for Neo4j, excluding None values."""
        data = self.model_dump(exclude_none=True)
        for key, val in data.items():
            if isinstance(val, datetime):
                data[key] = val.isoformat()
        return data
