"""Pydantic models for knowledge graph edge types."""

from datetime import UTC, datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


def _utcnow() -> datetime:
    """Return current UTC time (timezone-aware)."""
    return datetime.now(UTC)


class EdgeType(str, Enum):
    """All relationship types used in the knowledge graph."""

    REFERENCES = "REFERENCES"
    LINKS_TO_CODE = "LINKS_TO_CODE"
    DOCUMENTED_IN = "DOCUMENTED_IN"
    CALLS = "CALLS"
    IMPORTS = "IMPORTS"
    DEFINED_IN = "DEFINED_IN"
    RELATED_TO = "RELATED_TO"
    MENTIONS = "MENTIONS"
    IMPLEMENTS = "IMPLEMENTS"
    CAUSED_BY = "CAUSED_BY"
    SOLVED_BY = "SOLVED_BY"
    SUPERSEDES = "SUPERSEDES"
    BELONGS_TO = "BELONGS_TO"
    PARENT_OF = "PARENT_OF"
    DERIVED_FROM = "DERIVED_FROM"
    PART_OF = "PART_OF"
    NEXT = "NEXT"
    PRODUCED = "PRODUCED"
    DISCUSSED = "DISCUSSED"
    RESULTED_IN = "RESULTED_IN"


class GraphEdge(BaseModel):
    """A typed, weighted edge between two nodes in the knowledge graph."""

    source_id: str
    target_id: str
    edge_type: EdgeType
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source: str = "pipeline_b"
    relation: Optional[str] = None
    created_at: datetime = Field(default_factory=_utcnow)
    valid_from: datetime = Field(default_factory=_utcnow)
    valid_until: Optional[datetime] = None  # None = currently valid

    def to_neo4j_properties(self) -> dict:
        """Serialize edge metadata for Neo4j (excludes structural fields)."""
        props = {
            "confidence": self.confidence,
            "source": self.source,
            "created_at": self.created_at.isoformat(),
            "valid_from": self.valid_from.isoformat(),
        }
        if self.relation:
            props["relation"] = self.relation
        if self.valid_until is not None:
            props["valid_until"] = self.valid_until.isoformat()
        return props
