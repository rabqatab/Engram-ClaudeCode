"""Graph-aware reranker for local search candidates.

After graph expansion produces a list of candidate nodes (from vector search
and graph traversal), this module re-scores each candidate by combining
multiple signals into a single weighted score.  The result is a sorted list
of ``ScoredCandidate`` objects ready for final retrieval.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

__all__ = [
    "DEFAULT_WEIGHTS",
    "ScoredCandidate",
    "compute_graph_score",
    "rerank",
]

# Keys in candidate dicts that are signal inputs, not node properties.
_SIGNAL_KEYS = frozenset({
    "node_id",
    "vector_score",
    "edge_confidence",
    "hop_distance",
    "created_at",
    "source",
    "labels",
    "valid_until",
})

# ---------------------------------------------------------------------------
# Default scoring weights (from design doc)
# ---------------------------------------------------------------------------

DEFAULT_WEIGHTS: dict[str, float] = {
    "vector_similarity": 0.4,
    "edge_confidence": 0.2,
    "hop_distance": 0.2,
    "node_freshness": 0.05,
    "explicit_edge_bonus": 0.1,
    "temporal_validity": 0.05,
}


# ---------------------------------------------------------------------------
# ScoredCandidate dataclass
# ---------------------------------------------------------------------------


@dataclass
class ScoredCandidate:
    """A candidate node annotated with its composite reranking score.

    Attributes
    ----------
    node_id:
        Unique identifier of the graph node.
    score:
        Final weighted composite score (higher is better).
    properties:
        Arbitrary node properties (name, content, etc.).
    vector_similarity_score:
        Raw vector similarity signal used in scoring (0.0-1.0).
    edge_confidence_score:
        Raw edge confidence signal used in scoring (0.0-1.0).
    hop_distance_score:
        Transformed hop distance signal (closer = higher).
    node_freshness_score:
        Transformed freshness signal (more recent = higher).
    explicit_edge_bonus_score:
        1.0 if the node comes from pipeline_b, else 0.0.
    """

    node_id: str
    score: float
    properties: dict[str, Any] = field(default_factory=dict)
    vector_similarity_score: float = 0.0
    edge_confidence_score: float = 0.0
    hop_distance_score: float = 0.0
    node_freshness_score: float = 0.0
    explicit_edge_bonus_score: float = 0.0
    temporal_validity_score: float = 0.0


# ---------------------------------------------------------------------------
# Signal computation helpers
# ---------------------------------------------------------------------------


def _compute_hop_distance_score(hop_distance: int | float) -> float:
    """Return a score inversely proportional to hop distance.

    Formula: ``1.0 / (1.0 + max(0, hop_distance))``

    Direct vector matches (hop_distance=0) receive a score of 1.0.
    Negative values are clamped to 0.
    """
    return 1.0 / (1.0 + max(0, hop_distance))


def _compute_freshness_score(
    created_at: datetime | str | None,
    now: datetime | None = None,
) -> float:
    """Return a freshness score based on node age.

    Formula: ``1.0 / (1.0 + days_old)`` where
    ``days_old = (now - created_at).days``.

    If *created_at* is ``None`` or unparseable, returns 0.0.
    """
    if created_at is None:
        return 0.0

    if now is None:
        now = datetime.now(UTC)

    if isinstance(created_at, str):
        try:
            created_at = datetime.fromisoformat(created_at)
        except (ValueError, TypeError):
            return 0.0

    # Ensure both datetimes are timezone-aware for comparison
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)

    days_old = max((now - created_at).days, 0)
    return 1.0 / (1.0 + days_old)


def _compute_explicit_edge_bonus(source: str | None) -> float:
    """Return 1.0 if the node was produced by *pipeline_b*, else 0.0."""
    return 1.0 if source == "pipeline_b" else 0.0


def _compute_temporal_validity(valid_until: str | None) -> float:
    """1.0 if edge is currently valid (valid_until is None), else 0.0."""
    return 1.0 if valid_until is None else 0.0


# ---------------------------------------------------------------------------
# Core scoring function
# ---------------------------------------------------------------------------


def compute_graph_score(
    candidate: dict[str, Any],
    weights: dict[str, float] | None = None,
    now: datetime | None = None,
) -> ScoredCandidate:
    """Compute a weighted composite score for a single candidate dict.

    Parameters
    ----------
    candidate:
        A dict with keys such as ``node_id``, ``vector_score``,
        ``edge_confidence``, ``hop_distance``, ``created_at``, ``source``,
        and optionally other node properties.
    weights:
        Override the default signal weights.  Missing keys fall back to
        ``DEFAULT_WEIGHTS``.
    now:
        Reference time for freshness calculation.  Defaults to
        ``datetime.now(UTC)``.

    Returns
    -------
    ScoredCandidate
        A scored candidate with the composite score and per-signal breakdown.
    """
    w = {**DEFAULT_WEIGHTS, **(weights or {})}

    # Extract signals from the candidate dict, with safe defaults.
    vector_sim = float(candidate.get("vector_score", 0.0))
    edge_conf = float(candidate.get("edge_confidence", 0.0))
    hop_dist = candidate.get("hop_distance", 0)
    created_at = candidate.get("created_at")
    source = candidate.get("source")
    valid_until = candidate.get("valid_until")

    # Compute per-signal scores.
    hop_score = _compute_hop_distance_score(hop_dist)
    freshness_score = _compute_freshness_score(created_at, now=now)
    bonus_score = _compute_explicit_edge_bonus(source)
    temporal_score = _compute_temporal_validity(valid_until)

    # Weighted sum.
    composite = (
        w["vector_similarity"] * vector_sim
        + w["edge_confidence"] * edge_conf
        + w["hop_distance"] * hop_score
        + w["node_freshness"] * freshness_score
        + w["explicit_edge_bonus"] * bonus_score
        + w.get("temporal_validity", 0.0) * temporal_score
    )

    # Collect remaining properties (everything that is not a known signal).
    properties = {k: v for k, v in candidate.items() if k not in _SIGNAL_KEYS}

    return ScoredCandidate(
        node_id=str(candidate.get("node_id", "")),
        score=composite,
        properties=properties,
        vector_similarity_score=vector_sim,
        edge_confidence_score=edge_conf,
        hop_distance_score=hop_score,
        node_freshness_score=freshness_score,
        explicit_edge_bonus_score=bonus_score,
        temporal_validity_score=temporal_score,
    )


# ---------------------------------------------------------------------------
# Public rerank entry point
# ---------------------------------------------------------------------------


def rerank(
    candidates: list[dict[str, Any]],
    weights: dict[str, float] | None = None,
    now: datetime | None = None,
) -> list[ScoredCandidate]:
    """Re-score and sort candidate nodes by weighted composite score.

    Parameters
    ----------
    candidates:
        List of candidate dicts produced by graph expansion.
    weights:
        Optional override for signal weights.
    now:
        Reference time for freshness (useful for deterministic tests).

    Returns
    -------
    list[ScoredCandidate]
        Candidates sorted highest-score-first.
    """
    scored = [
        compute_graph_score(c, weights=weights, now=now) for c in candidates
    ]
    scored.sort(key=lambda sc: sc.score, reverse=True)
    return scored
