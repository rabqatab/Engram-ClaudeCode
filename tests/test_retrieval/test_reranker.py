"""Tests for the graph-aware reranker."""

from datetime import UTC, datetime, timedelta

import pytest

from agentic_memory.retrieval.reranker import (
    DEFAULT_WEIGHTS,
    ScoredCandidate,
    _compute_temporal_validity,
    compute_graph_score,
    rerank,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

NOW = datetime(2026, 3, 7, 12, 0, 0, tzinfo=UTC)


def _make_candidate(
    node_id: str = "n1",
    vector_score: float = 0.8,
    edge_confidence: float = 0.7,
    hop_distance: int = 1,
    created_at: datetime | None = None,
    source: str = "pipeline_b",
    **extra: object,
) -> dict:
    """Build a candidate dict with sensible defaults."""
    if created_at is None:
        created_at = NOW  # freshness = 1.0 / (1 + 0) = 1.0
    return {
        "node_id": node_id,
        "vector_score": vector_score,
        "edge_confidence": edge_confidence,
        "hop_distance": hop_distance,
        "created_at": created_at,
        "source": source,
        **extra,
    }


# ---------------------------------------------------------------------------
# Scoring formula correctness
# ---------------------------------------------------------------------------


class TestScoringFormula:
    """Verify the weighted composite score matches the design doc formula."""

    def test_known_values_default_weights(self):
        """Hand-computed score with known inputs and default weights."""
        candidate = _make_candidate(
            vector_score=0.9,
            edge_confidence=0.8,
            hop_distance=1,
            created_at=NOW - timedelta(days=9),  # freshness = 1/(1+9) = 0.1
            source="pipeline_b",
        )
        sc = compute_graph_score(candidate, now=NOW)

        # Individual signals
        assert sc.vector_similarity_score == pytest.approx(0.9)
        assert sc.edge_confidence_score == pytest.approx(0.8)
        assert sc.hop_distance_score == pytest.approx(0.5)  # 1/(1+1)
        assert sc.node_freshness_score == pytest.approx(0.1)  # 1/(1+9)
        assert sc.explicit_edge_bonus_score == pytest.approx(1.0)
        assert sc.temporal_validity_score == pytest.approx(1.0)  # no valid_until

        expected = (
            0.4 * 0.9    # vector_similarity
            + 0.2 * 0.8  # edge_confidence
            + 0.2 * 0.5  # hop_distance
            + 0.05 * 0.1 # node_freshness
            + 0.1 * 1.0  # explicit_edge_bonus
            + 0.05 * 1.0 # temporal_validity
        )
        assert sc.score == pytest.approx(expected)

    def test_zero_hop_distance_gives_score_one(self):
        """Direct vector matches (hop=0) get a hop_distance_score of 1.0."""
        candidate = _make_candidate(hop_distance=0)
        sc = compute_graph_score(candidate, now=NOW)
        assert sc.hop_distance_score == pytest.approx(1.0)

    def test_high_hop_distance_decreases_score(self):
        """Nodes further away receive lower hop_distance_score."""
        sc0 = compute_graph_score(_make_candidate(hop_distance=0), now=NOW)
        sc1 = compute_graph_score(_make_candidate(hop_distance=1), now=NOW)
        sc3 = compute_graph_score(_make_candidate(hop_distance=3), now=NOW)
        assert sc0.hop_distance_score > sc1.hop_distance_score > sc3.hop_distance_score

    def test_freshness_today_is_one(self):
        """A node created right now has freshness = 1.0."""
        candidate = _make_candidate(created_at=NOW)
        sc = compute_graph_score(candidate, now=NOW)
        assert sc.node_freshness_score == pytest.approx(1.0)

    def test_freshness_one_day_old(self):
        """A node created yesterday has freshness = 0.5."""
        candidate = _make_candidate(created_at=NOW - timedelta(days=1))
        sc = compute_graph_score(candidate, now=NOW)
        assert sc.node_freshness_score == pytest.approx(0.5)

    def test_freshness_very_old_node(self):
        """A node created 364 days ago has low freshness."""
        candidate = _make_candidate(created_at=NOW - timedelta(days=364))
        sc = compute_graph_score(candidate, now=NOW)
        expected = 1.0 / (1.0 + 364)
        assert sc.node_freshness_score == pytest.approx(expected)

    def test_all_perfect_signals(self):
        """When every signal is at its maximum the score equals 1.0."""
        candidate = _make_candidate(
            vector_score=1.0,
            edge_confidence=1.0,
            hop_distance=0,       # hop score = 1.0
            created_at=NOW,       # freshness = 1.0
            source="pipeline_b",  # bonus = 1.0
        )
        sc = compute_graph_score(candidate, now=NOW)
        assert sc.score == pytest.approx(1.0)

    def test_all_zero_signals(self):
        """When every signal is zero the score is just the hop baseline."""
        candidate = _make_candidate(
            vector_score=0.0,
            edge_confidence=0.0,
            hop_distance=1000,
            created_at=NOW - timedelta(days=10000),
            source="llm_extractor",
        )
        sc = compute_graph_score(candidate, now=NOW)
        # hop = 1/(1+1000) ~= 0.000999; freshness = 1/(1+10000) ~= 0.0001
        # temporal_validity = 1.0 (no valid_until)
        assert sc.score == pytest.approx(
            0.2 * (1.0 / 1001) + 0.05 * (1.0 / 10001) + 0.05 * 1.0
        )


# ---------------------------------------------------------------------------
# Pipeline-b explicit edge bonus
# ---------------------------------------------------------------------------


class TestExplicitEdgeBonus:
    """Nodes from pipeline_b should receive the explicit_edge_bonus."""

    def test_pipeline_b_gets_bonus(self):
        sc = compute_graph_score(
            _make_candidate(source="pipeline_b"), now=NOW,
        )
        assert sc.explicit_edge_bonus_score == pytest.approx(1.0)

    def test_pipeline_a_no_bonus(self):
        sc = compute_graph_score(
            _make_candidate(source="pipeline_a"), now=NOW,
        )
        assert sc.explicit_edge_bonus_score == pytest.approx(0.0)

    def test_llm_extractor_no_bonus(self):
        sc = compute_graph_score(
            _make_candidate(source="llm_extractor"), now=NOW,
        )
        assert sc.explicit_edge_bonus_score == pytest.approx(0.0)

    def test_bonus_affects_final_score(self):
        """Two otherwise identical candidates differ only by source."""
        base = dict(
            vector_score=0.5,
            edge_confidence=0.5,
            hop_distance=1,
            created_at=NOW,
        )
        sc_b = compute_graph_score(
            {**base, "node_id": "b", "source": "pipeline_b"}, now=NOW,
        )
        sc_a = compute_graph_score(
            {**base, "node_id": "a", "source": "pipeline_a"}, now=NOW,
        )
        assert sc_b.score > sc_a.score
        assert sc_b.score - sc_a.score == pytest.approx(0.1)  # bonus weight


# ---------------------------------------------------------------------------
# Sorting order
# ---------------------------------------------------------------------------


class TestSortingOrder:
    """rerank() must return candidates sorted highest-score-first."""

    def test_sorted_highest_first(self):
        candidates = [
            _make_candidate(node_id="low", vector_score=0.1),
            _make_candidate(node_id="high", vector_score=0.95),
            _make_candidate(node_id="mid", vector_score=0.5),
        ]
        results = rerank(candidates, now=NOW)
        assert results[0].node_id == "high"
        assert results[-1].node_id == "low"
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_single_candidate(self):
        results = rerank([_make_candidate()], now=NOW)
        assert len(results) == 1

    def test_empty_list(self):
        results = rerank([], now=NOW)
        assert results == []


# ---------------------------------------------------------------------------
# Custom weights
# ---------------------------------------------------------------------------


class TestCustomWeights:
    """Users should be able to override individual signal weights."""

    def test_vector_only_weight(self):
        """With all weight on vector_similarity, score equals the raw sim."""
        weights = {
            "vector_similarity": 1.0,
            "edge_confidence": 0.0,
            "hop_distance": 0.0,
            "node_freshness": 0.0,
            "explicit_edge_bonus": 0.0,
            "temporal_validity": 0.0,
        }
        candidate = _make_candidate(vector_score=0.77)
        sc = compute_graph_score(candidate, weights=weights, now=NOW)
        assert sc.score == pytest.approx(0.77)

    def test_hop_only_weight(self):
        weights = {
            "vector_similarity": 0.0,
            "edge_confidence": 0.0,
            "hop_distance": 1.0,
            "node_freshness": 0.0,
            "explicit_edge_bonus": 0.0,
            "temporal_validity": 0.0,
        }
        candidate = _make_candidate(hop_distance=3)
        sc = compute_graph_score(candidate, weights=weights, now=NOW)
        assert sc.score == pytest.approx(1.0 / (1.0 + 3))

    def test_partial_override_fills_defaults(self):
        """Providing only some weights uses defaults for the rest."""
        custom = {"vector_similarity": 0.8}
        candidate = _make_candidate(
            vector_score=1.0,
            edge_confidence=0.0,
            hop_distance=1000,
            created_at=NOW - timedelta(days=10000),
            source="llm_extractor",
        )
        sc = compute_graph_score(candidate, weights=custom, now=NOW)
        # vector contribution is now 0.8 * 1.0 = 0.8 (not 0.4)
        assert sc.score > 0.8 - 0.01  # dominant contribution

    def test_rerank_passes_weights(self):
        """rerank() propagates custom weights to every candidate."""
        weights = {
            "vector_similarity": 0.0,
            "edge_confidence": 0.0,
            "hop_distance": 0.0,
            "node_freshness": 0.0,
            "explicit_edge_bonus": 1.0,
            "temporal_validity": 0.0,
        }
        candidates = [
            _make_candidate(node_id="a", source="pipeline_a"),
            _make_candidate(node_id="b", source="pipeline_b"),
        ]
        results = rerank(candidates, weights=weights, now=NOW)
        assert results[0].node_id == "b"
        assert results[0].score == pytest.approx(1.0)
        assert results[1].score == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Edge cases & missing fields
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Robustness against missing or unusual inputs."""

    def test_missing_vector_score_defaults_zero(self):
        candidate = {"node_id": "x", "hop_distance": 0, "created_at": NOW}
        sc = compute_graph_score(candidate, now=NOW)
        assert sc.vector_similarity_score == pytest.approx(0.0)

    def test_missing_edge_confidence_defaults_zero(self):
        candidate = {"node_id": "x", "hop_distance": 0, "created_at": NOW}
        sc = compute_graph_score(candidate, now=NOW)
        assert sc.edge_confidence_score == pytest.approx(0.0)

    def test_missing_hop_distance_defaults_zero(self):
        candidate = {"node_id": "x", "created_at": NOW}
        sc = compute_graph_score(candidate, now=NOW)
        # hop_distance=0 => hop_score = 1.0
        assert sc.hop_distance_score == pytest.approx(1.0)

    def test_missing_created_at_gives_zero_freshness(self):
        candidate = {"node_id": "x", "hop_distance": 0}
        sc = compute_graph_score(candidate, now=NOW)
        assert sc.node_freshness_score == pytest.approx(0.0)

    def test_missing_source_gives_zero_bonus(self):
        candidate = {"node_id": "x", "hop_distance": 0, "created_at": NOW}
        sc = compute_graph_score(candidate, now=NOW)
        assert sc.explicit_edge_bonus_score == pytest.approx(0.0)

    def test_missing_node_id_defaults_empty_string(self):
        candidate = {"vector_score": 0.5}
        sc = compute_graph_score(candidate, now=NOW)
        assert sc.node_id == ""

    def test_created_at_as_iso_string(self):
        """created_at can be an ISO-format string."""
        ts = (NOW - timedelta(days=4)).isoformat()
        candidate = _make_candidate(created_at=ts)
        sc = compute_graph_score(candidate, now=NOW)
        assert sc.node_freshness_score == pytest.approx(1.0 / 5.0)

    def test_created_at_invalid_string(self):
        """An unparseable string should give freshness 0.0."""
        candidate = _make_candidate(created_at="not-a-date")
        sc = compute_graph_score(candidate, now=NOW)
        assert sc.node_freshness_score == pytest.approx(0.0)

    def test_created_at_naive_datetime(self):
        """A naive (tz-unaware) datetime should still work."""
        naive = datetime(2026, 3, 6, 12, 0, 0)  # 1 day before NOW
        candidate = _make_candidate(created_at=naive)
        sc = compute_graph_score(candidate, now=NOW)
        assert sc.node_freshness_score == pytest.approx(0.5)

    def test_extra_properties_preserved(self):
        """Non-signal keys are placed in properties."""
        candidate = _make_candidate(name="MyEntity", content="hello world")
        sc = compute_graph_score(candidate, now=NOW)
        assert sc.properties["name"] == "MyEntity"
        assert sc.properties["content"] == "hello world"

    def test_completely_empty_candidate(self):
        """An empty dict should not raise."""
        sc = compute_graph_score({}, now=NOW)
        assert sc.node_id == ""
        assert sc.score >= 0.0


# ---------------------------------------------------------------------------
# ScoredCandidate dataclass
# ---------------------------------------------------------------------------


class TestScoredCandidate:
    """Basic ScoredCandidate construction."""

    def test_defaults(self):
        sc = ScoredCandidate(node_id="n1", score=0.5)
        assert sc.node_id == "n1"
        assert sc.score == 0.5
        assert sc.properties == {}
        assert sc.vector_similarity_score == 0.0

    def test_with_properties(self):
        sc = ScoredCandidate(
            node_id="n2",
            score=0.9,
            properties={"name": "foo"},
        )
        assert sc.properties["name"] == "foo"


# ---------------------------------------------------------------------------
# DEFAULT_WEIGHTS sanity
# ---------------------------------------------------------------------------


class TestDefaultWeights:
    """The default weights should sum to 1.0 and match the design doc."""

    def test_weights_sum_to_one(self):
        assert sum(DEFAULT_WEIGHTS.values()) == pytest.approx(1.0)

    def test_six_signals(self):
        assert len(DEFAULT_WEIGHTS) == 6

    def test_expected_keys(self):
        expected = {
            "vector_similarity",
            "edge_confidence",
            "hop_distance",
            "node_freshness",
            "explicit_edge_bonus",
            "temporal_validity",
        }
        assert set(DEFAULT_WEIGHTS.keys()) == expected


# ---------------------------------------------------------------------------
# Temporal validity signal
# ---------------------------------------------------------------------------


class TestTemporalValidity:
    """Tests for the temporal_validity scoring signal."""

    def test_temporal_validity_currently_valid(self):
        """valid_until=None -> score 1.0."""
        assert _compute_temporal_validity(None) == 1.0

    def test_temporal_validity_expired(self):
        """valid_until in past -> score 0.0."""
        assert _compute_temporal_validity("2026-01-01T00:00:00+00:00") == 0.0

    def test_default_weights_sum_to_one(self):
        assert sum(DEFAULT_WEIGHTS.values()) == pytest.approx(1.0)
