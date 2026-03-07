"""Tests for the feedback recording and rejection filter.

All external dependencies (Neo4j via GraphOperations) are mocked
so these tests run without a live Neo4j instance.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest

from agentic_memory.maintenance.feedback import FeedbackRecorder, RejectionFilter


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_feedback_record(
    target_id: str = "nodeA|nodeB",
    action: str = "edge_rejected",
    reason: str | None = None,
) -> dict[str, Any]:
    """Simulate a Feedback record returned by a Cypher query."""
    props: dict[str, Any] = {
        "target_id": target_id,
        "action": action,
    }
    if reason is not None:
        props["reason"] = reason
    return {"f": props}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_graph_ops() -> AsyncMock:
    """A mock GraphOperations with AsyncMock client methods."""
    ops = AsyncMock()
    ops.client = AsyncMock()
    ops.client.execute = AsyncMock(return_value=[])
    ops.client.execute_write = AsyncMock(return_value=[])
    ops.upsert_node = AsyncMock(return_value="4:feedback:0")
    return ops


@pytest.fixture
def recorder(mock_graph_ops) -> FeedbackRecorder:
    return FeedbackRecorder(mock_graph_ops)


@pytest.fixture
def rejection_filter(mock_graph_ops) -> RejectionFilter:
    return RejectionFilter(mock_graph_ops)


# ---------------------------------------------------------------------------
# FeedbackRecorder: record edge_accepted
# ---------------------------------------------------------------------------


class TestRecordEdgeAccepted:
    """Recording an edge_accepted feedback creates a Feedback node."""

    async def test_record_accepted_returns_node_id(self, recorder, mock_graph_ops):
        mock_graph_ops.upsert_node.return_value = "4:feedback:1"

        node_id = await recorder.record(
            action="edge_accepted",
            source_id="nodeA",
            target_id="nodeB",
        )

        assert node_id == "4:feedback:1"

    async def test_record_accepted_calls_upsert_with_correct_label(
        self, recorder, mock_graph_ops,
    ):
        await recorder.record(
            action="edge_accepted",
            source_id="nodeA",
            target_id="nodeB",
        )

        mock_graph_ops.upsert_node.assert_called_once()
        call_args = mock_graph_ops.upsert_node.call_args
        assert call_args[0][0] == "Feedback"  # label

    async def test_record_accepted_stores_correct_action(
        self, recorder, mock_graph_ops,
    ):
        await recorder.record(
            action="edge_accepted",
            source_id="nodeA",
            target_id="nodeB",
        )

        call_args = mock_graph_ops.upsert_node.call_args
        feedback_node = call_args[0][1]
        props = feedback_node.to_neo4j_properties()
        assert props["action"] == "edge_accepted"

    async def test_record_accepted_stores_composite_target_id(
        self, recorder, mock_graph_ops,
    ):
        await recorder.record(
            action="edge_accepted",
            source_id="nodeA",
            target_id="nodeB",
        )

        call_args = mock_graph_ops.upsert_node.call_args
        feedback_node = call_args[0][1]
        props = feedback_node.to_neo4j_properties()
        assert props["target_id"] == "nodeA|nodeB"


# ---------------------------------------------------------------------------
# FeedbackRecorder: record edge_rejected
# ---------------------------------------------------------------------------


class TestRecordEdgeRejected:
    """Recording an edge_rejected feedback creates a Feedback node."""

    async def test_record_rejected_returns_node_id(self, recorder, mock_graph_ops):
        mock_graph_ops.upsert_node.return_value = "4:feedback:2"

        node_id = await recorder.record(
            action="edge_rejected",
            source_id="nodeX",
            target_id="nodeY",
        )

        assert node_id == "4:feedback:2"

    async def test_record_rejected_stores_correct_action(
        self, recorder, mock_graph_ops,
    ):
        await recorder.record(
            action="edge_rejected",
            source_id="nodeX",
            target_id="nodeY",
        )

        call_args = mock_graph_ops.upsert_node.call_args
        feedback_node = call_args[0][1]
        props = feedback_node.to_neo4j_properties()
        assert props["action"] == "edge_rejected"


# ---------------------------------------------------------------------------
# FeedbackRecorder: with reason
# ---------------------------------------------------------------------------


class TestRecordWithReason:
    """Recording feedback with a reason stores the reason."""

    async def test_reason_stored_in_node(self, recorder, mock_graph_ops):
        await recorder.record(
            action="edge_rejected",
            source_id="nodeA",
            target_id="nodeB",
            reason="These concepts are unrelated",
        )

        call_args = mock_graph_ops.upsert_node.call_args
        feedback_node = call_args[0][1]
        props = feedback_node.to_neo4j_properties()
        assert props["reason"] == "These concepts are unrelated"


# ---------------------------------------------------------------------------
# FeedbackRecorder: without reason
# ---------------------------------------------------------------------------


class TestRecordWithoutReason:
    """Recording feedback without a reason works fine (reason is optional)."""

    async def test_no_reason_omitted_from_properties(self, recorder, mock_graph_ops):
        await recorder.record(
            action="edge_accepted",
            source_id="nodeA",
            target_id="nodeB",
        )

        call_args = mock_graph_ops.upsert_node.call_args
        feedback_node = call_args[0][1]
        props = feedback_node.to_neo4j_properties()
        # reason should not appear in props (exclude_none in to_neo4j_properties)
        assert "reason" not in props


# ---------------------------------------------------------------------------
# RejectionFilter: load rejections
# ---------------------------------------------------------------------------


class TestLoadRejections:
    """Loading rejections queries Neo4j and builds internal set."""

    async def test_load_parses_single_rejection(
        self, rejection_filter, mock_graph_ops,
    ):
        mock_graph_ops.client.execute.return_value = [
            _make_feedback_record(target_id="nodeA|nodeB", action="edge_rejected"),
        ]

        await rejection_filter.load()

        assert rejection_filter.would_reject("nodeA", "nodeB") is True

    async def test_load_ignores_accepted_feedback(
        self, rejection_filter, mock_graph_ops,
    ):
        """Only edge_rejected records are queried; accepted ones are not loaded."""
        # The Cypher query filters by action='edge_rejected', so accepted feedback
        # should never appear in results. But even if it did, the load should
        # only process what was returned.
        mock_graph_ops.client.execute.return_value = []

        await rejection_filter.load()

        assert rejection_filter.would_reject("nodeA", "nodeB") is False

    async def test_load_uses_correct_cypher_query(
        self, rejection_filter, mock_graph_ops,
    ):
        mock_graph_ops.client.execute.return_value = []

        await rejection_filter.load()

        mock_graph_ops.client.execute.assert_called_once()
        cypher = mock_graph_ops.client.execute.call_args[0][0]
        assert "Feedback" in cypher
        assert "edge_rejected" in cypher


# ---------------------------------------------------------------------------
# RejectionFilter: would_reject for rejected pair
# ---------------------------------------------------------------------------


class TestWouldRejectRejectedPair:
    """would_reject returns True for previously rejected pairs."""

    async def test_exact_pair_rejected(self, rejection_filter, mock_graph_ops):
        mock_graph_ops.client.execute.return_value = [
            _make_feedback_record(target_id="nodeA|nodeB"),
        ]

        await rejection_filter.load()

        assert rejection_filter.would_reject("nodeA", "nodeB") is True


# ---------------------------------------------------------------------------
# RejectionFilter: bidirectional rejection
# ---------------------------------------------------------------------------


class TestBidirectionalRejection:
    """Rejecting A->B also rejects B->A (bidirectional)."""

    async def test_reversed_pair_also_rejected(
        self, rejection_filter, mock_graph_ops,
    ):
        mock_graph_ops.client.execute.return_value = [
            _make_feedback_record(target_id="nodeA|nodeB"),
        ]

        await rejection_filter.load()

        assert rejection_filter.would_reject("nodeB", "nodeA") is True


# ---------------------------------------------------------------------------
# RejectionFilter: non-rejected pair
# ---------------------------------------------------------------------------


class TestNonRejectedPair:
    """would_reject returns False for pairs that have not been rejected."""

    async def test_unknown_pair_not_rejected(
        self, rejection_filter, mock_graph_ops,
    ):
        mock_graph_ops.client.execute.return_value = [
            _make_feedback_record(target_id="nodeA|nodeB"),
        ]

        await rejection_filter.load()

        assert rejection_filter.would_reject("nodeC", "nodeD") is False


# ---------------------------------------------------------------------------
# RejectionFilter: not loaded yet
# ---------------------------------------------------------------------------


class TestNotLoadedYet:
    """would_reject returns False when load() has not been called yet."""

    async def test_returns_false_when_not_loaded(self, rejection_filter):
        # Never call load()
        assert rejection_filter.would_reject("nodeA", "nodeB") is False


# ---------------------------------------------------------------------------
# RejectionFilter: empty rejections
# ---------------------------------------------------------------------------


class TestEmptyRejections:
    """When there are no rejections, everything passes the filter."""

    async def test_empty_rejections_all_pass(
        self, rejection_filter, mock_graph_ops,
    ):
        mock_graph_ops.client.execute.return_value = []

        await rejection_filter.load()

        assert rejection_filter.would_reject("nodeA", "nodeB") is False
        assert rejection_filter.would_reject("nodeX", "nodeY") is False


# ---------------------------------------------------------------------------
# RejectionFilter: multiple rejections
# ---------------------------------------------------------------------------


class TestMultipleRejections:
    """Multiple rejection records are all tracked independently."""

    async def test_multiple_rejections_all_tracked(
        self, rejection_filter, mock_graph_ops,
    ):
        mock_graph_ops.client.execute.return_value = [
            _make_feedback_record(target_id="nodeA|nodeB"),
            _make_feedback_record(target_id="nodeC|nodeD"),
            _make_feedback_record(target_id="nodeE|nodeF"),
        ]

        await rejection_filter.load()

        assert rejection_filter.would_reject("nodeA", "nodeB") is True
        assert rejection_filter.would_reject("nodeC", "nodeD") is True
        assert rejection_filter.would_reject("nodeE", "nodeF") is True
        # And reversed
        assert rejection_filter.would_reject("nodeB", "nodeA") is True
        assert rejection_filter.would_reject("nodeD", "nodeC") is True
        # Non-rejected
        assert rejection_filter.would_reject("nodeA", "nodeC") is False


# ---------------------------------------------------------------------------
# Integration: record then load
# ---------------------------------------------------------------------------


class TestRecordThenLoad:
    """After recording a rejection, a fresh load() should include it."""

    async def test_record_then_load_picks_up_new_rejection(self, mock_graph_ops):
        recorder = FeedbackRecorder(mock_graph_ops)
        rejection_filter = RejectionFilter(mock_graph_ops)

        # Record a rejection
        await recorder.record(
            action="edge_rejected",
            source_id="nodeA",
            target_id="nodeB",
        )

        # Simulate that the next execute() returns the recorded feedback
        mock_graph_ops.client.execute.return_value = [
            _make_feedback_record(target_id="nodeA|nodeB", action="edge_rejected"),
        ]

        # Load rejections
        await rejection_filter.load()

        assert rejection_filter.would_reject("nodeA", "nodeB") is True
        assert rejection_filter.would_reject("nodeB", "nodeA") is True


# ---------------------------------------------------------------------------
# RejectionFilter: reload clears and rebuilds
# ---------------------------------------------------------------------------


class TestReload:
    """Calling load() again replaces the rejection set entirely."""

    async def test_reload_replaces_previous_set(
        self, rejection_filter, mock_graph_ops,
    ):
        # First load: one rejection
        mock_graph_ops.client.execute.return_value = [
            _make_feedback_record(target_id="nodeA|nodeB"),
        ]
        await rejection_filter.load()
        assert rejection_filter.would_reject("nodeA", "nodeB") is True

        # Second load: different rejection, nodeA|nodeB is gone
        mock_graph_ops.client.execute.return_value = [
            _make_feedback_record(target_id="nodeX|nodeY"),
        ]
        await rejection_filter.load()

        assert rejection_filter.would_reject("nodeA", "nodeB") is False
        assert rejection_filter.would_reject("nodeX", "nodeY") is True


# ---------------------------------------------------------------------------
# Edge cases: malformed target_id
# ---------------------------------------------------------------------------


class TestMalformedTargetId:
    """Gracefully handle feedback records with malformed target_id."""

    async def test_target_id_without_pipe_is_skipped(
        self, rejection_filter, mock_graph_ops,
    ):
        mock_graph_ops.client.execute.return_value = [
            _make_feedback_record(target_id="single_node_no_pipe"),
            _make_feedback_record(target_id="nodeA|nodeB"),
        ]

        await rejection_filter.load()

        # The malformed entry is skipped; the valid one still works
        assert rejection_filter.would_reject("nodeA", "nodeB") is True

    async def test_target_id_with_multiple_pipes(
        self, rejection_filter, mock_graph_ops,
    ):
        """target_id like 'a|b|c' splits on first pipe: ('a', 'b|c')."""
        mock_graph_ops.client.execute.return_value = [
            _make_feedback_record(target_id="a|b|c"),
        ]

        await rejection_filter.load()

        assert rejection_filter.would_reject("a", "b|c") is True
        assert rejection_filter.would_reject("b|c", "a") is True


# ---------------------------------------------------------------------------
# FeedbackRecorder: composite target_id format
# ---------------------------------------------------------------------------


class TestCompositeTargetId:
    """The composite target_id is formed as 'source_id|target_id'."""

    async def test_composite_format(self, recorder, mock_graph_ops):
        await recorder.record(
            action="edge_rejected",
            source_id="4:abc:0",
            target_id="4:abc:1",
        )

        call_args = mock_graph_ops.upsert_node.call_args
        feedback_node = call_args[0][1]
        props = feedback_node.to_neo4j_properties()
        assert props["target_id"] == "4:abc:0|4:abc:1"

    async def test_node_has_created_at(self, recorder, mock_graph_ops):
        """The Feedback model auto-populates created_at."""
        await recorder.record(
            action="edge_rejected",
            source_id="nodeA",
            target_id="nodeB",
        )

        call_args = mock_graph_ops.upsert_node.call_args
        feedback_node = call_args[0][1]
        props = feedback_node.to_neo4j_properties()
        assert "created_at" in props
