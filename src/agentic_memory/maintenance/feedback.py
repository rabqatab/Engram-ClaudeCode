"""Feedback recording and rejection filter for the maintenance subsystem.

Records user accept/reject decisions on edge suggestions as Feedback nodes
in Neo4j, and provides a rejection filter that the edge suggester can use
to skip previously-rejected patterns.

Typical usage:

    recorder = FeedbackRecorder(ops)
    await recorder.record("edge_rejected", source_id="A", target_id="B", reason="unrelated")

    rejection_filter = RejectionFilter(ops)
    await rejection_filter.load()

    if rejection_filter.would_reject("A", "B"):
        # skip this candidate pair
        ...
"""

from __future__ import annotations

import logging

from agentic_memory.graph.operations import GraphOperations
from agentic_memory.models.nodes import Feedback

logger = logging.getLogger(__name__)


class FeedbackRecorder:
    """Records user feedback on edge suggestions as Feedback nodes in Neo4j."""

    def __init__(self, ops: GraphOperations) -> None:
        self._ops = ops

    async def record(
        self,
        action: str,
        source_id: str,
        target_id: str,
        reason: str | None = None,
    ) -> str:
        """Record a feedback decision on an edge suggestion.

        Args:
            action: The feedback action, e.g. "edge_accepted" or "edge_rejected".
            source_id: Element ID of the source node in the suggested edge.
            target_id: Element ID of the target node in the suggested edge.
            reason: Optional user-provided reason for the decision.

        Returns:
            The Neo4j element ID of the created/updated Feedback node.
        """
        composite_target = f"{source_id}|{target_id}"

        feedback = Feedback(
            action=action,
            target_id=composite_target,
            reason=reason,
        )

        node_id = await self._ops.upsert_node("Feedback", feedback)
        logger.info(
            "Recorded feedback: action=%s, pair=%s, node_id=%s",
            action, composite_target, node_id,
        )
        return node_id


class RejectionFilter:
    """Loads edge-rejection feedback and provides a fast lookup for filtering.

    After calling ``load()``, the ``would_reject(source_id, target_id)`` method
    returns True if the pair (in either direction) was previously rejected by
    the user. This allows the edge suggester to skip known-bad suggestions.
    """

    def __init__(self, ops: GraphOperations) -> None:
        self._ops = ops
        self._rejected_pairs: set[tuple[str, str]] | None = None

    async def load(self) -> None:
        """Load all edge_rejected feedback from Neo4j.

        Replaces any previously loaded data (safe to call multiple times).
        """
        records = await self._ops.client.execute(
            "MATCH (f:Feedback {action: 'edge_rejected'}) RETURN f"
        )

        pairs: set[tuple[str, str]] = set()
        for record in records:
            props = record["f"]
            composite = props.get("target_id", "")
            parts = composite.split("|", 1)
            if len(parts) != 2:
                logger.warning(
                    "Skipping malformed feedback target_id: %r", composite,
                )
                continue
            src, tgt = parts
            # Add both directions so rejection is bidirectional.
            pairs.add((src, tgt))
            pairs.add((tgt, src))

        self._rejected_pairs = pairs
        logger.info("Loaded %d rejection pairs", len(pairs) // 2)

    def would_reject(self, source_id: str, target_id: str) -> bool:
        """Check if this pair has been previously rejected.

        Returns False if ``load()`` has not been called yet (fail-open).
        """
        if self._rejected_pairs is None:
            return False
        return (source_id, target_id) in self._rejected_pairs
