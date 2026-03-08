"""Tests for the staleness detector.

All external dependencies (Neo4j via GraphOperations, filesystem) are mocked
so these tests run without a live Neo4j instance or real project files.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from agentic_memory.maintenance.staleness import StalenessDetector, StalenessReport


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_symbol_record(
    name: str = "my_func",
    kind: str = "function",
    file_path: str = "src/utils.py",
    status: str | None = None,
    stale_since: str | None = None,
    last_verified: str | None = None,
) -> dict[str, Any]:
    """Simulate a CodeSymbol record returned by a Cypher query."""
    props: dict[str, Any] = {
        "name": name,
        "kind": kind,
        "file_path": file_path,
    }
    if status is not None:
        props["status"] = status
    if stale_since is not None:
        props["stale_since"] = stale_since
    if last_verified is not None:
        props["last_verified"] = last_verified
    return {"s": props}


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
    return ops


@pytest.fixture
def project_root(tmp_path: Path) -> Path:
    """Use a temporary directory as the project root."""
    return tmp_path


@pytest.fixture
def detector(mock_graph_ops, project_root) -> StalenessDetector:
    return StalenessDetector(mock_graph_ops, project_root)


# ---------------------------------------------------------------------------
# Empty graph
# ---------------------------------------------------------------------------


class TestEmptyGraph:
    """When there are no CodeSymbol nodes, scan should return an empty report."""

    async def test_empty_graph_returns_empty_report(self, detector, mock_graph_ops):
        mock_graph_ops.client.execute.return_value = []

        report = await detector.scan()

        assert isinstance(report, StalenessReport)
        assert report.total_scanned == 0
        assert report.fresh == 0
        assert report.relocated == 0
        assert report.stale == 0
        assert report.details == []


# ---------------------------------------------------------------------------
# Fresh symbols (file exists on disk)
# ---------------------------------------------------------------------------


class TestFreshSymbols:
    """When a symbol's file exists on disk, no changes should be made."""

    async def test_file_exists_no_update(
        self, detector, mock_graph_ops, project_root,
    ):
        # Create the file on disk
        src_dir = project_root / "src"
        src_dir.mkdir(parents=True)
        (src_dir / "utils.py").write_text("def my_func(): pass\n")

        mock_graph_ops.client.execute.return_value = [
            _make_symbol_record(name="my_func", file_path="src/utils.py"),
        ]

        report = await detector.scan()

        assert report.total_scanned == 1
        assert report.fresh == 1
        assert report.relocated == 0
        assert report.stale == 0
        # No write queries should be issued for fresh symbols
        mock_graph_ops.client.execute_write.assert_not_called()

    async def test_multiple_fresh_symbols(
        self, detector, mock_graph_ops, project_root,
    ):
        src_dir = project_root / "src"
        src_dir.mkdir(parents=True)
        (src_dir / "a.py").write_text("def func_a(): pass\n")
        (src_dir / "b.py").write_text("class MyClass: pass\n")

        mock_graph_ops.client.execute.return_value = [
            _make_symbol_record(name="func_a", file_path="src/a.py"),
            _make_symbol_record(name="MyClass", kind="class", file_path="src/b.py"),
        ]

        report = await detector.scan()

        assert report.total_scanned == 2
        assert report.fresh == 2
        assert report.relocated == 0
        assert report.stale == 0


# ---------------------------------------------------------------------------
# Relocated symbols (file missing, found elsewhere)
# ---------------------------------------------------------------------------


class TestRelocatedSymbols:
    """When a symbol's file is missing but the symbol is found elsewhere."""

    async def test_symbol_relocated_updates_file_path(
        self, detector, mock_graph_ops, project_root,
    ):
        # The original file does NOT exist, but the symbol is in a new location
        new_dir = project_root / "src" / "v2"
        new_dir.mkdir(parents=True)
        (new_dir / "refactored.py").write_text("def my_func():\n    return 42\n")

        mock_graph_ops.client.execute.return_value = [
            _make_symbol_record(name="my_func", file_path="src/old_utils.py"),
        ]

        report = await detector.scan()

        assert report.total_scanned == 1
        assert report.relocated == 1
        assert report.stale == 0
        # Verify execute_write was called to update the node
        mock_graph_ops.client.execute_write.assert_called_once()
        call_args = mock_graph_ops.client.execute_write.call_args
        query = call_args[0][0]
        params = call_args[0][1] if len(call_args[0]) > 1 else call_args[1].get("params", call_args[1])
        assert "SET" in query
        assert "file_path" in query
        assert params["new_file_path"] == "src/v2/refactored.py"

    async def test_relocated_symbol_appears_in_details(
        self, detector, mock_graph_ops, project_root,
    ):
        new_dir = project_root / "lib"
        new_dir.mkdir(parents=True)
        (new_dir / "moved.py").write_text("class Widget:\n    pass\n")

        mock_graph_ops.client.execute.return_value = [
            _make_symbol_record(
                name="Widget", kind="class", file_path="src/widget.py",
            ),
        ]

        report = await detector.scan()

        assert len(report.details) == 1
        detail = report.details[0]
        assert detail["name"] == "Widget"
        assert detail["action"] == "relocated"
        assert detail["old_path"] == "src/widget.py"
        assert detail["new_path"] == "lib/moved.py"


# ---------------------------------------------------------------------------
# Stale symbols (file missing, not found elsewhere)
# ---------------------------------------------------------------------------


class TestStaleSymbols:
    """When a symbol's file is missing and the symbol cannot be found elsewhere."""

    async def test_missing_symbol_tagged_stale(
        self, detector, mock_graph_ops, project_root,
    ):
        # No files on disk at all
        mock_graph_ops.client.execute.return_value = [
            _make_symbol_record(name="gone_func", file_path="src/deleted.py"),
        ]

        report = await detector.scan()

        assert report.total_scanned == 1
        assert report.stale == 1
        assert report.fresh == 0
        assert report.relocated == 0
        # Verify execute_write was called with stale tagging
        mock_graph_ops.client.execute_write.assert_called_once()
        call_args = mock_graph_ops.client.execute_write.call_args
        query = call_args[0][0]
        assert "status" in query
        assert "stale" in str(call_args)

    async def test_stale_symbol_appears_in_details(
        self, detector, mock_graph_ops, project_root,
    ):
        mock_graph_ops.client.execute.return_value = [
            _make_symbol_record(name="vanished", file_path="src/nowhere.py"),
        ]

        report = await detector.scan()

        assert len(report.details) == 1
        detail = report.details[0]
        assert detail["name"] == "vanished"
        assert detail["action"] == "stale"
        assert detail["old_path"] == "src/nowhere.py"


# ---------------------------------------------------------------------------
# Already-stale symbols (idempotent)
# ---------------------------------------------------------------------------


class TestIdempotentStale:
    """Symbols already marked stale should remain stale without extra writes."""

    async def test_already_stale_stays_stale(
        self, detector, mock_graph_ops, project_root,
    ):
        mock_graph_ops.client.execute.return_value = [
            _make_symbol_record(
                name="old_func",
                file_path="src/gone.py",
                status="stale",
                stale_since="2026-03-01T00:00:00+00:00",
            ),
        ]

        report = await detector.scan()

        assert report.total_scanned == 1
        assert report.stale == 1
        # Should NOT issue a write query since it's already stale
        mock_graph_ops.client.execute_write.assert_not_called()

    async def test_already_stale_appears_in_details(
        self, detector, mock_graph_ops, project_root,
    ):
        mock_graph_ops.client.execute.return_value = [
            _make_symbol_record(
                name="old_func",
                file_path="src/gone.py",
                status="stale",
                stale_since="2026-03-01T00:00:00+00:00",
            ),
        ]

        report = await detector.scan()

        detail = report.details[0]
        assert detail["action"] == "already_stale"

    async def test_previously_stale_but_now_found_gets_relocated(
        self, detector, mock_graph_ops, project_root,
    ):
        """If a symbol was stale but is now findable elsewhere, relocate it."""
        new_dir = project_root / "src" / "new"
        new_dir.mkdir(parents=True)
        (new_dir / "revived.py").write_text("def old_func():\n    return 1\n")

        mock_graph_ops.client.execute.return_value = [
            _make_symbol_record(
                name="old_func",
                file_path="src/gone.py",
                status="stale",
                stale_since="2026-03-01T00:00:00+00:00",
            ),
        ]

        report = await detector.scan()

        assert report.relocated == 1
        assert report.stale == 0


# ---------------------------------------------------------------------------
# Mixed states
# ---------------------------------------------------------------------------


class TestMixedStates:
    """Multiple symbols with different states in a single scan."""

    async def test_mixed_fresh_relocated_stale(
        self, detector, mock_graph_ops, project_root,
    ):
        # Fresh: file exists
        src_dir = project_root / "src"
        src_dir.mkdir(parents=True)
        (src_dir / "existing.py").write_text("def fresh_func(): pass\n")

        # Relocated: original gone, but found in new location
        new_dir = project_root / "lib"
        new_dir.mkdir(parents=True)
        (new_dir / "moved.py").write_text("class MovedClass:\n    pass\n")

        # Stale: completely gone
        # (no file created for stale_func)

        mock_graph_ops.client.execute.return_value = [
            _make_symbol_record(name="fresh_func", file_path="src/existing.py"),
            _make_symbol_record(
                name="MovedClass", kind="class", file_path="src/old_module.py",
            ),
            _make_symbol_record(name="stale_func", file_path="src/deleted.py"),
        ]

        report = await detector.scan()

        assert report.total_scanned == 3
        assert report.fresh == 1
        assert report.relocated == 1
        assert report.stale == 1
        assert len(report.details) == 2  # only relocated and stale get details

    async def test_multiple_stale_symbols(
        self, detector, mock_graph_ops, project_root,
    ):
        mock_graph_ops.client.execute.return_value = [
            _make_symbol_record(name="gone1", file_path="src/a.py"),
            _make_symbol_record(name="gone2", file_path="src/b.py"),
            _make_symbol_record(name="gone3", file_path="src/c.py"),
        ]

        report = await detector.scan()

        assert report.total_scanned == 3
        assert report.stale == 3
        assert report.fresh == 0
        assert mock_graph_ops.client.execute_write.call_count == 3


# ---------------------------------------------------------------------------
# Relocation search specifics
# ---------------------------------------------------------------------------


class TestRelocationSearch:
    """The find_symbol_by_name method should search .py files."""

    async def test_finds_function_def(
        self, detector, mock_graph_ops, project_root,
    ):
        """Should match 'def <name>' pattern in .py files."""
        pkg = project_root / "pkg"
        pkg.mkdir()
        (pkg / "module.py").write_text(
            "import os\n\ndef target_func(x, y):\n    return x + y\n"
        )

        mock_graph_ops.client.execute.return_value = [
            _make_symbol_record(name="target_func", file_path="src/old.py"),
        ]

        report = await detector.scan()
        assert report.relocated == 1

    async def test_finds_class_def(
        self, detector, mock_graph_ops, project_root,
    ):
        """Should match 'class <name>' pattern in .py files."""
        pkg = project_root / "pkg"
        pkg.mkdir()
        (pkg / "models.py").write_text("class TargetClass:\n    pass\n")

        mock_graph_ops.client.execute.return_value = [
            _make_symbol_record(
                name="TargetClass", kind="class", file_path="src/old.py",
            ),
        ]

        report = await detector.scan()
        assert report.relocated == 1

    async def test_ignores_venv_directories(
        self, detector, mock_graph_ops, project_root,
    ):
        """Should not search inside .venv or __pycache__ directories."""
        venv = project_root / ".venv" / "lib"
        venv.mkdir(parents=True)
        (venv / "module.py").write_text("def hidden_func(): pass\n")

        mock_graph_ops.client.execute.return_value = [
            _make_symbol_record(name="hidden_func", file_path="src/deleted.py"),
        ]

        report = await detector.scan()
        # Should NOT find it in .venv, so it should be stale
        assert report.stale == 1
        assert report.relocated == 0

    async def test_does_not_match_substring(
        self, detector, mock_graph_ops, project_root,
    ):
        """'def my_func_extended' should not match symbol 'my_func'."""
        pkg = project_root / "src"
        pkg.mkdir(parents=True)
        (pkg / "similar.py").write_text("def my_func_extended(): pass\n")

        mock_graph_ops.client.execute.return_value = [
            _make_symbol_record(name="my_func", file_path="src/old.py"),
        ]

        report = await detector.scan()
        assert report.stale == 1
        assert report.relocated == 0


# ---------------------------------------------------------------------------
# Report structure
# ---------------------------------------------------------------------------


class TestStalenessReport:
    """Verify the StalenessReport dataclass fields."""

    async def test_report_fields(self, detector, mock_graph_ops):
        mock_graph_ops.client.execute.return_value = []
        report = await detector.scan()

        assert hasattr(report, "total_scanned")
        assert hasattr(report, "fresh")
        assert hasattr(report, "relocated")
        assert hasattr(report, "stale")
        assert hasattr(report, "details")
        assert isinstance(report.details, list)


# ---------------------------------------------------------------------------
# Edge invalidation on stale
# ---------------------------------------------------------------------------


class TestEdgeInvalidationOnStale:
    """When a node is marked stale, its edges should be invalidated."""

    async def test_mark_stale_invalidates_edges(
        self, detector, mock_graph_ops, project_root,
    ):
        # _mark_stale returns a record with element ID
        mock_graph_ops.client.execute_write.return_value = [{"id": "4:abc:123"}]
        mock_graph_ops.invalidate_edges_for_node = AsyncMock(return_value=2)

        mock_graph_ops.client.execute.return_value = [
            _make_symbol_record(name="gone_func", file_path="src/deleted.py"),
        ]

        await detector.scan()

        mock_graph_ops.invalidate_edges_for_node.assert_called_once_with("4:abc:123")

    async def test_mark_stale_still_works_if_no_edges(
        self, detector, mock_graph_ops, project_root,
    ):
        mock_graph_ops.client.execute_write.return_value = [{"id": "4:abc:456"}]
        mock_graph_ops.invalidate_edges_for_node = AsyncMock(return_value=0)

        mock_graph_ops.client.execute.return_value = [
            _make_symbol_record(name="orphan_func", file_path="src/gone.py"),
        ]

        report = await detector.scan()

        assert report.stale == 1
        mock_graph_ops.invalidate_edges_for_node.assert_called_once()
