"""Staleness detector for CodeSymbol nodes in the knowledge graph.

Scans all CodeSymbol nodes, checks whether their referenced files still exist
on disk, and either relocates or marks them stale as appropriate.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agentic_memory.graph.operations import GraphOperations

# Directories to skip when searching for relocated symbols.
_SKIP_DIRS = {".venv", "__pycache__", "node_modules", ".git", ".tox", ".mypy_cache"}


@dataclass
class StalenessReport:
    """Summary of a staleness scan."""

    total_scanned: int = 0
    fresh: int = 0
    relocated: int = 0
    stale: int = 0
    details: list[dict[str, Any]] = field(default_factory=list)


class StalenessDetector:
    """Detects stale CodeSymbol nodes whose source files no longer exist."""

    def __init__(self, graph_ops: GraphOperations, project_root: Path) -> None:
        self._ops = graph_ops
        self._root = project_root

    async def scan(self) -> StalenessReport:
        """Scan all CodeSymbol nodes and return a staleness report."""
        records = await self._ops.client.execute(
            "MATCH (s:CodeSymbol) RETURN s"
        )

        report = StalenessReport()
        report.total_scanned = len(records)

        for record in records:
            props = record["s"]
            name = props["name"]
            file_path = props["file_path"]
            current_status = props.get("status")

            abs_path = self._root / file_path

            if abs_path.exists():
                # File is still there -- symbol is fresh.
                report.fresh += 1
                continue

            # File is missing. Try to find the symbol elsewhere.
            new_path = self._find_symbol_by_name(name)

            if new_path is not None:
                # Found in a new location -- relocate.
                await self._relocate_node(name, file_path, new_path)
                report.relocated += 1
                report.details.append({
                    "name": name,
                    "action": "relocated",
                    "old_path": file_path,
                    "new_path": new_path,
                })
            elif current_status == "stale":
                # Already tagged stale -- idempotent, skip the write.
                report.stale += 1
                report.details.append({
                    "name": name,
                    "action": "already_stale",
                    "old_path": file_path,
                })
            else:
                # Not found anywhere -- mark as stale.
                await self._mark_stale(name, file_path)
                report.stale += 1
                report.details.append({
                    "name": name,
                    "action": "stale",
                    "old_path": file_path,
                })

        return report

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _find_symbol_by_name(self, name: str) -> str | None:
        """Search .py files under project_root for ``def name`` or ``class name``.

        Returns the project-relative path if found, or ``None``.
        """
        # Build a regex that matches the symbol definition at word boundary.
        # We anchor with ( or : to avoid matching substrings like
        # "def my_func_extended".
        pattern = re.compile(
            rf"^(?:def|class)\s+{re.escape(name)}\s*[\(:\[]", re.MULTILINE,
        )

        for py_file in self._root.rglob("*.py"):
            # Skip excluded directories.
            if any(part in _SKIP_DIRS for part in py_file.parts):
                continue
            try:
                text = py_file.read_text(errors="replace")
            except OSError:
                continue
            if pattern.search(text):
                return str(py_file.relative_to(self._root))

        return None

    async def _relocate_node(
        self, name: str, old_file_path: str, new_file_path: str,
    ) -> None:
        """Update a CodeSymbol node's file_path and last_verified timestamp."""
        now_iso = datetime.now(UTC).isoformat()
        query = """
            MATCH (s:CodeSymbol {name: $name, file_path: $old_file_path})
            SET s.file_path = $new_file_path,
                s.last_verified = $now,
                s.status = null
            """
        await self._ops.client.execute_write(
            query,
            {
                "name": name,
                "old_file_path": old_file_path,
                "new_file_path": new_file_path,
                "now": now_iso,
            },
        )

    async def _mark_stale(self, name: str, file_path: str) -> None:
        """Tag a CodeSymbol node as stale and invalidate its edges."""
        now_iso = datetime.now(UTC).isoformat()
        query = """
            MATCH (s:CodeSymbol {name: $name, file_path: $file_path})
            SET s.status = "stale",
                s.stale_since = $now
            RETURN elementId(s) AS id
            """
        records = await self._ops.client.execute_write(
            query,
            {
                "name": name,
                "file_path": file_path,
                "now": now_iso,
            },
        )
        if records:
            await self._ops.invalidate_edges_for_node(records[0]["id"])
