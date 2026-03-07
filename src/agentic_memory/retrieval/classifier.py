"""Query classifier for tri-mode retrieval routing.

Classifies incoming queries into LOCAL (specific), GLOBAL (broad), or HYBRID
(mixed) to determine the optimal search strategy.

Currently uses heuristics only. LLM fallback for ambiguous queries is
intentionally deferred to a future iteration — the heuristics provide
sufficient coverage for the current query patterns.
"""

from __future__ import annotations

import re
from enum import Enum

__all__ = ["QueryMode", "classify_query"]


class QueryMode(str, Enum):
    """Retrieval mode determined by query classification."""

    LOCAL = "LOCAL"
    GLOBAL = "GLOBAL"
    HYBRID = "HYBRID"


# ---------------------------------------------------------------------------
# Detection patterns
# ---------------------------------------------------------------------------

# Code symbol patterns
_FUNC_CALL_RE = re.compile(r"\b\w+\(\)")  # e.g. foo(), my_func()
_CAMEL_CASE_RE = re.compile(r"\b[A-Z][a-z]+(?:[A-Z][a-z]+)+\b")  # e.g. MyClass, GraphNode
_SNAKE_CASE_TECH_RE = re.compile(
    r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b"
)  # e.g. refresh_token, get_user

# File path patterns
_FILE_EXT_RE = re.compile(
    r"\b[\w./-]*\w+\.(?:py|ts|js|jsx|tsx|rs|go|java|c|cpp|h|hpp|rb|toml|yaml|yml|json|md|sql|sh)\b"
)
_PATH_RE = re.compile(r"(?:^|[\s\"'])[./~]?(?:[\w.-]+/)+[\w.-]+")  # e.g. src/auth/service.py

# Line reference patterns
_LINE_REF_RE = re.compile(r"\blines?\s*\d+", re.IGNORECASE)

# Broad / summary keywords and phrases (matched case-insensitively)
_BROAD_PHRASES = [
    "summarize",
    "summary",
    "overview",
    "architecture",
    "high level",
    "high-level",
    "big picture",
    "explain the project",
    "explain the codebase",
    "what does this project do",
    "what is the purpose",
    "how does the",
    "how is the",
    "describe the overall",
    "general structure",
    "design of",
    "main components",
    "key concepts",
]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _has_code_symbol(query: str) -> bool:
    """Return True if the query contains code-like symbols."""
    if _FUNC_CALL_RE.search(query):
        return True
    if _CAMEL_CASE_RE.search(query):
        return True
    # Only count snake_case if it looks intentionally technical:
    # at least one underscore-separated segment with 2+ chars each side.
    if _SNAKE_CASE_TECH_RE.search(query):
        # Exclude very common English phrases that happen to match
        # (e.g., "ice_cream" won't appear in a code-query context, but
        # "refresh_token" will).  We keep this simple: any snake_case hit
        # is treated as a code symbol reference.
        return True
    return False


def _has_file_path(query: str) -> bool:
    """Return True if the query references a file path."""
    if _FILE_EXT_RE.search(query):
        return True
    if _PATH_RE.search(query):
        return True
    return False


def _has_line_reference(query: str) -> bool:
    """Return True if the query references a specific line number."""
    return bool(_LINE_REF_RE.search(query))


def _has_specific_target(query: str) -> bool:
    """Return True if the query targets a specific code artifact."""
    return _has_code_symbol(query) or _has_file_path(query) or _has_line_reference(query)


def _is_broad_query(query: str) -> bool:
    """Return True if the query is a broad/summary question."""
    lower = query.lower()
    return any(phrase in lower for phrase in _BROAD_PHRASES)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def classify_query(query: str) -> QueryMode:
    """Classify a query into a retrieval mode.

    Decision logic:
        1. If the query contains specific code symbols, file paths, or line
           references **and** does not also ask for a broad summary, route
           to LOCAL search.
        2. If the query is purely a broad / summary question with no specific
           targets, route to GLOBAL search.
        3. Otherwise default to HYBRID, which combines local and global results.

    Parameters
    ----------
    query:
        The natural-language query string.

    Returns
    -------
    QueryMode
        One of ``LOCAL``, ``GLOBAL``, or ``HYBRID``.
    """
    if not query or not query.strip():
        return QueryMode.HYBRID

    specific = _has_specific_target(query)
    broad = _is_broad_query(query)

    if specific and not broad:
        return QueryMode.LOCAL
    if broad and not specific:
        return QueryMode.GLOBAL
    # Mixed signals (both specific and broad) or neither clearly detected
    return QueryMode.HYBRID
