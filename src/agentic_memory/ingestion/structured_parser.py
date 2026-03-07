"""Structured document parser for converting linking-guide-compliant markdown
into graph nodes and edges.

This is the core of Pipeline B -- it deterministically converts structured
markdown documents into DocChunk nodes, CodeSymbol nodes, and edges without
requiring an LLM.

The expected markdown format follows the linking guide:
- Headings with {#anchor-id} define section boundaries
- Code: blocks followed by file.py::symbol() lines define code references
- Related: blocks with bullet lists define cross-references
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class CodeReference:
    """A reference to a code symbol in a source file."""

    file: str
    symbol: str


@dataclass
class RelatedReference:
    """A reference to a related document section or code symbol."""

    target: str


@dataclass
class Section:
    """A parsed markdown section with its metadata."""

    anchor: str
    heading: str
    body: str
    code_references: list[CodeReference] = field(default_factory=list)
    related_references: list[RelatedReference] = field(default_factory=list)


# Pattern to match headings with {#anchor-id} syntax
_HEADING_PATTERN = re.compile(
    r"^(#{1,6})\s+(.+?)\s*\{#([a-zA-Z0-9_-]+)\}\s*$"
)

# Pattern to match code reference lines like: src/auth/service.py::refresh_access_token()
_CODE_REF_PATTERN = re.compile(
    r"^(\S+?\.py)::(\S+)$"
)

# Pattern to match related reference list items
_RELATED_ITEM_PATTERN = re.compile(
    r"^-\s+(.+)$"
)


def parse_markdown_sections(filepath: Path | str) -> list[Section]:
    """Parse a markdown file into Section objects.

    Detects headings with {#anchor} patterns to delimit sections.
    Within each section, extracts Code: blocks and Related: blocks.

    Args:
        filepath: Path to the markdown file to parse.

    Returns:
        A list of Section objects, one per anchored heading found.
    """
    filepath = Path(filepath)
    content = filepath.read_text(encoding="utf-8")
    lines = content.splitlines()

    sections: list[Section] = []
    current_section: Section | None = None

    # Track which parsing mode we are in within a section
    mode: str = "body"  # "body", "code", "related"

    for line in lines:
        # Check if this line is an anchored heading
        heading_match = _HEADING_PATTERN.match(line)
        if heading_match:
            # Finalize the previous section if any
            if current_section is not None:
                current_section.body = current_section.body.strip()
                sections.append(current_section)

            heading_text = heading_match.group(2).strip()
            anchor = heading_match.group(3)
            current_section = Section(
                anchor=anchor,
                heading=heading_text,
                body="",
            )
            mode = "body"
            continue

        # Skip lines before the first anchored section
        if current_section is None:
            continue

        # Check for mode-switching keywords
        stripped = line.strip()

        if stripped == "Code:":
            mode = "code"
            continue

        if stripped == "Related:":
            mode = "related"
            continue

        # Process line based on current mode
        if mode == "code":
            code_match = _CODE_REF_PATTERN.match(stripped)
            if code_match:
                current_section.code_references.append(
                    CodeReference(
                        file=code_match.group(1),
                        symbol=code_match.group(2),
                    )
                )
            elif stripped == "":
                # Empty line after code block ends code mode
                mode = "body"
            continue

        if mode == "related":
            related_match = _RELATED_ITEM_PATTERN.match(stripped)
            if related_match:
                current_section.related_references.append(
                    RelatedReference(target=related_match.group(1))
                )
            elif stripped == "":
                # Empty line after related block ends related mode
                mode = "body"
            continue

        # Default: body mode -- accumulate body text
        current_section.body += line + "\n"

    # Finalize the last section
    if current_section is not None:
        current_section.body = current_section.body.strip()
        sections.append(current_section)

    return sections


def _is_code_reference(target: str) -> bool:
    """Check if a related reference target is a code reference (file.py::symbol)."""
    return "::" in target and ".py" in target.split("::")[0]


def parse_structured_doc(filepath: Path | str) -> list[dict]:
    """Convert a structured markdown document into graph nodes and edges.

    Produces three types of records:
    - DocChunk: One per section, containing the section text and metadata.
    - CodeSymbol: One per unique code symbol referenced.
    - Edge: Relationships between nodes (LINKS_TO_CODE, REFERENCES).

    Args:
        filepath: Path to the markdown file to parse.

    Returns:
        A list of dicts, each with a "type" key of "DocChunk", "CodeSymbol",
        or "Edge".
    """
    sections = parse_markdown_sections(filepath)
    results: list[dict] = []
    seen_code_symbols: set[str] = set()

    # First pass: create DocChunk nodes for all sections
    for section in sections:
        results.append({
            "type": "DocChunk",
            "anchor": section.anchor,
            "heading": section.heading,
            "body": section.body,
        })

    # Second pass: create CodeSymbol nodes and edges
    for section in sections:
        doc_chunk_id = section.anchor

        # Process code references -> CodeSymbol nodes + LINKS_TO_CODE edges
        for code_ref in section.code_references:
            symbol_id = f"{code_ref.file}::{code_ref.symbol}"

            if symbol_id not in seen_code_symbols:
                results.append({
                    "type": "CodeSymbol",
                    "file": code_ref.file,
                    "symbol": code_ref.symbol,
                    "id": symbol_id,
                })
                seen_code_symbols.add(symbol_id)

            results.append({
                "type": "Edge",
                "edge_type": "LINKS_TO_CODE",
                "source": doc_chunk_id,
                "target": symbol_id,
            })

        # Process related references -> REFERENCES edges
        for related_ref in section.related_references:
            target = related_ref.target

            # If the related reference is a code symbol, also create a CodeSymbol node
            if _is_code_reference(target):
                parts = target.split("::")
                ref_file = parts[0]
                ref_symbol = parts[1] if len(parts) > 1 else ""
                symbol_id = f"{ref_file}::{ref_symbol}"

                if symbol_id not in seen_code_symbols:
                    results.append({
                        "type": "CodeSymbol",
                        "file": ref_file,
                        "symbol": ref_symbol,
                        "id": symbol_id,
                    })
                    seen_code_symbols.add(symbol_id)

                results.append({
                    "type": "Edge",
                    "edge_type": "REFERENCES",
                    "source": doc_chunk_id,
                    "target": symbol_id,
                })
            else:
                # Document cross-reference (e.g., auth-bugs.md#refresh-failure)
                results.append({
                    "type": "Edge",
                    "edge_type": "REFERENCES",
                    "source": doc_chunk_id,
                    "target": target,
                })

    return results
