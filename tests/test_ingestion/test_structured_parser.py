import pytest
from pathlib import Path
from agentic_memory.ingestion.structured_parser import (
    parse_structured_doc,
    parse_markdown_sections,
    Section,
)

FIXTURE_PATH = Path(__file__).parent.parent / "fixtures" / "sample_structured_doc.md"


class TestParseMarkdownSections:
    def test_extracts_sections_with_anchors(self):
        sections = parse_markdown_sections(FIXTURE_PATH)
        assert len(sections) == 2

    def test_section_has_anchor(self):
        sections = parse_markdown_sections(FIXTURE_PATH)
        assert sections[0].anchor == "token-refresh-logic"
        assert sections[1].anchor == "refresh-failure"

    def test_section_has_heading(self):
        sections = parse_markdown_sections(FIXTURE_PATH)
        assert sections[0].heading == "Token Refresh Logic"

    def test_section_has_content(self):
        sections = parse_markdown_sections(FIXTURE_PATH)
        assert "expired access tokens" in sections[0].body

    def test_section_has_code_references(self):
        sections = parse_markdown_sections(FIXTURE_PATH)
        refs = sections[0].code_references
        assert len(refs) == 1
        assert refs[0].file == "src/auth/service.py"
        assert refs[0].symbol == "refresh_access_token()"

    def test_section_has_related_references(self):
        sections = parse_markdown_sections(FIXTURE_PATH)
        related = sections[0].related_references
        assert len(related) == 2


class TestParseStructuredDoc:
    def test_returns_nodes_and_edges(self):
        result = parse_structured_doc(FIXTURE_PATH)
        doc_chunks = [r for r in result if r["type"] == "DocChunk"]
        code_symbols = [r for r in result if r["type"] == "CodeSymbol"]
        edges = [r for r in result if r["type"] == "Edge"]

        assert len(doc_chunks) == 2
        assert len(code_symbols) >= 2
        assert len(edges) >= 4
