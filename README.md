# Engram

A GraphRAG memory system for AI agents. Dual-pipeline ingestion (structure-first + LLM), tri-mode retrieval with query expansion and LLM re-ranking, bi-temporal knowledge graph with memory evolution, exposed via MCP, REST API, and Obsidian plugin.

## Features

- **Dual-pipeline ingestion** — Structure-first deterministic parsing (Pipeline B) and LLM-only MS-GraphRAG extraction (Pipeline A) with A/B evaluation
- **Tri-mode retrieval** — Automatic query classification routes to local (specific), global (broad), or hybrid search with Reciprocal Rank Fusion
- **Bi-temporal edges** — `valid_from`/`valid_until` on relationships enable historical queries and automatic invalidation
- **Memory evolution** — New knowledge enriches neighboring nodes, making the graph self-improving over time
- **Query expansion** — LLM-generated query reformulations merged via RRF for better recall
- **LLM re-ranking** — Optional relevance scoring blended into the 6-signal reranker for higher precision
- **Session capture** — Ingest AI session transcripts as conversation nodes with provenance edges
- **Community detection** — Leiden algorithm clusters the graph; Gemini Pro generates community summaries
- **Maintenance agent** — Staleness detection, edge suggestion with feedback learning, duplicate consolidation
- **Multi-interface** — MCP server (7 tools, 3 resources), FastAPI REST API (11 endpoints), Next.js web dashboard, Obsidian plugin

## Architecture

```
                         ┌─────────────────────────┐
                         │      Public API          │
                         │      MemoryGraph         │
                         └────┬───────┬───────┬─────┘
                              │       │       │
                    ┌─────────┘       │       └─────────┐
                    ▼                 ▼                  ▼
              ┌───────────┐   ┌────────────┐   ┌──────────────┐
              │  MCP (7)  │   │ REST (11)  │   │   Obsidian   │
              │  FastMCP  │   │  FastAPI   │   │   Plugin     │
              └───────────┘   └────────────┘   └──────────────┘

         ┌──────────────────────────────────────────────────┐
         │              Retrieval Pipeline                   │
         │  QueryExpander → LocalSearch → LLMReranker       │
         │  GlobalSearch → HybridSearch (RRF fusion)        │
         │  QueryClassifier (LOCAL / GLOBAL / HYBRID)       │
         └──────────────────────────────────────────────────┘

         ┌──────────────────────────────────────────────────┐
         │              Ingestion Pipelines                  │
         │  Pipeline A: chunk → LLM extract → resolve →     │
         │              embed → upsert → communities        │
         │  Pipeline B: parse markdown → embed → upsert     │
         │  SessionCapture: transcripts → conversation nodes│
         └──────────────────────────────────────────────────┘

         ┌──────────────────────────────────────────────────┐
         │              Maintenance Layer                    │
         │  StalenessDetector · EdgeSuggester · Feedback    │
         │  ConsolidationEngine · EvolutionEngine           │
         └──────────────────────────────────────────────────┘

              ┌─────────────┐          ┌──────────────┐
              │   Neo4j 5   │          │  Gemini API  │
              │  Graph DB   │          │  Embed/LLM   │
              └─────────────┘          └──────────────┘
```

## Quick Start

### Prerequisites

- Python 3.12+
- Neo4j 5.x
- Google Gemini API key

### Install

```bash
git clone https://github.com/rabqatab/Engram-ClaudeCode.git
cd engram
uv pip install -e ".[dev]"
```

### Start Neo4j

```bash
docker run -d --name neo4j \
  -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/password \
  neo4j:5
```

### Set API Key

```bash
cp .env.example .env
# Edit .env and set your Gemini API key
```

Or via environment variable:

```bash
export AGENTIC_MEMORY_GEMINI_API_KEY="your-key-here"
```

### Use

```python
import asyncio
from agentic_memory.api import MemoryGraph

async def main():
    mg = MemoryGraph()
    await mg.connect()

    # Ingest a document
    await mg.ingest_document("docs/my-notes.md")

    # Store a memory
    await mg.remember("User prefers bun over npm", key="pkg_manager")

    # Query the knowledge graph
    result = await mg.query("How does authentication work?")
    for r in result.results:
        print(f"  {r['score']:.3f}  {r['properties'].get('name', r['node_id'])}")

    await mg.close()

asyncio.run(main())
```

### REST API

```bash
uv run python -m agentic_memory.rest_api
# http://localhost:8000

curl http://localhost:8000/health
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query_text": "How does the parser work?"}'
```

### MCP Server

```bash
uv run python -m agentic_memory.mcp_server
```

Add to your Claude Code config:

```json
{
  "mcpServers": {
    "engram": {
      "command": "uv",
      "args": ["run", "python", "-m", "agentic_memory.mcp_server"]
    }
  }
}
```

## Configuration

All settings use the `AGENTIC_MEMORY_` prefix:

| Variable | Default | Description |
|---|---|---|
| `NEO4J_URI` | `bolt://localhost:7687` | Neo4j connection |
| `NEO4J_USER` | `neo4j` | Neo4j username |
| `NEO4J_PASSWORD` | `password` | Neo4j password |
| `GEMINI_API_KEY` | *(required)* | Google Gemini API key |
| `QUERY_EXPANSION_ENABLED` | `false` | LLM query expansion |
| `EVOLUTION_ENABLED` | `false` | Memory evolution |
| `LLM_RERANKING_ENABLED` | `false` | LLM re-ranking |
| `AUTO_CAPTURE_ENABLED` | `false` | Auto session capture |

See [docs/PROJECT_DOCUMENTATION.md](docs/PROJECT_DOCUMENTATION.md) for the full configuration reference.

## Testing

```bash
# All tests (no Neo4j needed)
uv run pytest -m "not requires_neo4j" -v

# With coverage
uv run pytest -m "not requires_neo4j" --cov=agentic_memory

# Full suite (requires Neo4j)
uv run pytest -v
```

645 tests covering all subsystems.

## Knowledge Graph Schema

**8 node types:** CodeSymbol, DocChunk, Entity, Memory, Community, Conversation, ConversationTurn, Feedback

**20 edge types:** REFERENCES, LINKS_TO_CODE, CALLS, IMPORTS, RELATED_TO, MENTIONS, BELONGS_TO, PART_OF, NEXT, and more

**7 vector indexes** (cosine, 3072 dims) across all searchable node types

**Bi-temporal edges** with `valid_from`/`valid_until` for time-aware traversal

## Project Structure

```
src/agentic_memory/
├── api.py                  # MemoryGraph public API
├── config.py               # Settings (pydantic-settings)
├── mcp_server.py           # MCP server (FastMCP)
├── rest_api.py             # REST API (FastAPI)
├── models/                 # Pydantic node/edge models
├── graph/                  # Neo4j client, schema, CRUD
├── ingestion/              # Pipelines A/B, session capture
├── retrieval/              # Local/global/hybrid search, reranker, query expansion
├── community/              # Leiden detection, LLM summarization
├── maintenance/            # Staleness, suggestions, evolution, consolidation
└── evaluation/             # Benchmark runner, LLM judge, reporter

frontend/                   # Next.js web dashboard
obsidian-plugin/            # Obsidian plugin
```

## Documentation

- [Documentation Index](docs/INDEX.md) — Start here
- [Project Documentation](docs/PROJECT_DOCUMENTATION.md) — Architecture, schema, configuration, testing, roadmap
- [Module Reference](docs/MODULE_REFERENCE.md) — Detailed API signatures and pipeline diagrams
- [How-To Guide](docs/HOWTO.md) — Setup and usage for REST API, web dashboard, Obsidian plugin
- [Landscape Analysis](docs/LANDSCAPE_ANALYSIS.md) — Comparison with Mem0, Zep, Cognee, A-MEM, QMD, and others

## Tech Stack

- **Graph DB:** Neo4j 5
- **Embeddings:** Gemini Embedding 001 (3072 dims, MRL)
- **LLM Extraction:** Gemini 3.1 Flash Lite
- **LLM Judging:** Gemini 3.1 Pro
- **API:** FastAPI + FastMCP
- **Frontend:** Next.js 14, TypeScript, Tailwind CSS
- **Community Detection:** Leiden algorithm (igraph + leidenalg)

## Author

**Minhan Nick Cho** — [@rabqatab](https://github.com/rabqatab)
