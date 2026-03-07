# Agentic Memory — Project Documentation

**Version:** 0.1.0 (Phase 1: Foundation)
**Python:** >=3.12
**License:** Unlicensed (private project)

---

## Table of Contents

1. [Overview](#1-overview)
2. [Architecture](#2-architecture)
3. [Directory Structure](#3-directory-structure)
4. [Installation & Setup](#4-installation--setup)
5. [Configuration](#5-configuration)
6. [Module Reference](#6-module-reference)
   - 6.1 [Data Models (`src/agentic_memory/models/`)](#61-data-models)
   - 6.2 [Graph Database Layer (`src/agentic_memory/graph/`)](#62-graph-database-layer)
   - 6.3 [Ingestion Pipeline (`src/agentic_memory/ingestion/`)](#63-ingestion-pipeline)
   - 6.4 [Public API (`src/agentic_memory/api.py`)](#64-public-api)
7. [Knowledge Graph Schema](#7-knowledge-graph-schema)
8. [Testing](#8-testing)
9. [Development Roadmap](#9-development-roadmap)

---

## 1. Overview

Agentic Memory is a **GraphRAG-based personalized memory system** that converts structured documentation into a Neo4j knowledge graph, enabling semantic retrieval for AI agents (primarily Claude Code) and human users.

### Core Concept

The project builds on a key insight: instead of writing documents first and chunking them later (the typical RAG approach), documents are written following a **linking guide** that pre-encodes graph structure at write time. Paragraph anchors become graph nodes, `Related:` blocks become edges, and `Code:` links become cross-domain edges. This system treats that structure as a first-class graph schema, producing a high-fidelity knowledge graph without LLM inference on the explicit portions.

### What Phase 1 Delivers

Phase 1 implements the **write path** — the ability to ingest structured documents and store them as a knowledge graph:

- **Structured Document Parser**: Deterministic extraction of nodes and edges from linking-guide-compliant markdown
- **Embedding Generation**: Vector embeddings via Google Gemini (`gemini-embedding-001`, 3072 dimensions)
- **Neo4j Graph Storage**: Typed nodes with vector indexes, uniqueness constraints, and CRUD operations
- **Public Python API**: `MemoryGraph` class for document ingestion and memory storage

### Planned Capabilities (Phases 2-5)

- Tri-mode retrieval engine (local vector + global community + hybrid)
- LLM entity extraction for unstructured content
- MS-GraphRAG parallel pipeline for A/B evaluation
- Self-healing maintenance agent with feedback learning
- MCP server for cross-client access
- Web UI / Obsidian integration

---

## 2. Architecture

```
┌────────────────────────────────────────────────────────────┐
│                     Public API Layer                        │
│                                                            │
│   MemoryGraph                                              │
│   ├── ingest_document(filepath)                            │
│   ├── remember(content, key, scope)                        │
│   └── query(query_text, mode)  [Phase 2 placeholder]      │
│                                                            │
├────────────────────────────────────────────────────────────┤
│                   Ingestion Pipeline Layer                  │
│                                                            │
│   PipelineB (Structure-First)                              │
│   ├── StructuredParser ─── deterministic markdown parsing  │
│   └── EmbeddingService ─── Gemini vector generation        │
│                                                            │
├────────────────────────────────────────────────────────────┤
│                  Graph Database Layer                       │
│                                                            │
│   GraphOperations                                          │
│   ├── upsert_node() ──── MERGE-based idempotent writes    │
│   ├── create_edge() ──── typed relationship creation       │
│   ├── traverse() ─────── N-hop neighbor discovery          │
│   └── vector_search() ── cosine similarity via index       │
│                                                            │
│   GraphClient ─────────── async Neo4j driver wrapper       │
│   Schema ──────────────── constraints + vector indexes     │
│                                                            │
├────────────────────────────────────────────────────────────┤
│                    Data Models Layer                        │
│                                                            │
│   9 Node Types: CodeSymbol, DocChunk, Entity, Memory,      │
│                 Community, Conversation, ConversationTurn,  │
│                 Feedback + NodeBase                         │
│   1 Edge Model: GraphEdge with 20 EdgeType variants        │
│                                                            │
└────────────────────────────────────────────────────────────┘
          │                                    │
          ▼                                    ▼
   ┌─────────────┐                    ┌──────────────┐
   │   Neo4j 5   │                    │  Gemini API  │
   │  Graph DB   │                    │  Embeddings  │
   └─────────────┘                    └──────────────┘
```

### Design Principles

| Principle | How It's Applied |
|-----------|-----------------|
| **Async-first** | All database and API operations use `async/await` via Neo4j's `AsyncDriver` |
| **Idempotent writes** | All node operations use Cypher `MERGE` — re-ingestion updates, never duplicates |
| **Dependency injection** | `GraphOperations`, `EmbeddingService` are passed as constructor arguments, enabling mocking |
| **Configuration via environment** | `pydantic-settings` with `AGENTIC_MEMORY_` prefix for all config values |
| **Dual confidence model** | Explicit edges (from linking guide) carry `confidence: 1.0`; LLM-extracted edges carry `0.0-1.0` |
| **Separation of concerns** | Models know nothing about Neo4j; graph layer knows nothing about parsing; API orchestrates |

---

## 3. Directory Structure

```
agentic-memory/
│
├── pyproject.toml                          # Project metadata, dependencies, tool config
├── .gitignore                              # Excludes __pycache__, .venv, .pytest_cache, etc.
│
├── docs/
│   ├── claude_code_document_linking_guide.md   # The writing convention that defines graph structure
│   ├── PROJECT_DOCUMENTATION.md                # This file
│   └── plans/
│       ├── 2026-03-07-graphrag-agentic-memory-design.md           # Approved system design
│       └── 2026-03-07-graphrag-agentic-memory-implementation.md   # 31-task implementation plan
│
├── src/
│   └── agentic_memory/                     # Main Python package
│       ├── __init__.py                     # Package init, exports __version__
│       ├── config.py                       # Settings class (pydantic-settings)
│       ├── api.py                          # MemoryGraph public API
│       │
│       ├── models/                         # Pydantic data models
│       │   ├── __init__.py                 # Re-exports all models
│       │   ├── nodes.py                    # 9 node types (CodeSymbol, DocChunk, etc.)
│       │   └── edges.py                    # EdgeType enum (20 types) + GraphEdge model
│       │
│       ├── graph/                          # Neo4j database layer
│       │   ├── __init__.py                 # Re-exports GraphClient, setup_schema, GraphOperations
│       │   ├── client.py                   # Async Neo4j driver wrapper
│       │   ├── schema.py                   # Constraints, indexes, vector index creation
│       │   └── operations.py               # CRUD: upsert, edge creation, traversal, vector search
│       │
│       └── ingestion/                      # Document ingestion pipelines
│           ├── __init__.py                 # Package docstring
│           ├── structured_parser.py        # Markdown → nodes + edges (deterministic)
│           ├── embeddings.py               # Gemini embedding generation
│           └── pipeline_b.py               # Structure-First pipeline orchestrator
│
└── tests/
    ├── conftest.py                         # Shared fixtures (Neo4j connection, clean_db)
    ├── test_models.py                      # Node + edge model tests (13 tests)
    ├── test_api.py                         # MemoryGraph API tests (2 tests)
    │
    ├── fixtures/
    │   └── sample_structured_doc.md        # Test fixture: linking-guide-compliant markdown
    │
    ├── test_graph/                         # Graph layer tests
    │   ├── __init__.py
    │   ├── test_client.py                  # Neo4j client connection tests (2 tests)
    │   ├── test_schema.py                  # Schema setup tests (3 tests)
    │   └── test_operations.py              # CRUD operation tests (5 tests)
    │
    └── test_ingestion/                     # Ingestion pipeline tests
        ├── __init__.py
        ├── test_structured_parser.py       # Parser tests (7 tests)
        ├── test_embeddings.py              # Embedding service tests (2 tests)
        └── test_pipeline_b.py              # Pipeline B integration tests (2 tests)
```

### Subdirectory Summary

| Subdirectory | Purpose | Files | Key Exports |
|---|---|---|---|
| `src/agentic_memory/` | Package root | 3 | `__version__`, `Settings`, `MemoryGraph` |
| `src/agentic_memory/models/` | Pydantic data models for all graph entities | 3 | `NodeBase`, `CodeSymbol`, `DocChunk`, `Entity`, `Memory`, `Community`, `Conversation`, `ConversationTurn`, `Feedback`, `EdgeType`, `GraphEdge` |
| `src/agentic_memory/graph/` | Neo4j database abstraction layer | 4 | `GraphClient`, `setup_schema`, `GraphOperations` |
| `src/agentic_memory/ingestion/` | Document parsing and ingestion pipelines | 4 | `parse_structured_doc`, `parse_markdown_sections`, `EmbeddingService`, `PipelineB` |
| `tests/` | Test root with shared fixtures | 3 | Pytest fixtures: `neo4j_uri`, `neo4j_credentials`, `neo4j_driver`, `clean_db` |
| `tests/fixtures/` | Static test data | 1 | `sample_structured_doc.md` |
| `tests/test_graph/` | Graph layer integration tests | 4 | 10 tests requiring live Neo4j |
| `tests/test_ingestion/` | Ingestion pipeline tests | 4 | 11 tests (7 unit, 2 mocked, 2 integration) |
| `docs/plans/` | Design documents and implementation plans | 2 | Approved design, 31-task plan |

---

## 4. Installation & Setup

### Prerequisites

- **Python 3.12+**
- **Neo4j 5.x** (via Docker or local install)
- **Google Gemini API key** (for embedding generation)

### Quick Start

```bash
# 1. Clone and install
git clone <repository-url>
cd agentic-memory
pip install -e ".[dev]"

# 2. Start Neo4j
docker run -d --name neo4j-agentic \
  -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/password \
  neo4j:5

# 3. Set Gemini API key
export AGENTIC_MEMORY_GEMINI_API_KEY="your-key-here"

# 4. Run tests
pytest -v
```

### Usage Example

```python
import asyncio
from agentic_memory.api import MemoryGraph

async def main():
    memory = MemoryGraph()
    await memory.connect()

    # Ingest a structured document
    stats = await memory.ingest_document("docs/my_document.md")
    print(f"Ingested: {stats}")

    # Store a personal memory
    await memory.remember(
        content="User prefers bun over npm",
        key="pkg_manager_preference",
        scope="global",
    )

    await memory.close()

asyncio.run(main())
```

---

## 5. Configuration

All settings are managed via `src/agentic_memory/config.py` using `pydantic-settings`. Every field can be overridden with an environment variable prefixed with `AGENTIC_MEMORY_`.

| Setting | Env Variable | Type | Default | Description |
|---|---|---|---|---|
| `neo4j_uri` | `AGENTIC_MEMORY_NEO4J_URI` | str | `bolt://localhost:7687` | Neo4j bolt protocol URI |
| `neo4j_user` | `AGENTIC_MEMORY_NEO4J_USER` | str | `neo4j` | Neo4j username |
| `neo4j_password` | `AGENTIC_MEMORY_NEO4J_PASSWORD` | str | `password` | Neo4j password |
| `gemini_api_key` | `AGENTIC_MEMORY_GEMINI_API_KEY` | str | `""` | Google Gemini API key |
| `gemini_embedding_model` | `AGENTIC_MEMORY_GEMINI_EMBEDDING_MODEL` | str | `gemini-embedding-001` | Embedding model identifier |
| `gemini_extraction_model` | `AGENTIC_MEMORY_GEMINI_EXTRACTION_MODEL` | str | `gemini-3.1-flash-lite` | LLM for entity extraction |
| `gemini_judge_model` | `AGENTIC_MEMORY_GEMINI_JUDGE_MODEL` | str | `gemini-3-pro` | LLM for evaluation judging |
| `embedding_dimensions` | `AGENTIC_MEMORY_EMBEDDING_DIMENSIONS` | int | `3072` | Vector embedding dimensionality |
| `default_retrieval_mode` | `AGENTIC_MEMORY_DEFAULT_RETRIEVAL_MODE` | str | `hybrid` | Default query routing mode |
| `default_top_k` | `AGENTIC_MEMORY_DEFAULT_TOP_K` | int | `10` | Number of results to return |
| `default_hops` | `AGENTIC_MEMORY_DEFAULT_HOPS` | int | `2` | Graph traversal depth |
| `min_edge_confidence` | `AGENTIC_MEMORY_MIN_EDGE_CONFIDENCE` | float | `0.5` | Minimum confidence for edge traversal |
| `token_budget` | `AGENTIC_MEMORY_TOKEN_BUDGET` | int | `4000` | Max tokens in assembled context |

---

## 6. Module Reference

### 6.1 Data Models

**Directory:** `src/agentic_memory/models/`

This subdirectory contains all Pydantic data models that define the shape of nodes and edges in the knowledge graph. Models handle validation, serialization to Neo4j properties, and provide type safety throughout the codebase.

#### `nodes.py` — Graph Node Types (148 lines)

All nodes that can exist in the knowledge graph. Nodes that come from ingestion pipelines inherit from `NodeBase`; standalone domain objects inherit directly from `BaseModel`.

##### NodeBase (abstract base)

```python
class NodeBase(BaseModel):
    embedding: Optional[list[float]] = None
    source: str = "pipeline_b"              # "pipeline_a" | "pipeline_b" | "both"
    created_at: datetime = Field(default_factory=_utcnow)

    def to_neo4j_properties(self) -> dict:
        """Serialize to Neo4j property dict. Excludes None fields.
        Converts datetime to ISO 8601 strings."""
```

##### CodeSymbol — A function, class, method, or module in the codebase

```python
class CodeSymbol(NodeBase):
    name: str                               # e.g., "refresh_access_token()"
    kind: str                               # "function" | "class" | "method" | "module"
    file_path: str                          # e.g., "src/auth/service.py"
    signature: Optional[str] = None         # Full signature if available
    last_verified: Optional[datetime] = None  # When last confirmed to exist
    status: Optional[str] = None            # "stale" when moved/deleted
```

##### DocChunk — A paragraph-level documentation chunk with an anchor

```python
class DocChunk(NodeBase):
    anchor: str                             # {#anchor-id} — must not be empty
    file_path: str                          # Source markdown file
    heading: str                            # Section heading text
    content: str                            # Full paragraph body
    chunk_type: Optional[str] = None        # "decision" | "bug" | "pattern" | "experiment" | "explanation"
```

Validation: `anchor` field rejects empty strings via `@field_validator`.

##### Entity — A named entity extracted by LLM

```python
class Entity(NodeBase):
    name: str                               # e.g., "Redis"
    entity_type: str                        # "technology" | "concept" | "person" | "pattern"
    description: str                        # What this entity is
    confidence: float = Field(ge=0.0, le=1.0)  # Extraction confidence
```

##### Memory — A user preference or learned fact

```python
class Memory(NodeBase):
    key: str                                # Unique identifier, e.g., "user_prefers_bun"
    content: str                            # Human-readable memory text
    scope: str = "project"                  # "global" | "project"
    project: Optional[str] = None           # Project name (if scope="project")
    last_accessed: Optional[datetime] = None
```

##### Community — A graph community detected by Leiden algorithm

```python
class Community(BaseModel):                 # NOTE: not NodeBase
    id: str                                 # Unique community ID
    level: int = 0                          # Hierarchy level (0, 1, 2)
    summary: str                            # LLM-generated community summary
    member_count: int                       # Number of member nodes
    embedding: Optional[list[float]] = None
    generated_at: datetime = Field(default_factory=_utcnow)
```

##### Conversation — A conversation session

```python
class Conversation(BaseModel):
    session_id: str
    project: Optional[str] = None
    started_at: datetime = Field(default_factory=_utcnow)
    summary: Optional[str] = None
    embedding: Optional[list[float]] = None
```

##### ConversationTurn — A single message within a conversation

```python
class ConversationTurn(BaseModel):
    turn_id: str
    session_id: str
    role: str                               # "user" | "assistant"
    content_summary: str                    # Summarized content (not raw)
    embedding: Optional[list[float]] = None
    timestamp: datetime = Field(default_factory=_utcnow)
```

##### Feedback — User feedback on maintenance agent actions

```python
class Feedback(BaseModel):
    action: str     # "edge_rejected" | "edge_accepted" | "node_corrected" | "merge_rejected"
    target_id: str
    reason: Optional[str] = None
    created_at: datetime = Field(default_factory=_utcnow)
```

#### `edges.py` — Edge Type Enum and Edge Model (61 lines)

##### EdgeType (str, Enum) — All 20 relationship types

| Category | Types | Confidence |
|---|---|---|
| **Explicit** (linking guide) | `REFERENCES`, `LINKS_TO_CODE`, `DOCUMENTED_IN` | Always 1.0 |
| **Code structure** | `CALLS`, `IMPORTS`, `DEFINED_IN` | Always 1.0 |
| **Extracted** (LLM) | `RELATED_TO`, `MENTIONS`, `IMPLEMENTS` | Variable 0.0-1.0 |
| **Semantic** | `CAUSED_BY`, `SOLVED_BY`, `SUPERSEDES` | Variable |
| **Community** | `BELONGS_TO`, `PARENT_OF` | Always 1.0 |
| **Memory** | `DERIVED_FROM` | Always 1.0 |
| **Conversation** | `PART_OF`, `NEXT`, `PRODUCED`, `DISCUSSED`, `RESULTED_IN` | Always 1.0 |

##### GraphEdge — A typed, weighted relationship between two nodes

```python
class GraphEdge(BaseModel):
    source_id: str                          # Neo4j elementId of source node
    target_id: str                          # Neo4j elementId of target node
    edge_type: EdgeType                     # Relationship type
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source: str = "pipeline_b"             # Which pipeline created this
    relation: Optional[str] = None          # Sub-type for RELATED_TO (e.g., "uses")
    created_at: datetime

    def to_neo4j_properties(self) -> dict:
        """Returns edge metadata for Neo4j.
        Excludes structural fields (source_id, target_id, edge_type)."""
```

---

### 6.2 Graph Database Layer

**Directory:** `src/agentic_memory/graph/`

This subdirectory manages all interactions with Neo4j. It provides an async client wrapper, schema management, and high-level CRUD operations.

#### `client.py` — Async Neo4j Driver Wrapper (48 lines)

```python
class GraphClient:
    def __init__(self, uri: str, user: str, password: str, database: str = "neo4j")
    async def connect(self) -> None
    async def close(self) -> None
    async def verify_connectivity(self) -> bool
    async def execute(self, query: str, params: dict | None = None) -> list[dict]
    async def execute_write(self, query: str, params: dict | None = None) -> list[dict]
```

- `execute()` runs Cypher queries in auto-commit sessions (suitable for reads)
- `execute_write()` uses explicit write transactions with automatic retry on transient errors
- All methods assert `connect()` has been called

#### `schema.py` — Graph Schema Setup (73 lines)

```python
async def setup_schema(client: GraphClient) -> None
```

Creates the following (all idempotent via `IF NOT EXISTS`):

**7 Uniqueness Constraints:**

| Constraint | Label | Unique Key(s) |
|---|---|---|
| `code_symbol_unique` | CodeSymbol | `(file_path, name)` |
| `doc_chunk_unique` | DocChunk | `(file_path, anchor)` |
| `entity_unique` | Entity | `name` |
| `memory_unique` | Memory | `key` |
| `community_unique` | Community | `id` |
| `conversation_unique` | Conversation | `session_id` |
| `turn_unique` | ConversationTurn | `turn_id` |

**5 Vector Indexes** (cosine similarity, 3072 dimensions):

| Index Name | Label | Property |
|---|---|---|
| `doc_chunk_embedding` | DocChunk | embedding |
| `entity_embedding` | Entity | embedding |
| `memory_embedding` | Memory | embedding |
| `community_embedding` | Community | embedding |
| `code_symbol_embedding` | CodeSymbol | embedding |

#### `operations.py` — Graph CRUD Operations (100 lines)

```python
class GraphOperations:
    def __init__(self, client: GraphClient)
    async def upsert_node(self, label: str, node: NodeBase | Any) -> str
    async def create_edge(self, edge: GraphEdge) -> None
    async def get_node(self, node_id: str) -> dict | None
    async def traverse(self, start_id: str, max_hops: int = 2, min_confidence: float = 0.0) -> list[dict]
    async def vector_search(self, index_name: str, query_vector: list[float], top_k: int = 10) -> list[dict]
```

**`LABEL_KEYS` constant** — Maps each node label to its unique key fields for MERGE operations:

```python
LABEL_KEYS = {
    "CodeSymbol": ["file_path", "name"],
    "DocChunk": ["file_path", "anchor"],
    "Entity": ["name"],
    "Memory": ["key"],
    "Community": ["id"],
    "Conversation": ["session_id"],
    "ConversationTurn": ["turn_id"],
    "Feedback": ["target_id", "action"],
}
```

**`upsert_node()`**: Generates a Cypher `MERGE` clause using the label's key fields, then `SET n += $props` to update all properties. Returns the Neo4j `elementId`.

**`traverse()`**: Variable-length path traversal (`*1..{max_hops}`) with confidence filtering. Returns distinct neighbors sorted by shortest path distance.

**`vector_search()`**: Calls Neo4j's built-in `db.index.vector.queryNodes()` procedure against a named vector index.

---

### 6.3 Ingestion Pipeline

**Directory:** `src/agentic_memory/ingestion/`

This subdirectory handles converting external content (documents, text) into graph nodes and edges. Currently implements Pipeline B (Structure-First); Pipeline A (MS-GraphRAG) is planned for Phase 3.

#### `structured_parser.py` — Deterministic Markdown Parser (249 lines)

Parses linking-guide-compliant markdown files into a flat list of node and edge descriptors. No LLM required — extraction is entirely pattern-based.

**Data classes:**

```python
@dataclass
class CodeReference:
    file: str       # e.g., "src/auth/service.py"
    symbol: str     # e.g., "refresh_access_token()"

@dataclass
class RelatedReference:
    target: str     # e.g., "auth-bugs.md#refresh-failure"

@dataclass
class Section:
    anchor: str
    heading: str
    body: str
    code_references: list[CodeReference]
    related_references: list[RelatedReference]
```

**Functions:**

```python
def parse_markdown_sections(filepath: Path | str) -> list[Section]
def parse_structured_doc(filepath: Path | str) -> list[dict]
```

**Parsing Algorithm (Stateful FSM):**

1. Read file line-by-line
2. Track three parsing modes: `body`, `code`, `related`
3. On heading matching `## Title {#anchor}` → start new section
4. On `Code:` line → switch to `code` mode, extract `file.py::symbol()` patterns
5. On `Related:` line → switch to `related` mode, extract `- target` patterns
6. Empty line → revert to `body` mode
7. Accumulate body text between mode transitions

**Expected Input Format** (from the linking guide):

```markdown
## Section Title {#anchor-id}

Body text describing the concept.

Code:
src/module/file.py::function_name()

Related:
- other-doc.md#other-anchor
- src/other/file.py::OtherClass
```

**Output Format** from `parse_structured_doc()`:

```python
[
    {"type": "DocChunk", "anchor": "...", "heading": "...", "body": "...", ...},
    {"type": "CodeSymbol", "file": "...", "symbol": "...", "id": "...", ...},
    {"type": "Edge", "edge_type": "LINKS_TO_CODE", "source": "...", "target": "...", ...},
]
```

#### `embeddings.py` — Gemini Embedding Service (29 lines)

```python
class EmbeddingService:
    def __init__(self, api_key: str | None = None)
    def embed(self, text: str) -> list[float]
    def embed_batch(self, texts: list[str]) -> list[list[float]]
```

Wraps the `google-genai` SDK to generate vector embeddings. Uses the Matryoshka Representation Learning (MRL) model `gemini-embedding-001` which outputs 3072-dimensional vectors (truncatable to 768 or 1536 without quality loss).

Both methods pass `output_dimensionality` from `settings.embedding_dimensions` to control vector size.

#### `pipeline_b.py` — Structure-First Pipeline Orchestrator (76 lines)

```python
class PipelineB:
    def __init__(self, ops: GraphOperations, embedding_service: EmbeddingService | None = None)
    async def ingest_document(self, filepath: str | Path) -> dict[str, int]
```

**Two-Pass Ingestion Algorithm:**

```
Input Document
     │
     ▼
parse_structured_doc() ──▶ list of {DocChunk, CodeSymbol, Edge} descriptors
     │
     ├── Pass 1: Create Nodes
     │   ├── DocChunk → embed content → upsert_node("DocChunk", ...) → store elementId
     │   └── CodeSymbol → upsert_node("CodeSymbol", ...) → store elementId
     │
     └── Pass 2: Create Edges
         └── For each Edge descriptor:
             ├── Look up source elementId from node_id_map
             ├── Look up target elementId from node_id_map
             ├── If both found → create_edge()
             └── If either missing → skip (cross-document reference)
```

**Return value:**

```python
{
    "doc_chunks_created": int,   # Number of DocChunk nodes upserted
    "code_symbols_created": int, # Number of CodeSymbol nodes upserted
    "edges_created": int,        # Number of edges created
}
```

Cross-document references (e.g., `auth-bugs.md#refresh-failure` when only `auth.md` was ingested) are silently skipped. They will be resolved when the referenced document is ingested later.

---

### 6.4 Public API

**File:** `src/agentic_memory/api.py` (65 lines)

```python
class MemoryGraph:
    def __init__(self, neo4j_uri=None, neo4j_user=None, neo4j_password=None)
    async def connect(self) -> None
    async def close(self) -> None
    async def ingest_document(self, filepath: str) -> dict[str, int]
    async def remember(self, content: str, key: str, scope="project", project=None) -> str
    async def query(self, query_text: str, mode=None) -> list[dict]  # Phase 2
```

**Lifecycle:**

```python
memory = MemoryGraph(neo4j_uri="bolt://localhost:7687")
await memory.connect()    # Initializes: driver → schema → embeddings → ops → pipeline
# ... use memory ...
await memory.close()      # Closes Neo4j driver
```

`connect()` performs lazy initialization in this order:
1. `GraphClient.connect()` — establish Neo4j connection
2. `setup_schema()` — ensure constraints and indexes exist
3. `EmbeddingService()` — initialize Gemini client
4. `GraphOperations()` — create CRUD operations handler
5. `PipelineB()` — create ingestion pipeline with ops + embeddings

All parameters fall back to `settings` defaults if not provided.

---

## 7. Knowledge Graph Schema

### Node Labels and Their Unique Keys

```
┌─────────────────────────────────────────────────────────────┐
│                    Neo4j Knowledge Graph                     │
│                                                             │
│  (:CodeSymbol)  ──  unique on (file_path, name)             │
│  (:DocChunk)    ──  unique on (file_path, anchor)           │
│  (:Entity)      ──  unique on (name)                        │
│  (:Memory)      ──  unique on (key)                         │
│  (:Community)   ──  unique on (id)                          │
│  (:Conversation)──  unique on (session_id)                  │
│  (:ConversationTurn) ── unique on (turn_id)                 │
│  (:Feedback)    ──  unique on (target_id, action)           │
│                                                             │
│  Vector Indexes (cosine, 3072 dims):                        │
│  ├── doc_chunk_embedding                                    │
│  ├── entity_embedding                                       │
│  ├── memory_embedding                                       │
│  ├── community_embedding                                    │
│  └── code_symbol_embedding                                  │
└─────────────────────────────────────────────────────────────┘
```

### Relationship Types

```
(:DocChunk)-[:REFERENCES]->(:DocChunk)           # Explicit cross-reference
(:DocChunk)-[:LINKS_TO_CODE]->(:CodeSymbol)      # Doc → code link
(:CodeSymbol)-[:DOCUMENTED_IN]->(:DocChunk)      # Code → doc backlink

(:CodeSymbol)-[:CALLS]->(:CodeSymbol)            # Function call graph
(:CodeSymbol)-[:IMPORTS]->(:CodeSymbol)          # Import dependency
(:CodeSymbol)-[:DEFINED_IN]->(:CodeSymbol)       # Method in class

(:Entity)-[:RELATED_TO {relation}]->(:Entity)    # Extracted relationship
(:DocChunk)-[:MENTIONS]->(:Entity)               # Entity mention
(:CodeSymbol)-[:IMPLEMENTS]->(:Entity)           # Code → concept

(:DocChunk)-[:CAUSED_BY]->(:DocChunk)            # Causal chain
(:DocChunk)-[:SOLVED_BY]->(:DocChunk)            # Problem → solution
(:DocChunk)-[:SUPERSEDES]->(:DocChunk)           # Version replacement

(:DocChunk)-[:BELONGS_TO]->(:Community)          # Community membership
(:Entity)-[:BELONGS_TO]->(:Community)
(:Community)-[:PARENT_OF]->(:Community)          # Community hierarchy

(:Memory)-[:DERIVED_FROM]->(:DocChunk|:Entity|:CodeSymbol)

(:ConversationTurn)-[:PART_OF]->(:Conversation)
(:ConversationTurn)-[:NEXT]->(:ConversationTurn) # Sequential order
(:ConversationTurn)-[:PRODUCED]->(:Memory|:DocChunk)  # Provenance
(:ConversationTurn)-[:DISCUSSED]->(:Entity|:CodeSymbol)
(:Conversation)-[:RESULTED_IN]->(:DocChunk|:Memory)
```

---

## 8. Testing

### Test Suite Overview

| Test File | Tests | Type | Requires Neo4j | Requires Gemini |
|---|---|---|---|---|
| `tests/test_models.py` | 13 | Unit | No | No |
| `tests/test_graph/test_client.py` | 2 | Integration | Yes | No |
| `tests/test_graph/test_schema.py` | 3 | Integration | Yes | No |
| `tests/test_graph/test_operations.py` | 5 | Integration | Yes | No |
| `tests/test_ingestion/test_structured_parser.py` | 7 | Unit | No | No |
| `tests/test_ingestion/test_embeddings.py` | 2 | Unit (mocked) | No | No |
| `tests/test_ingestion/test_pipeline_b.py` | 2 | Integration | Yes | No (mocked) |
| `tests/test_api.py` | 2 | Integration | Yes | No (mocked) |
| **Total** | **36** | | | |

### Running Tests

```bash
# All tests (requires Neo4j running)
pytest -v

# Unit tests only (no Neo4j needed)
pytest tests/test_models.py tests/test_ingestion/test_structured_parser.py tests/test_ingestion/test_embeddings.py -v

# Graph integration tests only
pytest tests/test_graph/ -v

# With coverage
pytest --cov=agentic_memory --cov-report=term-missing
```

### Test Fixtures

**`tests/conftest.py`** provides shared fixtures:

| Fixture | Scope | Description |
|---|---|---|
| `neo4j_uri` | function | Returns `bolt://localhost:7687` or `AGENTIC_MEMORY_NEO4J_URI` |
| `neo4j_credentials` | function | Returns `{user, password}` from env or defaults |
| `neo4j_driver` | function | Creates async Neo4j driver, closes after test |
| `clean_db` | function | Runs `MATCH (n) DETACH DELETE n` before and after each test |

**`tests/fixtures/sample_structured_doc.md`** is a minimal linking-guide-compliant document with 2 sections, used by parser and pipeline tests.

### Mocking Strategy

- **Gemini API** is always mocked in tests via `unittest.mock.patch`
- Mock embeddings return `[0.1] * 3072` (fixed-length float vectors)
- **Neo4j** is NOT mocked — tests use a real Neo4j instance for integration verification
- The `clean_db` fixture ensures test isolation by wiping all data between tests

---

## 9. Development Roadmap

### Current Status: Phase 1 Complete

| Phase | Status | Description |
|---|---|---|
| **Phase 1: Foundation** | Complete | Schema, parser, embeddings, Pipeline B, API |
| Phase 2: Full Retrieval | Planned | LLM extraction, community detection, tri-mode retrieval |
| Phase 3: MS-GraphRAG | Planned | Pipeline A, evaluation harness, A/B comparison |
| Phase 4: Maintenance Agent | Planned | Staleness detection, edge suggestion, feedback learning |
| Phase 5: Interface Expansion | Planned | MCP server, conversation ingestion, web UI |

### Phase 2 Tasks (Next)

- Task 11: LLM Entity Extractor (Gemini 3.1 Flash Lite)
- Task 12: Community Detection (Leiden algorithm)
- Task 13: Community Summarizer (Gemini 3 Pro)
- Task 14: Query Classifier (SPECIFIC / BROAD / HYBRID)
- Task 15: Graph Reranker (weighted scoring)
- Task 16: Local Search (vector + graph expansion)
- Task 17: Global Search (community summaries)
- Task 18: Hybrid Search (Reciprocal Rank Fusion)
- Task 19: Wire retrieval into MemoryGraph API

Full 31-task implementation plan: `docs/plans/2026-03-07-graphrag-agentic-memory-implementation.md`

Full system design: `docs/plans/2026-03-07-graphrag-agentic-memory-design.md`
