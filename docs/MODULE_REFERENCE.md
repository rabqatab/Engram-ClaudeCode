# Agentic Memory — Module Reference

> Extracted from [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md) Section 6.
> This file is the authoritative module-level reference for the codebase.

---

## Table of Contents

- [6.1 Data Models (`src/agentic_memory/models/`)](#61-data-models)
- [6.2 Graph Database Layer (`src/agentic_memory/graph/`)](#62-graph-database-layer)
- [6.3 Ingestion Pipeline (`src/agentic_memory/ingestion/`)](#63-ingestion-pipeline)
- [6.4 Community Detection & Summarization (`src/agentic_memory/community/`)](#64-community-detection--summarization)
- [6.5 Retrieval Pipeline (`src/agentic_memory/retrieval/`)](#65-retrieval-pipeline)
- [6.6 Public API (`src/agentic_memory/api.py`)](#66-public-api)
- [6.7 Evaluation Harness (`src/agentic_memory/evaluation/`)](#67-evaluation-harness)
- [6.8 Maintenance Subsystem (`src/agentic_memory/maintenance/`)](#68-maintenance-subsystem)
- [6.9 MCP Server (`src/agentic_memory/mcp_server.py`)](#69-mcp-server)
- [6.10 REST API (`src/agentic_memory/rest_api.py`)](#610-rest-api)
- [6.11 Web Dashboard (`frontend/`)](#611-web-dashboard)
- [6.12 Obsidian Plugin (`obsidian-plugin/`)](#612-obsidian-plugin)

---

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

##### GraphEdge — A typed, weighted, bi-temporal relationship between two nodes

```python
class GraphEdge(BaseModel):
    source_id: str                          # Neo4j elementId of source node
    target_id: str                          # Neo4j elementId of target node
    edge_type: EdgeType                     # Relationship type
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source: str = "pipeline_b"             # Which pipeline created this
    relation: Optional[str] = None          # Sub-type for RELATED_TO (e.g., "uses")
    created_at: datetime
    valid_from: datetime                    # When this relationship became valid [Phase 9]
    valid_until: Optional[datetime] = None  # When invalidated (None = currently valid) [Phase 9]

    def to_neo4j_properties(self) -> dict:
        """Returns edge metadata for Neo4j.
        Excludes structural fields (source_id, target_id, edge_type).
        Always includes valid_from; only includes valid_until when not None."""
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

#### `schema.py` — Graph Schema Setup (85 lines)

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

**7 Vector Indexes** (cosine similarity, 3072 dimensions):

| Index Name | Label | Property |
|---|---|---|
| `doc_chunk_embedding` | DocChunk | embedding |
| `entity_embedding` | Entity | embedding |
| `memory_embedding` | Memory | embedding |
| `community_embedding` | Community | embedding |
| `code_symbol_embedding` | CodeSymbol | embedding |
| `conversation_turn_embedding` | ConversationTurn | embedding |
| `conversation_embedding` | Conversation | embedding |

#### `operations.py` — Graph CRUD Operations (161 lines)

```python
class GraphOperations:
    def __init__(self, client: GraphClient)
    async def upsert_node(self, label: str, node: NodeBase | Any) -> str
    async def create_edge(self, edge: GraphEdge) -> None
    async def get_node(self, node_id: str) -> dict | None
    async def traverse(self, start_id: str, max_hops: int = 2, min_confidence: float = 0.0, as_of: datetime | None = None) -> list[dict]
    async def vector_search(self, index_name: str, query_vector: list[float], top_k: int = 10) -> list[dict]
    async def invalidate_edge(self, source_id: str, target_id: str, edge_type: str) -> bool        # [Phase 9]
    async def invalidate_edges_for_node(self, node_id: str) -> int                                  # [Phase 9]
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

**`traverse()`**: Variable-length path traversal (`*1..{max_hops}`) with confidence and temporal filtering. When `as_of` is provided, only edges valid at that timestamp are traversed; when `None` (default), only currently-valid edges (where `valid_until IS NULL`) are included. Returns distinct neighbors sorted by shortest path distance.

**`invalidate_edge()`** [Phase 9]: Sets `valid_until=now()` on a specific edge. Returns `True` if an edge was invalidated.

**`invalidate_edges_for_node()`** [Phase 9]: Invalidates all currently-valid edges touching a given node. Returns the count of edges invalidated.

**`vector_search()`**: Calls Neo4j's built-in `db.index.vector.queryNodes()` procedure against a named vector index.

---

### 6.3 Ingestion Pipeline

**Directory:** `src/agentic_memory/ingestion/`

This subdirectory handles converting external content (documents, text) into graph nodes and edges. Implements two parallel pipelines: Pipeline B (Structure-First) for structured documents and Pipeline A (LLM-Only, MS-GraphRAG) for unstructured text. The LLM Extractor is shared between both pipelines.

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
    def embed(self, text: str, *, task_type: str = "RETRIEVAL_DOCUMENT") -> list[float]
    def embed_batch(self, texts: list[str], *, task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]
    def embed_query(self, text: str) -> list[float]
```

Wraps the `google-genai` SDK to generate vector embeddings. Uses the Matryoshka Representation Learning (MRL) model `gemini-embedding-001` which outputs 3072-dimensional vectors (truncatable to 768 or 1536 without quality loss).

All methods pass `output_dimensionality` from `settings.embedding_dimensions` and a `task_type` to Gemini's `embed_content` API. The `task_type` parameter optimizes embeddings for the intended use:

- **`RETRIEVAL_DOCUMENT`** (default) — used by ingestion pipelines, community summarizer, `remember()`, and `ingest_conversation()` to index content
- **`RETRIEVAL_QUERY`** — used by `embed_query()`, called by `LocalSearch` and `GlobalSearch` when embedding search queries

This asymmetric embedding (document vs. query) improves retrieval accuracy by letting Gemini optimize each vector for its role in the search process.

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

#### `llm_extractor.py` — LLM Entity Extraction (232 lines) [Phase 2]

Extracts entities and relationships from unstructured text using Gemini 3.1 Flash Lite. This complements the deterministic structured parser — the parser handles linking-guide-compliant documents, while the LLM extractor handles free-form text. Supports **explicit context caching** for multi-chunk document extraction, reducing costs by 75-90% on cached tokens.

```python
@dataclass
class ExtractedData:
    entities: list[Entity] = field(default_factory=list)
    edges: list[GraphEdge] = field(default_factory=list)

class LLMExtractor:
    def __init__(self, api_key: str | None = None)
    def extract(self, text: str) -> ExtractedData
    def create_document_cache(self, document_text: str, *, ttl: str = "300s") -> str | None
    def extract_with_cache(self, chunk: str, cache_name: str) -> ExtractedData
    def delete_cache(self, cache_name: str) -> None
```

**Context Caching:**

| Method | Purpose |
|---|---|
| `create_document_cache()` | Caches `EXTRACTION_PROMPT` + full document text via `client.caches.create()`. Returns cache name or `None` if document < 4096 chars or API fails |
| `extract_with_cache()` | Sends only the chunk text with `GenerateContentConfig(cached_content=cache_name)`, reusing the cached prompt + document context |
| `delete_cache()` | Deletes the explicit cache via `client.caches.delete()`. Silently handles expiry/failure |

Cache lifecycle: create before chunk loop → use per chunk → delete in `finally` block. TTL defaults to 300s (5 min).

**Extraction Prompt:**

The prompt instructs Gemini to extract entities (people, technologies, concepts, patterns, decisions, bugs) and relationships (uses, implements, caused_by, solved_by, related_to, depends_on, references, mentions), returning raw JSON.

**Internal Components:**

| Function | Purpose |
|---|---|
| `_strip_code_fence(text)` | Removes markdown ````json` fences that LLMs sometimes add around JSON responses |
| `_parse_response(text)` | Defensive JSON parsing into `ExtractedData`; handles malformed responses, missing keys, non-list values |
| `_map_relation(relation)` | Maps 8 free-form relation strings to `EdgeType` enum values, with fallback to `RELATED_TO` |
| `_clamp_confidence(value)` | Clamps confidence to `[0.0, 1.0]`, returns `1.0` for non-numeric values |

**Relation Mapping:**

| LLM Relation String | EdgeType |
|---|---|
| `uses` | `CALLS` |
| `implements` | `IMPLEMENTS` |
| `caused_by` | `CAUSED_BY` |
| `solved_by` | `SOLVED_BY` |
| `related_to` | `RELATED_TO` |
| `depends_on` | `IMPORTS` |
| `references` | `REFERENCES` |
| `mentions` | `MENTIONS` |

All extracted entities carry `source="llm_extractor"` and all edges carry `source="llm_extractor"` to distinguish them from Pipeline B's explicit extractions.

#### `pipeline_a.py` — LLM-Only (MS-GraphRAG) Pipeline (275 lines) [Phase 3]

Processes all content through LLM extraction, following the MS-GraphRAG approach. This contrasts with Pipeline B which uses a deterministic parser for structured documents. For multi-chunk documents, **explicit context caching** is used to avoid retransmitting the full document + extraction prompt with each chunk.

```python
def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]
def resolve_entities(entities: list[Entity]) -> list[Entity]

class PipelineA:
    def __init__(self, ops, extractor, embedding_service=None,
                 community_detector=None, community_summarizer=None,
                 chunk_size=1000, chunk_overlap=200,
                 evolution_engine=None)
    async def ingest_text(self, text: str) -> dict[str, int]
    async def ingest_file(self, filepath: str | Path) -> dict[str, int]
```

**7-Step Pipeline:**

```
Input Text
     │
     ├── 1. Chunk Text ─── fixed-size chunking (default 1000 chars, 200 overlap)
     │       Raises ValueError if overlap >= chunk_size
     │
     ├── 2. LLM Extraction ─── cache-aware extraction per chunk
     │       ├── Multi-chunk: create_document_cache() → extract_with_cache()
     │       ├── Single-chunk: extract() (no caching overhead)
     │       ├── Cache failure: transparent fallback to uncached extract()
     │       └── try/finally ensures cache cleanup via delete_cache()
     │
     ├── 3. Entity Resolution ─── case-insensitive name dedup
     │       ├── Descriptions concatenated (space-separated)
     │       ├── Highest confidence score kept
     │       ├── First-seen entity_type preserved
     │       └── All resolved entities tagged source="pipeline_a"
     │
     ├── 4+5. Embed + Upsert ─── single pass (no double upsert)
     │       ├── embed_batch() for all resolved entities
     │       └── upsert_node() with embedding in one call
     │
     ├── 6. Community Detection ─── optional, Leiden algorithm
     │
     └── 7. Community Summarization ─── optional, LLM summaries
```

**Return value:**

```python
{
    "chunks": int,
    "entities_extracted": int,   # Raw count before resolution
    "entities_resolved": int,    # After case-insensitive dedup
    "edges_created": int,
    "entities_embedded": int,
    "communities_detected": int,
    "communities_summarized": int,
}
```

**Key Design Decisions:**

- **Overlap validation**: `chunk_text()` raises `ValueError` if `overlap >= chunk_size` to prevent infinite loops
- **Single-pass upsert**: Entities are embedded and upserted in one pass (steps 4+5 merged) to avoid the performance cost of double-upserting
- **Edge remapping**: Edges reference entity names; after resolution, names are remapped to Neo4j element IDs before edge creation
- **Missing entity edges skipped**: If an edge references an entity not in the resolved set, it is silently skipped with a debug log
- **Explicit context caching**: For multi-chunk documents (`len(chunks) > 1`), a Gemini explicit cache is created with the full document + extraction prompt. Each chunk extraction then only sends the chunk text, reusing the cached prefix. Cache is cleaned up in a `finally` block. Single-chunk documents skip caching entirely. If cache creation fails (document too small or API error), the pipeline transparently falls back to uncached `extract()` calls

---

### 6.4 Community Detection & Summarization

**Directory:** `src/agentic_memory/community/` [Phase 2]

This subdirectory clusters the knowledge graph into communities using the Leiden algorithm and generates human-readable summaries for each community via Gemini 3.1 Pro. Community summaries are the foundation of the global search retrieval mode.

#### `detection.py` — Leiden Community Detection (156 lines)

```python
class CommunityDetector:
    def __init__(self, client: GraphClient)
    async def detect(self, level: int = 0) -> list[str]
```

**Detection Pipeline:**

```
Neo4j Graph
     │
     ├── Step 0: Clean up previous communities at this level (DETACH DELETE)
     │
     ├── Step 1: Export graph
     │   ├── Nodes: DocChunk, Entity, CodeSymbol, Memory
     │   └── Edges: All relationship types EXCEPT BELONGS_TO and PARENT_OF
     │
     ├── Step 2: Build igraph
     │   ├── Create undirected graph with deduped edges
     │   └── Edge dedup: set of (min(src, tgt), max(src, tgt)) tuples
     │
     ├── Step 3: Run Leiden algorithm
     │   └── leidenalg.find_partition(graph, ModularityVertexPartition)
     │
     └── Step 4: Write results to Neo4j
         ├── MERGE Community nodes with UUID ids
         └── MERGE BELONGS_TO edges with metadata:
             source='leiden', confidence=1.0, created_at=<timestamp>
```

**Key Design Decisions:**

- **Idempotent re-runs**: Previous communities at the given level are cleaned up via `DETACH DELETE` before re-running
- **Edge deduplication**: Multiple relationship types between the same pair of nodes are collapsed into a single undirected edge to prevent modularity inflation
- **Atomic writes**: Each community's node and `BELONGS_TO` edges are created in a single Cypher `WITH` transaction
- **BELONGS_TO metadata**: Edges carry `source`, `confidence`, and `created_at` properties consistent with all other edges in the graph

**Dependencies:** `igraph>=0.11`, `leidenalg>=0.10`

#### `summarizer.py` — Community Summarization (168 lines)

```python
class CommunitySummarizer:
    def __init__(self, client: GraphClient, embedding_service: EmbeddingService, api_key: str | None = None)
    async def summarize_all(self) -> int
```

**Summarization Pipeline:**

```
For each Community node:
     │
     ├── 1. Gather member content via BELONGS_TO edges
     │   └── Format by node type:
     │       ├── Entity: "Entity: {name} ({type}) - {description}"
     │       ├── DocChunk: "Document: {heading} - {content}"
     │       ├── CodeSymbol: "Code: {name} ({kind}) in {file_path}"
     │       ├── Memory: "Memory: {key} - {content}"
     │       └── Other: "{name} - {description}"
     │
     ├── 2. Generate summary via Gemini 3.1 Pro (2-4 sentences)
     │
     ├── 3. Embed the summary via EmbeddingService
     │
     └── 4. Update Community node:
         SET c.summary = $summary,
             c.embedding = $embedding,
             c.generated_at = $generated_at
```

- Communities with no member content are skipped with a warning
- Failed summarization calls are logged and skipped (does not abort the batch)
- Returns the count of successfully summarized communities

---

### 6.5 Retrieval Pipeline

**Directory:** `src/agentic_memory/retrieval/` [Phase 2]

This subdirectory implements the tri-mode retrieval engine that answers queries by combining vector similarity, graph structure, and community analysis.

#### `classifier.py` — Query Routing (154 lines)

Classifies incoming queries into one of three retrieval modes using heuristic pattern matching.

```python
class QueryMode(str, Enum):
    LOCAL = "LOCAL"      # Specific code/file references
    GLOBAL = "GLOBAL"    # Broad summary/overview questions
    HYBRID = "HYBRID"    # Mixed signals or default

def classify_query(query: str) -> QueryMode
```

**Detection Patterns:**

| Category | Pattern | Examples |
|---|---|---|
| **Function calls** | `\b\w+\(\)` | `foo()`, `my_func()` |
| **CamelCase symbols** | `\b[A-Z][a-z]+(?:[A-Z][a-z]+)+\b` | `MyClass`, `GraphNode` |
| **snake_case tech terms** | `\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b` | `refresh_token`, `get_user` |
| **File extensions** | `.py`, `.ts`, `.js`, `.jsx`, `.tsx`, `.rs`, `.go`, etc. | `auth/service.py` |
| **File paths** | `[./~]?(?:[\w.-]+/)+[\w.-]+` | `src/auth/service.py` |
| **Line references** | `lines?\s*\d+` | `line 42`, `lines 10` |
| **Broad phrases** | 17 phrases | `"summarize"`, `"overview"`, `"architecture"`, `"high level"`, `"big picture"`, etc. |

**Classification Logic:**

1. If specific targets detected AND no broad phrases → `LOCAL`
2. If broad phrases detected AND no specific targets → `GLOBAL`
3. Otherwise (mixed signals or neither) → `HYBRID`

LLM fallback for ambiguous queries is intentionally deferred — heuristics provide sufficient coverage for current query patterns.

#### `reranker.py` — Graph-Aware Reranking (237 lines)

After graph expansion produces candidate nodes, the reranker re-scores each using a 6-signal weighted formula.

```python
@dataclass
class ScoredCandidate:
    node_id: str
    score: float                          # Final weighted composite score
    properties: dict[str, Any]            # Arbitrary node properties
    vector_similarity_score: float        # Raw vector sim (0.0-1.0)
    edge_confidence_score: float          # Raw edge confidence (0.0-1.0)
    hop_distance_score: float             # Transformed: 1/(1+hops)
    node_freshness_score: float           # Transformed: 1/(1+days_old)
    explicit_edge_bonus_score: float      # 1.0 if pipeline_b, else 0.0
    temporal_validity_score: float        # 1.0 if valid_until is None, else 0.0 [Phase 9]

def compute_graph_score(candidate: dict, weights: dict | None = None, now: datetime | None = None) -> ScoredCandidate
def rerank(candidates: list[dict], weights: dict | None = None, now: datetime | None = None) -> list[ScoredCandidate]
```

**Default Weights (sum to 1.0):**

| Signal | Weight | Formula | Rationale |
|---|---|---|---|
| `vector_similarity` | 0.4 | Raw cosine similarity score | Primary relevance signal |
| `edge_confidence` | 0.2 | Raw confidence from edge metadata | Explicit relationships more reliable |
| `hop_distance` | 0.2 | `1.0 / (1.0 + max(0, hops))` | Closer nodes more relevant |
| `node_freshness` | 0.05 | `1.0 / (1.0 + days_old)` | Recent knowledge preferred |
| `explicit_edge_bonus` | 0.1 | `1.0` if source is `pipeline_b` | Reward structure-first edges |
| `temporal_validity` | 0.05 | `1.0` if `valid_until` is None, else `0.0` | Penalize expired edges [Phase 9] |

**Signal Key Filtering:** A module-level `_SIGNAL_KEYS` frozenset defines which candidate dict keys are scoring signals vs. node properties. Keys not in this set are passed through as `ScoredCandidate.properties`.

#### `local_search.py` — Local (Specific) Search (258 lines)

Local search is the retrieval mode for specific queries about code symbols, files, or targeted concepts. Since Phase 6, it also searches ConversationTurn nodes.

```python
class LocalSearch:
    def __init__(self, graph_ops: GraphOperations, embedding_service: EmbeddingService,
                 indexes: list[str] | None = None, llm_reranker: LLMReranker | None = None)
    async def search(self, query: str, top_k: int | None = None, hops: int | None = None,
                     min_confidence: float | None = None, weights: dict[str, float] | None = None) -> list[ScoredCandidate]
    async def search_expanded(self, queries: list[str], ...) -> list[ScoredCandidate]  # [Phase 9]
```

**7-Step Pipeline:**

```
Query Text
     │
     ├── 1. Embed ─── EmbeddingService.embed_query(query)
     │
     ├── 2. Multi-Index Vector Search ─── 5 indexes, top_k×3 per index
     │   ├── doc_chunk_embedding
     │   ├── entity_embedding
     │   ├── memory_embedding
     │   ├── code_symbol_embedding
     │   └── conversation_turn_embedding
     │   (concurrent via asyncio.gather, failed indexes skipped)
     │
     ├── 3. Graph Expansion ─── traverse N hops from each unique candidate
     │   (concurrent traversals, deduplicated start nodes)
     │
     ├── 4. Deduplication ─── per node_id:
     │   ├── max(vector_score)
     │   ├── max(edge_confidence)
     │   └── min(hop_distance)
     │
     ├── 5. Rerank ─── compute_graph_score() for each, sort DESC
     │
     ├── 5b. Optional LLM Re-ranking [Phase 9]
     │   └── If LLMReranker set, enabled, and score spread < threshold:
     │       score → blend with LLM relevance scores
     │
     └── 6. Truncate ─── return top_k results
```

**`search_expanded()`** [Phase 9]: Runs `search()` for each query in the list, merges all results via Reciprocal Rank Fusion. Single-query lists delegate directly to `search()`. Used by `HybridSearch` when query expansion is enabled.

#### `global_search.py` — Global (Broad) Search (222 lines)

Global search is the retrieval mode for broad queries about architecture, summaries, or concepts.

```python
@dataclass
class CommunityResult:
    community_id: str                     # UUID of the Community node
    summary: str                          # LLM-generated summary text
    score: float                          # Vector similarity to query
    key_members: list[dict[str, Any]]     # Top member entities with id, name, labels, properties

class GlobalSearch:
    def __init__(self, graph_ops: GraphOperations, embedding_service: EmbeddingService, graph_client: GraphClient)
    async def search(self, query: str, top_communities: int | None = None, members_per_community: int | None = None) -> list[CommunityResult]
```

**Pipeline:**

```
Query Text
     │
     ├── 1. Embed ─── EmbeddingService.embed_query(query)
     │
     ├── 2. Community Vector Search ─── community_embedding index
     │
     ├── 3. Member Lookup ─── concurrent per community
     │   └── MATCH (member)-[r:BELONGS_TO]->(c:Community {id: $id})
     │       RETURN elementId(member) AS id, labels(member), properties(member)
     │       ORDER BY r.confidence DESC LIMIT $limit
     │
     └── 4. Build CommunityResult objects, sorted by score DESC
```

- Each `key_members` entry includes the member's `elementId` for consistent ID referencing across local and global results
- Failed member lookups are isolated per community (the community is returned with an empty member list)
- Default: 10 members per community

#### `hybrid_search.py` — Hybrid Search with RRF (316 lines)

Hybrid search is the default retrieval mode. It runs local and global searches in parallel, merges results with Reciprocal Rank Fusion, and assembles the final context within a token budget.

```python
@dataclass
class HybridResult:
    results: list[ScoredCandidate]              # RRF-fused, budget-truncated results
    community_summaries: list[CommunityResult]  # Always included as framing context
    total_tokens: int                           # Estimated total tokens used

class HybridSearch:
    def __init__(self, local_search: LocalSearch, global_search: GlobalSearch,
                 query_expander: QueryExpander | None = None)  # [Phase 9]
    async def search(self, query: str, top_k: int | None = None, top_communities: int = 3, token_budget: int | None = None) -> HybridResult
```

**Pipeline:**

```
Query Text
     │
     ├── 1. Parallel Execution ─── asyncio.gather
     │   ├── LocalSearch.search(query, top_k)
     │   └── GlobalSearch.search(query, top_communities)
     │
     ├── 2. Flatten Community Members ─── convert to ScoredCandidate list
     │   └── Each member scored at its parent community's vector score
     │
     ├── 3. Reciprocal Rank Fusion
     │   ├── Input: [local_results, community_member_candidates]
     │   ├── Formula: score = sum(1 / (k + rank_i)), k=60
     │   ├── 1-based ranking per list
     │   └── Best candidate object preserved per node_id
     │
     ├── 4. Token Budget Assembly
     │   ├── Community summaries ALWAYS included first (as framing)
     │   ├── Summary tokens counted toward budget
     │   └── Fused results added one-by-one until budget exhausted
     │
     └── Return HybridResult
```

**RRF Implementation Details:**

```python
def reciprocal_rank_fusion(ranked_lists: list[list[ScoredCandidate]], k: int = 60) -> list[ScoredCandidate]
```

- Uses the standard RRF formula from the original paper (k=60)
- When the same node appears in multiple lists, its RRF scores are summed
- The `ScoredCandidate` object with the highest original score is preserved (for properties)
- Candidate's `.score` attribute is replaced with its RRF score

**Token Estimation:**

```python
def _estimate_tokens(text: str) -> int
    # tokens ≈ words / 0.75  (~1.33 tokens per word)
```

---

### 6.6 Public API

**File:** `src/agentic_memory/api.py` (507 lines)

```python
@dataclass
class QueryResult:
    results: list[dict[str, Any]]               # [{node_id, score, properties}, ...]
    community_summaries: list[dict[str, Any]]    # [{community_id, summary, score, key_members}, ...]
    mode: str = "HYBRID"                         # The QueryMode that was used

class MemoryGraph:
    def __init__(self, neo4j_uri=None, neo4j_user=None, neo4j_password=None)
    async def connect(self) -> None
    async def close(self) -> None
    async def ingest_document(self, filepath: str) -> dict[str, int]
    async def remember(self, content: str, key: str, scope="project", project=None) -> str
    async def query(self, query_text: str, mode: str | None = None) -> QueryResult
    async def ingest_conversation(self, session_id: str, turns: list, project=None, summary=None) -> dict[str, int]

    # Maintenance methods [Phase 4]
    async def run_maintenance(self, project_root=None, include_staleness=True, include_suggestions=True, include_consolidation=True) -> dict[str, Any]
    async def review_suggestions(self, max_age_days=7, min_edges=2) -> list[dict[str, Any]]
    async def feedback(self, action: str, source_id: str, target_id: str, reason=None) -> str

    # Session capture [Phase 9]
    async def ingest_session(self, session_id: str, messages: list[dict[str, str]], project=None) -> dict[str, int]
```

**Lifecycle:**

```python
memory = MemoryGraph(neo4j_uri="bolt://localhost:7687")
await memory.connect()    # Initializes all components
# ... use memory ...
await memory.close()      # Closes Neo4j driver
```

`connect()` performs lazy initialization in this order:
1. `GraphClient.connect()` — establish Neo4j connection
2. `setup_schema()` — ensure constraints and indexes exist
3. `EmbeddingService()` — initialize Gemini client
4. `GraphOperations()` — create CRUD operations handler
5. `PipelineB()` — create ingestion pipeline with ops + embeddings
6. `LocalSearch()` — create local search with graph ops + embeddings
7. `GlobalSearch()` — create global search with graph ops + embeddings + client
8. `HybridSearch()` — create hybrid search with local + global

**Query Routing:**

```
query(query_text, mode=None)
     │
     ├── If mode is provided: use QueryMode(mode.upper())
     │   └── Raises ValueError for invalid mode strings
     │
     ├── If mode is None: classify_query(query_text)
     │
     ├── LOCAL → LocalSearch.search() → serialize to QueryResult
     │   └── results only, no community_summaries
     │
     ├── GLOBAL → GlobalSearch.search() → serialize to QueryResult
     │   └── community_summaries only, no results
     │
     └── HYBRID → HybridSearch.search() → serialize to QueryResult
         └── both results and community_summaries
```

**Serialization Helpers:**

- `_serialize_scored_candidates()` — Extracts `{node_id, score, properties}` from each `ScoredCandidate`
- `_serialize_community_results()` — Extracts `{community_id, summary, score, key_members}` from each `CommunityResult`
- `_serialize_edge_suggestion()` — Extracts `{source_id, target_id, edge_type, confidence, reason, source_label, target_label}` from `EdgeSuggestion`

**Maintenance Methods (Phase 4):**

```
run_maintenance(project_root, include_staleness, include_suggestions, include_consolidation)
     │
     ├── 1. Staleness Scan (if enabled)
     │   ├── Requires project_root (ValueError if None)
     │   └── Returns StalenessReport
     │
     ├── 2. Edge Suggestions (if enabled)
     │   ├── Loads RejectionFilter from Feedback nodes
     │   ├── Runs EdgeSuggester.suggest()
     │   ├── Filters rejected pairs
     │   └── Returns serialized suggestion dicts
     │
     ├── 3. Consolidation (if enabled)
     │   └── Returns ConsolidationReport
     │
     └── Returns {staleness_report, suggestions, consolidation_report}

review_suggestions(max_age_days, min_edges)
     │ — Convenience method for suggestion review
     ├── Loads RejectionFilter
     ├── Runs EdgeSuggester.suggest() with custom params
     └── Returns filtered, serialized suggestion dicts

feedback(action, source_id, target_id, reason)
     │ — Records user decision on edge suggestions
     └── Creates Feedback node via FeedbackRecorder
```

All parameters fall back to `settings` defaults if not provided.

---

### 6.7 Evaluation Harness

**Directory:** `src/agentic_memory/evaluation/` [Phase 3]

This subdirectory implements the A/B evaluation framework for comparing Pipeline A and Pipeline B. It provides automated benchmark execution, LLM-based relevance scoring, and markdown report generation with statistical significance testing.

#### `benchmark.py` — Benchmark Runner (193 lines)

```python
BENCHMARK_QUERIES: list[dict[str, Any]]   # 5 predefined queries

@dataclass
class BenchmarkResult:
    query: str                              # Original query text
    query_type: str                         # "specific" | "broad" | "hybrid" | "memory" | "provenance"
    mode: str                               # QueryMode used (or "ERROR")
    results: list[dict[str, Any]]           # From QueryResult.results
    community_summaries: list[dict[str, Any]]
    latency_ms: float                       # Wall-clock time via perf_counter
    expected: dict[str, Any]                # expected_* fields from query dict

class BenchmarkRunner:
    def __init__(self, memory: MemoryGraph)
    async def run(self, queries=None) -> list[BenchmarkResult]
    async def run_single(self, query_dict) -> BenchmarkResult
```

**Predefined Queries:**

| # | Query | Type | Expected |
|---|---|---|---|
| 1 | "How does refresh_access_token handle expired tokens?" | specific | `src/auth/service.py` |
| 2 | "What are the main architectural patterns?" | broad | auth, caching, retry |
| 3 | "Why does the auth system use Redis for locking?" | hybrid | — |
| 4 | "What does the user prefer for package management?" | memory | bun |
| 5 | "When did we decide to use Neo4j?" | provenance | Conversation |

- Failed queries return `mode="ERROR"` with empty results (no crash)
- Latency measured via `time.perf_counter()` (high-resolution wall-clock)

#### `judge.py` — LLM Relevance Judge (232 lines)

```python
JUDGE_PROMPT: str   # Prompt template with {query} and {context} placeholders

@dataclass
class JudgeResult:
    query: str
    score: int          # 1-5 relevance score
    reasoning: str      # LLM's explanation
    raw_response: str   # Full response for debugging

class LLMJudge:
    def __init__(self, api_key: str | None = None)
    def judge(self, query: str, context: str) -> JudgeResult
    def judge_benchmark_result(self, benchmark_result: BenchmarkResult) -> JudgeResult
```

**Score Parsing (Two-Pass):**

1. `_SCORE_LABEL_RE` — matches `Score (1-5): N` or `Score: N` (preferred)
2. `_SCORE_STANDALONE_RE` — matches standalone digit 1-5 not part of a range (fallback)
3. Default: returns 3 if no valid score found

**Context Assembly:**

`_assemble_context()` builds a textual representation from results and community summaries:
- Results: `"Result 1 (score=0.85): <content or description or name>"`
- Communities: `"Community Summary 1: <summary>"`
- Empty: `"(no results)"`

#### `reporter.py` — Markdown Comparison Report (569 lines)

```python
@dataclass
class EvalResult:
    pipeline_name: str
    benchmark_results: list[BenchmarkResult]
    judge_results: list[JudgeResult]

@dataclass
class ComparisonReport:
    pipeline_a: EvalResult
    pipeline_b: EvalResult
    generated_at: str       # ISO-8601
    markdown: str           # Rendered report

class Reporter:
    def generate_report(self, pipeline_a: EvalResult, pipeline_b: EvalResult) -> ComparisonReport
```

**Report Sections:**

1. **Summary Header** — generation timestamp, pipeline names
2. **Per-Query Comparison Table** — query, type, scores, winner, latencies
3. **Aggregate Statistics** — mean, median, std dev of scores; mean latency
4. **Score Distribution** — histogram of 1-5 scores per pipeline
5. **Statistical Significance** — Wilcoxon signed-rank test (requires n >= 6, graceful scipy fallback)
6. **Recommendation** — data-driven suggestion based on mean scores and significance

**Wilcoxon Test Edge Cases:**

| Condition | Behavior |
|---|---|
| Score lists different lengths | Returns note, no test |
| Sample size < 6 | Returns note, insufficient data |
| All paired differences zero | Returns p=1.0, scores identical |
| scipy not installed | Returns note, graceful fallback |
| Test fails for other reason | Returns note with error message |

---

### 6.8 Maintenance Subsystem

**Directory:** `src/agentic_memory/maintenance/` [Phase 4]

This subsystem keeps the knowledge graph accurate and well-connected through four components: staleness detection, edge suggestion, feedback learning, and consolidation.

#### `staleness.py` — Staleness Detector (162 lines)

```python
@dataclass
class StalenessReport:
    total_scanned: int = 0
    fresh: int = 0                         # File+symbol still exists
    relocated: int = 0                     # Symbol found at a different path
    stale: int = 0                         # Symbol not found anywhere
    details: list[dict[str, Any]]          # Per-symbol action details

class StalenessDetector:
    def __init__(self, ops: GraphOperations, project_root: Path)
    async def scan(self) -> StalenessReport
```

**Detection Pipeline:**

```
scan()
 ├── Query all CodeSymbol nodes via Cypher
 ├── For each symbol:
 │   ├── File exists? → "fresh", skip
 │   ├── File missing? → attempt relocation
 │   │   ├── Regex search: ^(?:def|class)\s+{name}\s*[\(:\[]
 │   │   ├── Skips: .venv, __pycache__, node_modules, .git, .tox, .mypy_cache
 │   │   ├── Found? → update file_path via Cypher SET → "relocated"
 │   │   ├── Already stale? → count as "stale", skip the write (idempotent)
 │   │   └── Not found? → tag status="stale", invalidate edges → "stale"
 └── Return StalenessReport
```

#### `edge_suggester.py` — Edge Suggester (295 lines)

```python
@dataclass
class EdgeSuggestion:
    source_id: str
    target_id: str
    edge_type: EdgeType
    confidence: float                      # LLM-assessed (0.0-1.0)
    reason: str                            # LLM explanation
    source_label: str
    target_label: str

class EdgeSuggester:
    def __init__(self, ops: GraphOperations, llm_client=None)
    async def suggest(self, max_age_days=7, min_edges=2, similarity_threshold=0.8, confidence_threshold=0.6) -> list[EdgeSuggestion]
```

**Suggestion Pipeline:**

```
suggest()
 ├── Find "lonely" nodes: created recently, few edges
 │   └── Parameterized Cypher with $age_duration, $min_edges
 ├── Create assessment cache (if 2+ lonely nodes with >= 4096 chars context)
 │   └── Caches system prompt + all lonely node descriptions
 ├── For each lonely node (in try/finally for cache cleanup):
 │   ├── Vector similarity search via _LABEL_INDEX_MAP
 │   ├── Filter: score >= similarity_threshold, skip self-matches
 │   └── LLM assessment (Gemini Flash Lite):
 │       ├── Cached: sends only pair description with cached_content config
 │       ├── Uncached: sends full _ASSESSMENT_PROMPT with node props
 │       ├── JSON response parsing with graceful error handling
 │       └── Filter: confidence >= confidence_threshold
 ├── Delete assessment cache in finally block
 └── Return list[EdgeSuggestion] (never auto-applies edges)
```

**Context Caching:**

When multiple lonely nodes are found, `_create_assessment_cache()` caches the assessment system prompt + all node descriptions. Each `_assess_relationship()` call then only sends the specific pair, reducing token costs. Falls back to uncached assessment if cache creation fails (context too small or API error).

#### `feedback.py` — Feedback Recording & Learning (116 lines)

```python
class FeedbackRecorder:
    def __init__(self, ops: GraphOperations)
    async def record(self, action: str, source_id: str, target_id: str, reason: str | None) -> str

class RejectionFilter:
    def __init__(self, ops: GraphOperations)
    async def load(self) -> None
    def would_reject(self, source_id: str, target_id: str) -> bool
```

**Key Design Decisions:**

- Feedback stored as `Feedback` nodes with composite `target_id` = `"source_id|target_id"` (pipe-delimited)
- `RejectionFilter.load()` queries all `edge_rejected` feedback, stores bidirectional pairs in a `set`
- `would_reject()` checks both `(A,B)` and `(B,A)` directions — O(1) lookup
- Fail-open: `would_reject()` returns `False` if `load()` was never called

#### `consolidation.py` — Consolidation Engine (283 lines)

```python
@dataclass
class ConsolidationReport:
    duplicates_merged: int = 0
    orphans_pruned: int = 0
    communities_rebuilt: bool = False
    details: list[dict[str, Any]]          # Per-merge action details

class ConsolidationEngine:
    def __init__(self, ops: GraphOperations)
    async def consolidate(self, similarity_threshold=0.95, orphan_age_days=30, rebuild_communities=True) -> ConsolidationReport
```

**Consolidation Pipeline:**

```
consolidate()
 ├── Step 1: Duplicate Merge
 │   ├── Fetch all Entity nodes with embeddings
 │   ├── Vector search (top-5) per entity → find pairs above threshold
 │   ├── Union-find with path compression → transitive clusters
 │   ├── Primary selection: longest description, earliest created_at
 │   └── For each secondary: transfer edges → DETACH DELETE
 │
 ├── Step 2: Orphan Prune
 │   └── DELETE nodes with zero edges AND created_at > orphan_age_days
 │
 └── Step 3: Community Rebuild Signal
     └── No-op stub (returns True) — actual Leiden triggered externally
```

### 6.9 MCP Server

**File:** `src/agentic_memory/mcp_server.py` (~349 lines)

Exposes the full `MemoryGraph` API over the Model Context Protocol using FastMCP. Start with `uv run python -m agentic_memory.mcp_server`.

#### Architecture

- **Lazy initialization**: Module-level `_get_mg()` pattern defers `MemoryGraph()` creation until first tool call
- **Lifespan management**: `@asynccontextmanager` handles `connect()` on startup, `close()` on shutdown
- **Type-safe parameters**: `Literal` types on `mode` and `action` parameters for schema validation
- **Error isolation**: Every tool/resource wraps logic in try/except, returning `{"error": ...}` on failure

#### Tools (7)

| Tool | Parameters | Returns |
|---|---|---|
| `memory_query` | `query_text`, `mode` (LOCAL/GLOBAL/HYBRID, optional) | Results, community summaries, mode used |
| `memory_ingest` | `filepath` | Ingestion statistics |
| `memory_remember` | `content`, `key`, `scope`, `project` | `node_id` of created Memory |
| `memory_graph_status` | (none) | Node/edge counts by label/type |
| `memory_review_suggestions` | `max_age_days`, `min_edges` | Filtered suggestion list |
| `memory_feedback` | `action` (accepted/rejected), `source_id`, `target_id`, `reason` | `feedback_node_id` |
| `memory_ingest_session` | `session_id`, `messages` (JSON), `project` | Session ingestion stats [Phase 9] |

#### Resources (3)

| URI Pattern | Description |
|---|---|
| `memory://graph/stats` | Graph statistics as JSON |
| `memory://communities/{community_id}` | Community details + member list |
| `memory://nodes/{node_id}` | Node properties + relationships (embeddings sanitized) |

### 6.10 REST API

**File:** `src/agentic_memory/rest_api.py` (318 lines)

Exposes the full `MemoryGraph` API as a REST API using FastAPI. Start with `uv run python -m agentic_memory.rest_api`.

#### Architecture

- **App factory**: `create_app()` returns a configured FastAPI instance
- **Lazy initialization**: Same `_get_mg()` pattern as MCP server
- **Lifespan management**: `@asynccontextmanager` handles `connect()` on startup, `close()` on shutdown
- **CORS middleware**: Allows all origins for frontend development
- **Pydantic models**: Request and response models for type-safe validation
- **Global exception handler**: Returns 500 with error details for unhandled exceptions

#### Endpoints (11)

| Method | Path | Request Body | Returns |
|---|---|---|---|
| `GET` | `/health` | — | `{"status": "ok"}` |
| `GET` | `/status` | — | `GraphStatusResponse` (node/edge counts) |
| `POST` | `/query` | `QueryRequest` (query_text, mode) | `QueryResponse` (results, community_summaries, mode) |
| `POST` | `/ingest` | `IngestRequest` (filepath) | Ingestion statistics |
| `POST` | `/remember` | `RememberRequest` (content, key, scope, project) | `{"node_id": ...}` |
| `POST` | `/conversation` | `ConversationRequest` (session_id, turns, ...) | Conversation ingestion stats |
| `POST` | `/session` | `SessionRequest` (session_id, messages, project) | Session ingestion stats [Phase 9] |
| `GET` | `/suggestions` | Query params: max_age_days, min_edges | `{"suggestions": [...]}` |
| `POST` | `/feedback` | `FeedbackRequest` (action, source_id, target_id, reason) | `{"feedback_node_id": ...}` |
| `GET` | `/nodes/{node_id}` | — | Node properties + relationships (404 if missing) |
| `GET` | `/communities/{community_id}` | — | Community details + members (404 if missing) |

### 6.11 Web Dashboard

**Directory:** `frontend/` (Next.js 14+, TypeScript, Tailwind CSS)

A React-based web dashboard for browsing and querying the knowledge graph. Build with `cd frontend && npm run build`.

#### Architecture

- **App Router**: Next.js 14+ app-router with file-system routing
- **Typed API Client**: `src/lib/api.ts` provides typed fetch wrappers for all REST endpoints
- **Sidebar Navigation**: Persistent sidebar with links to Dashboard, Query, and Suggestions pages
- **Client-side rendering**: All pages use `"use client"` for interactive state management

#### Pages

| Route | Component | Features |
|---|---|---|
| `/dashboard` | `DashboardPage` | Node/edge counts, breakdown tables by label/type, auto-refresh (30s), manual refresh button |
| `/query` | `QueryPage` | Text input, mode selector (Auto/Local/Global/Hybrid), scored results with clickable node links, community summaries |
| `/suggestions` | `SuggestionsPage` | Edge suggestion cards with Accept/Reject buttons, card removed on feedback, source/target display |
| `/nodes/[nodeId]` | `NodeDetailPage` | Labels, properties table, outgoing/incoming relationship lists with clickable links |
| `/communities/[communityId]` | `CommunityDetailPage` | Summary, member count, generated_at, member list with clickable links |

### 6.12 Obsidian Plugin

**Directory:** `obsidian-plugin/` (TypeScript, esbuild)

An Obsidian plugin for querying and ingesting notes into the knowledge graph. Build with `cd obsidian-plugin && npm run build`.

#### Architecture

- **Plugin class**: Extends `Plugin`, registers commands, views, and ribbon icons
- **API client**: Uses Obsidian's `requestUrl` (not browser fetch) for proper Electron context handling
- **Settings**: API URL and default query mode, persisted via Obsidian's `loadData`/`saveData`

#### Commands

| Command ID | Name | Behavior |
|---|---|---|
| `agentic-memory:query` | Query knowledge graph | Opens modal with text input, mode selector, results display |
| `agentic-memory:query-selection` | Query with selected text | Editor command — pre-fills modal with selected text |
| `agentic-memory:ingest-note` | Ingest current note | Sends active file path to `POST /ingest`, shows Notice with stats |
| `agentic-memory:toggle-status` | Toggle status sidebar | Opens/closes the status sidebar view |

#### Sidebar View

`StatusView` (`ItemView` subclass) displays:
- Connection indicator (Connected/Disconnected)
- Total node and edge counts
- Node breakdown by label, edge breakdown by type
- Refresh button
- Ribbon icon (brain) toggles the view
