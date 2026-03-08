# GraphRAG Agentic Memory — Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a personalized agentic memory system that converts structured documents into a Neo4j knowledge graph with dual-pipeline ingestion (structure-first + MS-GraphRAG), tri-mode retrieval, a self-healing maintenance agent, REST API, web dashboard, and Obsidian plugin.

**Architecture:** Structure-First GraphRAG as the default pipeline (deterministic parsing of linking-guide docs + LLM extraction for unstructured content), with a parallel MS-GraphRAG pipeline for A/B evaluation. Neo4j stores the graph, Gemini provides embeddings and LLM calls, FastAPI + MCP SDK expose the interface. A Next.js web dashboard and Obsidian plugin provide user-facing interfaces.

**Tech Stack:** Python 3.12+, Neo4j, google-genai (Gemini 3.1 Flash Lite + Gemini 3.1 Pro + gemini-embedding-001), FastAPI, MCP Python SDK, pydantic, networkx, pytest, Next.js 14+, TypeScript, Tailwind CSS, Obsidian API

**Design Doc:** `docs/plans/2026-03-07-graphrag-agentic-memory-design.md`

---

## Project Structure

```
agentic-memory/
├── src/
│   └── agentic_memory/
│       ├── __init__.py
│       ├── config.py                    # Settings (Neo4j URI, Gemini keys, etc.)
│       ├── models/
│       │   ├── __init__.py
│       │   ├── nodes.py                 # Pydantic models for all node types
│       │   └── edges.py                 # Pydantic models for all edge types
│       ├── graph/
│       │   ├── __init__.py
│       │   ├── client.py                # Neo4j async driver wrapper
│       │   ├── schema.py                # Constraints, indexes, vector index setup
│       │   └── operations.py            # CRUD: upsert nodes/edges, traverse, search
│       ├── ingestion/
│       │   ├── __init__.py
│       │   ├── structured_parser.py     # Linking-guide markdown → nodes + edges
│       │   ├── llm_extractor.py         # Gemini entity/relationship extraction
│       │   ├── embeddings.py            # Gemini embedding generation
│       │   ├── pipeline_b.py            # Structure-First pipeline orchestrator
│       │   └── pipeline_a.py            # MS-GraphRAG pipeline orchestrator
│       ├── retrieval/
│       │   ├── __init__.py
│       │   ├── classifier.py            # Query → SPECIFIC | BROAD | HYBRID
│       │   ├── local_search.py          # Vector similarity + graph reranking
│       │   ├── global_search.py         # Community summary retrieval
│       │   ├── hybrid_search.py         # RRF fusion of local + global
│       │   └── reranker.py              # Graph-aware scoring
│       ├── community/
│       │   ├── __init__.py
│       │   ├── detection.py             # Leiden community detection
│       │   └── summarizer.py            # LLM community summary generation
│       ├── maintenance/
│       │   ├── __init__.py
│       │   ├── staleness.py             # Code symbol staleness detection
│       │   ├── edge_suggester.py        # Embedding-based edge suggestions
│       │   ├── consolidation.py         # Duplicate merging, orphan pruning
│       │   └── feedback.py              # Feedback recording + learning
│       ├── evaluation/
│       │   ├── __init__.py
│       │   ├── benchmark.py             # Benchmark query set + runner
│       │   ├── judge.py                 # LLM-as-judge scoring
│       │   └── reporter.py              # Comparison report generation
│       ├── api.py                       # MemoryGraph public Python API
│       └── mcp_server.py                # MCP server with tools + resources
├── tests/
│   ├── conftest.py                      # Shared fixtures (Neo4j test instance, etc.)
│   ├── test_models.py
│   ├── test_graph/
│   │   ├── test_client.py
│   │   ├── test_schema.py
│   │   └── test_operations.py
│   ├── test_ingestion/
│   │   ├── test_structured_parser.py
│   │   ├── test_llm_extractor.py
│   │   ├── test_embeddings.py
│   │   └── test_pipeline_b.py
│   ├── test_retrieval/
│   │   ├── test_classifier.py
│   │   ├── test_local_search.py
│   │   ├── test_global_search.py
│   │   └── test_hybrid_search.py
│   ├── test_community/
│   │   ├── test_detection.py
│   │   └── test_summarizer.py
│   ├── test_maintenance/
│   │   ├── test_staleness.py
│   │   ├── test_edge_suggester.py
│   │   ├── test_consolidation.py
│   │   └── test_feedback.py
│   ├── test_evaluation/
│   │   ├── test_benchmark.py
│   │   └── test_judge.py
│   └── test_api.py
├── pyproject.toml
└── docs/
    ├── claude_code_document_linking_guide.md
    └── plans/
```

---

# Phase 1: Foundation

## Task 1: Project Scaffolding + Dependencies

**Files:**
- Create: `pyproject.toml`
- Create: `src/agentic_memory/__init__.py`
- Create: `src/agentic_memory/config.py`
- Create: `tests/conftest.py`

**Step 1: Create pyproject.toml with all dependencies**

```toml
[project]
name = "agentic-memory"
version = "0.1.0"
description = "GraphRAG-based personalized agentic memory system"
requires-python = ">=3.12"
dependencies = [
    "neo4j>=5.0",
    "google-genai>=1.0",
    "pydantic>=2.0",
    "pydantic-settings>=2.0",
    "networkx>=3.0",
    "fastapi>=0.110",
    "uvicorn>=0.27",
    "mcp>=1.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0",
    "pytest-asyncio>=0.23",
    "pytest-cov>=5.0",
    "ruff>=0.4",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]

[tool.ruff]
target-version = "py312"
```

**Step 2: Create config module**

```python
# src/agentic_memory/config.py
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "password"

    gemini_api_key: str = ""
    gemini_embedding_model: str = "gemini-embedding-001"
    gemini_extraction_model: str = "gemini-3.1-flash-lite"
    gemini_judge_model: str = "gemini-3.1-pro"

    embedding_dimensions: int = 3072
    default_retrieval_mode: str = "hybrid"
    default_top_k: int = 10
    default_hops: int = 2
    min_edge_confidence: float = 0.5
    token_budget: int = 4000

    model_config = {"env_prefix": "AGENTIC_MEMORY_"}


settings = Settings()
```

**Step 3: Create package init**

```python
# src/agentic_memory/__init__.py
"""GraphRAG-based personalized agentic memory system."""

__version__ = "0.1.0"
```

**Step 4: Create test conftest with Neo4j fixture**

```python
# tests/conftest.py
import os
import pytest
from neo4j import AsyncGraphDatabase


@pytest.fixture
def neo4j_uri():
    return os.getenv("AGENTIC_MEMORY_NEO4J_URI", "bolt://localhost:7687")


@pytest.fixture
def neo4j_credentials():
    return {
        "user": os.getenv("AGENTIC_MEMORY_NEO4J_USER", "neo4j"),
        "password": os.getenv("AGENTIC_MEMORY_NEO4J_PASSWORD", "password"),
    }


@pytest.fixture
async def neo4j_driver(neo4j_uri, neo4j_credentials):
    driver = AsyncGraphDatabase.driver(
        neo4j_uri,
        auth=(neo4j_credentials["user"], neo4j_credentials["password"]),
    )
    yield driver
    await driver.close()


@pytest.fixture
async def clean_db(neo4j_driver):
    """Wipe all nodes and relationships before each test."""
    async with neo4j_driver.session() as session:
        await session.run("MATCH (n) DETACH DELETE n")
    yield
    async with neo4j_driver.session() as session:
        await session.run("MATCH (n) DETACH DELETE n")
```

**Step 5: Install dependencies**

Run: `pip install -e ".[dev]"`

**Step 6: Verify pytest discovers tests**

Run: `pytest --collect-only`
Expected: 0 tests collected (no test files yet), no import errors

**Step 7: Commit**

```bash
git add pyproject.toml src/ tests/conftest.py
git commit -m "feat: scaffold project with dependencies and config"
```

---

## Task 2: Pydantic Node Models

**Files:**
- Create: `src/agentic_memory/models/__init__.py`
- Create: `src/agentic_memory/models/nodes.py`
- Create: `tests/test_models.py`

**Step 1: Write failing tests for node models**

```python
# tests/test_models.py
import pytest
from datetime import datetime
from agentic_memory.models.nodes import (
    CodeSymbol,
    DocChunk,
    Entity,
    Memory,
    Community,
    Conversation,
    ConversationTurn,
    Feedback,
)


class TestCodeSymbol:
    def test_create_code_symbol(self):
        sym = CodeSymbol(
            name="refresh_access_token",
            kind="function",
            file_path="src/auth/service.py",
            signature="def refresh_access_token(token: str) -> str",
        )
        assert sym.name == "refresh_access_token"
        assert sym.kind == "function"
        assert sym.source == "pipeline_b"  # default

    def test_code_symbol_neo4j_properties(self):
        sym = CodeSymbol(
            name="Foo", kind="class", file_path="src/foo.py"
        )
        props = sym.to_neo4j_properties()
        assert "name" in props
        assert "embedding" not in props  # None excluded


class TestDocChunk:
    def test_create_doc_chunk(self):
        chunk = DocChunk(
            anchor="redis-lock-failure",
            file_path="docs/bugs/retry.md",
            heading="Why Redis lock failed",
            content="Non-atomic SETNX retry collision.",
            chunk_type="bug",
        )
        assert chunk.anchor == "redis-lock-failure"
        assert chunk.chunk_type == "bug"

    def test_doc_chunk_requires_anchor(self):
        with pytest.raises(ValueError):
            DocChunk(
                anchor="",
                file_path="docs/test.md",
                heading="Test",
                content="Test content",
            )


class TestEntity:
    def test_create_entity(self):
        entity = Entity(
            name="Redis",
            entity_type="technology",
            description="In-memory data store",
            confidence=0.9,
        )
        assert entity.confidence == 0.9


class TestMemory:
    def test_create_memory(self):
        mem = Memory(
            key="user_prefers_bun",
            content="User prefers bun over npm",
            scope="global",
        )
        assert mem.scope == "global"
        assert mem.project is None


class TestCommunity:
    def test_create_community(self):
        comm = Community(
            id="community_1",
            level=0,
            summary="Auth-related cluster",
            member_count=5,
        )
        assert comm.level == 0


class TestConversation:
    def test_create_conversation(self):
        conv = Conversation(
            session_id="uuid-1",
            project="agentic-memory",
            summary="Designed memory system",
        )
        assert conv.project == "agentic-memory"


class TestConversationTurn:
    def test_create_turn(self):
        turn = ConversationTurn(
            turn_id="turn-1",
            session_id="uuid-1",
            role="user",
            content_summary="Asked about GraphRAG",
        )
        assert turn.role == "user"


class TestFeedback:
    def test_create_feedback(self):
        fb = Feedback(
            action="edge_rejected",
            target_id="edge-123",
            reason="Unrelated concepts",
        )
        assert fb.action == "edge_rejected"
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_models.py -v`
Expected: FAIL — cannot import `agentic_memory.models.nodes`

**Step 3: Implement node models**

```python
# src/agentic_memory/models/__init__.py
"""Pydantic models for graph nodes and edges."""

# src/agentic_memory/models/nodes.py
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class NodeBase(BaseModel):
    """Base for all graph node models."""
    embedding: Optional[list[float]] = None
    source: str = "pipeline_b"
    created_at: datetime = Field(default_factory=datetime.utcnow)

    def to_neo4j_properties(self) -> dict:
        """Convert to Neo4j property dict, excluding None values."""
        data = self.model_dump(exclude_none=True)
        # Neo4j can't store datetime directly via bolt in all drivers
        for key, val in data.items():
            if isinstance(val, datetime):
                data[key] = val.isoformat()
        return data


class CodeSymbol(NodeBase):
    name: str
    kind: str  # "function" | "class" | "method" | "module"
    file_path: str
    signature: Optional[str] = None
    last_verified: Optional[datetime] = None
    status: Optional[str] = None  # "stale" when detected


class DocChunk(NodeBase):
    anchor: str
    file_path: str
    heading: str
    content: str
    chunk_type: Optional[str] = None  # "decision" | "bug" | "pattern" | ...

    @field_validator("anchor")
    @classmethod
    def anchor_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("anchor must not be empty")
        return v


class Entity(NodeBase):
    name: str
    entity_type: str  # "technology" | "concept" | "person" | "pattern"
    description: str
    confidence: float = Field(ge=0.0, le=1.0)


class Memory(NodeBase):
    key: str
    content: str
    scope: str = "project"  # "global" | "project"
    project: Optional[str] = None
    last_accessed: Optional[datetime] = None


class Community(BaseModel):
    id: str
    level: int = 0
    summary: str
    member_count: int
    embedding: Optional[list[float]] = None
    generated_at: datetime = Field(default_factory=datetime.utcnow)

    def to_neo4j_properties(self) -> dict:
        data = self.model_dump(exclude_none=True)
        for key, val in data.items():
            if isinstance(val, datetime):
                data[key] = val.isoformat()
        return data


class Conversation(BaseModel):
    session_id: str
    project: Optional[str] = None
    started_at: datetime = Field(default_factory=datetime.utcnow)
    summary: Optional[str] = None
    embedding: Optional[list[float]] = None

    def to_neo4j_properties(self) -> dict:
        data = self.model_dump(exclude_none=True)
        for key, val in data.items():
            if isinstance(val, datetime):
                data[key] = val.isoformat()
        return data


class ConversationTurn(BaseModel):
    turn_id: str
    session_id: str
    role: str  # "user" | "assistant"
    content_summary: str
    embedding: Optional[list[float]] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    def to_neo4j_properties(self) -> dict:
        data = self.model_dump(exclude_none=True)
        for key, val in data.items():
            if isinstance(val, datetime):
                data[key] = val.isoformat()
        return data


class Feedback(BaseModel):
    action: str  # "edge_rejected" | "edge_accepted" | "node_corrected" | "merge_rejected"
    target_id: str
    reason: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)

    def to_neo4j_properties(self) -> dict:
        data = self.model_dump(exclude_none=True)
        for key, val in data.items():
            if isinstance(val, datetime):
                data[key] = val.isoformat()
        return data
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_models.py -v`
Expected: All PASS

**Step 5: Commit**

```bash
git add src/agentic_memory/models/ tests/test_models.py
git commit -m "feat: add pydantic node models for all graph node types"
```

---

## Task 3: Edge Models

**Files:**
- Create: `src/agentic_memory/models/edges.py`
- Modify: `tests/test_models.py` — add edge tests

**Step 1: Write failing tests for edge models**

Append to `tests/test_models.py`:

```python
from agentic_memory.models.edges import GraphEdge, EdgeType


class TestGraphEdge:
    def test_create_explicit_edge(self):
        edge = GraphEdge(
            source_id="chunk-1",
            target_id="chunk-2",
            edge_type=EdgeType.REFERENCES,
            confidence=1.0,
            source="pipeline_b",
        )
        assert edge.confidence == 1.0

    def test_create_extracted_edge(self):
        edge = GraphEdge(
            source_id="entity-1",
            target_id="entity-2",
            edge_type=EdgeType.RELATED_TO,
            confidence=0.7,
            source="pipeline_a",
            relation="uses",
        )
        assert edge.relation == "uses"

    def test_edge_confidence_bounds(self):
        with pytest.raises(ValueError):
            GraphEdge(
                source_id="a",
                target_id="b",
                edge_type=EdgeType.REFERENCES,
                confidence=1.5,
            )
```

**Step 2: Run tests to verify new tests fail**

Run: `pytest tests/test_models.py::TestGraphEdge -v`
Expected: FAIL — cannot import

**Step 3: Implement edge models**

```python
# src/agentic_memory/models/edges.py
from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class EdgeType(str, Enum):
    # Explicit (linking guide)
    REFERENCES = "REFERENCES"
    LINKS_TO_CODE = "LINKS_TO_CODE"
    DOCUMENTED_IN = "DOCUMENTED_IN"

    # Code structure
    CALLS = "CALLS"
    IMPORTS = "IMPORTS"
    DEFINED_IN = "DEFINED_IN"

    # Extracted relationships
    RELATED_TO = "RELATED_TO"
    MENTIONS = "MENTIONS"
    IMPLEMENTS = "IMPLEMENTS"

    # Semantic
    CAUSED_BY = "CAUSED_BY"
    SOLVED_BY = "SOLVED_BY"
    SUPERSEDES = "SUPERSEDES"

    # Community
    BELONGS_TO = "BELONGS_TO"
    PARENT_OF = "PARENT_OF"

    # Memory
    DERIVED_FROM = "DERIVED_FROM"

    # Conversation
    PART_OF = "PART_OF"
    NEXT = "NEXT"
    PRODUCED = "PRODUCED"
    DISCUSSED = "DISCUSSED"
    RESULTED_IN = "RESULTED_IN"


class GraphEdge(BaseModel):
    source_id: str
    target_id: str
    edge_type: EdgeType
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source: str = "pipeline_b"
    relation: Optional[str] = None  # for RELATED_TO sub-type
    created_at: datetime = Field(default_factory=datetime.utcnow)

    def to_neo4j_properties(self) -> dict:
        props = {
            "confidence": self.confidence,
            "source": self.source,
            "created_at": self.created_at.isoformat(),
        }
        if self.relation:
            props["relation"] = self.relation
        return props
```

**Step 4: Run tests**

Run: `pytest tests/test_models.py -v`
Expected: All PASS

**Step 5: Commit**

```bash
git add src/agentic_memory/models/edges.py tests/test_models.py
git commit -m "feat: add edge type enum and graph edge model"
```

---

## Task 4: Neo4j Client Wrapper

**Files:**
- Create: `src/agentic_memory/graph/__init__.py`
- Create: `src/agentic_memory/graph/client.py`
- Create: `tests/test_graph/test_client.py`

**Prerequisite:** Neo4j must be running locally. Use Docker:

```bash
docker run -d --name neo4j-agentic \
  -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/password \
  neo4j:5
```

**Step 1: Write failing tests**

```python
# tests/test_graph/__init__.py

# tests/test_graph/test_client.py
import pytest
from agentic_memory.graph.client import GraphClient


class TestGraphClient:
    @pytest.fixture
    async def client(self, neo4j_uri, neo4j_credentials):
        c = GraphClient(
            uri=neo4j_uri,
            user=neo4j_credentials["user"],
            password=neo4j_credentials["password"],
        )
        await c.connect()
        yield c
        await c.close()

    async def test_connect_and_verify(self, client):
        result = await client.verify_connectivity()
        assert result is True

    async def test_execute_query(self, client, clean_db):
        await client.execute(
            "CREATE (n:TestNode {name: $name}) RETURN n",
            {"name": "test"},
        )
        records = await client.execute(
            "MATCH (n:TestNode) RETURN n.name AS name"
        )
        assert len(records) == 1
        assert records[0]["name"] == "test"
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_graph/test_client.py -v`
Expected: FAIL — cannot import

**Step 3: Implement Neo4j client**

```python
# src/agentic_memory/graph/__init__.py
"""Neo4j graph database operations."""

# src/agentic_memory/graph/client.py
from typing import Any

from neo4j import AsyncGraphDatabase, AsyncDriver


class GraphClient:
    """Async Neo4j driver wrapper."""

    def __init__(self, uri: str, user: str, password: str, database: str = "neo4j"):
        self._uri = uri
        self._auth = (user, password)
        self._database = database
        self._driver: AsyncDriver | None = None

    async def connect(self) -> None:
        self._driver = AsyncGraphDatabase.driver(self._uri, auth=self._auth)

    async def close(self) -> None:
        if self._driver:
            await self._driver.close()
            self._driver = None

    async def verify_connectivity(self) -> bool:
        assert self._driver is not None, "Call connect() first"
        await self._driver.verify_connectivity()
        return True

    async def execute(
        self, query: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Execute a Cypher query and return results as list of dicts."""
        assert self._driver is not None, "Call connect() first"
        async with self._driver.session(database=self._database) as session:
            result = await session.run(query, params or {})
            records = await result.data()
            return records

    async def execute_write(
        self, query: str, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Execute a write transaction."""
        assert self._driver is not None, "Call connect() first"
        async with self._driver.session(database=self._database) as session:

            async def _tx(tx):
                result = await tx.run(query, params or {})
                return await result.data()

            return await session.execute_write(_tx)
```

**Step 4: Run tests**

Run: `pytest tests/test_graph/test_client.py -v`
Expected: All PASS (requires running Neo4j)

**Step 5: Commit**

```bash
git add src/agentic_memory/graph/ tests/test_graph/
git commit -m "feat: add async Neo4j client wrapper"
```

---

## Task 5: Graph Schema Setup (Constraints + Indexes)

**Files:**
- Create: `src/agentic_memory/graph/schema.py`
- Create: `tests/test_graph/test_schema.py`

**Step 1: Write failing tests**

```python
# tests/test_graph/test_schema.py
import pytest
from agentic_memory.graph.client import GraphClient
from agentic_memory.graph.schema import setup_schema


class TestSchema:
    @pytest.fixture
    async def client(self, neo4j_uri, neo4j_credentials):
        c = GraphClient(
            uri=neo4j_uri,
            user=neo4j_credentials["user"],
            password=neo4j_credentials["password"],
        )
        await c.connect()
        yield c
        await c.close()

    async def test_setup_schema_creates_constraints(self, client, clean_db):
        await setup_schema(client)
        # Verify uniqueness constraints exist
        records = await client.execute("SHOW CONSTRAINTS")
        constraint_names = [r["name"] for r in records]
        assert any("code_symbol" in n.lower() for n in constraint_names)
        assert any("doc_chunk" in n.lower() for n in constraint_names)

    async def test_setup_schema_creates_vector_index(self, client, clean_db):
        await setup_schema(client)
        records = await client.execute("SHOW INDEXES")
        index_names = [r["name"] for r in records]
        assert any("embedding" in n.lower() for n in index_names)

    async def test_setup_schema_is_idempotent(self, client, clean_db):
        await setup_schema(client)
        await setup_schema(client)  # should not raise
```

**Step 2: Run tests — expect fail**

Run: `pytest tests/test_graph/test_schema.py -v`

**Step 3: Implement schema setup**

```python
# src/agentic_memory/graph/schema.py
from agentic_memory.graph.client import GraphClient
from agentic_memory.config import settings


async def setup_schema(client: GraphClient) -> None:
    """Create constraints, indexes, and vector indexes for the knowledge graph."""

    # Uniqueness constraints
    constraints = [
        (
            "code_symbol_unique",
            "CREATE CONSTRAINT code_symbol_unique IF NOT EXISTS "
            "FOR (n:CodeSymbol) REQUIRE (n.file_path, n.name) IS UNIQUE",
        ),
        (
            "doc_chunk_unique",
            "CREATE CONSTRAINT doc_chunk_unique IF NOT EXISTS "
            "FOR (n:DocChunk) REQUIRE (n.file_path, n.anchor) IS UNIQUE",
        ),
        (
            "entity_unique",
            "CREATE CONSTRAINT entity_unique IF NOT EXISTS "
            "FOR (n:Entity) REQUIRE n.name IS UNIQUE",
        ),
        (
            "memory_unique",
            "CREATE CONSTRAINT memory_unique IF NOT EXISTS "
            "FOR (n:Memory) REQUIRE n.key IS UNIQUE",
        ),
        (
            "community_unique",
            "CREATE CONSTRAINT community_unique IF NOT EXISTS "
            "FOR (n:Community) REQUIRE n.id IS UNIQUE",
        ),
        (
            "conversation_unique",
            "CREATE CONSTRAINT conversation_unique IF NOT EXISTS "
            "FOR (n:Conversation) REQUIRE n.session_id IS UNIQUE",
        ),
        (
            "turn_unique",
            "CREATE CONSTRAINT turn_unique IF NOT EXISTS "
            "FOR (n:ConversationTurn) REQUIRE n.turn_id IS UNIQUE",
        ),
    ]

    for _name, query in constraints:
        await client.execute(query)

    # Vector indexes for embedding-based search
    dim = settings.embedding_dimensions
    vector_indexes = [
        f"""CREATE VECTOR INDEX doc_chunk_embedding IF NOT EXISTS
            FOR (n:DocChunk) ON (n.embedding)
            OPTIONS {{indexConfig: {{
                `vector.dimensions`: {dim},
                `vector.similarity_function`: 'cosine'
            }}}}""",
        f"""CREATE VECTOR INDEX entity_embedding IF NOT EXISTS
            FOR (n:Entity) ON (n.embedding)
            OPTIONS {{indexConfig: {{
                `vector.dimensions`: {dim},
                `vector.similarity_function`: 'cosine'
            }}}}""",
        f"""CREATE VECTOR INDEX memory_embedding IF NOT EXISTS
            FOR (n:Memory) ON (n.embedding)
            OPTIONS {{indexConfig: {{
                `vector.dimensions`: {dim},
                `vector.similarity_function`: 'cosine'
            }}}}""",
        f"""CREATE VECTOR INDEX community_embedding IF NOT EXISTS
            FOR (n:Community) ON (n.embedding)
            OPTIONS {{indexConfig: {{
                `vector.dimensions`: {dim},
                `vector.similarity_function`: 'cosine'
            }}}}""",
        f"""CREATE VECTOR INDEX code_symbol_embedding IF NOT EXISTS
            FOR (n:CodeSymbol) ON (n.embedding)
            OPTIONS {{indexConfig: {{
                `vector.dimensions`: {dim},
                `vector.similarity_function`: 'cosine'
            }}}}""",
    ]

    for query in vector_indexes:
        await client.execute(query)
```

**Step 4: Run tests**

Run: `pytest tests/test_graph/test_schema.py -v`
Expected: All PASS

**Step 5: Commit**

```bash
git add src/agentic_memory/graph/schema.py tests/test_graph/test_schema.py
git commit -m "feat: add graph schema setup with constraints and vector indexes"
```

---

## Task 6: Graph CRUD Operations

**Files:**
- Create: `src/agentic_memory/graph/operations.py`
- Create: `tests/test_graph/test_operations.py`

**Step 1: Write failing tests**

```python
# tests/test_graph/test_operations.py
import pytest
from agentic_memory.graph.client import GraphClient
from agentic_memory.graph.schema import setup_schema
from agentic_memory.graph.operations import GraphOperations
from agentic_memory.models.nodes import DocChunk, CodeSymbol, Entity
from agentic_memory.models.edges import GraphEdge, EdgeType


class TestGraphOperations:
    @pytest.fixture
    async def ops(self, neo4j_uri, neo4j_credentials, clean_db):
        client = GraphClient(
            uri=neo4j_uri,
            user=neo4j_credentials["user"],
            password=neo4j_credentials["password"],
        )
        await client.connect()
        await setup_schema(client)
        ops = GraphOperations(client)
        yield ops
        await client.close()

    async def test_upsert_node(self, ops):
        chunk = DocChunk(
            anchor="test-anchor",
            file_path="docs/test.md",
            heading="Test",
            content="Test content",
        )
        node_id = await ops.upsert_node("DocChunk", chunk)
        assert node_id is not None

    async def test_upsert_node_is_idempotent(self, ops):
        chunk = DocChunk(
            anchor="test-anchor",
            file_path="docs/test.md",
            heading="Test",
            content="Version 1",
        )
        id1 = await ops.upsert_node("DocChunk", chunk)
        chunk.content = "Version 2"
        id2 = await ops.upsert_node("DocChunk", chunk)
        assert id1 == id2  # same node, updated

    async def test_create_edge(self, ops):
        chunk = DocChunk(
            anchor="a", file_path="docs/a.md", heading="A", content="A"
        )
        symbol = CodeSymbol(
            name="foo", kind="function", file_path="src/foo.py"
        )
        chunk_id = await ops.upsert_node("DocChunk", chunk)
        symbol_id = await ops.upsert_node("CodeSymbol", symbol)

        edge = GraphEdge(
            source_id=chunk_id,
            target_id=symbol_id,
            edge_type=EdgeType.LINKS_TO_CODE,
        )
        await ops.create_edge(edge)

        # Verify edge exists
        records = await ops.client.execute(
            "MATCH (a)-[r:LINKS_TO_CODE]->(b) RETURN r"
        )
        assert len(records) == 1

    async def test_get_node_by_id(self, ops):
        chunk = DocChunk(
            anchor="get-test", file_path="docs/t.md", heading="T", content="T"
        )
        node_id = await ops.upsert_node("DocChunk", chunk)
        result = await ops.get_node(node_id)
        assert result["anchor"] == "get-test"

    async def test_traverse_neighbors(self, ops):
        chunk = DocChunk(
            anchor="center", file_path="docs/c.md", heading="C", content="C"
        )
        related = DocChunk(
            anchor="neighbor", file_path="docs/n.md", heading="N", content="N"
        )
        c_id = await ops.upsert_node("DocChunk", chunk)
        n_id = await ops.upsert_node("DocChunk", related)

        edge = GraphEdge(
            source_id=c_id, target_id=n_id, edge_type=EdgeType.REFERENCES
        )
        await ops.create_edge(edge)

        neighbors = await ops.traverse(c_id, max_hops=1)
        assert len(neighbors) >= 1
```

**Step 2: Run tests — expect fail**

Run: `pytest tests/test_graph/test_operations.py -v`

**Step 3: Implement graph operations**

```python
# src/agentic_memory/graph/operations.py
from typing import Any

from agentic_memory.graph.client import GraphClient
from agentic_memory.models.nodes import NodeBase
from agentic_memory.models.edges import GraphEdge


# Map label to unique key fields for MERGE
LABEL_KEYS: dict[str, list[str]] = {
    "CodeSymbol": ["file_path", "name"],
    "DocChunk": ["file_path", "anchor"],
    "Entity": ["name"],
    "Memory": ["key"],
    "Community": ["id"],
    "Conversation": ["session_id"],
    "ConversationTurn": ["turn_id"],
    "Feedback": ["target_id", "action"],
}


class GraphOperations:
    def __init__(self, client: GraphClient):
        self.client = client

    async def upsert_node(self, label: str, node: NodeBase | Any) -> str:
        """Upsert a node by its unique key fields. Returns elementId."""
        props = node.to_neo4j_properties()
        keys = LABEL_KEYS.get(label, [])

        if not keys:
            raise ValueError(f"Unknown label: {label}")

        merge_clause = ", ".join(f"{k}: $props.{k}" for k in keys)
        query = f"""
            MERGE (n:{label} {{{merge_clause}}})
            SET n += $props
            RETURN elementId(n) AS id
        """
        records = await self.client.execute_write(query, {"props": props})
        return records[0]["id"]

    async def create_edge(self, edge: GraphEdge) -> None:
        """Create a relationship between two nodes by elementId."""
        props = edge.to_neo4j_properties()
        edge_type = edge.edge_type.value

        query = f"""
            MATCH (a) WHERE elementId(a) = $source_id
            MATCH (b) WHERE elementId(b) = $target_id
            MERGE (a)-[r:{edge_type}]->(b)
            SET r += $props
        """
        await self.client.execute_write(
            query,
            {
                "source_id": edge.source_id,
                "target_id": edge.target_id,
                "props": props,
            },
        )

    async def get_node(self, node_id: str) -> dict[str, Any] | None:
        """Get a node by elementId."""
        records = await self.client.execute(
            "MATCH (n) WHERE elementId(n) = $id RETURN properties(n) AS props",
            {"id": node_id},
        )
        return records[0]["props"] if records else None

    async def traverse(
        self,
        start_id: str,
        max_hops: int = 2,
        min_confidence: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Traverse from a node up to max_hops, filtering by edge confidence."""
        query = f"""
            MATCH path = (start)-[rels*1..{max_hops}]-(neighbor)
            WHERE elementId(start) = $start_id
            AND ALL(r IN rels WHERE coalesce(r.confidence, 1.0) >= $min_conf)
            WITH DISTINCT neighbor,
                 min(length(path)) AS distance
            RETURN elementId(neighbor) AS id,
                   labels(neighbor) AS labels,
                   properties(neighbor) AS props,
                   distance
            ORDER BY distance
        """
        return await self.client.execute(
            query, {"start_id": start_id, "min_conf": min_confidence}
        )

    async def vector_search(
        self,
        index_name: str,
        query_vector: list[float],
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        """Search by vector similarity using Neo4j vector index."""
        query = """
            CALL db.index.vector.queryNodes($index, $k, $vector)
            YIELD node, score
            RETURN elementId(node) AS id,
                   labels(node) AS labels,
                   properties(node) AS props,
                   score
            ORDER BY score DESC
        """
        return await self.client.execute(
            query, {"index": index_name, "k": top_k, "vector": query_vector}
        )
```

**Step 4: Run tests**

Run: `pytest tests/test_graph/test_operations.py -v`
Expected: All PASS

**Step 5: Commit**

```bash
git add src/agentic_memory/graph/operations.py tests/test_graph/test_operations.py
git commit -m "feat: add graph CRUD operations with upsert, traverse, vector search"
```

---

## Task 7: Structured Document Parser

**Files:**
- Create: `src/agentic_memory/ingestion/__init__.py`
- Create: `src/agentic_memory/ingestion/structured_parser.py`
- Create: `tests/test_ingestion/__init__.py`
- Create: `tests/test_ingestion/test_structured_parser.py`
- Create: `tests/fixtures/sample_structured_doc.md` (test fixture)

**Step 1: Create a test fixture — a sample linking-guide-compliant doc**

```markdown
<!-- tests/fixtures/sample_structured_doc.md -->
# Auth System Documentation

## Token Refresh Logic {#token-refresh-logic}

The token refresh mechanism handles expired access tokens by requesting
new ones using the refresh token.

Code:
src/auth/service.py::refresh_access_token()

Related:
- auth-bugs.md#refresh-failure
- src/auth/models.py::TokenPair

## Refresh Token Failure Mode {#refresh-failure}

When the refresh token itself is expired, the system forces re-authentication.

Code:
src/auth/service.py::handle_refresh_failure()

Related:
- auth.md#token-refresh-logic
```

**Step 2: Write failing tests**

```python
# tests/test_ingestion/test_structured_parser.py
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
        assert len(code_symbols) >= 2  # two Code: blocks + one from Related
        assert len(edges) >= 4  # 2 LINKS_TO_CODE + 2+ REFERENCES
```

**Step 3: Run tests — expect fail**

Run: `pytest tests/test_ingestion/test_structured_parser.py -v`

**Step 4: Implement structured parser**

```python
# src/agentic_memory/ingestion/__init__.py
"""Ingestion pipelines for the agentic memory system."""

# src/agentic_memory/ingestion/structured_parser.py
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class CodeReference:
    file: str
    symbol: str


@dataclass
class RelatedReference:
    target: str  # "file.md#anchor" or "file.py::symbol()"


@dataclass
class Section:
    anchor: str
    heading: str
    body: str
    code_references: list[CodeReference] = field(default_factory=list)
    related_references: list[RelatedReference] = field(default_factory=list)


# Patterns
HEADING_WITH_ANCHOR = re.compile(
    r"^(#{1,6})\s+(.+?)\s*\{#([\w-]+)\}\s*$"
)
HEADING_WITHOUT_ANCHOR = re.compile(
    r"^(#{1,6})\s+(.+?)\s*$"
)
CODE_REF_PATTERN = re.compile(
    r"^([\w/.]+\.py)::(\w+\(?[^)]*\)?)\s*$"
)
RELATED_ITEM = re.compile(
    r"^-\s+(.+)$"
)


def _make_anchor_from_heading(heading: str) -> str:
    """Convert heading text to a GitHub-style anchor."""
    anchor = heading.lower().strip()
    anchor = re.sub(r"[^\w\s-]", "", anchor)
    anchor = re.sub(r"\s+", "-", anchor)
    return anchor


def parse_markdown_sections(filepath: str | Path) -> list[Section]:
    """Parse a linking-guide-compliant markdown file into sections."""
    filepath = Path(filepath)
    content = filepath.read_text(encoding="utf-8")
    lines = content.split("\n")

    sections: list[Section] = []
    current_section: Section | None = None
    in_code_block = False
    in_related_block = False

    body_lines: list[str] = []

    def finalize_section():
        nonlocal current_section, body_lines
        if current_section:
            current_section.body = "\n".join(body_lines).strip()
            sections.append(current_section)
            body_lines = []
        current_section = None

    for line in lines:
        stripped = line.strip()

        # Track fenced code blocks (```)
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            if current_section:
                body_lines.append(line)
            continue

        if in_code_block:
            if current_section:
                body_lines.append(line)
            continue

        # Check for heading with explicit anchor
        match = HEADING_WITH_ANCHOR.match(stripped)
        if match:
            finalize_section()
            _level, heading_text, anchor = match.groups()
            current_section = Section(
                anchor=anchor,
                heading=heading_text,
                body="",
            )
            in_related_block = False
            continue

        # Check for heading without anchor (auto-generate)
        match = HEADING_WITHOUT_ANCHOR.match(stripped)
        if match:
            # Only start a new section if there's no explicit anchor
            # Top-level headings without anchors are ignored (they're doc titles)
            _level, _heading_text = match.groups()
            # Don't create sections for headings without anchors
            if current_section:
                body_lines.append(line)
            continue

        if current_section is None:
            continue

        # Detect "Code:" block
        if stripped.lower() == "code:":
            in_related_block = False
            continue

        # Detect "Related:" block
        if stripped.lower() == "related:":
            in_related_block = True
            continue

        # Parse code references (file.py::symbol())
        code_match = CODE_REF_PATTERN.match(stripped)
        if code_match and not in_related_block:
            current_section.code_references.append(
                CodeReference(file=code_match.group(1), symbol=code_match.group(2))
            )
            continue

        # Parse related items
        if in_related_block:
            related_match = RELATED_ITEM.match(stripped)
            if related_match:
                ref_text = related_match.group(1).strip()
                # Check if it's a code reference in related block
                code_in_related = CODE_REF_PATTERN.match(ref_text)
                if code_in_related:
                    current_section.code_references.append(
                        CodeReference(
                            file=code_in_related.group(1),
                            symbol=code_in_related.group(2),
                        )
                    )
                current_section.related_references.append(
                    RelatedReference(target=ref_text)
                )
                continue
            elif stripped:
                in_related_block = False

        # Regular content line
        if not in_related_block:
            body_lines.append(line)

    finalize_section()
    return sections


def parse_structured_doc(filepath: str | Path) -> list[dict]:
    """Parse a structured doc into node and edge descriptors for graph ingestion.

    Returns a list of dicts with "type" key:
      - {"type": "DocChunk", ...}
      - {"type": "CodeSymbol", ...}
      - {"type": "Edge", "edge_type": ..., "source": ..., "target": ...}
    """
    sections = parse_markdown_sections(filepath)
    result: list[dict] = []

    filepath_str = str(filepath)

    for section in sections:
        # DocChunk node
        chunk_key = f"{filepath_str}#{section.anchor}"
        result.append({
            "type": "DocChunk",
            "key": chunk_key,
            "anchor": section.anchor,
            "file_path": filepath_str,
            "heading": section.heading,
            "content": section.body,
        })

        # CodeSymbol nodes + LINKS_TO_CODE edges
        for code_ref in section.code_references:
            symbol_key = f"{code_ref.file}::{code_ref.symbol}"
            result.append({
                "type": "CodeSymbol",
                "key": symbol_key,
                "name": code_ref.symbol,
                "file_path": code_ref.file,
                "kind": "function" if "()" in code_ref.symbol else "class",
            })
            result.append({
                "type": "Edge",
                "edge_type": "LINKS_TO_CODE",
                "source": chunk_key,
                "target": symbol_key,
                "confidence": 1.0,
            })

        # REFERENCES edges from Related: block
        for related_ref in section.related_references:
            target = related_ref.target
            # Skip code refs already handled above
            if "::" in target:
                continue
            result.append({
                "type": "Edge",
                "edge_type": "REFERENCES",
                "source": chunk_key,
                "target": target,
                "confidence": 1.0,
            })

    return result
```

**Step 5: Run tests**

Run: `pytest tests/test_ingestion/test_structured_parser.py -v`
Expected: All PASS

**Step 6: Commit**

```bash
git add src/agentic_memory/ingestion/ tests/test_ingestion/ tests/fixtures/
git commit -m "feat: add structured doc parser for linking-guide-compliant markdown"
```

---

## Task 8: Gemini Embedding Generation

**Files:**
- Create: `src/agentic_memory/ingestion/embeddings.py`
- Create: `tests/test_ingestion/test_embeddings.py`

**Step 1: Write failing tests**

```python
# tests/test_ingestion/test_embeddings.py
import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from agentic_memory.ingestion.embeddings import EmbeddingService


class TestEmbeddingService:
    @pytest.fixture
    def mock_genai(self):
        with patch("agentic_memory.ingestion.embeddings.genai") as mock:
            mock_client = MagicMock()
            mock.Client.return_value = mock_client

            # Mock embedding response
            mock_result = MagicMock()
            mock_embedding = MagicMock()
            mock_embedding.values = [0.1] * 3072
            mock_result.embeddings = [mock_embedding]
            mock_client.models.embed_content.return_value = mock_result

            yield mock_client

    def test_embed_single_text(self, mock_genai):
        service = EmbeddingService(api_key="test-key")
        result = service.embed("Hello world")
        assert len(result) == 3072
        assert all(isinstance(v, float) for v in result)

    def test_embed_batch(self, mock_genai):
        mock_result = MagicMock()
        mock_e1 = MagicMock()
        mock_e1.values = [0.1] * 3072
        mock_e2 = MagicMock()
        mock_e2.values = [0.2] * 3072
        mock_result.embeddings = [mock_e1, mock_e2]
        mock_genai.models.embed_content.return_value = mock_result

        service = EmbeddingService(api_key="test-key")
        results = service.embed_batch(["Hello", "World"])
        assert len(results) == 2
        assert len(results[0]) == 3072
```

**Step 2: Run tests — expect fail**

Run: `pytest tests/test_ingestion/test_embeddings.py -v`

**Step 3: Implement embedding service**

```python
# src/agentic_memory/ingestion/embeddings.py
from google import genai
from agentic_memory.config import settings


class EmbeddingService:
    """Generate embeddings using Gemini embedding model."""

    def __init__(self, api_key: str | None = None):
        self._client = genai.Client(api_key=api_key or settings.gemini_api_key)
        self._model = settings.gemini_embedding_model
        self._dimensions = settings.embedding_dimensions

    def embed(self, text: str) -> list[float]:
        """Embed a single text string."""
        result = self._client.models.embed_content(
            model=self._model,
            contents=[text],
            config={"output_dimensionality": self._dimensions},
        )
        return result.embeddings[0].values

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of text strings."""
        result = self._client.models.embed_content(
            model=self._model,
            contents=texts,
            config={"output_dimensionality": self._dimensions},
        )
        return [e.values for e in result.embeddings]
```

**Step 4: Run tests**

Run: `pytest tests/test_ingestion/test_embeddings.py -v`
Expected: All PASS

**Step 5: Commit**

```bash
git add src/agentic_memory/ingestion/embeddings.py tests/test_ingestion/test_embeddings.py
git commit -m "feat: add Gemini embedding service with batch support"
```

---

## Task 9: Pipeline B Orchestrator (Structured Ingestion)

**Files:**
- Create: `src/agentic_memory/ingestion/pipeline_b.py`
- Create: `tests/test_ingestion/test_pipeline_b.py`

**Step 1: Write failing tests**

```python
# tests/test_ingestion/test_pipeline_b.py
import pytest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from agentic_memory.ingestion.pipeline_b import PipelineB
from agentic_memory.graph.client import GraphClient
from agentic_memory.graph.schema import setup_schema
from agentic_memory.graph.operations import GraphOperations


FIXTURE_PATH = Path(__file__).parent.parent / "fixtures" / "sample_structured_doc.md"


class TestPipelineB:
    @pytest.fixture
    async def pipeline(self, neo4j_uri, neo4j_credentials, clean_db):
        client = GraphClient(
            uri=neo4j_uri,
            user=neo4j_credentials["user"],
            password=neo4j_credentials["password"],
        )
        await client.connect()
        await setup_schema(client)
        ops = GraphOperations(client)

        with patch("agentic_memory.ingestion.pipeline_b.EmbeddingService") as mock_embed:
            mock_instance = MagicMock()
            mock_instance.embed.return_value = [0.1] * 3072
            mock_instance.embed_batch.return_value = [[0.1] * 3072, [0.2] * 3072]
            mock_embed.return_value = mock_instance

            pipeline = PipelineB(ops)
            yield pipeline

        await client.close()

    async def test_ingest_structured_doc(self, pipeline):
        stats = await pipeline.ingest_document(FIXTURE_PATH)
        assert stats["doc_chunks_created"] == 2
        assert stats["code_symbols_created"] >= 2
        assert stats["edges_created"] >= 2

    async def test_ingest_is_idempotent(self, pipeline):
        await pipeline.ingest_document(FIXTURE_PATH)
        stats = await pipeline.ingest_document(FIXTURE_PATH)
        # Second run should upsert, not duplicate
        assert stats["doc_chunks_created"] == 2
```

**Step 2: Run tests — expect fail**

Run: `pytest tests/test_ingestion/test_pipeline_b.py -v`

**Step 3: Implement Pipeline B**

```python
# src/agentic_memory/ingestion/pipeline_b.py
from pathlib import Path

from agentic_memory.graph.operations import GraphOperations
from agentic_memory.ingestion.embeddings import EmbeddingService
from agentic_memory.ingestion.structured_parser import parse_structured_doc
from agentic_memory.models.nodes import DocChunk, CodeSymbol
from agentic_memory.models.edges import GraphEdge, EdgeType


class PipelineB:
    """Structure-First ingestion pipeline.

    Parses linking-guide-compliant docs deterministically,
    generates embeddings, and upserts into Neo4j.
    """

    def __init__(self, ops: GraphOperations, embedding_service: EmbeddingService | None = None):
        self.ops = ops
        self.embeddings = embedding_service or EmbeddingService()

    async def ingest_document(self, filepath: str | Path) -> dict[str, int]:
        """Ingest a structured document into the knowledge graph."""
        parsed = parse_structured_doc(filepath)

        stats = {"doc_chunks_created": 0, "code_symbols_created": 0, "edges_created": 0}
        node_id_map: dict[str, str] = {}  # key -> neo4j elementId

        # Pass 1: Create nodes
        for item in parsed:
            if item["type"] == "DocChunk":
                embedding = self.embeddings.embed(item["content"])
                chunk = DocChunk(
                    anchor=item["anchor"],
                    file_path=item["file_path"],
                    heading=item["heading"],
                    content=item["content"],
                    embedding=embedding,
                    source="pipeline_b",
                )
                node_id = await self.ops.upsert_node("DocChunk", chunk)
                node_id_map[item["key"]] = node_id
                stats["doc_chunks_created"] += 1

            elif item["type"] == "CodeSymbol":
                symbol = CodeSymbol(
                    name=item["name"],
                    kind=item["kind"],
                    file_path=item["file_path"],
                    source="pipeline_b",
                )
                node_id = await self.ops.upsert_node("CodeSymbol", symbol)
                node_id_map[item["key"]] = node_id
                stats["code_symbols_created"] += 1

        # Pass 2: Create edges
        for item in parsed:
            if item["type"] != "Edge":
                continue

            source_id = node_id_map.get(item["source"])
            target_id = node_id_map.get(item["target"])

            if source_id and target_id:
                edge = GraphEdge(
                    source_id=source_id,
                    target_id=target_id,
                    edge_type=EdgeType(item["edge_type"]),
                    confidence=item["confidence"],
                    source="pipeline_b",
                )
                await self.ops.create_edge(edge)
                stats["edges_created"] += 1

        return stats
```

**Step 4: Run tests**

Run: `pytest tests/test_ingestion/test_pipeline_b.py -v`
Expected: All PASS

**Step 5: Commit**

```bash
git add src/agentic_memory/ingestion/pipeline_b.py tests/test_ingestion/test_pipeline_b.py
git commit -m "feat: add Pipeline B orchestrator for structured doc ingestion"
```

---

## Task 10: Basic Python API (MemoryGraph)

**Files:**
- Create: `src/agentic_memory/api.py`
- Create: `tests/test_api.py`

**Step 1: Write failing tests**

```python
# tests/test_api.py
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
from agentic_memory.api import MemoryGraph


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "sample_structured_doc.md"


class TestMemoryGraphAPI:
    @pytest.fixture
    async def memory(self, neo4j_uri, neo4j_credentials, clean_db):
        with patch("agentic_memory.api.EmbeddingService") as mock_embed:
            mock_instance = MagicMock()
            mock_instance.embed.return_value = [0.1] * 3072
            mock_instance.embed_batch.return_value = [[0.1] * 3072]
            mock_embed.return_value = mock_instance

            mg = MemoryGraph(
                neo4j_uri=neo4j_uri,
                neo4j_user=neo4j_credentials["user"],
                neo4j_password=neo4j_credentials["password"],
            )
            await mg.connect()
            yield mg
            await mg.close()

    async def test_ingest_document(self, memory):
        stats = await memory.ingest_document(str(FIXTURE_PATH))
        assert stats["doc_chunks_created"] > 0

    async def test_remember_and_recall(self, memory):
        await memory.remember("User prefers bun", key="pkg_manager", scope="global")
        # Verify node was created
        records = await memory.graph_client.execute(
            "MATCH (m:Memory {key: $key}) RETURN m",
            {"key": "pkg_manager"},
        )
        assert len(records) == 1
```

**Step 2: Run tests — expect fail**

Run: `pytest tests/test_api.py -v`

**Step 3: Implement MemoryGraph API**

```python
# src/agentic_memory/api.py
from pathlib import Path

from agentic_memory.config import settings
from agentic_memory.graph.client import GraphClient
from agentic_memory.graph.schema import setup_schema
from agentic_memory.graph.operations import GraphOperations
from agentic_memory.ingestion.embeddings import EmbeddingService
from agentic_memory.ingestion.pipeline_b import PipelineB
from agentic_memory.models.nodes import Memory


class MemoryGraph:
    """Public API for the agentic memory system."""

    def __init__(
        self,
        neo4j_uri: str | None = None,
        neo4j_user: str | None = None,
        neo4j_password: str | None = None,
    ):
        self.graph_client = GraphClient(
            uri=neo4j_uri or settings.neo4j_uri,
            user=neo4j_user or settings.neo4j_user,
            password=neo4j_password or settings.neo4j_password,
        )
        self._ops: GraphOperations | None = None
        self._embeddings: EmbeddingService | None = None
        self._pipeline_b: PipelineB | None = None

    async def connect(self) -> None:
        """Connect to Neo4j and set up schema."""
        await self.graph_client.connect()
        await setup_schema(self.graph_client)
        self._embeddings = EmbeddingService()
        self._ops = GraphOperations(self.graph_client)
        self._pipeline_b = PipelineB(self._ops, self._embeddings)

    async def close(self) -> None:
        await self.graph_client.close()

    async def ingest_document(self, filepath: str) -> dict[str, int]:
        """Ingest a structured document into the knowledge graph."""
        assert self._pipeline_b is not None, "Call connect() first"
        return await self._pipeline_b.ingest_document(Path(filepath))

    async def remember(
        self,
        content: str,
        key: str,
        scope: str = "project",
        project: str | None = None,
    ) -> str:
        """Store a personal memory."""
        assert self._ops is not None and self._embeddings is not None
        embedding = self._embeddings.embed(content)
        mem = Memory(
            key=key,
            content=content,
            scope=scope,
            project=project,
            embedding=embedding,
        )
        return await self._ops.upsert_node("Memory", mem)

    async def query(self, query_text: str, mode: str | None = None) -> list[dict]:
        """Query the knowledge graph. (Phase 2 — returns empty for now.)"""
        # Placeholder — will be implemented in Phase 2 retrieval tasks
        return []
```

**Step 4: Run tests**

Run: `pytest tests/test_api.py -v`
Expected: All PASS

**Step 5: Commit**

```bash
git add src/agentic_memory/api.py tests/test_api.py
git commit -m "feat: add MemoryGraph public API with ingest and remember"
```

---

# Phase 2: Full Retrieval

## Task 11: LLM Entity Extractor

**Files:**
- Create: `src/agentic_memory/ingestion/llm_extractor.py`
- Create: `tests/test_ingestion/test_llm_extractor.py`

**Step 1: Write failing tests** — mock the Gemini API, test entity/relationship extraction from unstructured text. Verify JSON parsing of LLM output, confidence scoring, and error handling for malformed responses.

**Step 2: Implement** — Gemini 3.1 Flash Lite calls with the extraction prompt from the design doc. Parse JSON response into Entity + GraphEdge models.

**Step 3: Commit**

---

## Task 12: Community Detection (Leiden)

**Files:**
- Create: `src/agentic_memory/community/__init__.py`
- Create: `src/agentic_memory/community/detection.py`
- Create: `tests/test_community/__init__.py`
- Create: `tests/test_community/test_detection.py`

**Step 1: Write failing tests** — given a populated Neo4j graph, verify that Leiden algorithm (via networkx or cdlib) detects communities and creates Community nodes with BELONGS_TO edges.

**Step 2: Implement** — Export graph to networkx, run Leiden (using `cdlib` or `leidenalg`), write Community nodes and BELONGS_TO edges back to Neo4j.

**Step 3: Commit**

---

## Task 13: Community Summarizer

**Files:**
- Create: `src/agentic_memory/community/summarizer.py`
- Create: `tests/test_community/test_summarizer.py`

**Step 1: Write failing tests** — mock Gemini 3.1 Pro, verify that community member content is concatenated and summarized, and the summary + embedding are stored on the Community node.

**Step 2: Implement** — For each Community node, gather member content, call Gemini 3.1 Pro to generate summary, embed the summary, update the Community node.

**Step 3: Commit**

---

## Task 14: Query Classifier

**Files:**
- Create: `src/agentic_memory/retrieval/__init__.py`
- Create: `src/agentic_memory/retrieval/classifier.py`
- Create: `tests/test_retrieval/__init__.py`
- Create: `tests/test_retrieval/test_classifier.py`

**Step 1: Write failing tests** — test classification of specific queries (contain symbols, paths), broad queries (summary/overview), and default to HYBRID.

**Step 2: Implement** — heuristic-first classifier with code symbol detection, path detection, summary keyword detection, LLM fallback.

**Step 3: Commit**

---

## Task 15: Graph Reranker

**Files:**
- Create: `src/agentic_memory/retrieval/reranker.py`
- Create: `tests/test_retrieval/test_reranker.py`

**Step 1: Write failing tests** — given a list of candidate nodes with vector scores, edge confidences, hop distances, verify the reranker produces correct weighted scores following the formula from the design doc.

**Step 2: Implement** — `compute_graph_score()` with configurable weights: vector_similarity (0.4), edge_confidence (0.2), hop_distance (0.2), node_freshness (0.1), explicit_edge_bonus (0.1).

**Step 3: Commit**

---

## Task 16: Local Search

**Files:**
- Create: `src/agentic_memory/retrieval/local_search.py`
- Create: `tests/test_retrieval/test_local_search.py`

**Step 1: Write failing tests** — populate graph with test nodes + edges + embeddings. Query via local_search, verify: vector candidates found, graph expansion follows edges, reranking applied, top_k returned.

**Step 2: Implement** — embed query → vector search → graph traverse N hops → rerank → return top_k.

**Step 3: Commit**

---

## Task 17: Global Search

**Files:**
- Create: `src/agentic_memory/retrieval/global_search.py`
- Create: `tests/test_retrieval/test_global_search.py`

**Step 1: Write failing tests** — create Community nodes with embeddings and summaries. Query via global_search, verify correct communities returned with summaries.

**Step 2: Implement** — embed query → vector search on Community index → return summaries + top member entities.

**Step 3: Commit**

---

## Task 18: Hybrid Search + RRF

**Files:**
- Create: `src/agentic_memory/retrieval/hybrid_search.py`
- Create: `tests/test_retrieval/test_hybrid_search.py`

**Step 1: Write failing tests** — mock local_search and global_search results. Verify Reciprocal Rank Fusion merges correctly, community summaries always included as framing, token budget respected.

**Step 2: Implement** — run local + global in parallel, RRF fusion, `assemble_context()` with token budget enforcement.

**Step 3: Commit**

---

## Task 19: Wire Retrieval into MemoryGraph API

**Files:**
- Modify: `src/agentic_memory/api.py` — implement `query()` method
- Modify: `tests/test_api.py` — add query tests

**Step 1: Write failing test** — after ingesting a doc, call `memory.query("token refresh")` and verify non-empty results.

**Step 2: Implement** — `query()` calls classifier → routes to local/global/hybrid → returns results.

**Step 3: Commit**

---

# Phase 3: MS-GraphRAG Pipeline

## Task 20: Pipeline A — LLM-Only Ingestion

**Files:**
- Create: `src/agentic_memory/ingestion/pipeline_a.py`
- Create: `tests/test_ingestion/test_pipeline_a.py`

**Step 1: Write failing tests** — given unstructured text, verify Pipeline A: chunks text → extracts entities/relationships via LLM → entity resolution → upserts to Neo4j with source="pipeline_a".

**Step 2: Implement** — chunking (semantic or fixed-size), LLM extraction, entity resolution (name similarity dedup), Neo4j upsert, community detection, summary generation.

**Step 3: Commit**

---

## Task 21: Evaluation Benchmark + LLM Judge

**Files:**
- Create: `src/agentic_memory/evaluation/__init__.py`
- Create: `src/agentic_memory/evaluation/benchmark.py`
- Create: `src/agentic_memory/evaluation/judge.py`
- Create: `tests/test_evaluation/__init__.py`
- Create: `tests/test_evaluation/test_benchmark.py`
- Create: `tests/test_evaluation/test_judge.py`

**Step 1: Write failing tests** — verify benchmark runner executes queries through both pipelines, LLM judge returns valid 1-5 scores with reasoning.

**Step 2: Implement** — benchmark query set from design doc, pipeline runner, LLM-as-judge with Gemini 3.1 Pro.

**Step 3: Commit**

---

## Task 22: Evaluation Reporter

**Files:**
- Create: `src/agentic_memory/evaluation/reporter.py`
- Create: `tests/test_evaluation/test_reporter.py`

**Step 1: Write failing tests** — given eval scores from both pipelines, verify reporter generates: per-query comparison, aggregate statistics, latency/cost comparison, recommendation.

**Step 2: Implement** — markdown report generator with tables, compute averages and statistical significance.

**Step 3: Commit**

---

# Phase 4: Maintenance Agent

## Task 23: Staleness Detector

**Files:**
- Create: `src/agentic_memory/maintenance/__init__.py`
- Create: `src/agentic_memory/maintenance/staleness.py`
- Create: `tests/test_maintenance/__init__.py`
- Create: `tests/test_maintenance/test_staleness.py`

**Step 1: Write failing tests** — create CodeSymbol nodes pointing to files. Delete/move a file. Run staleness detector. Verify: stale nodes tagged, relocated nodes updated.

**Step 2: Implement** — query all CodeSymbol nodes, check file existence, attempt relocation by name, tag stale.

**Step 3: Commit**

---

## Task 24: Edge Suggester

**Files:**
- Create: `src/agentic_memory/maintenance/edge_suggester.py`
- Create: `tests/test_maintenance/test_edge_suggester.py`

**Step 1: Write failing tests** — create "lonely" nodes (few edges, recent). Verify edge suggester: finds semantically similar nodes, calls LLM to assess relationship, queues suggestions.

**Step 2: Implement** — find lonely nodes, embedding similarity search, LLM assessment, suggestion queue.

**Step 3: Commit**

---

## Task 25: Feedback Recording + Learning

**Files:**
- Create: `src/agentic_memory/maintenance/feedback.py`
- Create: `tests/test_maintenance/test_feedback.py`

**Step 1: Write failing tests** — record edge_rejected feedback, verify it's stored as Feedback node. Then run edge suggester again and verify rejected patterns are excluded.

**Step 2: Implement** — Feedback CRUD, rejection pattern model, integration with edge suggester.

**Step 3: Commit**

---

## Task 26: Consolidation Engine

**Files:**
- Create: `src/agentic_memory/maintenance/consolidation.py`
- Create: `tests/test_maintenance/test_consolidation.py`

**Step 1: Write failing tests** — create duplicate entities (high name similarity). Create orphan nodes (no edges, old). Run consolidation. Verify: duplicates merged, orphans pruned, communities rebuilt.

**Step 2: Implement** — embedding-based duplicate detection, node merging (preserve edges), orphan pruning with age threshold, community rebuild trigger.

**Step 3: Commit**

---

## Task 27: Wire Maintenance into API

**Files:**
- Modify: `src/agentic_memory/api.py` — add `run_maintenance()`, `review_suggestions()`, `feedback()`
- Modify: `tests/test_api.py` — add maintenance tests

**Step 1: Write failing tests**

**Step 2: Implement**

**Step 3: Commit**

---

# Phase 5: Interface Expansion

## Task 28: MCP Server — Core Tools

**Files:**
- Create: `src/agentic_memory/mcp_server.py`

**Step 1: Write failing tests** — verify MCP server exposes tools: memory_query, memory_ingest, memory_remember, memory_graph_status, memory_review_suggestions, memory_feedback.

**Step 2: Implement** — FastMCP server wrapping the MemoryGraph API. Each tool delegates to the corresponding API method.

**Step 3: Commit**

---

## Task 29: MCP Server — Resources

**Files:**
- Modify: `src/agentic_memory/mcp_server.py`

**Step 1: Write failing tests** — verify MCP resources: `memory://graph/stats`, `memory://communities/{id}`, `memory://nodes/{id}`.

**Step 2: Implement** — resource handlers that query Neo4j and return formatted data.

**Step 3: Commit**

---

## Task 30: Conversation Node Ingestion

**Files:**
- Modify: `src/agentic_memory/api.py` — add `ingest_conversation()`
- Modify: `src/agentic_memory/ingestion/pipeline_b.py` — add conversation handling

**Step 1: Write failing tests** — verify: creates Conversation + ConversationTurn nodes, links turns with NEXT edges, creates PRODUCED edges to generated knowledge, creates DISCUSSED edges to entities.

**Step 2: Implement**

**Step 3: Commit**

---

## Task 31: Integration Test — End-to-End Flow

**Files:**
- Create: `tests/test_integration.py`

**Step 1: Write comprehensive integration test:**
1. Ingest the sample structured doc via Pipeline B
2. Run community detection + summarization
3. Query via all three modes (specific, broad, hybrid)
4. Store a memory
5. Record feedback
6. Run maintenance
7. Verify graph state at each step

**Step 2: Run and verify**

**Step 3: Commit**

---

---

## Phase 6: Core Retrieval + Live Tests (Tasks 32-39)

### Task 32: Add ConversationTurn + Conversation vector indexes to schema

- **Modify:** `src/agentic_memory/graph/schema.py` — add 2 vector indexes (cosine, 3072 dims)
- **Modify:** `tests/test_graph/test_schema.py` — assert new indexes in the index list

### Task 33: Add conversation_turn_embedding to local search DEFAULT_INDEXES

- **Modify:** `src/agentic_memory/retrieval/local_search.py` — add `"conversation_turn_embedding"` to `DEFAULT_INDEXES`
- **Modify:** `tests/test_retrieval/test_local_search.py` — update index count assertions

### Task 34: Unit tests for conversation-based retrieval

- **Create:** `tests/test_retrieval/test_conversation_retrieval.py` — 7 mock-based tests
- Tests: ConversationTurn in search results, graph expansion to parent Conversation, PRODUCED nodes reachable, mixed node type dedup

### Task 35: Add pytest `requires_neo4j` skip marker

- **Modify:** `tests/conftest.py` — add `_neo4j_is_available()` TCP check and `pytest_collection_modifyitems` auto-skip hook
- **Modify:** `pyproject.toml` — register the marker in `[tool.pytest.ini_options]`

### Task 36: Apply `requires_neo4j` to existing live-DB tests

- **Modify:** `tests/test_graph/test_client.py`, `test_schema.py`, `test_operations.py` — add `pytestmark = pytest.mark.requires_neo4j`

### Task 37: Live MCP server integration tests (tools)

- **Create:** `tests/test_mcp_live.py` — 15 tests against real Neo4j with mocked embeddings
- Tests: `graph_status`, `remember`+`query`, `ingest`, `feedback`, `ingest_conversation`+query

### Task 38: Live MCP server integration tests (resources)

- **Modify:** `tests/test_mcp_live.py` — 5 resource tests against real data

### Task 39: Live conversation retrieval end-to-end test

- **Modify:** `tests/test_mcp_live.py` — 3 E2E chain tests (ingest → vector search → graph traversal)

---

## Phase 7: REST API + Web Dashboard (Tasks 40-52)

### Task 40: FastAPI app factory + GET /health

- **Create:** `src/agentic_memory/rest_api.py` — app factory with lifespan, CORS, health endpoint
- **Create:** `tests/test_rest_api.py`

### Task 41-47: REST API endpoints

- `GET /status`, `POST /query`, `POST /ingest`, `POST /remember`, `POST /conversation`, `GET /suggestions`, `POST /feedback`, `GET /nodes/{node_id}`, `GET /communities/{community_id}`
- Global exception handler (500 for errors, 404 for not-found)
- 21 tests total

### Task 48-52: Next.js frontend

- **Create:** `frontend/` — Next.js 14+ app-router, TypeScript, Tailwind CSS
- Pages: dashboard (auto-refresh), query (mode selector), suggestions (accept/reject), node detail, community detail
- Typed API client in `frontend/src/lib/api.ts`

---

## Phase 8: Obsidian Plugin (Tasks 53-58)

### Task 53-54: Plugin scaffold + API client

- **Create:** `obsidian-plugin/` — manifest.json, esbuild config, settings tab
- API client using Obsidian's `requestUrl` (not fetch)

### Task 55-57: Commands + views

- Query modal (command palette + selection), ingest note, status sidebar view
- Ribbon icon to toggle status view

### Task 58: Build + distribution

- esbuild bundles `src/main.ts` → `main.js`, copies `manifest.json` + `styles.css`

---

## Dependency Map

```
Task 1 (scaffold) ──▶ Task 2 (nodes) ──▶ Task 3 (edges)
                                              │
Task 4 (neo4j client) ──▶ Task 5 (schema) ──▶ Task 6 (operations)
                                              │
Task 7 (parser) ──────────────────────────────┤
Task 8 (embeddings) ──────────────────────────┤
                                              ▼
                                   Task 9 (pipeline B)
                                              │
                                   Task 10 (API)
                                              │
                    ┌─────────────────────────┼──────────────────┐
                    ▼                         ▼                  ▼
           Task 11 (extractor)      Task 14 (classifier)   Task 12 (communities)
                    │                    │                       │
                    ▼                    ▼                  Task 13 (summarizer)
           Task 20 (pipeline A)  Task 15 (reranker)             │
                    │                    │                       ▼
                    ▼               Task 16-18 (search)    Task 19 (wire API)
           Task 21-22 (eval)            │                       │
                                        ▼                       │
                                 Task 23-27 (maintenance) ◀─────┘
                                        │
                                 Task 28-30 (MCP + conversations)
                                        │
                                 Task 31 (integration test)
                                        │
                    ┌───────────────────┼───────────────────┐
                    ▼                   ▼                   ▼
           Task 32-34 (conv    Task 35-36 (neo4j     Task 40-47 (REST API)
            vector indexes)     skip marker)                │
                    │                   │              Task 48-52 (frontend)
                    └───────────────────┘                    │
                              │                        Task 53-58 (Obsidian)
                    Task 37-39 (live tests)
```
