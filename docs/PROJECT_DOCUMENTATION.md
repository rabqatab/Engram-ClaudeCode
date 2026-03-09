# Agentic Memory — Project Documentation

**Version:** 0.9.0 (Phase 9: Advanced Features)
**Python:** >=3.12
**License:** Unlicensed (private project)

---

## Table of Contents

1. [Overview](#1-overview)
2. [Architecture](#2-architecture)
3. [Directory Structure](#3-directory-structure)
4. [Installation & Setup](#4-installation--setup)
5. [Configuration](#5-configuration)
6. [Module Reference](MODULE_REFERENCE.md) *(separate file)*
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

### What Phase 2 Delivers

Phase 2 implements the **read path** — tri-mode retrieval that combines vector search, graph traversal, and community analysis:

- **LLM Entity Extractor**: Gemini 3.1 Flash Lite extracts entities and relationships from unstructured text, complementing the deterministic parser
- **Community Detection**: Leiden algorithm clusters graph nodes into communities, stored as `Community` nodes with `BELONGS_TO` edges
- **Community Summarizer**: Gemini 3.1 Pro generates natural-language summaries for each community, with embedded vectors for semantic search
- **Query Classifier**: Heuristic-based routing that classifies queries as LOCAL (specific code/file references), GLOBAL (broad/summary questions), or HYBRID (mixed signals)
- **Graph Reranker**: 6-signal weighted scoring system that combines vector similarity, edge confidence, hop distance, freshness, and explicit edge bonuses
- **Local Search**: Multi-index vector search across 4 node types, followed by N-hop graph expansion, deduplication, and reranking
- **Global Search**: Community-level vector search returning summaries and top member entities per community
- **Hybrid Search**: Parallel local + global execution with Reciprocal Rank Fusion (RRF) merging and token-budget-aware context assembly
- **Fully wired API**: `MemoryGraph.query()` now routes through the classifier to the appropriate search mode and returns structured `QueryResult` objects

### What Phase 3 Delivers

Phase 3 implements the **MS-GraphRAG pipeline and evaluation harness** — enabling A/B comparison between the two ingestion approaches:

- **Pipeline A (LLM-Only)**: MS-GraphRAG-style ingestion that processes all text through LLM extraction — chunk text → LLM entity/relationship extraction → entity resolution → Neo4j upsert → embed → community detection → summarization
- **Evaluation Benchmark Runner**: Executes 5 predefined queries (specific, broad, hybrid, memory, provenance) against both pipelines with latency measurement
- **LLM Judge**: Gemini 3.1 Pro rates retrieval relevance on a 1-5 scale with structured reasoning
- **Evaluation Reporter**: Generates markdown comparison reports with per-query tables, aggregate statistics, score distributions, Wilcoxon signed-rank test for statistical significance, and data-driven recommendations

### What Phase 4 Delivers

Phase 4 implements the **maintenance subsystem** — a self-healing agent that keeps the knowledge graph accurate and well-connected:

- **Staleness Detector**: Scans `CodeSymbol` nodes, verifies source files still exist on disk, attempts regex-based relocation for moved symbols, tags unfindable symbols as `"stale"`
- **Edge Suggester**: Finds "lonely" nodes (few edges, recently created), proposes new relationships via vector similarity + LLM assessment (Gemini Flash Lite), never auto-applies edges
- **Feedback Recorder + Rejection Filter**: Records user accept/reject decisions as `Feedback` nodes, bidirectional rejection filtering prevents re-suggesting rejected pairs
- **Consolidation Engine**: Union-find clustering for duplicate entity merging via embedding similarity, orphan node pruning for nodes with zero edges past an age threshold, community rebuild signaling
- **API Integration**: Three new methods on `MemoryGraph` — `run_maintenance()`, `review_suggestions()`, `feedback()`

### What Phase 5 Delivers

Phase 5 implements the **interface expansion** — MCP server and conversation ingestion that make the knowledge graph accessible across AI clients:

- **MCP Server (FastMCP)**: 7 tools (`memory_query`, `memory_ingest`, `memory_remember`, `memory_graph_status`, `memory_review_suggestions`, `memory_feedback`, `memory_ingest_session`) and 3 resources (`memory://graph/stats`, `memory://communities/{id}`, `memory://nodes/{id}`) exposing the full MemoryGraph API over MCP protocol
- **Conversation Ingestion**: `ingest_conversation()` creates `Conversation` + `ConversationTurn` nodes with `PART_OF`, `NEXT`, `PRODUCED`, and `DISCUSSED` edges for provenance tracking
- **Input Validation**: Turn dicts validated for required keys with index-aware error messages
- **Integration Test**: End-to-end workflow test exercising all API methods in realistic sequence

### What Phase 6 Delivers

Phase 6 implements **conversation-based retrieval and live integration tests**:

- **Conversation Vector Indexes**: Two new vector indexes (`conversation_turn_embedding`, `conversation_embedding`) make ConversationTurn and Conversation nodes searchable
- **Local Search Expansion**: `DEFAULT_INDEXES` now includes `conversation_turn_embedding` — conversation turns appear in local search results alongside DocChunk, Entity, Memory, and CodeSymbol nodes
- **`requires_neo4j` Test Marker**: Auto-skip infrastructure for live-DB tests when Neo4j is unreachable (`pytest -m "not requires_neo4j"` runs all non-live tests)
- **Live MCP Integration Tests**: 23 tests against real Neo4j with mocked embeddings — `graph_status`, `remember` + `query` round-trip, `ingest`, `feedback`, `ingest_conversation`, resource endpoints, and full conversation retrieval E2E

### What Phase 7 Delivers

Phase 7 implements the **REST API and web dashboard**:

- **FastAPI REST API**: 11 endpoints (`/health`, `/status`, `/query`, `/ingest`, `/remember`, `/conversation`, `/session`, `/suggestions`, `/feedback`, `/nodes/{id}`, `/communities/{id}`) following the same `_get_mg()` lazy-init pattern as the MCP server
- **CORS + Error Handling**: Global exception handler (500 for server errors, 404 for not-found), CORS middleware for frontend access
- **Next.js Web Dashboard**: React/TypeScript frontend with Tailwind CSS — graph status dashboard (auto-refresh), query interface (mode selector, scored results with clickable node links), suggestion review page (accept/reject with card removal), node and community detail pages
- **Typed API Client**: Centralized fetch wrapper (`frontend/src/lib/api.ts`) with TypeScript interfaces matching all REST API responses

### What Phase 8 Delivers

Phase 8 implements the **Obsidian plugin**:

- **Plugin Scaffold**: `manifest.json`, settings tab (API URL, default query mode), esbuild build pipeline
- **API Client**: Uses Obsidian's `requestUrl` (not fetch) for proper Electron/CORS handling
- **Query Commands**: `agentic-memory:query` (opens modal) and `agentic-memory:query-selection` (uses selected text) — results displayed with scores and properties
- **Ingest Command**: `agentic-memory:ingest-note` sends active file to `POST /ingest`, shows Notice with stats
- **Status Sidebar**: Custom `ItemView` with node/edge counts, connection indicator, refresh button, ribbon icon toggle

### What Phase 9 Delivers

Phase 9 implements **5 advanced features** inspired by competitor analysis, closing key gaps against Zep, A-MEM, QMD, and claude-mem:

- **Bi-Temporal Edges**: `valid_from`/`valid_until` fields on `GraphEdge` enable time-aware graph traversal — edges can be invalidated without deletion, `traverse()` supports `as_of` queries for historical state, `StalenessDetector` auto-invalidates edges when nodes go stale, and a `temporal_validity` reranker signal (weight 0.05) penalizes expired relationships
- **Query Expansion**: `QueryExpander` class generates LLM-powered query reformulations, `LocalSearch.search_expanded()` runs each variation through the pipeline and merges via RRF, `HybridSearch` integrates expansion when `query_expansion_enabled=True`
- **Memory Evolution**: `EvolutionEngine` enriches existing graph nodes when new knowledge arrives — after entity ingestion (Pipeline A) or `remember()`, similar neighbors get context annotations appended and re-embedded, making the graph self-enriching over time
- **Auto-Capture Hooks**: `SessionCapture` ingests Claude Code session transcripts as `Conversation` + `ConversationTurn` nodes with `PART_OF`/`NEXT` edges, exposed via `MemoryGraph.ingest_session()`, MCP tool `memory_ingest_session`, and REST endpoint `POST /session`
- **LLM Re-ranking**: `LLMReranker` adds optional LLM relevance scoring after the signal-based reranker — `should_rerank()` gates activation on score spread, `apply_llm_scores()` blends LLM scores with existing composite scores using configurable weight

All features default to `enabled=False` in config for zero regression risk.

---

## 2. Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                        Public API Layer                          │
│                                                                  │
│   MemoryGraph                                                    │
│   ├── ingest_document(filepath)                                  │
│   ├── remember(content, key, scope)                              │
│   ├── query(query_text, mode) → QueryResult                     │
│   ├── run_maintenance(project_root, flags) → dict               │
│   ├── review_suggestions(max_age_days, min_edges) → list        │
│   ├── feedback(action, source_id, target_id) → str              │
│   ├── ingest_conversation(session_id, turns, ...) → dict        │
│   └── graph_status() → dict                                     │
│                                                                  │
├──────────────────────────────────────────────────────────────────┤
│              Interface Layer [Phase 5/7/8]                        │
│                                                                  │
│   FastMCP("agentic-memory") [Phase 5]                             │
│   ├── 7 Tools: query, ingest, remember, status, suggestions,     │
│   │   feedback, ingest_session                                    │
│   └── 3 Resources: graph/stats, communities/{id}, nodes/{id}     │
│                                                                  │
│   FastAPI REST API [Phase 7]                                      │
│   ├── 11 Endpoints: health, status, query, ingest, remember,     │
│   │   conversation, session, suggestions, feedback, nodes/{id},   │
│   │   communities/{id}                                            │
│   ├── CORS middleware, global exception handler                   │
│   └── Pydantic request/response models                           │
│                                                                  │
│   Next.js Web Dashboard [Phase 7]                                 │
│   ├── Dashboard (auto-refresh), Query, Suggestions pages          │
│   └── Node + Community detail pages with clickable links          │
│                                                                  │
│   Obsidian Plugin [Phase 8]                                       │
│   ├── Query modal, ingest note, status sidebar                    │
│   └── Uses Obsidian requestUrl → REST API                         │
│                                                                  │
├──────────────────────────────────────────────────────────────────┤
│                     Evaluation Layer [Phase 3]                    │
│                                                                  │
│   BenchmarkRunner ─── 5 predefined queries, latency measurement  │
│   LLMJudge ────────── Gemini 3.1 Pro relevance scoring (1-5)       │
│   Reporter ────────── markdown comparison with Wilcoxon test     │
│                                                                  │
├──────────────────────────────────────────────────────────────────┤
│                   Maintenance Layer [Phase 4]                     │
│                                                                  │
│   StalenessDetector ── file existence + edge invalidation        │
│   EdgeSuggester ────── lonely node discovery + cached LLM assess │
│   FeedbackRecorder ─── accept/reject → Feedback nodes            │
│   RejectionFilter ──── bidirectional pair filtering              │
│   ConsolidationEngine─ union-find merge, orphan prune, rebuild   │
│   EvolutionEngine ──── neighbor enrichment on new knowledge [P9] │
│                                                                  │
├──────────────────────────────────────────────────────────────────┤
│                     Retrieval Pipeline Layer                      │
│                                                                  │
│   QueryClassifier ─── heuristic routing (LOCAL/GLOBAL/HYBRID)    │
│                                                                  │
│   QueryExpander ───── LLM query reformulation [Phase 9]         │
│                                                                  │
│   ┌─ LocalSearch ───────────────────────────────────────┐        │
│   │  embed → multi-index vector search → graph expand   │        │
│   │  → deduplicate → rerank (6-signal weighted scoring) │        │
│   │  → optional LLM re-ranking [Phase 9]                │        │
│   └─────────────────────────────────────────────────────┘        │
│                                                                  │
│   ┌─ GlobalSearch ──────────────────────────────────────┐        │
│   │  embed → community vector search → member lookup    │        │
│   └─────────────────────────────────────────────────────┘        │
│                                                                  │
│   ┌─ HybridSearch ──────────────────────────────────────┐        │
│   │  optional query expansion → local ∥ global → RRF    │        │
│   │  → token budget assembly                            │        │
│   └─────────────────────────────────────────────────────┘        │
│                                                                  │
├──────────────────────────────────────────────────────────────────┤
│                  Community Detection Layer                        │
│                                                                  │
│   CommunityDetector ─── Leiden algorithm via igraph              │
│   CommunitySummarizer ── Gemini 3.1 Pro summary generation         │
│                                                                  │
├──────────────────────────────────────────────────────────────────┤
│                   Ingestion Pipeline Layer                        │
│                                                                  │
│   PipelineA (LLM-Only) [Phase 3]                                 │
│   ├── chunk_text() ────── fixed-size chunking with overlap       │
│   ├── LLMExtractor ────── Gemini extraction + explicit caching   │
│   ├── resolve_entities()─ case-insensitive name dedup            │
│   └── EmbeddingService ── Gemini vector generation               │
│                                                                  │
│   PipelineB (Structure-First)                                    │
│   ├── StructuredParser ─── deterministic markdown parsing        │
│   └── EmbeddingService ─── Gemini vector generation              │
│                                                                  │
│   LLMExtractor ─── Gemini 3.1 Flash Lite entity extraction       │
│                                                                  │
├──────────────────────────────────────────────────────────────────┤
│                  Graph Database Layer                             │
│                                                                  │
│   GraphOperations                                                │
│   ├── upsert_node() ──── MERGE-based idempotent writes           │
│   ├── create_edge() ──── typed relationship creation             │
│   ├── traverse() ─────── N-hop neighbor discovery                │
│   └── vector_search() ── cosine similarity via index             │
│                                                                  │
│   GraphClient ─────────── async Neo4j driver wrapper             │
│   Schema ──────────────── constraints + vector indexes           │
│                                                                  │
├──────────────────────────────────────────────────────────────────┤
│                    Data Models Layer                              │
│                                                                  │
│   9 Node Types: CodeSymbol, DocChunk, Entity, Memory,            │
│                 Community, Conversation, ConversationTurn,        │
│                 Feedback + NodeBase                               │
│   1 Edge Model: GraphEdge with 20 EdgeType variants              │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
          │                                    │
          ▼                                    ▼
   ┌─────────────┐                    ┌──────────────┐
   │   Neo4j 5   │                    │  Gemini API  │
   │  Graph DB   │                    │  Embeddings  │
   └─────────────┘                    │  Extraction  │
                                      │  Summarizer  │
                                      │  Judge       │
                                      └──────────────┘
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
| **Graceful degradation** | Search indexes that fail don't abort the pipeline; `asyncio.gather(return_exceptions=True)` isolates failures |
| **Pure scoring functions** | Reranker and RRF are stateless pure functions with no I/O — easy to test and tune |

---

## 3. Directory Structure

```
agentic-memory/
│
├── pyproject.toml                          # Project metadata, dependencies, tool config
├── .gitignore                              # Excludes __pycache__, .venv, .pytest_cache, etc.
│
├── docs/
│   ├── PROJECT_DOCUMENTATION.md                # This file
│   ├── MODULE_REFERENCE.md                     # Detailed module-level API reference
│   ├── HOWTO.md                                # Setup guide for REST API, web dashboard, Obsidian plugin
│   ├── LANDSCAPE_ANALYSIS.md                   # Competitive analysis of memory systems
│   └── plans/
│       ├── 2026-03-07-graphrag-agentic-memory-design.md           # Approved system design
│       └── 2026-03-07-graphrag-agentic-memory-implementation.md   # 31-task implementation plan
│
├── src/
│   └── agentic_memory/                     # Main Python package
│       ├── __init__.py                     # Package init, exports __version__
│       ├── config.py                       # Settings class (pydantic-settings)
│       ├── api.py                          # MemoryGraph public API + QueryResult
│       ├── mcp_server.py                   # FastMCP server wrapping MemoryGraph [Phase 5]
│       ├── rest_api.py                     # FastAPI REST API wrapping MemoryGraph [Phase 7]
│       │
│       ├── models/                         # Pydantic data models
│       │   ├── __init__.py                 # Re-exports all models
│       │   ├── nodes.py                    # 8 node types (CodeSymbol, DocChunk, etc.)
│       │   └── edges.py                    # EdgeType enum (20 types) + GraphEdge model
│       │
│       ├── graph/                          # Neo4j database layer
│       │   ├── __init__.py                 # Re-exports GraphClient, setup_schema, GraphOperations
│       │   ├── client.py                   # Async Neo4j driver wrapper
│       │   ├── schema.py                   # Constraints, indexes, vector index creation
│       │   └── operations.py              # CRUD: upsert, edge creation, traversal, vector search
│       │
│       ├── ingestion/                      # Document ingestion pipelines
│       │   ├── __init__.py                 # Package docstring
│       │   ├── session_capture.py          # Session transcript ingestion [Phase 9]
│       │   ├── structured_parser.py        # Markdown → nodes + edges (deterministic)
│       │   ├── embeddings.py               # Gemini embedding generation
│       │   ├── pipeline_b.py               # Structure-First pipeline orchestrator
│       │   ├── pipeline_a.py               # LLM-Only (MS-GraphRAG) pipeline [Phase 3]
│       │   └── llm_extractor.py            # Gemini 3.1 Flash Lite entity extraction [Phase 2]
│       │
│       ├── community/                      # Community detection & summarization [Phase 2]
│       │   ├── __init__.py                 # Package docstring
│       │   ├── detection.py                # Leiden algorithm via igraph + leidenalg
│       │   └── summarizer.py               # Gemini 3.1 Pro community summarization
│       │
│       ├── retrieval/                      # Tri-mode retrieval engine [Phase 2/9]
│       │   ├── __init__.py                 # Package docstring
│       │   ├── classifier.py               # Query routing: LOCAL / GLOBAL / HYBRID
│       │   ├── reranker.py                 # 6-signal weighted graph-aware reranker
│       │   ├── local_search.py             # Vector search + graph expansion + reranking + LLM rerank
│       │   ├── global_search.py            # Community summary search + member lookup
│       │   ├── hybrid_search.py            # Parallel local+global with RRF fusion + query expansion
│       │   ├── query_expander.py           # LLM query reformulation [Phase 9]
│       │   └── llm_reranker.py             # LLM relevance re-ranking [Phase 9]
│       │
│       ├── evaluation/                     # A/B evaluation harness [Phase 3]
│       │   ├── __init__.py                 # Package exports
│       │   ├── benchmark.py                # Benchmark runner with predefined queries
│       │   ├── judge.py                    # LLM-as-judge (Gemini 3.1 Pro) relevance scoring
│       │   └── reporter.py                 # Markdown comparison report generator
│       │
│       └── maintenance/                    # Graph maintenance subsystem [Phase 4/9]
│           ├── __init__.py                 # Re-exports all maintenance components
│           ├── staleness.py                # CodeSymbol file existence + relocation + edge invalidation
│           ├── edge_suggester.py           # Lonely node discovery + LLM proposals
│           ├── feedback.py                 # FeedbackRecorder + RejectionFilter
│           ├── consolidation.py            # Duplicate merge, orphan prune, rebuild
│           └── evolution.py                # Memory evolution: neighbor enrichment [Phase 9]
│
├── frontend/                              # Next.js Web Dashboard [Phase 7]
│   ├── package.json
│   ├── tsconfig.json
│   ├── next.config.js
│   ├── tailwind.config.ts
│   └── src/
│       ├── lib/api.ts                     # Typed API client for REST endpoints
│       ├── components/Sidebar.tsx          # Navigation sidebar
│       └── app/
│           ├── layout.tsx                 # Root layout with sidebar
│           ├── page.tsx                   # Redirect to /dashboard
│           ├── dashboard/page.tsx         # Graph status dashboard
│           ├── query/page.tsx             # Query interface
│           ├── suggestions/page.tsx       # Suggestion review page
│           ├── nodes/[nodeId]/page.tsx    # Node detail page
│           └── communities/[communityId]/page.tsx  # Community detail page
│
├── obsidian-plugin/                       # Obsidian Plugin [Phase 8]
│   ├── manifest.json
│   ├── package.json
│   ├── esbuild.config.mjs
│   ├── styles.css
│   └── src/
│       ├── main.ts                        # Plugin entry point
│       ├── settings.ts                    # Settings tab (API URL, default mode)
│       ├── api-client.ts                  # API client using Obsidian requestUrl
│       ├── query-modal.ts                 # Query modal + selection command
│       ├── ingest.ts                      # Ingest current note command
│       └── status-view.ts                 # Status sidebar view
│
└── tests/
    ├── conftest.py                         # Shared fixtures (Neo4j, clean_db, requires_neo4j marker)
    ├── test_models.py                      # Node + edge model tests (17 tests)
    ├── test_api.py                         # MemoryGraph API tests (45 tests)
    ├── test_mcp_server.py                  # MCP server tool + resource tests (30 tests) [Phase 5]
    ├── test_mcp_live.py                    # Live MCP integration tests (23 tests) [Phase 6]
    ├── test_rest_api.py                    # REST API endpoint tests (21 tests) [Phase 7]
    ├── test_integration.py                 # End-to-end API workflow test (11 tests) [Phase 5]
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
    ├── test_ingestion/                     # Ingestion pipeline tests
    │   ├── __init__.py
    │   ├── test_structured_parser.py       # Parser tests (7 tests)
    │   ├── test_embeddings.py              # Embedding service tests (2 tests)
    │   ├── test_pipeline_b.py              # Pipeline B integration tests (2 tests)
    │   ├── test_pipeline_a.py              # Pipeline A unit tests (40 tests) [Phase 3]
    │   └── test_llm_extractor.py           # LLM extractor tests (38 tests) [Phase 2]
    │
    ├── test_community/                     # Community layer tests [Phase 2]
    │   ├── __init__.py
    │   ├── test_detection.py               # Leiden detection tests (8 tests)
    │   └── test_summarizer.py              # Summarizer tests (11 tests)
    │
    ├── test_retrieval/                     # Retrieval pipeline tests [Phase 2/6]
    │   ├── __init__.py
    │   ├── test_classifier.py              # Query classifier tests (38 tests)
    │   ├── test_reranker.py                # Reranker tests (35 tests)
    │   ├── test_local_search.py            # Local search pipeline tests (26 tests)
    │   ├── test_global_search.py           # Global search pipeline tests (26 tests)
    │   ├── test_hybrid_search.py           # Hybrid search + RRF tests (43 tests)
    │   └── test_conversation_retrieval.py  # Conversation retrieval tests (7 tests) [Phase 6]
    │
    ├── test_evaluation/                    # Evaluation harness tests [Phase 3]
    │   ├── __init__.py
    │   ├── test_benchmark.py               # Benchmark runner tests (16 tests)
    │   ├── test_judge.py                   # LLM judge tests (39 tests)
    │   └── test_reporter.py               # Reporter tests (43 tests)
    │
    └── test_maintenance/                   # Maintenance subsystem tests [Phase 4]
        ├── __init__.py
        ├── test_staleness.py               # Staleness detector tests (17 tests)
        ├── test_edge_suggester.py          # Edge suggester tests (25 tests)
        ├── test_feedback.py                # Feedback + rejection filter tests (23 tests)
        └── test_consolidation.py           # Consolidation engine tests (20 tests)
```

### Subdirectory Summary

| Subdirectory | Purpose | Files | Key Exports |
|---|---|---|---|
| `src/agentic_memory/` | Package root | 5 | `__version__`, `Settings`, `MemoryGraph`, `QueryResult`, `mcp` (FastMCP server), `rest_api` (FastAPI app) |
| `src/agentic_memory/models/` | Pydantic data models for all graph entities | 3 | `NodeBase`, `CodeSymbol`, `DocChunk`, `Entity`, `Memory`, `Community`, `Conversation`, `ConversationTurn`, `Feedback`, `EdgeType`, `GraphEdge` |
| `src/agentic_memory/graph/` | Neo4j database abstraction layer | 4 | `GraphClient`, `setup_schema`, `GraphOperations` |
| `src/agentic_memory/ingestion/` | Document parsing, LLM extraction, ingestion pipelines, session capture | 7 | `parse_structured_doc`, `parse_markdown_sections`, `EmbeddingService`, `PipelineB`, `PipelineA`, `LLMExtractor`, `ExtractedData`, `SessionCapture` |
| `src/agentic_memory/community/` | Leiden community detection and LLM summarization | 3 | `CommunityDetector`, `CommunitySummarizer` |
| `src/agentic_memory/retrieval/` | Tri-mode retrieval engine (local, global, hybrid) + query expansion + LLM re-ranking | 8 | `QueryMode`, `classify_query`, `ScoredCandidate`, `rerank`, `LocalSearch`, `GlobalSearch`, `CommunityResult`, `HybridSearch`, `HybridResult`, `QueryExpander`, `LLMReranker` |
| `tests/` | Test root with shared fixtures | 3 | Pytest fixtures: `neo4j_uri`, `neo4j_credentials`, `neo4j_driver`, `clean_db` |
| `tests/fixtures/` | Static test data | 1 | `sample_structured_doc.md` |
| `tests/test_graph/` | Graph layer integration tests | 4 | 10 tests requiring live Neo4j |
| `src/agentic_memory/evaluation/` | A/B evaluation harness | 4 | `BenchmarkRunner`, `BenchmarkResult`, `BENCHMARK_QUERIES`, `LLMJudge`, `JudgeResult`, `JUDGE_PROMPT`, `Reporter`, `EvalResult`, `ComparisonReport` |
| `tests/test_ingestion/` | Ingestion pipeline tests | 6 | 100 tests (96 unit, 2 mocked, 2 integration) |
| `tests/test_community/` | Community detection and summarizer tests | 3 | 19 tests (8 integration, 11 mocked) |
| `tests/test_retrieval/` | Retrieval pipeline tests | 7 | 175 tests (all unit with mocked dependencies) |
| `tests/test_evaluation/` | Evaluation harness tests | 4 | 98 tests (all unit with mocked dependencies) |
| `src/agentic_memory/maintenance/` | Graph maintenance subsystem + memory evolution | 6 | `StalenessDetector`, `StalenessReport`, `EdgeSuggester`, `EdgeSuggestion`, `FeedbackRecorder`, `RejectionFilter`, `ConsolidationEngine`, `ConsolidationReport`, `EvolutionEngine` |
| `tests/test_maintenance/` | Maintenance subsystem tests | 5 | 89 tests (all unit with mocked dependencies) |
| `frontend/` | Next.js web dashboard | 10 | Dashboard, query, suggestions, node/community detail pages, typed API client |
| `obsidian-plugin/` | Obsidian plugin | 8 | Query modal, ingest command, status sidebar, API client, settings |
| `docs/plans/` | Design documents and implementation plans | 2 | Approved design, 58-task plan |

---

## 4. Installation & Setup

### Prerequisites

- **Python 3.12+**
- **Neo4j 5.x** (via Docker or local install)
- **Google Gemini API key** (for embedding generation, entity extraction, and community summarization)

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

    # Query the knowledge graph (auto-classifies mode)
    result = await memory.query("How does the authentication system work?")
    print(f"Mode: {result.mode}")
    for r in result.results:
        print(f"  {r['node_id']}: {r['score']:.3f}")
    for cs in result.community_summaries:
        print(f"  Community: {cs['summary']}")

    # Force a specific retrieval mode
    local_result = await memory.query("refresh_token() in auth/service.py", mode="LOCAL")
    global_result = await memory.query("Give me an architecture overview", mode="GLOBAL")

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
| `gemini_judge_model` | `AGENTIC_MEMORY_GEMINI_JUDGE_MODEL` | str | `gemini-3.1-pro` | LLM for evaluation judging and community summarization |
| `embedding_dimensions` | `AGENTIC_MEMORY_EMBEDDING_DIMENSIONS` | int | `3072` | Vector embedding dimensionality |
| `default_retrieval_mode` | `AGENTIC_MEMORY_DEFAULT_RETRIEVAL_MODE` | str | `hybrid` | Default query routing mode |
| `default_top_k` | `AGENTIC_MEMORY_DEFAULT_TOP_K` | int | `10` | Number of results to return |
| `default_hops` | `AGENTIC_MEMORY_DEFAULT_HOPS` | int | `2` | Graph traversal depth |
| `min_edge_confidence` | `AGENTIC_MEMORY_MIN_EDGE_CONFIDENCE` | float | `0.5` | Minimum confidence for edge traversal |
| `token_budget` | `AGENTIC_MEMORY_TOKEN_BUDGET` | int | `4000` | Max tokens in assembled context |
| `query_expansion_enabled` | `AGENTIC_MEMORY_QUERY_EXPANSION_ENABLED` | bool | `False` | Enable LLM query expansion [Phase 9] |
| `query_expansion_max` | `AGENTIC_MEMORY_QUERY_EXPANSION_MAX` | int | `3` | Max expansion variations per query |
| `evolution_enabled` | `AGENTIC_MEMORY_EVOLUTION_ENABLED` | bool | `False` | Enable memory evolution [Phase 9] |
| `evolution_max_neighbors` | `AGENTIC_MEMORY_EVOLUTION_MAX_NEIGHBORS` | int | `3` | Max neighbors to enrich per new node |
| `evolution_similarity_threshold` | `AGENTIC_MEMORY_EVOLUTION_SIMILARITY_THRESHOLD` | float | `0.85` | Min similarity for evolution |
| `auto_capture_enabled` | `AGENTIC_MEMORY_AUTO_CAPTURE_ENABLED` | bool | `False` | Enable auto session capture [Phase 9] |
| `auto_capture_similarity_threshold` | `AGENTIC_MEMORY_AUTO_CAPTURE_SIMILARITY_THRESHOLD` | float | `0.8` | Session capture similarity threshold |
| `llm_reranking_enabled` | `AGENTIC_MEMORY_LLM_RERANKING_ENABLED` | bool | `False` | Enable LLM re-ranking [Phase 9] |
| `llm_reranking_max_candidates` | `AGENTIC_MEMORY_LLM_RERANKING_MAX_CANDIDATES` | int | `10` | Max candidates for LLM scoring |
| `llm_reranking_weight` | `AGENTIC_MEMORY_LLM_RERANKING_WEIGHT` | float | `0.15` | LLM score blending weight |
| `llm_reranking_spread_threshold` | `AGENTIC_MEMORY_LLM_RERANKING_SPREAD_THRESHOLD` | float | `0.3` | Score spread threshold for triggering re-rank |

---

## 6. Module Reference

> **Moved to [MODULE_REFERENCE.md](MODULE_REFERENCE.md)** — full API signatures, pipeline diagrams, and design decisions for all 12 subsystems.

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
│  ├── code_symbol_embedding                                  │
│  ├── conversation_turn_embedding                            │
│  └── conversation_embedding                                 │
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
(:CodeSymbol)-[:BELONGS_TO]->(:Community)
(:Memory)-[:BELONGS_TO]->(:Community)
(:Community)-[:PARENT_OF]->(:Community)          # Community hierarchy

(:Memory)-[:DERIVED_FROM]->(:DocChunk|:Entity|:CodeSymbol)

(:ConversationTurn)-[:PART_OF]->(:Conversation)
(:ConversationTurn)-[:NEXT]->(:ConversationTurn) # Sequential order
(:ConversationTurn)-[:PRODUCED]->(:Memory|:DocChunk)  # Provenance
(:ConversationTurn)-[:DISCUSSED]->(:Entity|:CodeSymbol)
(:Conversation)-[:RESULTED_IN]->(:DocChunk|:Memory)
```

### BELONGS_TO Edge Metadata (Phase 2)

Community membership edges (`BELONGS_TO`) carry metadata consistent with all other edges:

| Property | Value | Description |
|---|---|---|
| `source` | `"leiden"` | Detection algorithm that created the membership |
| `confidence` | `1.0` | Leiden produces hard assignments |
| `created_at` | ISO 8601 timestamp | When the community was detected |

---

## 8. Testing

### Test Suite Overview

| Test File | Tests | Type | Requires Neo4j | Requires Gemini |
|---|---|---|---|---|
| `tests/test_models.py` | 17 | Unit | No | No |
| `tests/test_graph/test_client.py` | 2 | Integration | Yes | No |
| `tests/test_graph/test_schema.py` | 4 | Integration | Yes | No |
| `tests/test_graph/test_operations.py` | 12 | Integration | Yes | No |
| `tests/test_ingestion/test_structured_parser.py` | 7 | Unit | No | No |
| `tests/test_ingestion/test_embeddings.py` | 2 | Unit (mocked) | No | No |
| `tests/test_ingestion/test_pipeline_b.py` | 2 | Integration | Yes | No (mocked) |
| `tests/test_ingestion/test_pipeline_a.py` | 46 | Unit (mocked) | No | No |
| `tests/test_ingestion/test_llm_extractor.py` | 46 | Unit (mocked) | No | No |
| `tests/test_community/test_detection.py` | 8 | Integration | Yes | No |
| `tests/test_community/test_summarizer.py` | 11 | Unit (mocked) | No | No |
| `tests/test_retrieval/test_classifier.py` | 38 | Unit | No | No |
| `tests/test_retrieval/test_reranker.py` | 38 | Unit | No | No |
| `tests/test_retrieval/test_local_search.py` | 32 | Unit (mocked) | No | No |
| `tests/test_retrieval/test_global_search.py` | 26 | Unit (mocked) | No | No |
| `tests/test_retrieval/test_hybrid_search.py` | 46 | Unit (mocked) | No | No |
| `tests/test_retrieval/test_conversation_retrieval.py` | 7 | Unit (mocked) | No | No |
| `tests/test_api.py` | 49 | Unit (mocked) | No | No |
| `tests/test_mcp_server.py` | 32 | Unit (mocked) | No | No |
| `tests/test_mcp_live.py` | 23 | Integration | Yes | No (mocked) |
| `tests/test_rest_api.py` | 23 | Unit (mocked) | No | No |
| `tests/test_integration.py` | 11 | Unit (mocked) | No | No |
| `tests/test_evaluation/test_benchmark.py` | 16 | Unit (mocked) | No | No |
| `tests/test_evaluation/test_judge.py` | 39 | Unit (mocked) | No | No |
| `tests/test_evaluation/test_reporter.py` | 43 | Unit (mocked) | No | No |
| `tests/test_maintenance/test_staleness.py` | 19 | Unit (mocked) | No | No |
| `tests/test_maintenance/test_edge_suggester.py` | 29 | Unit (mocked) | No | No |
| `tests/test_maintenance/test_feedback.py` | 23 | Unit (mocked) | No | No |
| `tests/test_maintenance/test_consolidation.py` | 20 | Unit (mocked) | No | No |
| `tests/test_maintenance/test_evolution.py` | 6 | Unit (mocked) | No | No |
| `tests/test_retrieval/test_query_expander.py` | 5 | Unit (mocked) | No | No |
| `tests/test_retrieval/test_llm_reranker.py` | 8 | Unit (mocked) | No | No |
| `tests/test_ingestion/test_session_capture.py` | 5 | Unit (mocked) | No | No |
| **Total** | **645** | | | |

### Running Tests

```bash
# All non-live tests (no Neo4j needed)
uv run pytest -m "not requires_neo4j" -v

# All tests (requires Neo4j running)
uv run pytest -v

# Live integration tests only (requires Neo4j)
uv run pytest -m requires_neo4j -v

# Unit tests only (no Neo4j needed)
uv run pytest tests/test_models.py tests/test_ingestion/ tests/test_retrieval/ -v

# Phase 1 tests only
uv run pytest tests/test_models.py tests/test_graph/ tests/test_ingestion/test_structured_parser.py tests/test_ingestion/test_embeddings.py tests/test_ingestion/test_pipeline_b.py -v

# Phase 2 retrieval tests only
uv run pytest tests/test_retrieval/ tests/test_community/ tests/test_ingestion/test_llm_extractor.py -v

# Phase 3 evaluation + Pipeline A tests only
uv run pytest tests/test_evaluation/ tests/test_ingestion/test_pipeline_a.py -v

# Phase 4 maintenance tests only
uv run pytest tests/test_maintenance/ -v

# Phase 5 interface + integration tests only
uv run pytest tests/test_mcp_server.py tests/test_integration.py -v

# Phase 6 conversation retrieval + live tests only
uv run pytest tests/test_retrieval/test_conversation_retrieval.py tests/test_mcp_live.py -v

# Phase 7 REST API tests only
uv run pytest tests/test_rest_api.py -v

# Graph integration tests only
uv run pytest tests/test_graph/ -v

# With coverage
uv run pytest -m "not requires_neo4j" --cov=agentic_memory --cov-report=term-missing
```

### Test Fixtures

**`tests/conftest.py`** provides shared fixtures and infrastructure:

| Fixture / Hook | Scope | Description |
|---|---|---|
| `neo4j_uri` | function | Returns `bolt://localhost:7687` or `AGENTIC_MEMORY_NEO4J_URI` |
| `neo4j_credentials` | function | Returns `{user, password}` from env or defaults |
| `neo4j_driver` | function | Creates async Neo4j driver, closes after test |
| `clean_db` | function | Runs `MATCH (n) DETACH DELETE n` before and after each test |
| `_neo4j_is_available()` | — | TCP socket check to `localhost:7687` (1s timeout) |
| `pytest_collection_modifyitems` | — | Auto-skips `requires_neo4j`-marked tests when Neo4j is unreachable |

**`tests/fixtures/sample_structured_doc.md`** is a minimal linking-guide-compliant document with 2 sections, used by parser and pipeline tests.

### Mocking Strategy

- **Gemini API** is always mocked in tests via `unittest.mock.patch` or `unittest.mock.MagicMock`
- Mock embeddings return `[0.1] * 3072` (fixed-length float vectors)
- **Neo4j** is NOT mocked for graph and API tests — uses a real Neo4j instance for integration verification
- **Neo4j IS mocked** for retrieval pipeline tests — `AsyncMock` instances of `GraphOperations` and `GraphClient` enable fast, isolated unit testing of the search logic
- The `clean_db` fixture ensures test isolation by wiping all data between tests
- **Gemini genai client** is mocked via `patch("agentic_memory.ingestion.llm_extractor.genai")` for LLM extractor tests and `patch("agentic_memory.community.summarizer.genai")` for summarizer tests
- **`requires_neo4j` marker**: Tests decorated with `@pytest.mark.requires_neo4j` are auto-skipped when Neo4j is unavailable. The `pytest_collection_modifyitems` hook in `conftest.py` checks TCP connectivity to `localhost:7687` at collection time
- **REST API tests** use `httpx.AsyncClient` with a mocked `MemoryGraph` — no Neo4j or Gemini needed
- **Live MCP tests** (`test_mcp_live.py`) run against real Neo4j with mocked embeddings for deterministic results

### Phase 2 Test Highlights

| Test Area | Key Tests | What's Verified |
|---|---|---|
| **LLM Extractor** | `TestParseResponse` (14 tests) | Malformed JSON, missing keys, code fences, confidence clamping |
| **LLM Extractor** | `TestMapRelation` (4 tests) | All 8 relation mappings, case insensitivity, whitespace |
| **LLM Extractor** | `TestLLMExtractor` (10 tests) | API errors, empty responses, confidence propagation, model selection |
| **LLM Extractor Caching** | `TestLLMExtractorCaching` (8 tests) | Cache creation (success, too small, API failure), cached extraction (success, empty chunk, API failure), cache deletion (success, silent failure) |
| **Community Detection** | 8 tests | Graph export, igraph construction, edge dedup, Leiden partitioning, MERGE writes |
| **Community Summarizer** | 11 tests | Member gathering, node-type-specific formatting, Gemini call, embedding storage |
| **Query Classifier** | 38 tests (parametrized) | All regex patterns, broad phrases, mixed signals, edge cases |
| **Reranker** | `TestScoringFormula` (8 tests) | Known values with exact numerical assertions |
| **Reranker** | `TestEdgeCases` (12 tests) | Missing fields, ISO string dates, naive datetimes, property passthrough |
| **Local Search** | `TestGraphExpansion` (5 tests) | Dedup starts, concurrent traversals, failure isolation |
| **Local Search** | `TestDeduplication` (3 tests) | Max vector_score, max edge_confidence, min hop_distance |
| **Global Search** | 26 tests | Community vector search, concurrent member fetch, error isolation |
| **Hybrid Search** | `TestRRF` (10 tests) | Exact RRF formula verification, multi-list fusion, k parameter |
| **Hybrid Search** | `TestAssembleContext` (4 tests) | Token budget enforcement, summary inclusion, truncation |
| **API Query** | 15 tests | Mode routing, classifier integration, serialization, invalid mode error |

---

## 9. Development Roadmap

### Current Status: Phase 9 Complete

| Phase | Status | Description |
|---|---|---|
| **Phase 1: Foundation** | Complete | Schema, parser, embeddings, Pipeline B, API |
| **Phase 2: Full Retrieval** | Complete | LLM extraction, community detection, tri-mode retrieval |
| **Phase 3: MS-GraphRAG + Evaluation** | Complete | Pipeline A, evaluation harness, A/B comparison |
| **Phase 4: Maintenance Agent** | Complete | Staleness detection, edge suggestion, feedback learning, consolidation |
| **Phase 5: Interface Expansion** | Complete | MCP server, conversation ingestion, integration test |
| **Phase 6: Core Retrieval + Live Tests** | Complete | Conversation vector indexes, `requires_neo4j` marker, live MCP integration tests |
| **Phase 7: REST API + Web Dashboard** | Complete | FastAPI REST API (11 endpoints), Next.js React dashboard |
| **Phase 8: Obsidian Plugin** | Complete | Plugin scaffold, query modal, ingest command, status sidebar |
| **Phase 9: Advanced Features** | Complete | Bi-temporal edges, query expansion, memory evolution, auto-capture, LLM re-ranking |

### Phase 2 Tasks (Completed)

- Task 11: LLM Entity Extractor (Gemini 3.1 Flash Lite) — 232 lines, 46 tests (includes explicit context caching)
- Task 12: Community Detection (Leiden algorithm) — 156 lines, 8 tests
- Task 13: Community Summarizer (Gemini 3.1 Pro) — 168 lines, 11 tests
- Task 14: Query Classifier (LOCAL / GLOBAL / HYBRID) — 154 lines, 38 tests
- Task 15: Graph Reranker (6-signal weighted scoring) — 237 lines, 35 tests
- Task 16: Local Search (multi-index vector + graph expansion) — 257 lines, 26 tests
- Task 17: Global Search (community summaries) — 222 lines, 26 tests
- Task 18: Hybrid Search (Reciprocal Rank Fusion) — 316 lines, 43 tests
- Task 19: Wire retrieval into MemoryGraph API — 190 lines, 17 tests

### Phase 3 Tasks (Completed)

- Task 20: Pipeline A — LLM-Only (MS-GraphRAG) ingestion — 275 lines, 43 tests (includes cache-aware multi-chunk extraction)
- Task 21: Evaluation Benchmark + LLM Judge — 425 lines, 55 tests
- Task 22: Evaluation Reporter — 569 lines, 43 tests

### Phase 4 Tasks (Completed)

- Task 23: Staleness Detector — 159 lines, 17 tests
- Task 24: Edge Suggester — 295 lines, 29 tests (includes explicit context caching for batch assessment)
- Task 25: Feedback Recording + Rejection Filter — 116 lines, 23 tests
- Task 26: Consolidation Engine — 283 lines, 20 tests
- Task 27: Wire maintenance into MemoryGraph API — 341 lines total, 31 tests (14 new)

### Phase 5 Tasks (Completed)

- Task 28: MCP Server — Core Tools — 6 tools wrapping MemoryGraph API, 18 tests
- Task 29: MCP Server — Resources — 3 resources (graph/stats, communities, nodes), 12 tests
- Task 30: Conversation Ingestion — `ingest_conversation()` with 4 edge types, input validation, 15 tests
- Task 31: Integration Test — End-to-end workflow test exercising all API methods, 11 tests

### Phase 6 Tasks (Completed)

- Task 32: ConversationTurn + Conversation vector indexes — 2 new cosine vector indexes in schema
- Task 33: Add `conversation_turn_embedding` to local search `DEFAULT_INDEXES` — 5 indexes total
- Task 34: Unit tests for conversation-based retrieval — 7 mock-based tests
- Task 35: Add `requires_neo4j` pytest skip marker — auto-skip via `pytest_collection_modifyitems`
- Task 36: Apply `requires_neo4j` to existing live-DB tests — 3 test files decorated
- Task 37: Live MCP server integration tests (tools) — 15 tests against real Neo4j
- Task 38: Live MCP server integration tests (resources) — 5 resource tests
- Task 39: Live conversation retrieval end-to-end test — 3 E2E chain tests

### Phase 7 Tasks (Completed)

- Task 40: FastAPI app factory + `GET /health` — lifespan, CORS, health check
- Task 41: `GET /status` endpoint — Pydantic `GraphStatusResponse`
- Task 42: `POST /query` endpoint — 3 modes + auto-classification
- Task 43: `POST /ingest` + `POST /remember` endpoints — document and memory ingestion
- Task 44: `POST /conversation` endpoint — full conversation ingestion
- Task 45: `GET /suggestions` + `POST /feedback` endpoints — edge suggestions and feedback
- Task 46: `GET /nodes/{node_id}` + `GET /communities/{community_id}` — detail views with 404 handling
- Task 47: REST API error handling — global exception handler
- Task 48: Frontend scaffolding — Next.js 14+ app-router, TypeScript, Tailwind, typed API client
- Task 49: Graph status dashboard page — node/edge counts, breakdown tables, auto-refresh
- Task 50: Query interface page — text input, mode selector, scored results
- Task 51: Suggestion review page — accept/reject with feedback
- Task 52: Node + community detail pages — properties, relationships, clickable links

### Phase 8 Tasks (Completed)

- Task 53: Plugin scaffolding + settings — manifest, esbuild config, `AgenticMemorySettingTab`
- Task 54: API client module — Obsidian `requestUrl`-based typed client
- Task 55: Query from command palette — `QueryModal` with mode dropdown and results display
- Task 56: Ingest current note command — sends active file path to REST API
- Task 57: Graph status sidebar view — `StatusView` ItemView with refresh, connection indicator
- Task 58: Build + distribution setup — esbuild bundles to `main.js` + `manifest.json` + `styles.css`

### Phase 9 Tasks (Completed)

**Feature 1: Bi-Temporal Edges** (inspired by Zep/Graphiti)
- Task 62: Add `valid_from`/`valid_until` to GraphEdge model — 4 tests
- Task 63: Add `invalidate_edge()`/`invalidate_edges_for_node()` to GraphOperations — 4 tests
- Task 64: Add temporal filtering to `traverse()` with `as_of` parameter — 3 tests
- Task 65: Integrate edge invalidation into StalenessDetector — 2 tests
- Task 66: Add `temporal_validity` signal to reranker (weight 0.05) — 3 tests

**Feature 2: Query Expansion** (inspired by QMD)
- Task 67: Create `QueryExpander` class — 5 tests
- Task 68: Add `search_expanded()` to LocalSearch — 3 tests
- Task 69: Add query expansion config settings
- Task 70: Integrate query expansion into HybridSearch — 3 tests

**Feature 3: Memory Evolution** (inspired by A-MEM)
- Task 71: Create `EvolutionEngine` class — 6 tests
- Task 72: Add evolution config settings
- Task 73: Integrate evolution into PipelineA — 3 tests
- Task 74: Integrate evolution into `MemoryGraph.remember()` — 2 tests

**Feature 4: Auto-Capture Hooks** (inspired by claude-mem)
- Task 75: Create `SessionCapture` class — 5 tests
- Task 76: Add auto-capture config settings
- Task 77: Add `ingest_session()` to MemoryGraph API — 2 tests
- Task 78: Add MCP tool `memory_ingest_session` — 2 tests
- Task 79: Add REST endpoint `POST /session` — 2 tests

**Feature 5: LLM Re-ranking** (inspired by QMD)
- Task 80: Create `LLMReranker` class with `should_rerank()`, `apply_llm_scores()` — 8 tests
- Task 81: Add LLM re-ranking config settings
- Task 82: Integrate LLM re-ranking into LocalSearch — 3 tests

### Phase 3 Test Highlights

| Test Area | Key Tests | What's Verified |
|---|---|---|
| **Pipeline A Chunking** | `TestChunkText` (9 tests) | Fixed-size overlap, zero overlap, exact boundaries, overlap >= chunk_size raises ValueError |
| **Entity Resolution** | `TestResolveEntities` (9 tests) | Case-insensitive dedup, description merge, max confidence, first-seen type, pipeline_a tagging |
| **Pipeline A Integration** | `TestPipelineA` (25 tests) | Full 7-step pipeline, single-pass upsert, edge remapping, missing entity edge skip, empty input, cache-aware multi-chunk extraction, single-chunk cache skip, cache failure fallback |
| **Benchmark Runner** | 16 tests | Query execution via MemoryGraph, latency measurement, error handling, custom query lists |
| **LLM Judge** | `TestParseScore` (9 tests) | Two-pass regex: labeled → standalone → default, edge cases (ranges, multi-digit) |
| **LLM Judge** | `TestLLMJudge` (9 tests) | Gemini API call, error recovery, context assembly, benchmark result judging |
| **Reporter** | `TestComputeStats` (6 tests) | Mean/median/std/min/max, empty input, single value, identical values |
| **Reporter** | `TestWilcoxon` (6 tests) | Small sample guard, identical scores, scipy fallback, mismatched lengths |
| **Reporter** | `TestGenerateReport` (18 tests) | Full report rendering, per-query tables, aggregate stats, significance, recommendation |

### Phase 4 Test Highlights

| Test Area | Key Tests | What's Verified |
|---|---|---|
| **Staleness Detector** | `TestScan` (10 tests) | File existence checks, regex relocation, stale tagging, idempotent already-stale, skip directories |
| **Staleness Detector** | `TestSymbolFinding` (4 tests) | Regex patterns for def/class/method, whitespace handling, .py-only scanning |
| **Edge Suggester** | `TestSuggest` (12 tests) | Lonely node discovery, vector similarity, LLM assessment, self-loop prevention, confidence filtering |
| **Edge Suggester** | `TestLLMParsing` (8 tests) | JSON response parsing, missing fields, malformed responses, graceful error handling |
| **Edge Suggester Caching** | `TestCaching` (4 tests) | Cache creation for multiple lonely nodes, single-node cache skip, cache failure fallback, cached_content config verification |
| **Feedback** | `TestFeedbackRecorder` (10 tests) | Accept/reject recording, composite target_id, Cypher MERGE, reason propagation |
| **Feedback** | `TestRejectionFilter` (13 tests) | Bidirectional pair checking, fail-open before load(), malformed target_id handling |
| **Consolidation** | `TestMergeDuplicates` (8 tests) | Vector search, union-find clustering, primary selection, edge transfer, self-loop prevention |
| **Consolidation** | `TestOrphanPruning` (4 tests) | Age threshold, zero-edge detection, count reporting |
| **API Maintenance** | 14 tests | run_maintenance() flag routing, ValueError on missing project_root, suggestion serialization, feedback recording |

### Phase 5 Test Highlights

| Test Area | Key Tests | What's Verified |
|---|---|---|
| **MCP Tools** | 18 tests (3 per tool) | Happy path, parameter variations, error handling for all 6 tools |
| **MCP Resources** | 12 tests | Graph stats aggregation, community member lookup, node relationships, embedding sanitization, 404 handling |
| **Conversation Ingestion** | 15 tests | Node creation, PART_OF/NEXT/PRODUCED/DISCUSSED edges, embedding generation, input validation, edge cases |
| **Integration Test** | 11 tests | Full sequential workflow: ingest → query (3 modes) → remember → conversation → status → feedback → suggestions → maintenance |

### Phase 6 Test Highlights

| Test Area | Key Tests | What's Verified |
|---|---|---|
| **Schema Indexes** | 1 test | ConversationTurn + Conversation vector indexes created in schema |
| **Conversation Retrieval** | 7 tests | ConversationTurn appears in search results, graph expansion finds parent Conversation, PRODUCED nodes reachable, mixed node type dedup |
| **Live MCP Tools** | 15 tests | `graph_status` on empty DB, `remember`+`query` round-trip, `ingest` document, `feedback` recording, `ingest_conversation`+query |
| **Live MCP Resources** | 5 tests | `resource_graph_stats`, `resource_node_details`, `resource_community_details` against real Neo4j data |
| **Live Conversation E2E** | 3 tests | Full chain: ingest conversation → vector search returns ConversationTurn → graph traversal reaches linked knowledge nodes, PART_OF/NEXT/DISCUSSED edges verified |

### Phase 7 Test Highlights

| Test Area | Key Tests | What's Verified |
|---|---|---|
| **REST API Health** | 1 test | `GET /health` returns `{"status": "ok"}` |
| **REST API Status** | 1 test | `GET /status` delegates to `graph_status()` |
| **REST API Query** | 4 tests | All 3 modes (local/global/hybrid) + auto-classification |
| **REST API Ingest** | 2 tests | `POST /ingest` filepath, `POST /remember` content+metadata |
| **REST API Conversation** | 1 test | `POST /conversation` full parameter forwarding |
| **REST API Suggestions** | 2 tests | `GET /suggestions` with query params, `POST /feedback` recording |
| **REST API Detail Views** | 4 tests | Node details (with 404 + embedding sanitization), community details (with 404) |
| **REST API Errors** | 1 test | Global exception handler returns 500 with detail message |
| **Frontend Build** | Manual | `npm run build` produces 7 routes (dashboard, query, suggestions, node detail, community detail) |

### Phase 8 Test Highlights

| Test Area | Key Tests | What's Verified |
|---|---|---|
| **Obsidian Plugin Build** | Manual | `npm run build` produces `main.js` (~12KB), esbuild bundles all modules |
| **Plugin Architecture** | Manual | 4 commands registered, ribbon icon, settings tab, status view |

### Known Limitations

- **Edge confidence approximation**: `LocalSearch._expand_graph()` assigns `min_confidence` as the `edge_confidence` for traversal neighbours because `GraphOperations.traverse()` does not return per-edge confidence. This makes the reranker's edge confidence signal a constant for graph-expanded nodes. A future improvement would expose actual path confidence from the traversal query.
- **LLM classifier fallback**: The query classifier uses heuristics only. An LLM fallback for ambiguous queries is intentionally deferred until real-world query patterns reveal specific gaps in the heuristics.
- **Single-level communities**: Community detection currently runs at a single level (default 0). Hierarchical multi-level detection is supported by the `level` parameter but not yet exercised by the summarizer or retrieval pipeline.
- **Synchronous LLM judge**: `LLMJudge.judge()` calls Gemini synchronously, blocking the event loop. For batch evaluation workflows, consider running in a thread pool via `asyncio.to_thread()`.
- **Token cost tracking**: The evaluation reporter compares latency but does not yet track LLM token costs per pipeline (API call tracking deferred).
- **Synchronous LLM edge assessment**: `EdgeSuggester` calls Gemini synchronously for each candidate pair. Explicit context caching mitigates the token cost for batches with 2+ lonely nodes, but for very large graphs, consider `asyncio.to_thread()` for non-blocking execution.
- **Community rebuild stub**: `ConsolidationEngine._rebuild_communities()` is a no-op that returns `True`. Actual Leiden re-detection is triggered externally via the community module.
- **O(N^2) duplicate detection**: `ConsolidationEngine._merge_duplicates()` performs a vector search per entity node. For very large graphs, consider a batch vector similarity index query.
- **Frontend tests**: The Next.js frontend and Obsidian plugin have build verification only — no automated unit or integration tests yet.
- **REST API authentication**: The REST API has no authentication or rate limiting — intended for local development use.

Full 58-task implementation plan: `docs/plans/2026-03-07-graphrag-agentic-memory-implementation.md`

Full system design: `docs/plans/2026-03-07-graphrag-agentic-memory-design.md`
