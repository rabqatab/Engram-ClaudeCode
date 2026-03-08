# Agentic Memory Systems — Landscape Analysis

A survey of existing agentic memory systems, MCP servers, and plugins as of March 2026, with comparison to our project.

---

## 1. Landscape Overview

The agentic memory space has exploded since late 2024. Systems fall into three broad categories:

| Category | Focus | Examples |
|---|---|---|
| **Full-stack memory platforms** | End-to-end memory for AI agents with APIs, SDKs, and managed infrastructure | Mem0, Zep/Graphiti, Cognee, MemOS |
| **MCP memory servers** | Lightweight persistent memory exposed via Model Context Protocol | Anthropic Knowledge Graph Memory, mcp-memory-service, A-MEM, OpenMemory, Redis Agent Memory Server |
| **Local search engines** | On-device hybrid retrieval for personal knowledge bases | QMD |
| **Claude Code plugins** | Session-aware memory for Claude Code specifically | claude-mem, memsearch, memory-mcp, Basic Memory |

---

## 2. Full-Stack Memory Platforms

### 2.1 Mem0

**Source:** [mem0ai/mem0](https://github.com/mem0ai/mem0) | [Research paper](https://arxiv.org/abs/2504.19413) | [Graph Memory docs](https://docs.mem0.ai/open-source/features/graph-memory)

**Architecture:** Hybrid vector + optional graph memory. Memories are directed labeled graphs `G=(V,E,L)`. Two-stage LLM pipeline: entity extractor identifies nodes, relationship generator creates edges. Vector and graph operations run in parallel via `ThreadPoolExecutor`.

**Storage:** Qdrant (vector), Neo4j (optional graph). Also supports Postgres, ChromaDB, and other vector backends.

**Key differentiators:**
- Production-grade: 26% improvement over OpenAI on LLM-as-a-Judge metric, 91% lower p95 latency
- Conflict detection and resolution when integrating new information
- Memory categories (user_preferences, implementation, troubleshooting, etc.)
- Cross-client: Cursor, VS Code, Claude, Windsurf share the same memory store via OpenMemory MCP
- Managed cloud offering alongside open-source

**Limitations:** Graph memory is optional overlay, not the primary retrieval path. No community detection. No document-level ingestion pipeline.

---

### 2.2 Zep / Graphiti

**Source:** [getzep/graphiti](https://github.com/getzep/graphiti) | [Paper](https://arxiv.org/abs/2501.13956) | [Blog](https://blog.getzep.com/)

**Architecture:** Temporal knowledge graph with three hierarchical tiers: episode subgraph (raw interactions), semantic entity subgraph (extracted entities/relations), and community subgraph (clustered summaries). Built on Neo4j.

**Key differentiators:**
- **Bi-temporal modeling**: every edge has `(t_valid, t_invalid)` tracking when something was true vs. when it was ingested — enables historical queries like "what did the user prefer last month?"
- Real-time incremental updates without full graph recomputation
- Outperforms MemGPT on Deep Memory Retrieval benchmark (94.8% vs 93.4%)
- 90% faster response times than MemGPT
- Handles both unstructured conversation data and structured business data

**Limitations:** Complex to self-host. Primarily conversation-oriented, not document-ingestion-oriented. Commercial platform with limited open-source scope.

---

### 2.3 Cognee

**Source:** [topoteretes/cognee](https://github.com/topoteretes/cognee) | [Architecture blog](https://www.cognee.ai/blog/fundamentals/how-cognee-builds-ai-memory)

**Architecture:** Dual-layer memory — session memory (short-term working memory with embeddings + graph fragments) and permanent memory (long-term knowledge with continuous cross-connections). Every graph node has a corresponding embedding, allowing seamless switching between semantic similarity and relational traversal.

**Key differentiators:**
- Two-stream retrieval: vector search (broad, context-rich) + graph search (precise, structured) run simultaneously and merge
- LangGraph integration for agent frameworks
- Self-improving: memory quality improves over time through refinement
- Triplet extraction (subject-relation-object) stored in knowledge graph
- 6-line setup: `cognee.add()` → `cognee.cognify()` → `cognee.search()`

**Limitations:** Early-stage with rapidly changing API. Less mature evaluation benchmarks than Mem0/Zep.

---

### 2.4 MemOS

**Source:** [MemTensor/MemOS](https://github.com/MemTensor/MemOS) | [Paper (EMNLP 2025)](https://arxiv.org/abs/2505.22101)

**Architecture:** Memory operating system treating memory as a first-class OS primitive. Three memory types: parametric (model weights), activation (KV cache), and plaintext (external knowledge). Multi-modal: text, images, tool traces, personas.

**Key differentiators:**
- 159% improvement in temporal reasoning on LoCoMo benchmark
- 60.95% reduction in token overhead
- Memory organized as composable "cubes" with isolation and controlled sharing
- Tool memory for agent planning — agents remember which tools worked for which tasks
- Enterprise features: Redis Streams scheduling, multi-tenant isolation

**Limitations:** Research-oriented, complex deployment. Heavyweight for simple use cases.

---

## 3. MCP Memory Servers

### 3.1 Anthropic Knowledge Graph Memory (Official Reference)

**Source:** [modelcontextprotocol/servers/memory](https://github.com/modelcontextprotocol/servers/tree/main/src/memory) | [PulseMCP](https://www.pulsemcp.com/servers/modelcontextprotocol-knowledge-graph-memory)

**Architecture:** Simple local knowledge graph stored as a JSON file. Three primitives: entities (named nodes with type), relations (directed, active-voice), observations (string facts attached to entities).

**Tools:** `create_entities`, `create_relations`, `add_observations`, `delete_entities`, `delete_observations`, `delete_relations`, `read_graph`, `search_nodes`, `open_nodes`

**Key differentiators:**
- Official Anthropic reference implementation — minimal, clean, well-documented
- Zero dependencies beyond Node.js
- MIT licensed

**Limitations:** No vector search. No embeddings. No LLM extraction. No community detection. JSON file storage doesn't scale. Essentially a demo showing the concept.

---

### 3.2 mcp-memory-service

**Source:** [doobidoo/mcp-memory-service](https://github.com/doobidoo/mcp-memory-service)

**Architecture:** REST API + knowledge graph + autonomous consolidation. D3.js interactive visualization. Relationship inference engine with multi-factor analysis and confidence scoring.

**Key differentiators:**
- 5ms retrieval latency
- Relationship inference engine that intelligently types associations
- Knowledge graph dashboard with D3.js force-directed visualization
- Multi-agent support (LangGraph, CrewAI, AutoGen)
- CLAUDE.md memory pattern integration
- Natural memory triggers (v7.1.0)
- 7-language support for visualization

**Limitations:** Complex setup. Consolidation engine has had stability issues (exponential metadata nesting bugs fixed in v10.22.0). Not GraphRAG-based.

---

### 3.3 A-MEM (Agentic Memory)

**Source:** [agiresearch/A-mem](https://github.com/agiresearch/A-mem) | [Paper](https://arxiv.org/abs/2502.12110) | [MCP Server](https://github.com/tobs-code/a-mem-mcp-server)

**Architecture:** Zettelkasten-inspired autonomous memory. Three modules: Note Construction (raw content + timestamps + keywords + tags + context + embeddings), Link Generation (embedding-space nearest neighbors + LLM-decided links), Memory Evolution (revisit and update neighbor contexts when new memories form).

**Storage:** Dual: ChromaDB (vector similarity) + NetworkX DiGraph (explicit typed relationships).

**Key differentiators:**
- **Autonomous memory evolution**: memories actively update their own contextual descriptions and connections as new information arrives — no manual curation
- Zettelkasten-inspired — each memory is a self-contained "note" that links to related notes
- File import with automatic chunking
- Superior performance across 6 foundation models vs. baselines on long-term conversational tasks
- Academic paper backing (AAAI workshop)

**Limitations:** NetworkX graph is in-memory (no persistence beyond serialization). ChromaDB is lightweight but not enterprise-grade. No community detection or global search.

---

### 3.4 OpenMemory (Mem0)

**Source:** [mem0.ai/openmemory](https://mem0.ai/openmemory) | [GitHub](https://github.com/mem0ai/mem0-mcp)

**Architecture:** Dockerized stack: FastAPI + Postgres (relational metadata) + Qdrant (vector search). All local, no cloud sync.

**Key differentiators:**
- Cross-client memory: store in Cursor, retrieve in Claude or Windsurf
- Memory categories with project-scoped retrieval
- Full audit trail via `MemoryAccessLog` tables
- Security: SQLAlchemy parameter binding, no injection attacks
- Works with any MCP-compatible client

**Limitations:** Requires Docker. No graph-based retrieval. No community detection or graph traversal.

---

### 3.5 Redis Agent Memory Server

**Source:** [redis/agent-memory-server](https://github.com/redis/agent-memory-server) | [Docs](https://redis.github.io/agent-memory-server/)

**Architecture:** Two-tier: working memory (session-level conversation state) + long-term memory (persistent, searchable knowledge). Redis for both tiers. LiteLLM for multi-provider LLM support.

**Key differentiators:**
- Auto-extraction of topics and entities from conversations
- Semantic deduplication (content hashing + similarity checks)
- Automatic conversation summarization to stay within token limits
- Metadata-filtered semantic search (user, session, topics, time ranges)
- Battle-tested infrastructure (Redis)
- Multi-provider LLM support (OpenAI, Anthropic, Bedrock, Ollama, Azure, Gemini)

**Limitations:** No knowledge graph. No graph traversal. Redis-only (no Neo4j option). No document ingestion pipeline.

---

## 4. Local Search Engines

### 4.1 QMD

**Source:** [tobi/qmd](https://github.com/tobi/qmd) | [lazyqmd TUI](https://alexanderzeitler.com/articles/introducing-lazyqmd-a-tui-for-qmd/)

**Architecture:** Fully on-device hybrid retrieval engine combining three search techniques merged via Reciprocal Rank Fusion (RRF):

1. **BM25 full-text search** — SQLite FTS5 keyword matching
2. **Vector semantic search** — local embeddings via GGUF models
3. **LLM re-ranking** — fine-tuned reranker with confidence logprobs

Three GGUF models run locally via `node-llama-cpp`:
- `embedding-gemma-300M` (~300MB) — vector embeddings, swappable for multilingual (e.g., Qwen3)
- `qwen3-reranker-0.6b` (~640MB) — re-ranking with confidence logprobs
- `qmd-query-expansion-1.7B` (~1.1GB) — fine-tuned query variation generation

**Storage:** SQLite (single-file, no server). Documents chunked at 900 tokens with 15% overlap. Config/indexes in platform-specific locations, models cached to `~/.cache/qmd/models/`.

**Search modes:**
- `search` — fast BM25 keyword-only
- `vsearch` — semantic vector similarity
- `query` — full hybrid pipeline with query expansion and reranking

**Key differentiators:**
- **Completely local** — no cloud APIs, no external dependencies, everything runs on-device (~2GB disk for models)
- **Position-aware RRF blending** — top-ranked retrieval results get 75% weight (ranks 1-3) over reranker scores, preventing reranker noise from burying confident matches
- **Query expansion** — fine-tuned 1.7B model generates query variations to surface less obvious matches
- **Hierarchical context** — collections have context metadata that helps the search understand document relationships
- **MCP integration** — 6 MCP tools (`search`, `vector_search`, `deep_search`, `get`, `multi_get`, `status`) for Claude Desktop; optional HTTP daemon mode
- **Agent-friendly output** — CLI, JSON, CSV, Markdown, XML formats for easy integration into agentic workflows
- **Single binary** — `npm install -g @tobilu/qmd`, no server setup

**Limitations:** Read-only retrieval — no memory creation, no graph construction, no relationship tracking. No knowledge graph or entity extraction. No conversation memory or session continuity. Designed for searching existing documents, not building a growing memory system. Node.js ≥22 required. macOS-centric (Homebrew SQLite needed for extension support).

---

## 5. Claude Code Plugins

### 5.1 claude-mem

**Source:** [thedotmack/claude-mem](https://github.com/thedotmack/claude-mem)

**Architecture:** Hooks-based lifecycle capture. Summarizes sessions, indexes them, injects relevant context on next session start. Uses Claude Agent SDK for compression.

**Key differentiators:**
- **Automatic**: no manual "remember this" — captures everything
- Endless Mode (beta): compresses tool outputs to ~500 tokens each, extending session length dramatically
- Smart Explore: structural code search at 6-12x lower token cost
- 4 MCP tools with 3-layer workflow (search → timeline → get_observations)

**Limitations:** Claude Code-specific. Compression is lossy. No structured graph or retrieval pipeline.

---

### 5.2 memsearch (Zilliz/Milvus)

**Source:** [zilliztech/memsearch](https://github.com/zilliztech/memsearch) | [Blog](https://milvus.io/blog/adding-persistent-memory-to-claude-code-with-the-lightweight-memsearch-plugin.md)

**Architecture:** Markdown-first memory. One file per day with session summaries. Milvus vector index as a cache over markdown files (rebuildable from source).

**Key differentiators:**
- **Fully automatic recall**: every prompt triggers semantic search, top-3 memories injected
- Human-readable: all memory is plain Markdown in `.memsearch/memory/`
- Decoupled architecture: plugin handles lifecycle, CLI handles storage/retrieval
- Extracted from OpenClaw's production memory system
- Works with any agent framework

**Limitations:** No graph structure. Flat memory (no relationships between memories). Milvus dependency.

---

### 5.3 Basic Memory

**Source:** [basicmachines-co/basic-memory](https://github.com/basicmachines-co/basic-memory) | [Docs](https://docs.basicmemory.com/)

**Architecture:** Markdown files as the source of truth. Semantic patterns in markdown (observations, categories, relations) form a traversable knowledge graph. MCP tools for reading/writing. Obsidian integration for visualization.

**Key differentiators:**
- **Obsidian-native**: memories are markdown files that work directly with Obsidian's graph view
- `memory://` URL scheme for cross-referencing between notes
- No opaque database — everything is human-readable, git-trackable
- Used by OpenClaw

**Limitations:** No vector search. No embeddings. Graph is implicit (file links), not a real graph database. No LLM extraction or community detection.

---

## 6. Comparative Matrix

| Feature | **Our Project** | Mem0 | Zep/Graphiti | Cognee | A-MEM | QMD | Anthropic KG | mcp-memory-service | Redis AMS |
|---|---|---|---|---|---|---|---|---|---|
| **Graph DB** | Neo4j | Neo4j (optional) | Neo4j | Multiple | NetworkX | None | JSON file | Custom | Redis |
| **Vector search** | Yes (7 indexes) | Yes | Yes | Yes | ChromaDB | Yes (local GGUF) | No | Yes | Yes |
| **Community detection** | Leiden | No | Yes (hierarchy) | No | No | No | No | No | No |
| **Document ingestion** | Yes (dual pipeline) | No | No | Yes | File chunking | Yes (chunking) | No | No | No |
| **Conversation memory** | Yes | Yes | Yes | Yes | Yes | No | No | Yes | Yes |
| **Temporal tracking** | **Bi-temporal** | No | **Bi-temporal** | No | Timestamps | No | No | No | No |
| **LLM extraction** | Yes (Gemini) | Yes | Yes | Yes (triplets) | Yes | No | No | Yes (inference) | Yes (topics/entities) |
| **Autonomous evolution** | **Maintenance + evolution** | Conflict resolution | Incremental update | Self-improving | **Full evolution** | No | No | Consolidation | Dedup |
| **Retrieval modes** | 3 (local/global/hybrid) | Vector + graph | Graph + vector | Dual-stream | Vector + graph | 3 (BM25/vector/hybrid) | Full graph scan | Vector | Vector + metadata |
| **Query expansion** | **Yes (LLM)** | No | No | No | No | **Yes (fine-tuned)** | No | No | No |
| **LLM re-ranking** | **Yes (LLM)** | No | No | No | No | **Yes (logprobs)** | No | No | No |
| **Fully local** | No (Gemini API) | No (cloud) | No (cloud) | No (LLM API) | No (LLM API) | **Yes** | Yes | Yes | Yes |
| **MCP support** | Yes | Yes (OpenMemory) | No | Yes | Yes | Yes (6 tools) | Yes | Yes | Yes |
| **REST API** | Yes (FastAPI) | Yes | Yes | Yes | No | HTTP daemon | No | Yes | Yes |
| **Web UI** | Yes (Next.js) | Yes (OpenMemory) | Yes (Zep Cloud) | No | No | No | No | Yes (D3.js) | No |
| **Obsidian plugin** | Yes | No | No | No | No | No | No | No | No |
| **Self-hosted** | Yes | Yes + Cloud | Partial | Yes | Yes | Yes (single binary) | Yes | Yes | Yes |
| **Academic backing** | No | Yes (arXiv) | Yes (arXiv) | No | Yes (AAAI) | No | No | No | No |

---

## 7. Positioning Analysis

### What makes our project unique

1. **Dual-pipeline ingestion (Pipeline A + B)** — no other system offers both structure-first deterministic parsing AND LLM-only MS-GraphRAG extraction with A/B evaluation
2. **Tri-mode retrieval with query classification** — automatic routing between local, global, and hybrid search is rare; most systems offer only vector search
3. **Leiden community detection + summarization** — only Zep/Graphiti has comparable hierarchical community structure
4. **Maintenance agent with feedback loop** — staleness detection, edge suggestion, feedback learning, consolidation, and memory evolution as an integrated subsystem
5. **7 vector indexes across all node types** — granular per-type indexing (DocChunk, Entity, Memory, CodeSymbol, ConversationTurn) rather than a single embedding space
6. **Obsidian plugin** — no other GraphRAG memory system has native Obsidian integration
7. **Full evaluation harness** — built-in A/B benchmarking with LLM judge and statistical reporting
8. **Bi-temporal edges + temporal traversal** — time-validity tracking on par with Zep/Graphiti, with auto-invalidation on staleness
9. **Query expansion + LLM re-ranking** — dual retrieval enhancement on par with QMD, using Gemini instead of local models

### Where competitors are ahead

| Area | Leader | Gap |
|---|---|---|
| **Cross-client sharing** | Mem0/OpenMemory | We're single-instance, no multi-client memory sharing |
| **Production scale** | Mem0 (benchmarked), Zep (benchmarked) | We lack published benchmarks against external datasets |
| **Multi-modal memory** | MemOS | We're text-only |
| **Fully local operation** | QMD (zero cloud APIs) | We require Gemini API for embeddings and LLM calls |

### Gaps closed in Phase 9

| Area | Previously | Now |
|---|---|---|
| **Temporal reasoning** | No time-validity tracking | Bi-temporal edges with `valid_from`/`valid_until`, temporal `traverse()`, auto-invalidation |
| **Autonomous memory evolution** | Memories didn't self-update | `EvolutionEngine` enriches neighbors on new knowledge arrival |
| **Session continuity** | No auto-capture | `SessionCapture` ingests session transcripts via API, MCP, and REST |
| **Query expansion** | Literal query only | `QueryExpander` generates LLM variations, merged via RRF |
| **LLM re-ranking** | Heuristic signals only | Optional `LLMReranker` blends LLM relevance scores into composite scoring |

### Potential directions

1. ~~**Bi-temporal edges** (inspired by Zep)~~ — **Done (Phase 9)**: `valid_from`/`valid_until` on edges, temporal `traverse()`, auto-invalidation
2. ~~**Memory evolution** (inspired by A-MEM)~~ — **Done (Phase 9)**: `EvolutionEngine` enriches neighbors on new knowledge
3. **Cross-client MCP** (inspired by OpenMemory) — share memory across Claude Code, Cursor, etc.
4. ~~**Auto-capture hooks** (inspired by claude-mem)~~ — **Done (Phase 9)**: `SessionCapture` + MCP tool + REST endpoint
5. **External benchmarks** — evaluate against LoCoMo, DMR, or LLM-as-a-Judge benchmarks for credibility
6. ~~**Query expansion** (inspired by QMD)~~ — **Done (Phase 9)**: `QueryExpander` with RRF merging
7. ~~**LLM re-ranking** (inspired by QMD)~~ — **Done (Phase 9)**: `LLMReranker` with spread-gated activation

---

## Sources

### Full-Stack Platforms
- [Mem0 — Graph Memory for AI Agents](https://mem0.ai/blog/graph-memory-solutions-ai-agents)
- [Mem0 — Research Paper (arXiv)](https://arxiv.org/abs/2504.19413)
- [Mem0 — Graph Memory Docs](https://docs.mem0.ai/open-source/features/graph-memory)
- [Zep — Temporal Knowledge Graph Architecture (arXiv)](https://arxiv.org/abs/2501.13956)
- [Graphiti — Knowledge Graph Memory for an Agentic World](https://neo4j.com/blog/developer/graphiti-knowledge-graph-memory/)
- [Cognee — AI Memory Architecture](https://www.cognee.ai/blog/fundamentals/how-cognee-builds-ai-memory)
- [Cognee — GraphRAG](https://www.cognee.ai/blog/deep-dives/cognee-graphrag-supercharging-search-with-knowledge-graphs-and-vector-magic)
- [Cognee — GitHub](https://github.com/topoteretes/cognee)
- [MemOS — Paper (EMNLP 2025)](https://arxiv.org/abs/2505.22101)
- [MemOS — GitHub](https://github.com/MemTensor/MemOS)

### MCP Memory Servers
- [Anthropic Knowledge Graph Memory Server](https://github.com/modelcontextprotocol/servers/tree/main/src/memory)
- [mcp-memory-service](https://github.com/doobidoo/mcp-memory-service)
- [A-MEM — Paper (arXiv)](https://arxiv.org/abs/2502.12110)
- [A-MEM — MCP Server](https://github.com/tobs-code/a-mem-mcp-server)
- [A-MEM — GitHub](https://github.com/agiresearch/A-mem)
- [OpenMemory — Mem0](https://mem0.ai/openmemory)
- [Redis Agent Memory Server](https://github.com/redis/agent-memory-server)

### Local Search Engines
- [QMD — GitHub](https://github.com/tobi/qmd)
- [lazyqmd TUI](https://alexanderzeitler.com/articles/introducing-lazyqmd-a-tui-for-qmd/)

### Claude Code Plugins
- [claude-mem](https://github.com/thedotmack/claude-mem)
- [memsearch (Zilliz)](https://github.com/zilliztech/memsearch)
- [memsearch — Milvus Blog](https://milvus.io/blog/adding-persistent-memory-to-claude-code-with-the-lightweight-memsearch-plugin.md)
- [Basic Memory](https://github.com/basicmachines-co/basic-memory)
- [Basic Memory — Obsidian Integration](https://docs.basicmemory.com/integrations/obsidian/)
- [memory-mcp (yuvalsuede)](https://github.com/yuvalsuede/memory-mcp)
- [MCP Memory Keeper](https://github.com/mkreyman/mcp-memory-keeper)

### General References
- [IBM — What Is AI Agent Memory?](https://www.ibm.com/think/topics/ai-agent-memory)
- [Microsoft — Memory for AI Agents](https://microsoft.github.io/ai-agents-for-beginners/13-agent-memory/)
- [Arize — AI Memory Layer: Top Platforms](https://arize.com/ai-memory/)
- [FalkorDB — AI Agents: Memory Systems and Graph Database Integration](https://www.falkordb.com/blog/ai-agents-memory-systems/)
- [AWS — Build persistent memory with Mem0, ElastiCache, and Neptune](https://aws.amazon.com/blogs/database/build-persistent-memory-for-agentic-ai-applications-with-mem0-open-source-amazon-elasticache-for-valkey-and-amazon-neptune-analytics/)
