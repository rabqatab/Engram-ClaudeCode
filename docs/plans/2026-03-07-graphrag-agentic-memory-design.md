# GraphRAG-Based Agentic Memory System — Design Document

**Date**: 2026-03-07
**Status**: Approved
**Approach**: Structure-First GraphRAG (B) + Self-Healing Maintenance Agent (C) + MS-GraphRAG parallel pipeline (A) for A/B evaluation

---

## 1. Overview {#overview}

A personalized agentic memory system that converts granularity-enhanced documents (following the [Claude Code Documentation & Linking Guide](../claude_code_document_linking_guide.md)) into a knowledge graph, enabling GraphRAG-powered retrieval for Claude Code and other MCP-compatible clients.

### Core Idea {#core-idea}

The linking guide pre-encodes graph structure at write-time: paragraph anchors become nodes, `Related:` blocks become edges, `Code:` links become cross-domain edges. This system treats that structure as a **first-class graph schema** rather than just a writing convention, supplementing it with LLM-extracted relationships for unstructured content.

### Consumers {#consumers}

- **Primary**: Claude Code — persistent memory across sessions
- **Secondary**: Human-browsable (Neo4j Browser / web UI)
- **Stretch**: MCP server for any MCP-compatible client

---

## 2. Architecture {#architecture}

### Dual-Pipeline Architecture {#dual-pipeline}

```
┌─────────────────────────────────────────────────────────────────┐
│                      AGENTIC MEMORY SYSTEM                       │
│                                                                  │
│  ┌─────────────── Ingestion Pipelines ────────────────────┐     │
│  │                                                         │     │
│  │  ┌─────────────────┐      ┌─────────────────────────┐  │     │
│  │  │ Pipeline A:      │      │ Pipeline B (default):    │  │     │
│  │  │ MS-GraphRAG      │      │ Structure-First          │  │     │
│  │  │                  │      │                          │  │     │
│  │  │ ALL content ──▶  │      │ Structured docs ──▶      │  │     │
│  │  │ LLM extraction   │      │  Deterministic parser    │  │     │
│  │  │ (entities +      │      │                          │  │     │
│  │  │  relationships)  │      │ Unstructured ──▶         │  │     │
│  │  │                  │      │  LLM extraction          │  │     │
│  │  └────────┬─────────┘      └────────┬────────────────┘  │     │
│  └───────────┼─────────────────────────┼───────────────────┘     │
│              │                         │                          │
│              ▼                         ▼                          │
│  ┌─────────────────────────────────────────────────────────┐     │
│  │              Shared Storage Layer                        │     │
│  │                                                         │     │
│  │   Neo4j Graph DB                                        │     │
│  │   ├── Nodes: tagged with pipeline_source (A | B | both)│     │
│  │   ├── Edges: tagged with confidence + source            │     │
│  │   └── Embeddings: vector index on node content          │     │
│  └─────────────────────────────────────────────────────────┘     │
│              │                         │                          │
│              ▼                         ▼                          │
│  ┌─────────────── Retrieval Engines ──────────────────────┐     │
│  │                                                         │     │
│  │  ┌─────────────────┐      ┌─────────────────────────┐  │     │
│  │  │ Retrieval A:     │      │ Retrieval B (default):   │  │     │
│  │  │ Community        │      │ Vector similarity +      │  │     │
│  │  │ summaries only   │      │ graph reranking +        │  │     │
│  │  │ (MS-GraphRAG)    │      │ community summaries      │  │     │
│  │  └─────────────────┘      └─────────────────────────┘  │     │
│  └─────────────────────────────────────────────────────────┘     │
│                                                                  │
│  ┌─────────────────────────────────────────────────────────┐     │
│  │  Evaluation Harness                                      │     │
│  │  Compare Pipeline A vs B on: relevance, latency, cost   │     │
│  └─────────────────────────────────────────────────────────┘     │
│                                                                  │
│  ┌─────────────────────────────────────────────────────────┐     │
│  │  Maintenance Agent (Phase C)                             │     │
│  │  Staleness | Edge Suggestion | Consolidation | Feedback │     │
│  └─────────────────────────────────────────────────────────┘     │
│                                                                  │
│  ┌─────────────────────────────────────────────────────────┐     │
│  │  Interface Layer                                         │     │
│  │  Claude Code API | MCP Server | Web UI | Eval Dashboard │     │
│  └─────────────────────────────────────────────────────────┘     │
└─────────────────────────────────────────────────────────────────┘
```

### Component Summary {#component-summary}

| Component | Responsibility |
|---|---|
| **Structured Doc Parser** | Parses linking-guide-compliant docs into deterministic nodes + edges |
| **LLM Entity Extractor** | Processes unstructured content into probabilistic entities + relationships |
| **Neo4j Graph DB** | Stores the knowledge graph with typed nodes and weighted edges |
| **Embedding Store** | Vector index (Neo4j built-in) for similarity search |
| **Retrieval Engine** | Tri-mode: local (vector+graph), global (community summaries), hybrid (both) |
| **Evaluation Harness** | A/B comparison of Pipeline A vs B on relevance, latency, cost |
| **Maintenance Agent** | Background: staleness detection, edge suggestion, consolidation, feedback learning |
| **Interface Layer** | Python API, MCP server, optional web UI |

Related:
- [Core idea](#core-idea)
- [Graph schema](#graph-schema)

---

## 3. Knowledge Graph Schema {#graph-schema}

### Node Types {#node-types}

```cypher
// Layer 1: Code entities
(:CodeSymbol {
  name: String,
  kind: "function" | "class" | "method" | "module",
  file_path: String,
  signature: String,
  embedding: [Float],
  source: "pipeline_a" | "pipeline_b" | "both",
  last_verified: DateTime
})

// Layer 2: Document chunks (paragraph-level)
(:DocChunk {
  anchor: String,                 // from {#anchor-id}
  file_path: String,
  heading: String,
  content: String,
  embedding: [Float],
  source: "pipeline_a" | "pipeline_b" | "both",
  chunk_type: "decision" | "bug" | "pattern" | "experiment" | "explanation"
})

// Layer 3: Extracted entities (from LLM extraction)
(:Entity {
  name: String,
  entity_type: "technology" | "concept" | "person" | "pattern",
  description: String,
  embedding: [Float],
  confidence: Float,              // 0.0-1.0
  source: "pipeline_a" | "pipeline_b" | "both"
})

// Layer 4: Personal memory
(:Memory {
  key: String,
  content: String,
  scope: "global" | "project",
  project: String,
  embedding: [Float],
  created_at: DateTime,
  last_accessed: DateTime
})

// Layer 5: Community summaries
(:Community {
  id: String,
  level: Integer,                 // hierarchy level (0, 1, 2)
  summary: String,
  member_count: Integer,
  embedding: [Float],
  generated_at: DateTime
})

// Layer 6: Conversation context
(:Conversation {
  session_id: String,
  project: String,
  started_at: DateTime,
  summary: String,
  embedding: [Float]
})

(:ConversationTurn {
  turn_id: String,
  session_id: String,
  role: "user" | "assistant",
  content_summary: String,
  embedding: [Float],
  timestamp: DateTime
})

// Layer 7: Feedback
(:Feedback {
  action: "edge_rejected" | "edge_accepted" | "node_corrected" | "merge_rejected",
  target_id: String,
  reason: String,
  created_at: DateTime
})
```

### Edge Types {#edge-types}

```cypher
// Explicit edges (from linking guide — confidence: 1.0)
(:DocChunk)-[:REFERENCES {confidence: 1.0, source: "pipeline_b"}]->(:DocChunk)
(:DocChunk)-[:LINKS_TO_CODE {confidence: 1.0, source: "pipeline_b"}]->(:CodeSymbol)
(:CodeSymbol)-[:DOCUMENTED_IN {confidence: 1.0}]->(:DocChunk)

// Code structure edges
(:CodeSymbol)-[:CALLS]->(:CodeSymbol)
(:CodeSymbol)-[:IMPORTS]->(:CodeSymbol)
(:CodeSymbol)-[:DEFINED_IN]->(:CodeSymbol)

// Extracted relationship edges (confidence varies)
(:Entity)-[:RELATED_TO {confidence: Float, relation: String}]->(:Entity)
(:DocChunk)-[:MENTIONS {confidence: Float}]->(:Entity)
(:CodeSymbol)-[:IMPLEMENTS {confidence: Float}]->(:Entity)

// Semantic edges
(:DocChunk)-[:CAUSED_BY {confidence: Float}]->(:DocChunk)
(:DocChunk)-[:SOLVED_BY {confidence: Float}]->(:DocChunk)
(:DocChunk)-[:SUPERSEDES {confidence: 1.0}]->(:DocChunk)

// Community membership
(:DocChunk)-[:BELONGS_TO]->(:Community)
(:Entity)-[:BELONGS_TO]->(:Community)
(:Community)-[:PARENT_OF]->(:Community)

// Memory edges
(:Memory)-[:DERIVED_FROM]->(:DocChunk | :Entity | :CodeSymbol)

// Conversation edges
(:ConversationTurn)-[:PART_OF]->(:Conversation)
(:ConversationTurn)-[:NEXT]->(:ConversationTurn)
(:ConversationTurn)-[:PRODUCED]->(:Memory | :DocChunk)
(:ConversationTurn)-[:DISCUSSED]->(:Entity | :CodeSymbol)
(:Conversation)-[:RESULTED_IN]->(:DocChunk | :Memory)
```

### Confidence Model {#confidence-model}

Two confidence regimes:
- **Explicit edges** (from linking guide): always `confidence: 1.0` — ground truth
- **LLM-extracted edges**: variable `confidence: 0.0-1.0` based on extraction certainty
- **Ensemble reinforcement**: when both pipelines independently extract the same relationship, effective confidence increases

Related:
- [Ingestion pipeline](#ingestion-pipeline)
- [Retrieval reranking](#local-search)

---

## 4. Ingestion Pipeline {#ingestion-pipeline}

### Pipeline B: Structure-First (Default) {#pipeline-b}

```
Input Document ──▶ Is it linking-guide compliant?
                         │
                    ┌────┴────┐
                    YES       NO
                    │         │
                    ▼         ▼
            Structured    LLM Entity
            Parser        Extractor
                    │         │
                    ▼         ▼
              Deterministic  Probabilistic
              nodes+edges    nodes+edges
              (conf: 1.0)    (conf: 0-1.0)
                    │         │
                    └────┬────┘
                         ▼
                  Embedding Generation (gemini-embedding-001)
                         │
                         ▼
                  Neo4j Upsert (merge on anchor/symbol identity)
                         │
                         ▼
                  Community Detection (incremental Leiden)
                         │
                         ▼
                  Community Summary Generation (Gemini 3.1 Pro)
```

#### Structured Doc Parser {#structured-parser}

```python
def parse_structured_doc(filepath: str) -> list[Node | Edge]:
    """Parse a linking-guide-compliant markdown file."""
    result = []

    for section in parse_markdown_sections(filepath):
        # Create DocChunk node from each anchored paragraph
        chunk = DocChunk(
            anchor=section.anchor,
            file_path=filepath,
            heading=section.heading,
            content=section.body,
            chunk_type=classify_chunk(section),
            confidence=1.0,
            source="pipeline_b"
        )
        result.append(chunk)

        # Parse Code: blocks → CodeSymbol nodes + LINKS_TO_CODE edges
        for code_ref in section.code_references:
            symbol = CodeSymbol(file_path=code_ref.file, name=code_ref.symbol)
            edge = Edge(chunk, "LINKS_TO_CODE", symbol, confidence=1.0)
            result.append(symbol)
            result.append(edge)

        # Parse Related: blocks → REFERENCES edges
        for related_ref in section.related_references:
            edge = Edge(chunk, "REFERENCES", related_ref.target, confidence=1.0)
            result.append(edge)

    return result
```

### Pipeline A: MS-GraphRAG (Parallel) {#pipeline-a}

```
ALL Input Content ──▶ Chunking (fixed-size or semantic)
                              │
                              ▼
                    LLM Entity + Relationship Extraction
                    (Gemini 3.1 Flash Lite)
                              │
                              ▼
                    Entity Resolution (deduplicate, merge)
                              │
                              ▼
                    Neo4j Upsert (tagged source: "pipeline_a")
                              │
                              ▼
                    Leiden Community Detection
                              │
                              ▼
                    Community Summary Generation (Gemini 3.1 Pro)
```

### LLM Entity Extraction Prompt {#extraction-prompt}

```python
EXTRACTION_PROMPT = """
Given the following text, extract all entities and relationships.

Entities: people, technologies, concepts, patterns, decisions, bugs
Relationships: uses, implements, caused_by, solved_by, related_to, depends_on

Output as JSON:
{
  "entities": [{"name": "...", "type": "...", "description": "..."}],
  "relationships": [
    {"source": "...", "target": "...", "relation": "...", "confidence": 0.0-1.0}
  ]
}
"""
```

Related:
- [Graph schema](#graph-schema)
- [Confidence model](#confidence-model)

---

## 5. Retrieval Engine {#retrieval-engine}

### Tri-Mode Retrieval {#tri-mode}

```
Query ──▶ Query Classifier
              │
         ┌────┼─────┐
      SPECIFIC │   BROAD
         │   HYBRID  │
         │     │     │
         ▼     ▼     ▼
     Local   Hybrid  Global
     Search  Search  Search
```

### Query Classification {#query-classification}

```python
def classify_query(query: str) -> "SPECIFIC" | "BROAD" | "HYBRID":
    if has_specific_target(query) and not asks_for_context(query):
        return "SPECIFIC"
    if is_pure_summary(query):
        return "BROAD"
    return "HYBRID"  # default — most queries benefit from both
```

### Local Search {#local-search}

Vector similarity + graph expansion + reranking.

```python
def local_search(query: str, top_k: int = 10, hops: int = 2) -> list[Chunk]:
    # 1. Vector similarity (gemini-embedding-001)
    candidates = neo4j.vector_search(query_embedding, top_k=top_k * 3)

    # 2. Graph expansion — follow edges N hops
    expanded = set()
    for node in candidates:
        neighbors = neo4j.traverse(start=node, max_hops=hops, min_confidence=0.5)
        expanded.update(neighbors)

    # 3. Graph reranking
    scoring_weights = {
        "vector_similarity": 0.4,
        "edge_confidence": 0.2,
        "hop_distance": 0.2,
        "node_freshness": 0.1,
        "explicit_edge_bonus": 0.1  # pipeline_b edges get bonus
    }
    return rank_and_return(expanded, scoring_weights, top_k)
```

### Global Search {#global-search}

Community-based summarization.

```python
def global_search(query: str, top_communities: int = 5) -> list[Summary]:
    communities = neo4j.vector_search(
        query_embedding, top_k=top_communities, label="Community"
    )
    return [{"summary": c.summary, "key_entities": get_top_members(c)}
            for c in communities]
```

### Hybrid Search {#hybrid-search}

Combines local and global with Reciprocal Rank Fusion.

```python
def hybrid_search(query: str, top_k: int = 10) -> list[Chunk | Summary]:
    local_results = local_search(query, top_k=top_k)
    global_results = global_search(query, top_communities=3)

    fused = reciprocal_rank_fusion(
        ranked_lists=[local_results, flatten_community_members(global_results)],
        k=60
    )

    return assemble_context(
        fused_results=fused[:top_k],
        community_summaries=global_results,  # always include as framing
        token_budget=4000
    )
```

Related:
- [Local search scoring](#local-search)
- [Community summaries](#graph-schema)
- [Evaluation harness](#evaluation-harness)

---

## 6. Maintenance Agent {#maintenance-agent}

### Components {#maintenance-components}

```
┌──────────────────────────────────────────────────────┐
│              MAINTENANCE AGENT                        │
│                                                      │
│  ┌──────────┐  ┌───────────┐  ┌──────────────────┐  │
│  │ Staleness │  │ Edge      │  │ Consolidation    │  │
│  │ Detector  │  │ Suggester │  │ Engine           │  │
│  └─────┬────┘  └─────┬─────┘  └────────┬─────────┘  │
│        │              │                  │            │
│  Checks code    Suggests new       Merges duplicates │
│  symbols still  edges from         Prunes orphans    │
│  exist          semantic           Rebuilds           │
│                 similarity         communities        │
│                                                      │
│  ┌───────────────────────────────────────────────┐   │
│  │  Trigger Modes:                                │   │
│  │  • Scheduled (daily/weekly)                    │   │
│  │  • Event-driven (git commit, file save)        │   │
│  │  • On-demand (explicit invocation)             │   │
│  └───────────────────────────────────────────────┘   │
│                                                      │
│  ┌───────────────────────────────────────────────┐   │
│  │  Feedback Loop:                                │   │
│  │  • Records user accept/reject on suggestions   │   │
│  │  • Builds rejection patterns as negative examples│  │
│  │  • Progressively improves suggestion quality   │   │
│  │  • Borderline suggestions → approval queue     │   │
│  │  • High-confidence → auto-apply                │   │
│  └───────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────┘
```

### Staleness Detector {#staleness-detector}

```python
def detect_stale_links():
    for symbol in neo4j.query("MATCH (s:CodeSymbol) RETURN s"):
        if not check_symbol_exists(symbol.file_path, symbol.name):
            new_location = find_symbol_by_name(symbol.name)
            if new_location:
                update_node(symbol, file_path=new_location.file_path)
            else:
                tag_node(symbol, status="stale", stale_since=now())
```

### Edge Suggester with Feedback Learning {#edge-suggester}

```python
def suggest_new_edges_with_learning():
    rejections = neo4j.query("MATCH (f:Feedback {action: 'edge_rejected'}) RETURN f")
    rejection_patterns = build_rejection_model(rejections)

    lonely_nodes = neo4j.query("""
        MATCH (n) WHERE n.created_at > datetime() - duration('P7D')
        AND size((n)--()) < 2 RETURN n
    """)

    for node in lonely_nodes:
        similar = neo4j.vector_search(node.embedding, top_k=5, min_similarity=0.8)
        for candidate in similar:
            if rejection_patterns.would_reject(node, candidate):
                continue
            relationship = llm_assess_relationship(
                node, candidate,
                negative_examples=get_relevant_rejections(node, candidate)
            )
            if relationship and relationship.confidence > 0.6:
                queue_suggestion(node, relationship, candidate)
```

### Consolidation Engine {#consolidation-engine}

```python
def consolidate_graph():
    # 1. Entity resolution — merge duplicates
    duplicates = find_duplicate_entities(similarity_threshold=0.95)
    for group in duplicates:
        merge_nodes(group, into=select_primary(group))

    # 2. Prune orphans (no edges, older than 30 days)
    neo4j.query("""
        MATCH (n) WHERE NOT (n)--()
        AND n.created_at < datetime() - duration('P30D') DELETE n
    """)

    # 3. Rebuild communities
    run_leiden_community_detection()
    regenerate_community_summaries()
```

Related:
- [Feedback node type](#node-types)
- [Confidence model](#confidence-model)

---

## 7. Evaluation Harness {#evaluation-harness}

### Metrics {#eval-metrics}

| Metric | Description | Method |
|---|---|---|
| **Retrieval Relevance** | Are returned chunks useful? | LLM-as-judge (Gemini 3.1 Pro), 1-5 scale |
| **Graph Coverage** | How much content is in the graph? | Node count / total symbols+paragraphs |
| **Edge Precision** | Are extracted relationships correct? | Sampled review |
| **Latency** | Query-to-results time | Wall-clock measurement |
| **Token Cost** | LLM tokens per ingestion + retrieval | API call tracking |
| **Staleness Rate** | Link decay over time | % stale CodeSymbol nodes |
| **Community Quality** | Are summaries coherent? | LLM-as-judge on summary vs. members |

### Benchmark Query Set {#benchmark-queries}

```python
BENCHMARK_QUERIES = [
    # Specific
    {"query": "How does refresh_access_token handle expired tokens?",
     "type": "specific", "expected_sources": ["src/auth/service.py"]},
    # Broad
    {"query": "What are the main architectural patterns?",
     "type": "broad", "expected_topics": ["auth", "caching", "retry"]},
    # Hybrid
    {"query": "Why does the auth system use Redis for locking?",
     "type": "hybrid"},
    # Memory recall
    {"query": "What does the user prefer for package management?",
     "type": "memory", "expected_answer": "bun"},
    # Provenance
    {"query": "When did we decide to use Neo4j?",
     "type": "provenance", "expected_source_type": "Conversation"},
]
```

### LLM-as-Judge {#llm-judge}

```python
JUDGE_PROMPT = """
Rate relevance on a 1-5 scale:
1 = Completely irrelevant
2 = Tangentially related
3 = Somewhat relevant but missing key info
4 = Mostly relevant, covers main points
5 = Highly relevant, directly answers the query

Query: {query}
Retrieved Context: {context}

Score (1-5):
Reasoning:
"""
```

### Evaluation Flow {#eval-flow}

1. Run benchmark queries through both pipelines
2. Score each result set with LLM-as-judge
3. Measure latency and token cost per pipeline
4. Aggregate with statistical significance tests
5. Output: comparison report, per-query scores, recommendation

Related:
- [Retrieval engine](#retrieval-engine)
- [Dual pipeline](#dual-pipeline)

---

## 8. Interface Layer {#interface-layer}

### Python API {#python-api}

```python
from agentic_memory import MemoryGraph

memory = MemoryGraph(neo4j_uri="bolt://localhost:7687")

# Ingest
memory.ingest_document("docs/auth.md")
memory.ingest_text("Fixed Redis lock bug", source="conversation", session_id="...")

# Retrieve
results = memory.query("How does token refresh work?")

# Personal memory
memory.remember("User prefers bun over npm", scope="global")

# Maintenance
memory.run_maintenance()
memory.review_suggestions()
memory.feedback("edge_rejected", edge_id="...", reason="...")
```

### MCP Server {#mcp-server}

```python
@mcp.tool()
def memory_query(query: str, mode: str = "hybrid") -> str:
    """Query the agentic memory knowledge graph."""

@mcp.tool()
def memory_ingest(content: str, content_type: str = "text") -> str:
    """Add new knowledge to the memory graph."""

@mcp.tool()
def memory_remember(fact: str, scope: str = "project") -> str:
    """Store a personal memory/preference."""

@mcp.tool()
def memory_graph_status() -> str:
    """Get graph statistics: node/edge counts, staleness report."""

@mcp.tool()
def memory_review_suggestions() -> str:
    """Review pending edge suggestions from maintenance agent."""

@mcp.tool()
def memory_feedback(action: str, target_id: str, reason: str = "") -> str:
    """Provide feedback on maintenance agent actions."""

# Resources
@mcp.resource("memory://graph/stats")
@mcp.resource("memory://communities/{community_id}")
@mcp.resource("memory://nodes/{node_id}")
```

### Human-Browsable UI (Stretch Goal) {#web-ui}

- **Neo4j Browser** — built-in, free, immediate
- **Obsidian integration** — export to markdown with wikilinks
- **Web dashboard** — FastAPI + D3.js force-directed graph visualization

Related:
- [MCP server](#mcp-server)
- [Python API](#python-api)

---

## 9. Tech Stack {#tech-stack}

| Component | Choice | Details |
|---|---|---|
| **Embedding Model** | `gemini-embedding-001` | 3072 dims (MRL, truncatable to 768/1536), 100+ languages |
| **LLM (extraction)** | Gemini 3.1 Flash Lite | Speed/cost optimized for high-volume entity extraction |
| **LLM (judging/eval)** | Gemini 3.1 Pro | Higher reasoning for evaluation and complex assessment |
| **Graph DB** | Neo4j | Native graph + built-in vector index |
| **Framework** | FastAPI + MCP Python SDK | Async HTTP + MCP server |
| **Python** | 3.12+ | Modern Python with type hints |
| **Key Libraries** | `neo4j`, `google-genai`, `networkx`, `pydantic` |

Related:
- [Architecture](#architecture)

---

## 10. Phasing {#phasing}

### Phase 1: Foundation
- Neo4j setup + schema
- Structured doc parser (Pipeline B, deterministic only)
- Basic vector search retrieval
- Python API

### Phase 2: Full Retrieval
- LLM entity extraction (Pipeline B, unstructured path)
- Community detection + summarization
- Tri-mode retrieval (local + global + hybrid)
- Embedding generation with gemini-embedding-001

### Phase 3: MS-GraphRAG Pipeline
- Pipeline A implementation
- Evaluation harness
- A/B comparison framework

### Phase 4: Maintenance Agent
- Staleness detector
- Edge suggester with feedback loop
- Consolidation engine
- Feedback learning

### Phase 5: Interface Expansion
- MCP server
- Conversation node ingestion
- Web UI / Obsidian integration

Related:
- [All sections above]
