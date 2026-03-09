# Agentic Memory — How-To Guide

This guide walks you through setting up and using the three user-facing interfaces: the **REST API**, the **Web Dashboard**, and the **Obsidian Plugin**.

---

## Prerequisites

Before using any interface, you need:

1. **Neo4j** running on `localhost:7687` (or set `AGENTIC_MEMORY_NEO4J_URI`)
2. **Gemini API key** set as `AGENTIC_MEMORY_GEMINI_API_KEY`
3. **Python 3.12+** with the project installed

### Install the project

```bash
cd agentic-memory
uv pip install -e ".[dev]"
```

### Environment variables

Copy the example and fill in your API key:

```bash
cp .env.example .env
```

All variables can be set in `.env` or via `export`. The `.env` file is gitignored.

| Variable | Default | Description |
|---|---|---|
| `AGENTIC_MEMORY_NEO4J_URI` | `bolt://localhost:7687` | Neo4j connection URI |
| `AGENTIC_MEMORY_NEO4J_USER` | `neo4j` | Neo4j username |
| `AGENTIC_MEMORY_NEO4J_PASSWORD` | `password` | Neo4j password |
| `AGENTIC_MEMORY_GEMINI_API_KEY` | *(required)* | Google Gemini API key |
| `AGENTIC_MEMORY_QUERY_EXPANSION_ENABLED` | `false` | Enable LLM query expansion |
| `AGENTIC_MEMORY_EVOLUTION_ENABLED` | `false` | Enable memory evolution |
| `AGENTIC_MEMORY_LLM_RERANKING_ENABLED` | `false` | Enable LLM re-ranking |
| `AGENTIC_MEMORY_AUTO_CAPTURE_ENABLED` | `false` | Enable auto session capture |

---

## 1. REST API

The REST API is the backbone — both the web dashboard and the Obsidian plugin connect to it.

### Start the server

```bash
uv run python -m agentic_memory.rest_api
```

The server starts on `http://localhost:8000` with CORS enabled for all origins.

### Verify it's running

```bash
curl http://localhost:8000/health
# {"status":"ok"}
```

### Available endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Health check |
| `GET` | `/status` | Graph stats (node/edge counts by type) |
| `POST` | `/query` | Query the knowledge graph |
| `POST` | `/ingest` | Ingest a document file |
| `POST` | `/remember` | Store a memory node |
| `POST` | `/conversation` | Ingest a conversation |
| `POST` | `/session` | Ingest a session transcript |
| `GET` | `/suggestions` | Get edge suggestions from the maintenance agent |
| `POST` | `/feedback` | Accept/reject a suggested edge |
| `GET` | `/nodes/{node_id}` | Get node details + relationships |
| `GET` | `/communities/{community_id}` | Get community details + members |

### Example: Query the graph

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query_text": "How does the parser work?", "mode": "HYBRID"}'
```

The `mode` field is optional. Omit it (or set to `null`) for automatic mode classification.

### Example: Ingest a document

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"filepath": "/path/to/your/document.md"}'
```

### Example: Ingest a session transcript

```bash
curl -X POST http://localhost:8000/session \
  -H "Content-Type: application/json" \
  -d '{"session_id": "sess-001", "messages": [{"role": "user", "content": "How do I add caching?"}, {"role": "assistant", "content": "Use Redis for distributed caching."}], "project": "my-project"}'
```

### Example: Store a memory

```bash
curl -X POST http://localhost:8000/remember \
  -H "Content-Type: application/json" \
  -d '{"content": "Always use snake_case for Python functions", "key": "python-style", "scope": "project", "project": "my-project"}'
```

---

## 2. Web Dashboard

A Next.js React app that provides a visual interface for the knowledge graph.

### Setup

```bash
cd frontend
npm install
```

### Development mode

```bash
npm run dev
```

Opens at `http://localhost:3000`. The dashboard expects the REST API running on `http://localhost:8000`.

### Production build

```bash
npm run build
npm start
```

### Pages

| Page | URL | What it does |
|---|---|---|
| **Dashboard** | `/dashboard` | Node/edge counts with breakdown tables. Auto-refreshes every 30 seconds. |
| **Query** | `/query` | Text input with mode selector (Auto/Local/Global/Hybrid). Shows scored results with clickable node IDs. |
| **Suggestions** | `/suggestions` | Edge suggestions from the maintenance agent. Accept or reject with an optional reason. |
| **Node Detail** | `/nodes/[nodeId]` | Properties table, outgoing/incoming relationships with clickable links. |
| **Community Detail** | `/communities/[communityId]` | Community summary and member list with clickable links. |

---

## 3. Obsidian Plugin

Query and ingest notes directly from Obsidian.

### Build the plugin

```bash
cd obsidian-plugin
npm install
npm run build
```

This produces three files in the `obsidian-plugin/` directory:
- `main.js` — the bundled plugin code
- `manifest.json` — plugin metadata
- `styles.css` — plugin styles

### Install into Obsidian

1. Open your Obsidian vault's directory in a file manager
2. Navigate to `.obsidian/plugins/` (create the `plugins/` folder if it doesn't exist)
3. Create a folder called `agentic-memory`
4. Copy these three files into it:
   ```
   .obsidian/plugins/agentic-memory/
   ├── main.js
   ├── manifest.json
   └── styles.css
   ```
5. Open Obsidian → **Settings** → **Community plugins**
6. Disable **Restricted mode** if prompted
7. Find **Agentic Memory** in the plugin list and enable it

### Configure

Go to **Settings** → **Agentic Memory**:

| Setting | Default | Description |
|---|---|---|
| **API URL** | `http://localhost:8000` | Base URL of the REST API. Change this if the API runs on a different host/port. |
| **Default query mode** | Auto | Retrieval mode: Auto (classifier picks), Local, Global, or Hybrid. |

### Commands

Open the command palette (`Cmd+P` / `Ctrl+P`) and search for:

| Command | What it does |
|---|---|
| **Agentic Memory: Query knowledge graph** | Opens a modal where you type a query, choose a mode, and see scored results from the knowledge graph. |
| **Agentic Memory: Query with selected text** | Same as above, but pre-fills the query with your currently selected text. Useful for quick lookups. |
| **Agentic Memory: Ingest current note** | Sends the active note's file path to the REST API for ingestion. Shows a notice with stats (chunks created, entities extracted, edges created). |
| **Agentic Memory: Toggle status sidebar** | Opens/closes the status sidebar panel. |

### Status Sidebar

Click the **brain icon** in the ribbon (left sidebar) or use the toggle command. The sidebar shows:

- **Connection indicator** — green "Connected" or red "Disconnected" with error details
- **Node/edge counts** — total counts at a glance
- **Breakdown** — nodes by label and edges by type
- **Refresh button** — manually refresh the status

### Development mode

For development with hot reload:

```bash
cd obsidian-plugin
npm run dev
```

This watches for file changes and rebuilds `main.js` automatically. Reload the plugin in Obsidian (`Cmd+P` → "Reload app without saving") to pick up changes.

---

## Typical Workflow

1. **Start the backend:**
   ```bash
   # Terminal 1: Neo4j (if not already running)
   neo4j start

   # Terminal 2: REST API
   cd agentic-memory
   uv run python -m agentic_memory.rest_api
   ```

2. **Ingest your documents** — either from the web dashboard, Obsidian, or the API:
   ```bash
   # From CLI
   curl -X POST http://localhost:8000/ingest \
     -H "Content-Type: application/json" \
     -d '{"filepath": "/path/to/notes/my-doc.md"}'

   # Or from Obsidian: open the note → Cmd+P → "Ingest current note"
   ```

3. **Query your knowledge** — from any interface:
   - **Obsidian:** Select text → `Cmd+P` → "Query with selected text"
   - **Web dashboard:** Go to `http://localhost:3000/query`
   - **CLI:** `curl -X POST http://localhost:8000/query -H "Content-Type: application/json" -d '{"query_text": "your question"}'`

4. **Review suggestions** — the maintenance agent finds potential missing edges:
   - Visit `http://localhost:3000/suggestions`
   - Accept or reject with a reason to improve future suggestions

---

## Troubleshooting

| Problem | Solution |
|---|---|
| Obsidian plugin shows "Disconnected" | Make sure the REST API is running (`uv run python -m agentic_memory.rest_api`) |
| "Connection refused" errors | Check that Neo4j is running and the `AGENTIC_MEMORY_NEO4J_URI` matches |
| Empty query results | Ingest some documents first — the graph starts empty |
| Plugin not visible in Obsidian | Ensure all 3 files (`main.js`, `manifest.json`, `styles.css`) are in `.obsidian/plugins/agentic-memory/` |
| API returns 500 errors | Check the terminal running the REST API for stack traces. Usually a Neo4j connection or Gemini API issue. |
