# API Documentation MCP Server — Design Spec

An MCP server that provides LLMs with up-to-date API documentation for any programming language or library via a RAG (Retrieval-Augmented Generation) system. It crawls documentation sites, chunks and embeds the content, stores it in a vector database, and exposes semantic search tools so LLMs can retrieve precise, current API information instead of relying on potentially stale training data.

## Technology Choices

| Component | Choice | Rationale |
|---|---|---|
| Language | Python 3.12+ | Matches existing MCP server codebase |
| Package manager | uv | Already in use for web-search-MCP |
| MCP framework | `mcp>=1.27.1` | Same as web-search-MCP |
| Embedding model | `sentence-transformers` / `all-MiniLM-L6-v2` | Fully offline, no API key, ~80MB, 384-dim vectors |
| Vector database | ChromaDB | Embedded, file-based, purpose-built for embeddings, zero infrastructure |
| Web crawler | `crawl4ai` | Handles JS-rendered docs, returns clean markdown, recursive crawling built-in |
| CLI framework | `click` | Clean subcommand interface |
| Data persistence | `~/.local/share/api-docs-mcp/` | XDG-compliant, survives project changes |

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────┐
│                  api-docs-mcp                       │
│                                                     │
│  ┌──────────┐   ┌──────────────┐   ┌────────────┐  │
│  │ MCP      │   │  Ingestion   │   │  Retrieval  │  │
│  │ Server   │──▶│  Pipeline    │   │  Engine     │  │
│  │ (stdio)  │   │              │   │             │  │
│  └──────────┘   │ crawl4ai    │   │ ChromaDB    │  │
│       │         │ → chunker   │   │ + sentence  │  │
│       │         │ → embedder  │   │ transformers│  │
│       │         │ → ChromaDB  │   │             │  │
│  ┌──────────┐   └──────────────┘   └────────────┘  │
│  │ CLI      │          │                  ▲         │
│  │ (click)  │──────────┘                  │         │
│  └──────────┘                             │         │
│       │           ┌──────────────┐        │         │
│       └──────────▶│  Metadata    │────────┘         │
│                   │  Store       │                   │
│                   │  (ChromaDB)  │                   │
│                   └──────────────┘                   │
└─────────────────────────────────────────────────────┘
          Data: ~/.local/share/api-docs-mcp/
```

**Components:**

1. **MCP Server** — stdio-based, exposes 5 tools to LLMs. Follows the same pattern as the existing web-search-MCP.
2. **CLI** — same ingestion logic, invokable via `uv run api-docs-mcp add <url> --language rust --library std`. Uses `click` for argument parsing.
3. **Ingestion Pipeline** — `crawl4ai` crawls doc sites → hybrid chunker splits into sections → `sentence-transformers` embeds → ChromaDB stores vectors + metadata.
4. **Retrieval Engine** — Takes a query + metadata filters (language, library) → embeds the query → ChromaDB does pre-filtered similarity search → returns ranked chunks.
5. **Metadata Store** — ChromaDB itself (stores both vectors and metadata; no separate DB needed).

---

## Ingestion Pipeline

The flow when `add_documentation` is called (via MCP tool or CLI):

### Step 1: Crawl (crawl4ai)

- Start from the given URL.
- Follow links that stay within the same URL path prefix (e.g., `/std/*`).
- Max depth: configurable (default 3).
- Max pages: configurable (default 200).
- Rate limit: 1 request/second to be polite.
- Output: list of `(url, markdown_content)` pairs.

### Step 2: Extract & Clean

- `crawl4ai` returns markdown by default.
- Strip navigation, headers, footers (crawl4ai handles most of this).
- Detect code blocks (`` ``` `` fenced blocks) and tag with `has_code=True` metadata.
- Preserve heading hierarchy for chunking.

### Step 3: Chunk (Hybrid Strategy)

- **Primary split**: on h1/h2/h3 headings.
- **Breadcrumb prefix**: each chunk gets a heading path prepended — e.g., `"std > collections > HashMap > insert"`.
- **Sub-split**: if a section exceeds 1500 tokens, sub-split at paragraph boundaries with 100-token overlap.
- **Minimum size**: skip chunks under 50 tokens.
- **Metadata per chunk**:
  ```json
  {
    "language": "rust",
    "library": "std",
    "version": "1.78",
    "source_url": "https://doc.rust-lang.org/std/collections/struct.HashMap.html",
    "heading_path": "std > collections > HashMap > insert",
    "has_code": true
  }
  ```

### Step 4: Embed & Store

- Embed each chunk with `all-MiniLM-L6-v2` (384-dim vectors).
- Batch embed 32 chunks at a time.
- Store in a ChromaDB collection named by language (e.g., `"rust"`, `"python"`).
- Chunk ID = deterministic hash of `source_url + chunk_index` for deduplication (upsert).
- Progress reported to stderr.

### Key Design Decisions

- **One ChromaDB collection per language** — keeps pre-filtering fast and collections manageable. Library filtering is done via metadata `where` clauses within the collection.
- **Breadcrumb prefix on chunk text** — prepending `"HashMap > insert: "` to the text before embedding improves retrieval for symbol-specific queries.
- **Deduplication via upsert** — re-running `add_documentation` on the same URL updates existing chunks rather than creating duplicates.

---

## MCP Tools

The server exposes 5 tools via stdio MCP protocol.

### Tool 1: `search_documentation`

Core semantic search with language/library pre-filtering.

**Schema:**
```json
{
  "name": "search_documentation",
  "description": "Search indexed API documentation for a specific programming language or library. Returns the most relevant documentation chunks ranked by semantic similarity.",
  "inputSchema": {
    "type": "object",
    "properties": {
      "query": {
        "type": "string",
        "description": "What to search for, without mentioning the language name (e.g., 'how to iterate over a hashmap', 'async file I/O')"
      },
      "language": {
        "type": "string",
        "description": "The programming language (e.g., 'rust', 'python', 'go', 'javascript')"
      },
      "library": {
        "type": "string",
        "description": "Optional: specific library to filter by (e.g., 'tokio', 'numpy', 'gin'). Omit to search all libraries for the language."
      },
      "top_k": {
        "type": "integer",
        "description": "Number of results to return (default: 5, max: 20)"
      }
    },
    "required": ["query", "language"]
  }
}
```

**Retrieval logic:**
1. Embed the `query` with `all-MiniLM-L6-v2`.
2. Select the ChromaDB collection for `language`.
3. If `library` is provided, add a `where` filter: `{"library": library}`.
4. Run similarity search with `top_k` results.
5. Return chunks formatted as:
   ```
   [1/5] HashMap > insert (score: 0.87)
   Source: https://doc.rust-lang.org/std/collections/struct.HashMap.html

   pub fn insert(&mut self, k: K, v: V) -> Option<V>
   Inserts a key-value pair into the map...
   ---
   [2/5] ...
   ```

### Tool 2: `add_documentation`

Crawl and index documentation from a URL.

**Schema:**
```json
{
  "name": "add_documentation",
  "description": "Crawl and index documentation from a URL. Recursively follows links within the same domain path. This may take several minutes for large doc sites.",
  "inputSchema": {
    "type": "object",
    "properties": {
      "url": {
        "type": "string",
        "description": "The root URL of the documentation to index (e.g., 'https://doc.rust-lang.org/std/')"
      },
      "language": {
        "type": "string",
        "description": "The programming language (e.g., 'rust', 'python')"
      },
      "library": {
        "type": "string",
        "description": "The library name (e.g., 'std', 'tokio', 'numpy'). Use 'std' or 'standard' for the language's standard library."
      },
      "version": {
        "type": "string",
        "description": "Optional: version string (e.g., '3.12', '1.78'). Defaults to 'latest'."
      },
      "max_pages": {
        "type": "integer",
        "description": "Maximum pages to crawl (default: 200)"
      },
      "max_depth": {
        "type": "integer",
        "description": "Maximum link depth from the starting URL (default: 3)"
      }
    },
    "required": ["url", "language", "library"]
  }
}
```

### Tool 3: `list_sources`

List all indexed documentation sources with statistics.

**Schema:**
```json
{
  "name": "list_sources",
  "description": "List all indexed documentation sources with statistics (chunk count, languages, libraries).",
  "inputSchema": {
    "type": "object",
    "properties": {
      "language": {
        "type": "string",
        "description": "Optional: filter to a specific language"
      }
    }
  }
}
```

**Output format:**
```
Indexed Documentation Sources
=============================
rust:
  - std (v1.78) — 1,245 chunks from https://doc.rust-lang.org/std/
  - tokio (v1.37) — 834 chunks from https://docs.rs/tokio/latest/
python:
  - standard (v3.12) — 2,100 chunks from https://docs.python.org/3/library/
Total: 4,179 chunks across 2 languages, 3 libraries
```

### Tool 4: `get_code_examples`

Search documentation specifically for code examples.

**Schema:**
```json
{
  "name": "get_code_examples",
  "description": "Search documentation specifically for code examples and snippets. Only returns chunks that contain code blocks.",
  "inputSchema": {
    "type": "object",
    "properties": {
      "query": {
        "type": "string",
        "description": "What to find examples for (e.g., 'reading a file line by line', 'HTTP GET request')"
      },
      "language": {
        "type": "string",
        "description": "The programming language"
      },
      "library": {
        "type": "string",
        "description": "Optional: specific library"
      },
      "top_k": {
        "type": "integer",
        "description": "Number of results (default: 5)"
      }
    },
    "required": ["query", "language"]
  }
}
```

**Same retrieval as `search_documentation` but adds `where` filter: `{"has_code": True}`.**

### Tool 5: `lookup_api_symbol`

Exact-match lookup of a specific API symbol.

**Schema:**
```json
{
  "name": "lookup_api_symbol",
  "description": "Look up a specific API symbol (function, class, method, type) by exact name. Faster and more precise than semantic search for known symbols.",
  "inputSchema": {
    "type": "object",
    "properties": {
      "symbol": {
        "type": "string",
        "description": "The symbol name (e.g., 'HashMap::insert', 'os.path.join', 'fmt.Println')"
      },
      "language": {
        "type": "string",
        "description": "The programming language"
      },
      "library": {
        "type": "string",
        "description": "Optional: specific library"
      }
    },
    "required": ["symbol", "language"]
  }
}
```

**Retrieval logic:** Uses ChromaDB's `where_document` filter to find chunks containing the exact symbol string, then ranks by embedding similarity to the symbol name. Falls back to pure semantic search if no exact match is found.

---

## CLI Interface

The CLI uses `click` and provides the same functionality as the MCP tools, plus management commands:

```bash
# Ingest documentation
uv run api-docs-mcp add "https://doc.rust-lang.org/std/" \
  --language rust --library std --version 1.78 \
  --max-pages 200 --max-depth 3

# List indexed sources
uv run api-docs-mcp list [--language rust]

# Search (for testing/debugging)
uv run api-docs-mcp search "how to iterate hashmap" --language rust --top-k 5

# Remove a source (CLI-only management command)
uv run api-docs-mcp remove --language rust --library tokio

# Start the MCP server
uv run api-docs-mcp serve
```

---

## Project File Structure

```
api-docs-mcp/
├── pyproject.toml              # uv project, hatchling build, dependencies
├── start.sh                    # MCP startup script
├── README.md
├── .gitignore
└── api_docs_mcp/               # Python package
    ├── __init__.py
    ├── server.py               # MCP server class (tools, stdio loop)
    ├── cli.py                  # Click CLI entry point
    ├── ingestion/
    │   ├── __init__.py
    │   ├── crawler.py          # crawl4ai wrapper (crawl a doc site)
    │   ├── chunker.py          # Hybrid heading+size chunker
    │   └── processor.py        # Orchestrates: crawl → chunk → embed → store
    ├── retrieval/
    │   ├── __init__.py
    │   └── engine.py           # Query embedding, ChromaDB search, formatting
    ├── storage/
    │   ├── __init__.py
    │   └── vector_store.py     # ChromaDB wrapper (init, upsert, query, delete)
    └── embeddings/
        ├── __init__.py
        └── model.py            # sentence-transformers model loader + embed()
```

**Design rationale:**
- **Separation of concerns** — each module has one job.
- **Shared core** — `server.py` and `cli.py` both import from the same `ingestion/`, `retrieval/`, `storage/`, and `embeddings/` modules. No code duplication.
- **Testable units** — each module can be tested independently.

---

## Dependencies

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "api-docs-mcp"
version = "0.1.0"
description = "MCP server providing LLMs with up-to-date API documentation via RAG"
requires-python = ">=3.12"
dependencies = [
    "mcp>=1.27.1",
    "click>=8.1.0",
    "chromadb>=1.0.0",
    "sentence-transformers>=3.0.0",
    "crawl4ai>=0.6.0",
]

[project.scripts]
api-docs-mcp = "api_docs_mcp.cli:main"

[tool.hatch.build.targets.wheel]
packages = ["api_docs_mcp"]
```

---

## Error Handling

| Scenario | Handling |
|---|---|
| `crawl4ai` fails on a page (404, timeout, JS error) | Log warning to stderr, skip that page, continue crawling. Report skipped count in final summary. |
| Crawl finds 0 valid pages | Return error: "No documentation pages found at {url}. Check the URL and try again." |
| ChromaDB collection doesn't exist for a language | `search_documentation` returns: "No documentation indexed for '{language}'. Use add_documentation first." `list_sources` shows available languages. |
| Embedding model fails to load (first run, download needed) | On first startup, `sentence-transformers` auto-downloads the model (~80MB). Log progress to stderr. If offline and model not cached, raise clear error. |
| `lookup_api_symbol` finds no exact match | Falls back to semantic search with the symbol as the query. Returns results prefixed with "No exact match found. Closest results:" |
| ChromaDB data directory doesn't exist | Auto-create `~/.local/share/api-docs-mcp/` on first use. |
| Duplicate `add_documentation` call (same URL + language + library) | Upsert — existing chunks are updated, new ones added. Stale chunks from pages that no longer exist are NOT removed (acceptable for v1). |

---

## Edge Cases

- **Large doc sites (>500 pages)**: `max_pages` caps the crawl. Default 200. CLI shows progress.
- **Non-English docs**: Embedding model handles multilingual text but retrieval quality degrades. Not a v1 concern.
- **Rate limiting by doc sites**: crawl4ai configurable delay (1 req/sec). Blocked requests logged and skipped.
- **Concurrent MCP calls**: ChromaDB handles concurrent reads safely. Concurrent writes handled via internal locking.

---

## Testing & Verification Strategy

No formal test suite for v1. Verify by:

1. **CLI smoke test:**
   ```bash
   uv run api-docs-mcp add "https://docs.python.org/3/library/json.html" \
     --language python --library standard --max-pages 5 --max-depth 1
   uv run api-docs-mcp list
   uv run api-docs-mcp search "parse json string" --language python
   ```

2. **MCP server smoke test:** Configure in VS Code `mcp.json`, restart, verify tools appear and respond.

3. **Verification criteria:**
   - `list` shows indexed source with chunk count > 0
   - `search` returns relevant results with similarity scores
   - MCP server starts without errors
   - Tools return formatted text, not stack traces
