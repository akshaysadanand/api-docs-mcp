# API Documentation MCP Server — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an MCP server that provides LLMs with up-to-date API documentation via a RAG system — crawl doc sites, embed and store chunks in ChromaDB, expose semantic search tools over MCP stdio protocol.

**Architecture:** A Python package with two entry points (MCP stdio server + Click CLI) sharing a common core of 4 modules: ingestion (crawl4ai crawler + hybrid chunker), embeddings (sentence-transformers wrapper), storage (ChromaDB wrapper), and retrieval (query engine). One ChromaDB collection per language; library filtering via metadata.

**Tech Stack:** Python 3.12+, uv, mcp>=1.27.1, click, chromadb, sentence-transformers (all-MiniLM-L6-v2), crawl4ai

## Global Constraints

- Python >= 3.12, managed by `uv`
- All data persisted to `~/.local/share/api-docs-mcp/` (auto-created if missing)
- Embedding model: `all-MiniLM-L6-v2` (384-dim vectors), loaded lazily on first use
- One ChromaDB collection per programming language (e.g., collection name = `"rust"`, `"python"`)
- All logging goes to stderr (never stdout, which is reserved for MCP stdio protocol)
- Project root: `/home/akshaysdnd/Projects/api-docs-mcp/`

## File Map

| File | Responsibility |
|---|---|
| `pyproject.toml` | Project metadata, dependencies, entry point |
| `start.sh` | MCP startup script |
| `.gitignore` | Git ignore rules |
| `api_docs_mcp/__init__.py` | Package init, version |
| `api_docs_mcp/embeddings/model.py` | Load sentence-transformers model, embed text |
| `api_docs_mcp/storage/vector_store.py` | ChromaDB init, upsert, query, delete, list |
| `api_docs_mcp/ingestion/chunker.py` | Hybrid heading + size chunker |
| `api_docs_mcp/ingestion/crawler.py` | crawl4ai wrapper |
| `api_docs_mcp/ingestion/processor.py` | Orchestrate: crawl → chunk → embed → store |
| `api_docs_mcp/retrieval/engine.py` | Query embedding, filtered search, formatting |
| `api_docs_mcp/cli.py` | Click CLI (add, list, search, remove, serve) |
| `api_docs_mcp/server.py` | MCP server (5 tools, stdio) |

---

### Task 1: Project Scaffolding & Dependencies

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `start.sh`
- Create: `api_docs_mcp/__init__.py`
- Create: `api_docs_mcp/embeddings/__init__.py`
- Create: `api_docs_mcp/storage/__init__.py`
- Create: `api_docs_mcp/ingestion/__init__.py`
- Create: `api_docs_mcp/retrieval/__init__.py`

**Interfaces:**
- Produces: Project skeleton with all dependencies installable via `uv sync`. All subsequent tasks import from `api_docs_mcp.*`.

- [ ] **Step 1: Create `pyproject.toml`**

Create the file `/home/akshaysdnd/Projects/api-docs-mcp/pyproject.toml`:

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

- [ ] **Step 2: Create `.gitignore`**

Create the file `/home/akshaysdnd/Projects/api-docs-mcp/.gitignore`:

```
__pycache__/
*.pyc
*.pyo
.venv/
dist/
*.egg-info/
.eggs/
data/
*.lock
```

- [ ] **Step 3: Create `start.sh`**

Create the file `/home/akshaysdnd/Projects/api-docs-mcp/start.sh`:

```bash
#!/usr/bin/env bash

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

log() { echo "$@" >&2; }

log "Starting api-docs-mcp server..."
exec uv run api-docs-mcp serve
```

Make it executable:

```bash
chmod +x start.sh
```

- [ ] **Step 4: Create all `__init__.py` files**

Create `/home/akshaysdnd/Projects/api-docs-mcp/api_docs_mcp/__init__.py`:

```python
"""API Documentation MCP Server — provides LLMs with up-to-date API docs via RAG."""

__version__ = "0.1.0"
```

Create these four empty `__init__.py` files (each with just a docstring):

`/home/akshaysdnd/Projects/api-docs-mcp/api_docs_mcp/embeddings/__init__.py`:
```python
"""Embedding model wrapper for sentence-transformers."""
```

`/home/akshaysdnd/Projects/api-docs-mcp/api_docs_mcp/storage/__init__.py`:
```python
"""ChromaDB vector store wrapper."""
```

`/home/akshaysdnd/Projects/api-docs-mcp/api_docs_mcp/ingestion/__init__.py`:
```python
"""Documentation ingestion pipeline: crawl, chunk, embed, store."""
```

`/home/akshaysdnd/Projects/api-docs-mcp/api_docs_mcp/retrieval/__init__.py`:
```python
"""Retrieval engine for semantic search over indexed documentation."""
```

- [ ] **Step 5: Install dependencies with uv**

```bash
cd /home/akshaysdnd/Projects/api-docs-mcp
uv sync
```

Expected: uv creates `.venv/`, resolves and installs all dependencies. This may take a few minutes on first run (sentence-transformers pulls PyTorch). Verify with:

```bash
uv run python -c "import mcp; import click; import chromadb; import sentence_transformers; print('All imports OK')"
```

Expected output: `All imports OK`

> **Note on crawl4ai:** After `uv sync`, crawl4ai may need its browser dependencies installed. Run:
> ```bash
> uv run crawl4ai-setup
> ```
> This installs the Playwright browsers that crawl4ai uses internally. If this command doesn't exist in the installed version, try:
> ```bash
> uv run python -m crawl4ai.install
> ```
> If neither works, try:
> ```bash
> uv run playwright install chromium
> ```

- [ ] **Step 6: Commit**

```bash
cd /home/akshaysdnd/Projects/api-docs-mcp
git add pyproject.toml .gitignore start.sh api_docs_mcp/
git commit -m "feat: project scaffolding with all dependencies"
```

---

### Task 2: Embedding Model Wrapper

**Files:**
- Create: `api_docs_mcp/embeddings/model.py`

**Interfaces:**
- Consumes: Nothing (leaf module).
- Produces:
  - `EmbeddingModel.load() -> EmbeddingModel` — class method, loads the sentence-transformers model
  - `EmbeddingModel.embed(texts: list[str]) -> list[list[float]]` — embeds a list of strings, returns list of 384-dim float vectors
  - `EmbeddingModel.embed_query(text: str) -> list[float]` — convenience method for a single query string

- [ ] **Step 1: Create `api_docs_mcp/embeddings/model.py`**

Create the file `/home/akshaysdnd/Projects/api-docs-mcp/api_docs_mcp/embeddings/model.py`:

```python
"""Sentence-transformers embedding model wrapper.

Loads all-MiniLM-L6-v2 (384-dim) lazily on first use.
The model is ~80MB and auto-downloaded on first run.
"""

from __future__ import annotations

import sys
from sentence_transformers import SentenceTransformer

_MODEL_NAME = "all-MiniLM-L6-v2"
_BATCH_SIZE = 32


class EmbeddingModel:
    """Wrapper around sentence-transformers for text embedding."""

    def __init__(self, model: SentenceTransformer) -> None:
        self._model = model

    @classmethod
    def load(cls) -> EmbeddingModel:
        """Load the embedding model. Downloads on first run (~80MB).

        Returns:
            An initialized EmbeddingModel ready for embedding.
        """
        print(f"Loading embedding model '{_MODEL_NAME}'...", file=sys.stderr)
        model = SentenceTransformer(_MODEL_NAME)
        print("Embedding model loaded.", file=sys.stderr)
        return cls(model)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of text strings into 384-dim vectors.

        Args:
            texts: List of strings to embed.

        Returns:
            List of embedding vectors (each a list of 384 floats).
        """
        embeddings = self._model.encode(
            texts,
            batch_size=_BATCH_SIZE,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return embeddings.tolist()

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string.

        Args:
            text: The query string.

        Returns:
            A single 384-dim embedding vector.
        """
        return self.embed([text])[0]
```

- [ ] **Step 2: Verify the model loads and embeds**

```bash
cd /home/akshaysdnd/Projects/api-docs-mcp
uv run python -c "
from api_docs_mcp.embeddings.model import EmbeddingModel
m = EmbeddingModel.load()
vecs = m.embed(['hello world', 'test embedding'])
print(f'Vectors: {len(vecs)}, Dims: {len(vecs[0])}')
q = m.embed_query('single query')
print(f'Query dims: {len(q)}')
"
```

Expected output (first run may take longer due to model download):
```
Loading embedding model 'all-MiniLM-L6-v2'...
Embedding model loaded.
Vectors: 2, Dims: 384
Query dims: 384
```

- [ ] **Step 3: Commit**

```bash
cd /home/akshaysdnd/Projects/api-docs-mcp
git add api_docs_mcp/embeddings/model.py
git commit -m "feat: embedding model wrapper (sentence-transformers)"
```

---

### Task 3: ChromaDB Vector Store

**Files:**
- Create: `api_docs_mcp/storage/vector_store.py`

**Interfaces:**
- Consumes: Nothing (leaf module — receives embeddings as raw lists from callers).
- Produces:
  - `VectorStore(data_dir: str | None = None)` — init, creates/opens ChromaDB persistent client
  - `VectorStore.upsert(collection_name: str, ids: list[str], documents: list[str], embeddings: list[list[float]], metadatas: list[dict]) -> None`
  - `VectorStore.query(collection_name: str, query_embedding: list[float], top_k: int = 5, where: dict | None = None, where_document: dict | None = None) -> QueryResult` — returns `QueryResult` dataclass
  - `VectorStore.delete_by_metadata(collection_name: str, where: dict) -> int` — deletes matching docs, returns count
  - `VectorStore.list_collections() -> list[CollectionInfo]` — returns collection names and counts
  - `VectorStore.get_collection_metadata(collection_name: str, group_by: str = "library") -> list[SourceInfo]` — returns grouped metadata stats
  - `QueryResult` dataclass with fields: `ids`, `documents`, `metadatas`, `distances`
  - `CollectionInfo` dataclass with fields: `name`, `count`
  - `SourceInfo` dataclass with fields: `library`, `version`, `source_url`, `chunk_count`

- [ ] **Step 1: Create `api_docs_mcp/storage/vector_store.py`**

Create the file `/home/akshaysdnd/Projects/api-docs-mcp/api_docs_mcp/storage/vector_store.py`:

```python
"""ChromaDB vector store wrapper.

Manages persistent collections (one per programming language).
Data stored at ~/.local/share/api-docs-mcp/ by default.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import chromadb


def _default_data_dir() -> str:
    """Return the default data directory path (XDG-compliant)."""
    return os.path.join(
        os.environ.get("XDG_DATA_HOME", os.path.expanduser("~/.local/share")),
        "api-docs-mcp",
    )


@dataclass
class QueryResult:
    """Results from a vector similarity search."""

    ids: list[str] = field(default_factory=list)
    documents: list[str] = field(default_factory=list)
    metadatas: list[dict] = field(default_factory=list)
    distances: list[float] = field(default_factory=list)


@dataclass
class CollectionInfo:
    """Summary info for a ChromaDB collection."""

    name: str
    count: int


@dataclass
class SourceInfo:
    """Summary info for an indexed documentation source."""

    library: str
    version: str
    source_url: str
    chunk_count: int


class VectorStore:
    """ChromaDB persistent vector store wrapper."""

    def __init__(self, data_dir: str | None = None) -> None:
        """Initialize the vector store.

        Args:
            data_dir: Directory for ChromaDB persistence.
                      Defaults to ~/.local/share/api-docs-mcp/
        """
        self._data_dir = data_dir or _default_data_dir()
        Path(self._data_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=self._data_dir)

    def _get_or_create_collection(self, name: str) -> chromadb.Collection:
        """Get or create a collection by name.

        Args:
            name: Collection name (typically a language like 'rust', 'python').

        Returns:
            A ChromaDB Collection object.
        """
        return self._client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(
        self,
        collection_name: str,
        ids: list[str],
        documents: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict],
    ) -> None:
        """Insert or update documents in a collection.

        Args:
            collection_name: Name of the collection (language).
            ids: Unique IDs for each document chunk.
            documents: The text content of each chunk.
            embeddings: Pre-computed embedding vectors.
            metadatas: Metadata dicts for each chunk.
        """
        collection = self._get_or_create_collection(collection_name)
        # ChromaDB has a batch size limit; process in chunks of 5000
        batch_size = 5000
        for i in range(0, len(ids), batch_size):
            end = i + batch_size
            collection.upsert(
                ids=ids[i:end],
                documents=documents[i:end],
                embeddings=embeddings[i:end],
                metadatas=metadatas[i:end],
            )

    def query(
        self,
        collection_name: str,
        query_embedding: list[float],
        top_k: int = 5,
        where: dict | None = None,
        where_document: dict | None = None,
    ) -> QueryResult:
        """Query a collection for similar documents.

        Args:
            collection_name: Name of the collection (language).
            query_embedding: The query vector.
            top_k: Number of results to return.
            where: Optional metadata filter (e.g., {"library": "tokio"}).
            where_document: Optional document content filter
                            (e.g., {"$contains": "HashMap"}).

        Returns:
            QueryResult with matching documents, metadata, and distances.
        """
        try:
            collection = self._client.get_collection(collection_name)
        except Exception:
            return QueryResult()

        kwargs: dict = {
            "query_embeddings": [query_embedding],
            "n_results": min(top_k, collection.count()),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        if where_document:
            kwargs["where_document"] = where_document

        if collection.count() == 0:
            return QueryResult()

        results = collection.query(**kwargs)

        return QueryResult(
            ids=results["ids"][0] if results["ids"] else [],
            documents=results["documents"][0] if results["documents"] else [],
            metadatas=results["metadatas"][0] if results["metadatas"] else [],
            distances=results["distances"][0] if results["distances"] else [],
        )

    def delete_by_metadata(self, collection_name: str, where: dict) -> int:
        """Delete all documents matching a metadata filter.

        Args:
            collection_name: Name of the collection.
            where: Metadata filter (e.g., {"library": "tokio"}).

        Returns:
            Number of documents deleted.
        """
        try:
            collection = self._client.get_collection(collection_name)
        except Exception:
            return 0

        # Get matching IDs first
        matching = collection.get(where=where, include=[])
        count = len(matching["ids"])
        if count > 0:
            collection.delete(ids=matching["ids"])
        return count

    def list_collections(self) -> list[CollectionInfo]:
        """List all collections with their document counts.

        Returns:
            List of CollectionInfo with name and count.
        """
        collections = self._client.list_collections()
        result = []
        for name in collections:
            # list_collections returns collection names as strings in newer chromadb
            if isinstance(name, str):
                col = self._client.get_collection(name)
                result.append(CollectionInfo(name=name, count=col.count()))
            else:
                # Older chromadb returns Collection objects
                result.append(CollectionInfo(name=name.name, count=name.count()))
        return result

    def get_collection_metadata(
        self, collection_name: str, group_by: str = "library"
    ) -> list[SourceInfo]:
        """Get metadata statistics grouped by a field (default: library).

        Args:
            collection_name: Name of the collection.
            group_by: Metadata field to group by.

        Returns:
            List of SourceInfo with per-group statistics.
        """
        try:
            collection = self._client.get_collection(collection_name)
        except Exception:
            return []

        if collection.count() == 0:
            return []

        # Get all metadata (ChromaDB doesn't have GROUP BY, so we do it in Python)
        all_data = collection.get(include=["metadatas"])
        metadatas = all_data["metadatas"] or []

        # Group by the specified field
        groups: dict[str, dict] = {}
        for meta in metadatas:
            key = meta.get(group_by, "unknown")
            if key not in groups:
                groups[key] = {
                    "library": key,
                    "version": meta.get("version", "latest"),
                    "source_url": meta.get("source_url", ""),
                    "chunk_count": 0,
                }
            groups[key]["chunk_count"] += 1
            # Keep the first source_url we see (they should all be from the same root)
            if not groups[key]["source_url"] and meta.get("source_url"):
                groups[key]["source_url"] = meta["source_url"]

        return [
            SourceInfo(
                library=g["library"],
                version=g["version"],
                source_url=g["source_url"],
                chunk_count=g["chunk_count"],
            )
            for g in groups.values()
        ]

    def collection_exists(self, name: str) -> bool:
        """Check if a collection exists.

        Args:
            name: Collection name.

        Returns:
            True if the collection exists.
        """
        try:
            self._client.get_collection(name)
            return True
        except Exception:
            return False
```

- [ ] **Step 2: Verify ChromaDB operations work**

```bash
cd /home/akshaysdnd/Projects/api-docs-mcp
uv run python -c "
import tempfile, os
from api_docs_mcp.storage.vector_store import VectorStore

# Use a temp dir for testing
with tempfile.TemporaryDirectory() as tmp:
    store = VectorStore(data_dir=tmp)

    # Upsert
    store.upsert(
        collection_name='test_lang',
        ids=['chunk_1', 'chunk_2'],
        documents=['Hello world doc', 'Another doc about testing'],
        embeddings=[[0.1] * 384, [0.2] * 384],
        metadatas=[
            {'library': 'std', 'version': '1.0', 'source_url': 'http://example.com', 'has_code': False},
            {'library': 'std', 'version': '1.0', 'source_url': 'http://example.com', 'has_code': True},
        ],
    )

    # List
    cols = store.list_collections()
    print(f'Collections: {[(c.name, c.count) for c in cols]}')

    # Query
    result = store.query('test_lang', query_embedding=[0.1] * 384, top_k=2)
    print(f'Query results: {len(result.ids)} docs')

    # Collection metadata
    sources = store.get_collection_metadata('test_lang')
    print(f'Sources: {[(s.library, s.chunk_count) for s in sources]}')

    # Delete
    deleted = store.delete_by_metadata('test_lang', where={'library': 'std'})
    print(f'Deleted: {deleted}')

print('All VectorStore operations OK')
"
```

Expected output:
```
Collections: [('test_lang', 2)]
Query results: 2 docs
Sources: [('std', 2)]
Deleted: 2
All VectorStore operations OK
```

- [ ] **Step 3: Commit**

```bash
cd /home/akshaysdnd/Projects/api-docs-mcp
git add api_docs_mcp/storage/vector_store.py
git commit -m "feat: ChromaDB vector store wrapper"
```

---

### Task 4: Hybrid Document Chunker

**Files:**
- Create: `api_docs_mcp/ingestion/chunker.py`

**Interfaces:**
- Consumes: Nothing (pure function, takes markdown text as input).
- Produces:
  - `Chunk` dataclass with fields: `text: str`, `heading_path: str`, `has_code: bool`, `chunk_index: int`
  - `chunk_document(markdown: str, max_chunk_tokens: int = 1500, min_chunk_tokens: int = 50, overlap_tokens: int = 100) -> list[Chunk]`

- [ ] **Step 1: Create `api_docs_mcp/ingestion/chunker.py`**

Create the file `/home/akshaysdnd/Projects/api-docs-mcp/api_docs_mcp/ingestion/chunker.py`:

```python
"""Hybrid document chunker for markdown API documentation.

Strategy:
1. Split on h1/h2/h3 headings to preserve logical structure.
2. Build a breadcrumb heading path for each section (e.g., "std > HashMap > insert").
3. If a section exceeds max_chunk_tokens, sub-split at paragraph boundaries with overlap.
4. Skip chunks smaller than min_chunk_tokens.
5. Detect code blocks and tag chunks with has_code=True.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Chunk:
    """A single chunk of documentation text."""

    text: str
    heading_path: str
    has_code: bool
    chunk_index: int


def _estimate_tokens(text: str) -> int:
    """Rough token count estimate (~4 chars per token for English)."""
    return len(text) // 4


def _has_code_block(text: str) -> bool:
    """Check if text contains a fenced code block."""
    return "```" in text


def _split_by_headings(markdown: str) -> list[tuple[str, int, str]]:
    """Split markdown into sections by h1/h2/h3 headings.

    Returns:
        List of (heading_text, heading_level, section_content) tuples.
        The first element may have heading_text="" if content precedes any heading.
    """
    # Match lines starting with #, ##, or ###
    heading_pattern = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)

    sections: list[tuple[str, int, str]] = []
    last_end = 0
    last_heading = ""
    last_level = 0

    for match in heading_pattern.finditer(markdown):
        # Capture content before this heading as the previous section
        content = markdown[last_end : match.start()].strip()
        if content or last_heading:
            sections.append((last_heading, last_level, content))

        last_heading = match.group(2).strip()
        last_level = len(match.group(1))
        last_end = match.end()

    # Capture remaining content after the last heading
    remaining = markdown[last_end:].strip()
    if remaining or last_heading:
        sections.append((last_heading, last_level, remaining))

    return sections


def _build_heading_paths(
    sections: list[tuple[str, int, str]],
) -> list[tuple[str, str]]:
    """Build breadcrumb heading paths for each section.

    For example, if sections are:
        h1: "std", h2: "collections", h3: "HashMap"
    The path for HashMap's content would be: "std > collections > HashMap"

    Returns:
        List of (heading_path, section_content) tuples.
    """
    heading_stack: list[tuple[int, str]] = []
    result: list[tuple[str, str]] = []

    for heading, level, content in sections:
        if heading:
            # Pop headings at same or deeper level
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, heading))

        path = " > ".join(h[1] for h in heading_stack) if heading_stack else ""
        result.append((path, content))

    return result


def _sub_split(
    text: str,
    max_tokens: int,
    overlap_tokens: int,
) -> list[str]:
    """Split text at paragraph boundaries if it exceeds max_tokens.

    Args:
        text: The text to potentially split.
        max_tokens: Maximum tokens per sub-chunk.
        overlap_tokens: Token overlap between consecutive sub-chunks.

    Returns:
        List of text sub-chunks.
    """
    if _estimate_tokens(text) <= max_tokens:
        return [text]

    # Split on double newlines (paragraph boundaries)
    paragraphs = re.split(r"\n\n+", text)
    if len(paragraphs) <= 1:
        # Can't split by paragraph; return as-is (oversized but coherent)
        return [text]

    chunks: list[str] = []
    current_paragraphs: list[str] = []
    current_tokens = 0

    for para in paragraphs:
        para_tokens = _estimate_tokens(para)

        if current_tokens + para_tokens > max_tokens and current_paragraphs:
            # Emit current chunk
            chunks.append("\n\n".join(current_paragraphs))

            # Keep overlap: walk backwards through current_paragraphs
            overlap_paras: list[str] = []
            overlap_count = 0
            for p in reversed(current_paragraphs):
                p_tokens = _estimate_tokens(p)
                if overlap_count + p_tokens > overlap_tokens:
                    break
                overlap_paras.insert(0, p)
                overlap_count += p_tokens

            current_paragraphs = overlap_paras
            current_tokens = overlap_count

        current_paragraphs.append(para)
        current_tokens += para_tokens

    # Emit final chunk
    if current_paragraphs:
        chunks.append("\n\n".join(current_paragraphs))

    return chunks


def chunk_document(
    markdown: str,
    max_chunk_tokens: int = 1500,
    min_chunk_tokens: int = 50,
    overlap_tokens: int = 100,
) -> list[Chunk]:
    """Chunk a markdown document using hybrid heading + size strategy.

    Args:
        markdown: The markdown text to chunk.
        max_chunk_tokens: Maximum tokens per chunk before sub-splitting.
        min_chunk_tokens: Minimum tokens; smaller chunks are skipped.
        overlap_tokens: Token overlap when sub-splitting large sections.

    Returns:
        List of Chunk objects with text, heading_path, has_code, and chunk_index.
    """
    if not markdown or not markdown.strip():
        return []

    sections = _split_by_headings(markdown)
    headed_sections = _build_heading_paths(sections)

    chunks: list[Chunk] = []
    chunk_index = 0

    for heading_path, content in headed_sections:
        if not content.strip():
            continue

        # Prepend heading path as breadcrumb prefix for better embedding context
        prefix = f"{heading_path}: " if heading_path else ""

        sub_chunks = _sub_split(content, max_chunk_tokens, overlap_tokens)

        for sub_text in sub_chunks:
            full_text = f"{prefix}{sub_text}" if prefix else sub_text

            if _estimate_tokens(full_text) < min_chunk_tokens:
                continue

            chunks.append(
                Chunk(
                    text=full_text,
                    heading_path=heading_path,
                    has_code=_has_code_block(sub_text),
                    chunk_index=chunk_index,
                )
            )
            chunk_index += 1

    return chunks
```

- [ ] **Step 2: Verify chunker works**

```bash
cd /home/akshaysdnd/Projects/api-docs-mcp
uv run python -c "
from api_docs_mcp.ingestion.chunker import chunk_document

test_md = '''
# std

Overview of the standard library.

## collections

Collection types for Rust.

### HashMap

A hash map implementation.

\`\`\`rust
use std::collections::HashMap;
let mut map = HashMap::new();
map.insert(\"key\", \"value\");
\`\`\`

### Vec

A growable array type.

Vectors are the most commonly used collection.
They store values in contiguous memory.
'''

chunks = chunk_document(test_md)
for c in chunks:
    print(f'[{c.chunk_index}] path=\"{c.heading_path}\" has_code={c.has_code} tokens~{len(c.text)//4}')
    print(f'    text preview: {c.text[:80]}...')
    print()
"
```

Expected: Multiple chunks with correct heading paths like `"std > collections > HashMap"` and `has_code=True` for the HashMap chunk.

- [ ] **Step 3: Commit**

```bash
cd /home/akshaysdnd/Projects/api-docs-mcp
git add api_docs_mcp/ingestion/chunker.py
git commit -m "feat: hybrid heading+size document chunker"
```

---

### Task 5: crawl4ai Crawler Wrapper

**Files:**
- Create: `api_docs_mcp/ingestion/crawler.py`

**Interfaces:**
- Consumes: Nothing (leaf module).
- Produces:
  - `CrawlResult` dataclass with fields: `url: str`, `markdown: str`, `title: str`
  - `async crawl_documentation(start_url: str, max_pages: int = 200, max_depth: int = 3) -> list[CrawlResult]` — crawls a doc site, returns list of pages as markdown

- [ ] **Step 1: Create `api_docs_mcp/ingestion/crawler.py`**

Create the file `/home/akshaysdnd/Projects/api-docs-mcp/api_docs_mcp/ingestion/crawler.py`:

```python
"""crawl4ai wrapper for crawling documentation sites.

Crawls a documentation site starting from a root URL, following links
that stay within the same URL path prefix. Returns clean markdown content
for each page.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from urllib.parse import urlparse, urljoin

from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode


@dataclass
class CrawlResult:
    """A single crawled documentation page."""

    url: str
    markdown: str
    title: str


async def crawl_documentation(
    start_url: str,
    max_pages: int = 200,
    max_depth: int = 3,
) -> list[CrawlResult]:
    """Crawl a documentation site and extract markdown content.

    Follows links that stay within the same domain and path prefix as the
    start_url. For example, starting at https://docs.python.org/3/library/
    will only follow links under /3/library/.

    Args:
        start_url: The root URL to start crawling from.
        max_pages: Maximum number of pages to crawl.
        max_depth: Maximum link depth from the starting URL.

    Returns:
        List of CrawlResult with url, markdown content, and title.
    """
    parsed_start = urlparse(start_url)
    base_domain = parsed_start.netloc
    base_path = parsed_start.path.rstrip("/")

    def _is_same_scope(url: str) -> bool:
        """Check if a URL is within the same domain and path prefix."""
        parsed = urlparse(url)
        if parsed.netloc != base_domain:
            return False
        # Must be under the same path prefix
        return parsed.path.startswith(base_path)

    visited: set[str] = set()
    results: list[CrawlResult] = []
    # Queue entries: (url, depth)
    queue: list[tuple[str, int]] = [(start_url, 0)]

    browser_config = BrowserConfig(
        headless=True,
        verbose=False,
    )
    crawl_config = CrawlerRunConfig(
        cache_mode=CacheMode.BYPASS,
        wait_until="domcontentloaded",
    )

    print(f"Starting crawl of {start_url}", file=sys.stderr)
    print(f"  Scope: {base_domain}{base_path}/*", file=sys.stderr)
    print(f"  Max pages: {max_pages}, Max depth: {max_depth}", file=sys.stderr)

    async with AsyncWebCrawler(config=browser_config) as crawler:
        while queue and len(results) < max_pages:
            url, depth = queue.pop(0)

            # Normalize URL (strip fragment and trailing slash for dedup)
            parsed = urlparse(url)
            normalized = f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}"
            if normalized in visited:
                continue
            visited.add(normalized)

            try:
                result = await crawler.arun(url=url, config=crawl_config)

                if not result.success:
                    print(f"  SKIP (failed): {url}", file=sys.stderr)
                    continue

                markdown = result.markdown_v2.raw_markdown if hasattr(result, 'markdown_v2') and result.markdown_v2 else result.markdown
                if not markdown or len(markdown.strip()) < 100:
                    print(f"  SKIP (too short): {url}", file=sys.stderr)
                    continue

                title = result.metadata.get("title", "") if result.metadata else ""
                results.append(CrawlResult(url=url, markdown=markdown, title=title))
                print(
                    f"  [{len(results)}/{max_pages}] Crawled: {url} "
                    f"({len(markdown)} chars)",
                    file=sys.stderr,
                )

                # Extract and queue links if we haven't reached max depth
                if depth < max_depth and result.links:
                    internal_links = result.links.get("internal", [])
                    for link_info in internal_links:
                        href = link_info.get("href", "") if isinstance(link_info, dict) else str(link_info)
                        if not href:
                            continue
                        absolute_url = urljoin(url, href)
                        # Strip fragment
                        abs_parsed = urlparse(absolute_url)
                        clean_url = f"{abs_parsed.scheme}://{abs_parsed.netloc}{abs_parsed.path}"
                        if _is_same_scope(clean_url) and clean_url not in visited:
                            queue.append((clean_url, depth + 1))

            except Exception as e:
                print(f"  ERROR: {url}: {e}", file=sys.stderr)
                continue

    print(
        f"Crawl complete: {len(results)} pages crawled, "
        f"{len(visited) - len(results)} skipped",
        file=sys.stderr,
    )
    return results
```

- [ ] **Step 2: Verify crawler works with a small test**

```bash
cd /home/akshaysdnd/Projects/api-docs-mcp
uv run python -c "
import asyncio
from api_docs_mcp.ingestion.crawler import crawl_documentation

async def test():
    results = await crawl_documentation(
        'https://docs.python.org/3/library/json.html',
        max_pages=2,
        max_depth=0,
    )
    print(f'Crawled {len(results)} pages')
    for r in results:
        print(f'  - {r.url}: {len(r.markdown)} chars, title=\"{r.title}\"')

asyncio.run(test())
"
```

Expected: Should crawl 1-2 pages and print their sizes. The exact output depends on network access and the site's response. If `crawl4ai` has issues, check the browser setup note from Task 1, Step 5.

- [ ] **Step 3: Commit**

```bash
cd /home/akshaysdnd/Projects/api-docs-mcp
git add api_docs_mcp/ingestion/crawler.py
git commit -m "feat: crawl4ai documentation crawler wrapper"
```

---

### Task 6: Ingestion Processor (Orchestrator)

**Files:**
- Create: `api_docs_mcp/ingestion/processor.py`

**Interfaces:**
- Consumes:
  - `crawl_documentation(start_url, max_pages, max_depth) -> list[CrawlResult]` from `api_docs_mcp.ingestion.crawler`
  - `chunk_document(markdown, ...) -> list[Chunk]` from `api_docs_mcp.ingestion.chunker`
  - `EmbeddingModel.embed(texts) -> list[list[float]]` from `api_docs_mcp.embeddings.model`
  - `VectorStore.upsert(collection_name, ids, documents, embeddings, metadatas)` from `api_docs_mcp.storage.vector_store`
- Produces:
  - `IngestionResult` dataclass with fields: `pages_crawled: int`, `pages_skipped: int`, `chunks_stored: int`, `language: str`, `library: str`
  - `async ingest_documentation(url: str, language: str, library: str, version: str = "latest", max_pages: int = 200, max_depth: int = 3, embedding_model: EmbeddingModel | None = None, vector_store: VectorStore | None = None) -> IngestionResult`

- [ ] **Step 1: Create `api_docs_mcp/ingestion/processor.py`**

Create the file `/home/akshaysdnd/Projects/api-docs-mcp/api_docs_mcp/ingestion/processor.py`:

```python
"""Ingestion processor: orchestrates crawl -> chunk -> embed -> store.

This module ties together the crawler, chunker, embedding model, and
vector store into a single pipeline.
"""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass

from api_docs_mcp.ingestion.crawler import crawl_documentation
from api_docs_mcp.ingestion.chunker import chunk_document
from api_docs_mcp.embeddings.model import EmbeddingModel
from api_docs_mcp.storage.vector_store import VectorStore


@dataclass
class IngestionResult:
    """Summary of an ingestion run."""

    pages_crawled: int
    pages_skipped: int
    chunks_stored: int
    language: str
    library: str


def _make_chunk_id(source_url: str, chunk_index: int) -> str:
    """Generate a deterministic chunk ID for deduplication.

    Args:
        source_url: The URL the chunk was extracted from.
        chunk_index: The index of the chunk within that page.

    Returns:
        A hex string ID.
    """
    raw = f"{source_url}::chunk_{chunk_index}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


async def ingest_documentation(
    url: str,
    language: str,
    library: str,
    version: str = "latest",
    max_pages: int = 200,
    max_depth: int = 3,
    embedding_model: EmbeddingModel | None = None,
    vector_store: VectorStore | None = None,
) -> IngestionResult:
    """Run the full ingestion pipeline: crawl -> chunk -> embed -> store.

    Args:
        url: Root URL of the documentation site to crawl.
        language: Programming language (e.g., 'rust', 'python').
        library: Library name (e.g., 'std', 'tokio').
        version: Version string (default: 'latest').
        max_pages: Maximum pages to crawl.
        max_depth: Maximum link-following depth.
        embedding_model: Pre-loaded EmbeddingModel (created if None).
        vector_store: Pre-initialized VectorStore (created if None).

    Returns:
        IngestionResult with statistics about the run.
    """
    # Initialize components if not provided
    if embedding_model is None:
        embedding_model = EmbeddingModel.load()
    if vector_store is None:
        vector_store = VectorStore()

    # --- Phase 1: Crawl ---
    print(f"\n{'='*50}", file=sys.stderr)
    print(f"Phase 1/3: Crawling {url}", file=sys.stderr)
    print(f"{'='*50}", file=sys.stderr)

    pages = await crawl_documentation(
        start_url=url,
        max_pages=max_pages,
        max_depth=max_depth,
    )

    if not pages:
        print("ERROR: No pages crawled. Check the URL.", file=sys.stderr)
        return IngestionResult(
            pages_crawled=0,
            pages_skipped=0,
            chunks_stored=0,
            language=language,
            library=library,
        )

    # --- Phase 2: Chunk ---
    print(f"\n{'='*50}", file=sys.stderr)
    print(f"Phase 2/3: Chunking {len(pages)} pages", file=sys.stderr)
    print(f"{'='*50}", file=sys.stderr)

    all_ids: list[str] = []
    all_documents: list[str] = []
    all_metadatas: list[dict] = []
    global_chunk_idx = 0

    for page in pages:
        chunks = chunk_document(page.markdown)
        for chunk in chunks:
            chunk_id = _make_chunk_id(page.url, global_chunk_idx)
            all_ids.append(chunk_id)
            all_documents.append(chunk.text)
            all_metadatas.append(
                {
                    "language": language,
                    "library": library,
                    "version": version,
                    "source_url": page.url,
                    "heading_path": chunk.heading_path,
                    "has_code": chunk.has_code,
                }
            )
            global_chunk_idx += 1

    print(
        f"Generated {len(all_documents)} chunks from {len(pages)} pages",
        file=sys.stderr,
    )

    if not all_documents:
        print("WARNING: No chunks generated.", file=sys.stderr)
        return IngestionResult(
            pages_crawled=len(pages),
            pages_skipped=0,
            chunks_stored=0,
            language=language,
            library=library,
        )

    # --- Phase 3: Embed & Store ---
    print(f"\n{'='*50}", file=sys.stderr)
    print(f"Phase 3/3: Embedding and storing {len(all_documents)} chunks", file=sys.stderr)
    print(f"{'='*50}", file=sys.stderr)

    # Batch embed
    batch_size = 32
    all_embeddings: list[list[float]] = []
    for i in range(0, len(all_documents), batch_size):
        batch = all_documents[i : i + batch_size]
        embeddings = embedding_model.embed(batch)
        all_embeddings.extend(embeddings)
        print(
            f"  Embedded {min(i + batch_size, len(all_documents))}/{len(all_documents)} chunks",
            file=sys.stderr,
        )

    # Store in ChromaDB (collection name = language)
    vector_store.upsert(
        collection_name=language,
        ids=all_ids,
        documents=all_documents,
        embeddings=all_embeddings,
        metadatas=all_metadatas,
    )

    print(f"\nIngestion complete!", file=sys.stderr)
    print(f"  Language: {language}", file=sys.stderr)
    print(f"  Library: {library} (v{version})", file=sys.stderr)
    print(f"  Pages crawled: {len(pages)}", file=sys.stderr)
    print(f"  Chunks stored: {len(all_documents)}", file=sys.stderr)

    return IngestionResult(
        pages_crawled=len(pages),
        pages_skipped=0,
        chunks_stored=len(all_documents),
        language=language,
        library=library,
    )
```

- [ ] **Step 2: Verify the full pipeline**

This is a heavier test that actually crawls, embeds, and stores. Use a single page to keep it fast:

```bash
cd /home/akshaysdnd/Projects/api-docs-mcp
uv run python -c "
import asyncio
from api_docs_mcp.ingestion.processor import ingest_documentation

async def test():
    result = await ingest_documentation(
        url='https://docs.python.org/3/library/json.html',
        language='python',
        library='standard',
        version='3.12',
        max_pages=1,
        max_depth=0,
    )
    print(f'\nResult: {result.pages_crawled} pages, {result.chunks_stored} chunks')

asyncio.run(test())
"
```

Expected: Should crawl 1 page, generate multiple chunks, embed them, and store them. Check that `chunks_stored > 0`.

- [ ] **Step 3: Commit**

```bash
cd /home/akshaysdnd/Projects/api-docs-mcp
git add api_docs_mcp/ingestion/processor.py
git commit -m "feat: ingestion processor (crawl -> chunk -> embed -> store)"
```

---

### Task 7: Retrieval Engine

**Files:**
- Create: `api_docs_mcp/retrieval/engine.py`

**Interfaces:**
- Consumes:
  - `EmbeddingModel.embed_query(text) -> list[float]` from `api_docs_mcp.embeddings.model`
  - `VectorStore.query(collection_name, query_embedding, top_k, where, where_document) -> QueryResult` from `api_docs_mcp.storage.vector_store`
  - `VectorStore.list_collections() -> list[CollectionInfo]` from `api_docs_mcp.storage.vector_store`
  - `VectorStore.get_collection_metadata(collection_name) -> list[SourceInfo]` from `api_docs_mcp.storage.vector_store`
  - `VectorStore.collection_exists(name) -> bool` from `api_docs_mcp.storage.vector_store`
- Produces:
  - `RetrievalEngine(embedding_model: EmbeddingModel, vector_store: VectorStore)` — init
  - `RetrievalEngine.search(query, language, library, top_k) -> str` — formatted search results
  - `RetrievalEngine.search_code_examples(query, language, library, top_k) -> str` — code-only search
  - `RetrievalEngine.lookup_symbol(symbol, language, library) -> str` — exact symbol lookup
  - `RetrievalEngine.list_sources(language) -> str` — formatted source listing

- [ ] **Step 1: Create `api_docs_mcp/retrieval/engine.py`**

Create the file `/home/akshaysdnd/Projects/api-docs-mcp/api_docs_mcp/retrieval/engine.py`:

```python
"""Retrieval engine for semantic search over indexed documentation.

Handles query embedding, ChromaDB filtered search, and result formatting
for all search-related MCP tools.
"""

from __future__ import annotations

from api_docs_mcp.embeddings.model import EmbeddingModel
from api_docs_mcp.storage.vector_store import VectorStore


class RetrievalEngine:
    """Semantic search engine for indexed API documentation."""

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: VectorStore,
    ) -> None:
        """Initialize the retrieval engine.

        Args:
            embedding_model: Loaded EmbeddingModel for query embedding.
            vector_store: Initialized VectorStore for similarity search.
        """
        self._model = embedding_model
        self._store = vector_store

    def _check_collection(self, language: str) -> str | None:
        """Check if a collection exists for the given language.

        Returns:
            Error message string if collection doesn't exist, None if it does.
        """
        if not self._store.collection_exists(language):
            available = self._store.list_collections()
            if available:
                names = ", ".join(c.name for c in available)
                return (
                    f"No documentation indexed for '{language}'. "
                    f"Available languages: {names}. "
                    f"Use add_documentation to index docs first."
                )
            return (
                f"No documentation indexed for '{language}'. "
                f"No documentation has been indexed yet. "
                f"Use add_documentation to index docs first."
            )
        return None

    def _format_results(
        self,
        query_result,
        total_label: str = "results",
    ) -> str:
        """Format query results into a readable string.

        Args:
            query_result: QueryResult from the vector store.
            total_label: Label for the results (e.g., "results", "code examples").

        Returns:
            Formatted string with numbered results.
        """
        if not query_result.ids:
            return f"No {total_label} found."

        lines: list[str] = []
        total = len(query_result.ids)

        for i, (doc, meta, dist) in enumerate(
            zip(
                query_result.documents,
                query_result.metadatas,
                query_result.distances,
            ),
            1,
        ):
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity score: 1 - (distance / 2)
            similarity = 1 - (dist / 2)
            heading = meta.get("heading_path", "")
            source = meta.get("source_url", "")
            library = meta.get("library", "")
            version = meta.get("version", "")

            header = f"[{i}/{total}]"
            if heading:
                header += f" {heading}"
            header += f" (score: {similarity:.2f})"

            lines.append(header)
            if source:
                lib_info = f"{library}" if library else ""
                if version and version != "latest":
                    lib_info += f" v{version}"
                if lib_info:
                    lines.append(f"Source: {source} ({lib_info})")
                else:
                    lines.append(f"Source: {source}")
            lines.append("")
            lines.append(doc)
            lines.append("---")

        return "\n".join(lines)

    def search(
        self,
        query: str,
        language: str,
        library: str | None = None,
        top_k: int = 5,
    ) -> str:
        """Search indexed documentation for a query.

        Args:
            query: Search query (e.g., "how to iterate over a hashmap").
            language: Programming language to search in.
            library: Optional library filter.
            top_k: Number of results to return (max 20).

        Returns:
            Formatted string of search results.
        """
        error = self._check_collection(language)
        if error:
            return error

        top_k = min(max(top_k, 1), 20)
        query_embedding = self._model.embed_query(query)

        where = {"library": library} if library else None

        result = self._store.query(
            collection_name=language,
            query_embedding=query_embedding,
            top_k=top_k,
            where=where,
        )

        return self._format_results(result, "results")

    def search_code_examples(
        self,
        query: str,
        language: str,
        library: str | None = None,
        top_k: int = 5,
    ) -> str:
        """Search specifically for code examples in indexed documentation.

        Args:
            query: What to find examples for.
            language: Programming language.
            library: Optional library filter.
            top_k: Number of results.

        Returns:
            Formatted string of code example results.
        """
        error = self._check_collection(language)
        if error:
            return error

        top_k = min(max(top_k, 1), 20)
        query_embedding = self._model.embed_query(query)

        where: dict | None = None
        if library:
            where = {"$and": [{"library": library}, {"has_code": True}]}
        else:
            where = {"has_code": True}

        result = self._store.query(
            collection_name=language,
            query_embedding=query_embedding,
            top_k=top_k,
            where=where,
        )

        return self._format_results(result, "code examples")

    def lookup_symbol(
        self,
        symbol: str,
        language: str,
        library: str | None = None,
    ) -> str:
        """Look up a specific API symbol by exact name.

        First tries exact document match, then falls back to semantic search.

        Args:
            symbol: Symbol name (e.g., "HashMap::insert", "os.path.join").
            language: Programming language.
            library: Optional library filter.

        Returns:
            Formatted string of matching results.
        """
        error = self._check_collection(language)
        if error:
            return error

        query_embedding = self._model.embed_query(symbol)

        where = {"library": library} if library else None

        # First: try exact document match
        result = self._store.query(
            collection_name=language,
            query_embedding=query_embedding,
            top_k=5,
            where=where,
            where_document={"$contains": symbol},
        )

        if result.ids:
            return self._format_results(result, "symbol matches")

        # Fallback: semantic search
        result = self._store.query(
            collection_name=language,
            query_embedding=query_embedding,
            top_k=5,
            where=where,
        )

        if result.ids:
            header = f"No exact match found for '{symbol}'. Closest results:\n---\n"
            return header + self._format_results(result, "results")

        return f"No results found for symbol '{symbol}' in {language}."

    def list_sources(self, language: str | None = None) -> str:
        """List all indexed documentation sources.

        Args:
            language: Optional language filter.

        Returns:
            Formatted string listing all indexed sources.
        """
        collections = self._store.list_collections()
        if not collections:
            return "No documentation has been indexed yet. Use add_documentation to get started."

        if language:
            collections = [c for c in collections if c.name == language]
            if not collections:
                all_names = ", ".join(
                    c.name for c in self._store.list_collections()
                )
                return (
                    f"No documentation indexed for '{language}'. "
                    f"Available languages: {all_names}"
                )

        lines: list[str] = ["Indexed Documentation Sources", "=" * 30, ""]
        total_chunks = 0
        total_libraries = 0

        for col in sorted(collections, key=lambda c: c.name):
            lines.append(f"{col.name}:")
            sources = self._store.get_collection_metadata(col.name)
            for src in sources:
                version_str = f" (v{src.version})" if src.version != "latest" else ""
                url_str = f" from {src.source_url}" if src.source_url else ""
                lines.append(
                    f"  - {src.library}{version_str} — "
                    f"{src.chunk_count:,} chunks{url_str}"
                )
                total_chunks += src.chunk_count
                total_libraries += 1
            lines.append("")

        lines.append("-" * 30)
        lines.append(
            f"Total: {total_chunks:,} chunks across "
            f"{len(collections)} language(s), {total_libraries} library/libraries"
        )

        return "\n".join(lines)
```

- [ ] **Step 2: Verify retrieval engine**

This test requires data from Task 6's test. If you ran Task 6's verification, the python/standard data should be in `~/.local/share/api-docs-mcp/`. Otherwise, run Task 6's verification first.

```bash
cd /home/akshaysdnd/Projects/api-docs-mcp
uv run python -c "
from api_docs_mcp.embeddings.model import EmbeddingModel
from api_docs_mcp.storage.vector_store import VectorStore
from api_docs_mcp.retrieval.engine import RetrievalEngine

model = EmbeddingModel.load()
store = VectorStore()
engine = RetrievalEngine(model, store)

# List sources
print(engine.list_sources())
print()

# Search
print('--- Search Results ---')
print(engine.search('parse json string', language='python'))
print()

# Non-existent language
print(engine.search('anything', language='golang'))
"
```

Expected: `list_sources` shows the python/standard source. Search returns relevant chunks. The golang search returns a "not indexed" message.

- [ ] **Step 3: Commit**

```bash
cd /home/akshaysdnd/Projects/api-docs-mcp
git add api_docs_mcp/retrieval/engine.py
git commit -m "feat: retrieval engine with semantic search and symbol lookup"
```

---

### Task 8: Click CLI

**Files:**
- Create: `api_docs_mcp/cli.py`

**Interfaces:**
- Consumes:
  - `ingest_documentation(url, language, library, version, max_pages, max_depth, embedding_model, vector_store) -> IngestionResult` from `api_docs_mcp.ingestion.processor`
  - `RetrievalEngine(embedding_model, vector_store)` from `api_docs_mcp.retrieval.engine`
  - `EmbeddingModel.load() -> EmbeddingModel` from `api_docs_mcp.embeddings.model`
  - `VectorStore(data_dir)` from `api_docs_mcp.storage.vector_store`
  - `VectorStore.delete_by_metadata(collection_name, where) -> int` from `api_docs_mcp.storage.vector_store`
- Produces:
  - `main()` — Click group entry point (registered as `api-docs-mcp` console script)
  - Subcommands: `add`, `list`, `search`, `remove`, `serve`

- [ ] **Step 1: Create `api_docs_mcp/cli.py`**

Create the file `/home/akshaysdnd/Projects/api-docs-mcp/api_docs_mcp/cli.py`:

```python
"""Click CLI for api-docs-mcp.

Provides command-line access to documentation ingestion, search,
and management. Also starts the MCP server via the 'serve' command.
"""

from __future__ import annotations

import asyncio
import sys

import click


@click.group()
def main():
    """API Documentation MCP Server — index and search API docs for LLMs."""
    pass


@main.command()
@click.argument("url")
@click.option("--language", "-l", required=True, help="Programming language (e.g., rust, python)")
@click.option("--library", "-L", required=True, help="Library name (e.g., std, tokio, numpy)")
@click.option("--version", "-v", default="latest", help="Version string (default: latest)")
@click.option("--max-pages", default=200, help="Maximum pages to crawl (default: 200)")
@click.option("--max-depth", default=3, help="Maximum link depth (default: 3)")
def add(url: str, language: str, library: str, version: str, max_pages: int, max_depth: int):
    """Crawl and index documentation from a URL.

    Example: api-docs-mcp add "https://doc.rust-lang.org/std/" -l rust -L std
    """
    from api_docs_mcp.ingestion.processor import ingest_documentation

    async def _run():
        result = await ingest_documentation(
            url=url,
            language=language.lower(),
            library=library.lower(),
            version=version,
            max_pages=max_pages,
            max_depth=max_depth,
        )
        click.echo(
            f"\nDone! Indexed {result.chunks_stored} chunks "
            f"from {result.pages_crawled} pages "
            f"into '{result.language}/{result.library}'."
        )

    asyncio.run(_run())


@main.command("list")
@click.option("--language", "-l", default=None, help="Filter to a specific language")
def list_sources(language: str | None):
    """List all indexed documentation sources."""
    from api_docs_mcp.embeddings.model import EmbeddingModel
    from api_docs_mcp.storage.vector_store import VectorStore
    from api_docs_mcp.retrieval.engine import RetrievalEngine

    model = EmbeddingModel.load()
    store = VectorStore()
    engine = RetrievalEngine(model, store)
    click.echo(engine.list_sources(language=language))


@main.command()
@click.argument("query")
@click.option("--language", "-l", required=True, help="Programming language")
@click.option("--library", "-L", default=None, help="Optional library filter")
@click.option("--top-k", "-k", default=5, help="Number of results (default: 5)")
def search(query: str, language: str, library: str | None, top_k: int):
    """Search indexed documentation.

    Example: api-docs-mcp search "parse json string" -l python
    """
    from api_docs_mcp.embeddings.model import EmbeddingModel
    from api_docs_mcp.storage.vector_store import VectorStore
    from api_docs_mcp.retrieval.engine import RetrievalEngine

    model = EmbeddingModel.load()
    store = VectorStore()
    engine = RetrievalEngine(model, store)
    click.echo(engine.search(query, language=language.lower(), library=library, top_k=top_k))


@main.command()
@click.option("--language", "-l", required=True, help="Programming language")
@click.option("--library", "-L", required=True, help="Library to remove")
def remove(language: str, library: str):
    """Remove indexed documentation for a specific library.

    Example: api-docs-mcp remove -l rust -L tokio
    """
    from api_docs_mcp.storage.vector_store import VectorStore

    store = VectorStore()
    deleted = store.delete_by_metadata(
        collection_name=language.lower(),
        where={"library": library.lower()},
    )
    if deleted > 0:
        click.echo(f"Removed {deleted} chunks for {language}/{library}.")
    else:
        click.echo(f"No indexed documentation found for {language}/{library}.")


@main.command()
def serve():
    """Start the MCP server (stdio protocol)."""
    from api_docs_mcp.server import run_server

    asyncio.run(run_server())
```

- [ ] **Step 2: Verify CLI commands**

```bash
cd /home/akshaysdnd/Projects/api-docs-mcp

# Test help
uv run api-docs-mcp --help

# Test list (should show data from Task 6 verification, or empty)
uv run api-docs-mcp list
```

Expected: `--help` shows all commands (add, list, search, remove, serve). `list` shows either previously indexed data or "No documentation has been indexed yet."

- [ ] **Step 3: Commit**

```bash
cd /home/akshaysdnd/Projects/api-docs-mcp
git add api_docs_mcp/cli.py
git commit -m "feat: Click CLI with add, list, search, remove, serve commands"
```

---

### Task 9: MCP Server

**Files:**
- Create: `api_docs_mcp/server.py`

**Interfaces:**
- Consumes:
  - `RetrievalEngine(embedding_model, vector_store)` from `api_docs_mcp.retrieval.engine`
  - `RetrievalEngine.search(query, language, library, top_k) -> str`
  - `RetrievalEngine.search_code_examples(query, language, library, top_k) -> str`
  - `RetrievalEngine.lookup_symbol(symbol, language, library) -> str`
  - `RetrievalEngine.list_sources(language) -> str`
  - `ingest_documentation(url, language, library, version, max_pages, max_depth, embedding_model, vector_store) -> IngestionResult` from `api_docs_mcp.ingestion.processor`
  - `EmbeddingModel.load() -> EmbeddingModel` from `api_docs_mcp.embeddings.model`
  - `VectorStore()` from `api_docs_mcp.storage.vector_store`
- Produces:
  - `async run_server() -> None` — starts the MCP stdio server (called by `cli.py serve` command)

- [ ] **Step 1: Create `api_docs_mcp/server.py`**

Create the file `/home/akshaysdnd/Projects/api-docs-mcp/api_docs_mcp/server.py`:

```python
"""MCP Server for API Documentation search.

Exposes 5 tools via stdio MCP protocol:
- search_documentation: semantic search with language/library pre-filtering
- add_documentation: crawl and index a documentation site
- list_sources: list all indexed documentation sources
- get_code_examples: search specifically for code examples
- lookup_api_symbol: exact-match symbol lookup with semantic fallback
"""

from __future__ import annotations

import sys

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

from api_docs_mcp.embeddings.model import EmbeddingModel
from api_docs_mcp.storage.vector_store import VectorStore
from api_docs_mcp.retrieval.engine import RetrievalEngine
from api_docs_mcp.ingestion.processor import ingest_documentation


def _build_tools() -> list[Tool]:
    """Define the MCP tool schemas."""
    return [
        Tool(
            name="search_documentation",
            description=(
                "Search indexed API documentation for a specific programming language or library. "
                "Returns the most relevant documentation chunks ranked by semantic similarity."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "What to search for, without mentioning the language name "
                            "(e.g., 'how to iterate over a hashmap', 'async file I/O')"
                        ),
                    },
                    "language": {
                        "type": "string",
                        "description": "The programming language (e.g., 'rust', 'python', 'go', 'javascript')",
                    },
                    "library": {
                        "type": "string",
                        "description": (
                            "Optional: specific library to filter by (e.g., 'tokio', 'numpy', 'gin'). "
                            "Omit to search all libraries for the language."
                        ),
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of results to return (default: 5, max: 20)",
                    },
                },
                "required": ["query", "language"],
            },
        ),
        Tool(
            name="add_documentation",
            description=(
                "Crawl and index documentation from a URL. Recursively follows links "
                "within the same domain path. This may take several minutes for large doc sites."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The root URL of the documentation to index (e.g., 'https://doc.rust-lang.org/std/')",
                    },
                    "language": {
                        "type": "string",
                        "description": "The programming language (e.g., 'rust', 'python')",
                    },
                    "library": {
                        "type": "string",
                        "description": (
                            "The library name (e.g., 'std', 'tokio', 'numpy'). "
                            "Use 'std' or 'standard' for the language's standard library."
                        ),
                    },
                    "version": {
                        "type": "string",
                        "description": "Optional: version string (e.g., '3.12', '1.78'). Defaults to 'latest'.",
                    },
                    "max_pages": {
                        "type": "integer",
                        "description": "Maximum pages to crawl (default: 200)",
                    },
                    "max_depth": {
                        "type": "integer",
                        "description": "Maximum link depth from the starting URL (default: 3)",
                    },
                },
                "required": ["url", "language", "library"],
            },
        ),
        Tool(
            name="list_sources",
            description="List all indexed documentation sources with statistics (chunk count, languages, libraries).",
            inputSchema={
                "type": "object",
                "properties": {
                    "language": {
                        "type": "string",
                        "description": "Optional: filter to a specific language",
                    },
                },
            },
        ),
        Tool(
            name="get_code_examples",
            description=(
                "Search documentation specifically for code examples and snippets. "
                "Only returns chunks that contain code blocks."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to find examples for (e.g., 'reading a file line by line', 'HTTP GET request')",
                    },
                    "language": {
                        "type": "string",
                        "description": "The programming language",
                    },
                    "library": {
                        "type": "string",
                        "description": "Optional: specific library",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of results (default: 5)",
                    },
                },
                "required": ["query", "language"],
            },
        ),
        Tool(
            name="lookup_api_symbol",
            description=(
                "Look up a specific API symbol (function, class, method, type) by exact name. "
                "Faster and more precise than semantic search for known symbols."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "The symbol name (e.g., 'HashMap::insert', 'os.path.join', 'fmt.Println')",
                    },
                    "language": {
                        "type": "string",
                        "description": "The programming language",
                    },
                    "library": {
                        "type": "string",
                        "description": "Optional: specific library",
                    },
                },
                "required": ["symbol", "language"],
            },
        ),
    ]


async def run_server() -> None:
    """Start the MCP server with stdio transport."""
    print("Initializing api-docs-mcp server...", file=sys.stderr)

    # Load shared components
    embedding_model = EmbeddingModel.load()
    vector_store = VectorStore()
    engine = RetrievalEngine(embedding_model, vector_store)

    server = Server("api-docs-mcp")

    @server.list_tools()
    async def handle_list_tools():
        return _build_tools()

    @server.call_tool()
    async def handle_call_tool(name: str, arguments: dict):
        try:
            if name == "search_documentation":
                query = arguments.get("query", "")
                language = arguments.get("language", "").lower()
                library = arguments.get("library")
                top_k = int(arguments.get("top_k", 5))

                if not query or not language:
                    return [TextContent(type="text", text="Error: 'query' and 'language' are required.")]

                result = engine.search(
                    query=query,
                    language=language,
                    library=library.lower() if library else None,
                    top_k=top_k,
                )
                return [TextContent(type="text", text=result)]

            elif name == "add_documentation":
                url = arguments.get("url", "")
                language = arguments.get("language", "").lower()
                library = arguments.get("library", "").lower()
                version = arguments.get("version", "latest")
                max_pages = int(arguments.get("max_pages", 200))
                max_depth = int(arguments.get("max_depth", 3))

                if not url or not language or not library:
                    return [TextContent(type="text", text="Error: 'url', 'language', and 'library' are required.")]

                result = await ingest_documentation(
                    url=url,
                    language=language,
                    library=library,
                    version=version,
                    max_pages=max_pages,
                    max_depth=max_depth,
                    embedding_model=embedding_model,
                    vector_store=vector_store,
                )

                return [TextContent(
                    type="text",
                    text=(
                        f"Successfully indexed documentation!\n"
                        f"  Pages crawled: {result.pages_crawled}\n"
                        f"  Chunks stored: {result.chunks_stored}\n"
                        f"  Language: {result.language}\n"
                        f"  Library: {result.library}"
                    ),
                )]

            elif name == "list_sources":
                language = arguments.get("language")
                result = engine.list_sources(
                    language=language.lower() if language else None
                )
                return [TextContent(type="text", text=result)]

            elif name == "get_code_examples":
                query = arguments.get("query", "")
                language = arguments.get("language", "").lower()
                library = arguments.get("library")
                top_k = int(arguments.get("top_k", 5))

                if not query or not language:
                    return [TextContent(type="text", text="Error: 'query' and 'language' are required.")]

                result = engine.search_code_examples(
                    query=query,
                    language=language,
                    library=library.lower() if library else None,
                    top_k=top_k,
                )
                return [TextContent(type="text", text=result)]

            elif name == "lookup_api_symbol":
                symbol = arguments.get("symbol", "")
                language = arguments.get("language", "").lower()
                library = arguments.get("library")

                if not symbol or not language:
                    return [TextContent(type="text", text="Error: 'symbol' and 'language' are required.")]

                result = engine.lookup_symbol(
                    symbol=symbol,
                    language=language,
                    library=library.lower() if library else None,
                )
                return [TextContent(type="text", text=result)]

            else:
                return [TextContent(type="text", text=f"Unknown tool: {name}")]

        except Exception as e:
            error_msg = f"Error executing '{name}': {str(e)}"
            print(error_msg, file=sys.stderr)
            return [TextContent(type="text", text=error_msg)]

    print("api-docs-mcp server ready.", file=sys.stderr)

    async with stdio_server() as (read_stream, write_stream):
        init_options = server.create_initialization_options()
        await server.run(read_stream, write_stream, init_options)
```

- [ ] **Step 2: Verify the server starts without errors**

The MCP server communicates via stdio, so we can't interact with it directly from the terminal. Instead, verify it initializes correctly:

```bash
cd /home/akshaysdnd/Projects/api-docs-mcp
timeout 10 uv run api-docs-mcp serve 2>&1 || true
```

Expected: Should print initialization messages to stderr:
```
Initializing api-docs-mcp server...
Loading embedding model 'all-MiniLM-L6-v2'...
Embedding model loaded.
api-docs-mcp server ready.
```

Then it will hang waiting for stdio input until the timeout kills it. This is expected behavior — the server is waiting for MCP messages. The `timeout 10` ensures it doesn't hang forever.

- [ ] **Step 3: Commit**

```bash
cd /home/akshaysdnd/Projects/api-docs-mcp
git add api_docs_mcp/server.py
git commit -m "feat: MCP server with 5 tools (search, add, list, examples, symbol lookup)"
```

---

### Task 10: Integration Testing & MCP Configuration

**Files:**
- Modify: `~/.config/Code/User/mcp.json` (add api-docs-mcp entry)

**Interfaces:**
- Consumes: Everything from Tasks 1-9.
- Produces: A working, end-to-end tested MCP server.

- [ ] **Step 1: Run the full CLI smoke test**

```bash
cd /home/akshaysdnd/Projects/api-docs-mcp

# Index a small doc page
uv run api-docs-mcp add "https://docs.python.org/3/library/json.html" \
  --language python --library standard --version 3.12 \
  --max-pages 2 --max-depth 0

# List sources — should show python/standard
uv run api-docs-mcp list

# Search — should return relevant chunks
uv run api-docs-mcp search "parse json string" --language python

# Search non-existent language — should show error message
uv run api-docs-mcp search "anything" --language golang
```

Expected:
- `add` crawls 1-2 pages, embeds chunks, stores them
- `list` shows `python: standard (v3.12) — N chunks`
- `search` returns relevant chunks about JSON parsing
- `search` for golang returns "No documentation indexed for 'golang'"

- [ ] **Step 2: Configure MCP in VS Code**

Edit `~/.config/Code/User/mcp.json` to add the api-docs-mcp server. The file should look like:

```json
{
  "inputs": [],
  "servers": {
    "web-search-mcp": {
      "command": "bash",
      "args": [
        "/home/akshaysdnd/Projects/web-search-MCP/start.sh"
      ]
    },
    "api-docs-mcp": {
      "command": "bash",
      "args": [
        "/home/akshaysdnd/Projects/api-docs-mcp/start.sh"
      ]
    }
  }
}
```

- [ ] **Step 3: Verify MCP server works in VS Code**

1. Restart VS Code (or reload the window).
2. The api-docs-mcp server should appear in the MCP server list.
3. The 5 tools should be visible: `search_documentation`, `add_documentation`, `list_sources`, `get_code_examples`, `lookup_api_symbol`.

- [ ] **Step 4: Final commit**

```bash
cd /home/akshaysdnd/Projects/api-docs-mcp
git add -A
git commit -m "feat: integration testing and MCP configuration"
```

---

## Verification Summary

After completing all tasks, verify:

| Check | Expected |
|---|---|
| `uv run api-docs-mcp --help` | Shows all CLI commands |
| `uv run api-docs-mcp add <url> -l python -L standard --max-pages 2 --max-depth 0` | Crawls, chunks, embeds, stores. Reports chunk count > 0 |
| `uv run api-docs-mcp list` | Shows indexed sources with chunk counts |
| `uv run api-docs-mcp search "query" -l python` | Returns ranked results with similarity scores |
| `uv run api-docs-mcp remove -l python -L standard` | Deletes chunks, reports count |
| `timeout 10 uv run api-docs-mcp serve 2>&1` | Prints "api-docs-mcp server ready." |
| VS Code MCP panel | Shows api-docs-mcp with 5 tools |

## Troubleshooting

| Problem | Fix |
|---|---|
| `crawl4ai` fails with browser error | Run `uv run crawl4ai-setup` or `uv run playwright install chromium` |
| `sentence-transformers` model download fails | Check internet connection. Model is cached in `~/.cache/huggingface/` after first download |
| ChromaDB import error | Ensure `uv sync` completed successfully. Try `uv pip install chromadb` directly |
| MCP server doesn't appear in VS Code | Check `mcp.json` syntax. Restart VS Code. Check `start.sh` is executable (`chmod +x start.sh`) |
| `uv run api-docs-mcp` command not found | Ensure `pyproject.toml` has `[project.scripts]` entry and `uv sync` was run |
