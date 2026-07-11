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
