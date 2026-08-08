"""Ingestion processor: orchestrates crawl -> chunk -> embed -> store.

This module ties together the crawler, chunker, embedding model, vector store,
and link graph store into a single pipeline.

Supports incremental updates: pages whose content hasn't changed are
skipped, and pages that were removed from the site are cleaned up.
"""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from typing import Any

from api_docs_mcp.ingestion.crawler import crawl_documentation
from api_docs_mcp.ingestion.chunker import chunk_document, normalize_url
from api_docs_mcp.embeddings.model import EmbeddingModel
from api_docs_mcp.storage.vector_store import VectorStore
from api_docs_mcp.storage.link_graph import LinkGraphStore


@dataclass
class IngestionResult:
    """Summary of an ingestion run."""

    pages_crawled: int
    pages_skipped: int
    chunks_stored: int
    chunks_deleted: int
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


def _compute_page_hash(markdown: str) -> str:
    """Compute an MD5 hash of markdown content for change detection.

    Args:
        markdown: The raw markdown text of a page.

    Returns:
        Hex digest of the MD5 hash.
    """
    return hashlib.md5(markdown.encode("utf-8", errors="replace")).hexdigest()


def _load_existing_state(
    vector_store: VectorStore,
    language: str,
    library: str,
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Load existing metadata from the vector store for incremental diffing.

    Builds two indexes:
    - url_to_hash: maps source_url -> page_hash (from previous ingestion)
    - url_to_chunk_ids: maps source_url -> list of chunk IDs

    Args:
        vector_store: The vector store to query.
        language: Collection name (programming language).
        library: Library filter.

    Returns:
        Tuple of (url_to_hash, url_to_chunk_ids).
        Returns empty dicts if the collection doesn't exist or has no data.
    """
    try:
        ids, metadatas = vector_store.get_metadata(
            collection_name=language,
            where={"library": library},
        )
    except Exception as e:
        print(
            f"Warning: could not load existing state: {e}",
            file=sys.stderr,
        )
        return {}, {}

    url_to_hash: dict[str, str] = {}
    url_to_chunk_ids: dict[str, list[str]] = {}

    for chunk_id, meta in zip(ids, metadatas):
        source_url = meta.get("source_url", "")
        if not source_url:
            continue

        # Normalize URL for consistent matching (fixes URL normalization defect)
        normalized = normalize_url(source_url)

        page_hash = meta.get("page_hash", "")
        if page_hash:
            url_to_hash[normalized] = page_hash

        url_to_chunk_ids.setdefault(normalized, []).append(chunk_id)

    return url_to_hash, url_to_chunk_ids


async def ingest_documentation(
    url: str,
    language: str,
    library: str,
    version: str = "latest",
    max_pages: int = 200,
    max_depth: int = 3,
    skip_indexed: bool = False,
    embedding_model: EmbeddingModel | None = None,
    vector_store: VectorStore | None = None,
    link_graph_store: LinkGraphStore | None = None,
) -> IngestionResult:
    """Run the full ingestion pipeline: crawl -> chunk -> embed -> store.

    Supports incremental updates: pages whose content hasn't changed are
    skipped, and pages removed from the site are cleaned up.

    Args:
        url: Root URL of the documentation site to crawl.
        language: Programming language (e.g., 'rust', 'python').
        library: Library name (e.g., 'std', 'tokio').
        version: Version string (default: 'latest').
        max_pages: Maximum pages to crawl.
        max_depth: Maximum link-following depth.
        skip_indexed: If True, skip already-indexed URLs during crawl
                      (they won't count toward max_pages).
        embedding_model: Pre-loaded EmbeddingModel (created if None).
        vector_store: Pre-initialized VectorStore (created if None).
        link_graph_store: Pre-initialized LinkGraphStore (created if None).

    Returns:
        IngestionResult with statistics about the run.
    """
    # Initialize components if not provided
    if embedding_model is None:
        embedding_model = EmbeddingModel.load()
    if vector_store is None:
        vector_store = VectorStore()
    if link_graph_store is None:
        link_graph_store = LinkGraphStore()

    # Load existing state ONCE upfront (fixes redundant query defect)
    url_to_hash, url_to_chunk_ids = _load_existing_state(
        vector_store, language, library
    )
    existing_urls = set(url_to_hash.keys())

    # Load persisted link graph for lossless zero-HTTP resume
    initial_link_graph = link_graph_store.load(language, library)

    # Build skip_urls from existing state if skip_indexed is enabled
    skip_urls: set[str] | None = None
    if skip_indexed and existing_urls:
        skip_urls = existing_urls
        print(
            f"Will skip {len(skip_urls)} already-indexed URLs during crawl.",
            file=sys.stderr,
        )

    # --- Phase 1: Crawl ---
    print(f"\n{'='*50}", file=sys.stderr)
    print(f"Phase 1/3: Crawling {url}", file=sys.stderr)
    print(f"{'='*50}", file=sys.stderr)

    pages, updated_link_graph = await crawl_documentation(
        start_url=url,
        max_pages=max_pages,
        max_depth=max_depth,
        skip_urls=skip_urls,
        initial_link_graph=initial_link_graph,
    )

    # Persist updated link graph
    if updated_link_graph:
        link_graph_store.save(language, library, updated_link_graph)

    if not pages:
        print("INFO: No new pages crawled.", file=sys.stderr)
        return IngestionResult(
            pages_crawled=0,
            pages_skipped=0,
            chunks_stored=0,
            chunks_deleted=0,
            language=language,
            library=library,
        )

    if existing_urls:
        print(
            f"Found {len(existing_urls)} previously indexed URLs for incremental diff.",
            file=sys.stderr,
        )

    # --- Phase 2: Chunk (with incremental diffing) ---
    print(f"\n{'='*50}", file=sys.stderr)
    print(f"Phase 2/3: Chunking {len(pages)} pages", file=sys.stderr)
    print(f"{'='*50}", file=sys.stderr)

    all_ids: list[str] = []
    all_documents: list[str] = []
    all_metadatas: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    updated_urls: set[str] = set()
    pages_skipped = 0
    pages_updated = 0
    pages_new = 0
    global_chunk_idx = 0

    for page in pages:
        page_hash = _compute_page_hash(page.markdown)
        seen_urls.add(page.url)

        # Check if page content is unchanged
        if page.url in url_to_hash and url_to_hash[page.url] == page_hash:
            pages_skipped += 1
            print(f"  SKIP (unchanged): {page.url}", file=sys.stderr)
            continue

        # Page is new or updated
        if page.url not in url_to_hash:
            pages_new += 1
        else:
            pages_updated += 1
            updated_urls.add(page.url)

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
                    "page_hash": page_hash,
                    "heading_path": chunk.heading_path,
                    "has_code": chunk.has_code,
                }
            )
            global_chunk_idx += 1

    processed = pages_new + pages_updated
    print(
        f"Generated {len(all_documents)} chunks from {processed} pages "
        f"({pages_new} new, {pages_updated} updated, {pages_skipped} skipped)",
        file=sys.stderr,
    )

    # --- Phase 3: Embed & Store ---
    print(f"\n{'='*50}", file=sys.stderr)
    print(
        f"Phase 3/3: Embedding and storing {len(all_documents)} chunks",
        file=sys.stderr,
    )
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

    # --- Cleanup: Remove stale and replaced chunks ---
    chunks_deleted = 0

    # Account for skipped URLs so they are not treated as deleted
    # (fixes catastrophic data loss defect)
    if skip_indexed and skip_urls:
        seen_urls.update(skip_urls)

    # URLs that were in the DB but no longer crawled (removed from site)
    stale_urls = existing_urls - seen_urls
    if stale_urls:
        stale_ids = [
            cid
            for stale_url in stale_urls
            for cid in url_to_chunk_ids.get(stale_url, [])
        ]
        if stale_ids:
            deleted = vector_store.delete_by_ids(language, stale_ids)
            chunks_deleted += deleted
            print(
                f"Removed {deleted} stale chunks for {len(stale_urls)} "
                f"URLs no longer on the site.",
                file=sys.stderr,
            )

    # URLs that were updated — delete old chunks before inserting new ones
    # (updated_urls was already tracked during Phase 2 diffing)
    if updated_urls:
        old_ids = [
            cid
            for updated_url in updated_urls
            for cid in url_to_chunk_ids.get(updated_url, [])
        ]
        if old_ids:
            deleted = vector_store.delete_by_ids(language, old_ids)
            chunks_deleted += deleted
            print(
                f"Removed {deleted} old chunks for {len(updated_urls)} updated URLs.",
                file=sys.stderr,
            )

    # Store new/updated chunks
    if all_documents:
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
    print(f"  Pages skipped (unchanged): {pages_skipped}", file=sys.stderr)
    print(f"  Chunks stored: {len(all_documents)}", file=sys.stderr)
    print(f"  Chunks deleted: {chunks_deleted}", file=sys.stderr)

    return IngestionResult(
        pages_crawled=len(pages),
        pages_skipped=pages_skipped,
        chunks_stored=len(all_documents),
        chunks_deleted=chunks_deleted,
        language=language,
        library=library,
    )
