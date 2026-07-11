# Task 2: Ingestion Processor — True Incremental Updates

**Status:** DONE

## What was implemented

### `api_docs_mcp/storage/vector_store.py`
- **`get_metadata(collection_name, where)`** — Returns `(list[str], list[dict])` of IDs and metadata dicts for documents matching a filter. Handles missing/empty collections gracefully.
- **`delete_by_ids(collection_name, ids)`** — Deletes documents by their IDs. Filters to only existing IDs before deletion (ChromaDB safety).

### `api_docs_mcp/ingestion/processor.py`
- **`_compute_page_hash(markdown: str) -> str`** — MD5 hash of markdown content for change detection.
- **`_load_existing_state(...)`** — Pre-flight helper that queries the vector store and builds:
  - `url_to_hash`: maps `source_url -> page_hash`
  - `url_to_chunk_ids`: maps `source_url -> list[chunk_id]`
- **Incremental diffing in Phase 2:**
  - Each crawled page gets a `page_hash` computed before chunking.
  - If the hash matches the stored hash → skip (no chunking, no embedding).
  - If the hash differs or URL is new → proceed with chunking.
  - `page_hash` is added to every chunk's metadata dict.
- **Cleanup after Phase 3:**
  - Stale URLs (in DB but not crawled) → old chunks deleted.
  - Updated URLs (hash changed) → old chunks deleted before new ones inserted.
- **`IngestionResult`** updated with `chunks_deleted: int` field.
- **Informative logging:** Shows new/updated/skipped counts, stale removal counts, per-URL skip messages.

## Files changed
- `api_docs_mcp/storage/vector_store.py` (+63 lines)
- `api_docs_mcp/ingestion/processor.py` (+186 lines, -23 lines)

## Self-review findings

### Completeness
- ✅ Pre-flight check with `_load_existing_state`
- ✅ State building (url_to_hash, url_to_chunk_ids dictionaries)
- ✅ Diffing logic during Phase 2 (skip unchanged, process new/updated)
- ✅ Cleanup of stale data (removed URLs + updated URLs)
- ✅ `page_hash` in chunk metadata
- ✅ `IngestionResult.chunks_deleted` field
- ✅ Informative log messages

### Quality
- Helper functions are well-named and documented with docstrings.
- Error handling: `_load_existing_state` catches exceptions from `get_metadata` and returns empty dicts (graceful first-run behavior).
- `delete_by_ids` filters to existing IDs before deletion (ChromaDB safety).

### Discipline
- Only modified the two files specified in the task.
- Followed existing patterns (stderr logging, batch processing, dataclass style).
- Used `hashlib.md5` as specified.

## Concerns
- **Dynamic content:** Some documentation pages have dynamic content (timestamps, JS-rendered elements) that causes the hash to change between crawls even when the "real" content is the same. This is inherent to web scraping and not a bug in the implementation — it just means some pages get re-embedded more often than necessary.
- **Re-computing page_hash in cleanup:** The cleanup section re-computes `_compute_page_hash(page.markdown)` for updated URL detection. This is a minor inefficiency (the hash was already computed in Phase 2). Could be optimized by storing `(url, hash)` pairs during Phase 2, but the current approach is clear and correct.
