# True Incremental Updates (Option B) Implementation Plan

This plan details the changes required to support incremental scraping and indexing. The goal is to avoid re-chunking and re-embedding pages that haven't changed since the last run, while also removing stale chunks for pages that were deleted from the documentation site.

## User Review Required

> [!IMPORTANT]
> To support this, we need to store a `page_hash` in the metadata of every chunk. This means previously ingested data (which lacks this hash) will be treated as "changed" and will be re-embedded one last time during the first run after this update. After that, it will be truly incremental.

## Proposed Changes

---

### Storage Layer

We need a way to fetch the existing metadata for a specific library before we begin processing so we know what is already in the database.

#### [MODIFY] `api_docs_mcp/storage/vector_store.py`
- Add a new method `get_metadata(self, collection_name: str, where: dict) -> tuple[list[str], list[dict]]`:
  - Uses ChromaDB's `collection.get(where=where, include=["metadatas"])` to return a list of chunk IDs and their corresponding metadata.
- We will use this in the processor to build a map of existing URLs to their hashes.

---

### Ingestion Processor

The processor orchestrates the ingestion. We will modify it to implement the incremental update logic.

#### [MODIFY] `api_docs_mcp/ingestion/processor.py`
- **Pre-flight Check:** Before Phase 2 (Chunking), query the `VectorStore` for all existing metadata for the given `language` and `library`.
- **State Building:**
  - Build a dictionary mapping `source_url -> page_hash` from the existing metadata.
  - Build a dictionary mapping `source_url -> list[chunk_id]` to track which chunk IDs belong to which URLs.
- **Diffing Logic during Phase 2:**
  - For each crawled page, calculate an MD5/SHA256 hash of its markdown content (`page_hash`).
  - Compare the new `page_hash` against the stored `page_hash` for that URL.
  - If the hash matches: Skip chunking and embedding for this page. Add the URL to a `seen_urls` set.
  - If the hash differs or the URL is new: Proceed with chunking. Ensure the new `page_hash` is added to the chunk's metadata dict. Add the URL to a `seen_urls` set.
- **Cleanup (Stale Data Removal):**
  - After Phase 3 (Embedding), identify any URLs that were in the database but were *not* in `seen_urls` (meaning they were removed from the documentation site).
  - Also identify any URLs that were updated (hash changed), so we can delete their *old* chunks before inserting the new ones (otherwise we'll have duplicate/stale chunks for the same page).
  - Use `VectorStore.delete_by_metadata` or a new `delete_by_ids` method to remove the stale/old chunk IDs from the database.

## Verification Plan

### Automated Tests
Currently, there is no test suite (as noted in the previous review). To verify this:
1. I will run a standard `add_documentation` command on a small site.
2. I will run the exact same command again and verify that the logs show `0 chunks embedded` and that unchanged pages are skipped.
3. I will manually modify a page's hash in the code temporarily to simulate an update and ensure only that page is re-embedded and its old chunks are cleaned up.
