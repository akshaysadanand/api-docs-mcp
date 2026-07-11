### Storage Layer

We need a way to fetch the existing metadata for a specific library before we begin processing so we know what is already in the database.

#### [MODIFY] `api_docs_mcp/storage/vector_store.py`
- Add a new method `get_metadata(self, collection_name: str, where: dict) -> tuple[list[str], list[dict]]`:
  - Uses ChromaDB's `collection.get(where=where, include=["metadatas"])` to return a list of chunk IDs and their corresponding metadata.
- We will use this in the processor to build a map of existing URLs to their hashes.
