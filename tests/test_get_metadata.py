from api_docs_mcp.storage.vector_store import VectorStore
import chromadb
import traceback

store = VectorStore("/tmp/test_chroma_db")
print("Testing get_metadata for non-existent collection...")
try:
    store.get_metadata("nonexistent_collection", {"library": "test"})
    print("FAILED: Expected an exception to be raised.")
except Exception as e:
    print(f"PASSED: Exception raised correctly -> {type(e).__name__}: {e}")
    traceback.print_exc()

print("\nTesting get_metadata for existing collection...")
try:
    store.upsert("existing_collection", ["1"], ["test doc"], [[1.0, 2.0, 3.0]], [{"library": "test"}])
    ids, metas = store.get_metadata("existing_collection", {"library": "test"})
    print(f"PASSED: Results returned: {ids}, {metas}")
except Exception as e:
    print(f"FAILED: Exception raised unexpectedly -> {type(e).__name__}: {e}")
