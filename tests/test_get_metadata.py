from api_docs_mcp.storage.vector_store import VectorStore
import chromadb
import traceback
import shutil
from pathlib import Path

# Use a fresh temp directory for each test run
test_db = "/tmp/test_chroma_db"
shutil.rmtree(test_db, ignore_errors=True)
Path(test_db).mkdir(parents=True, exist_ok=True)

store = VectorStore(test_db)
print("Testing get_metadata for non-existent collection...")
try:
    store.get_metadata("nonexistent_collection", {"library": "test"})
    print("FAILED: Expected an exception to be raised.")
except Exception as e:
    print(f"PASSED: Exception raised correctly -> {type(e).__name__}: {e}")

print("\nTesting get_metadata for existing collection...")
try:
    store.upsert("existing_collection", ["1"], ["test doc"], [[1.0, 2.0, 3.0]], [{"library": "test"}])
    ids, metas = store.get_metadata("existing_collection", {"library": "test"})
    print(f"PASSED: Results returned: {ids}, {metas}")
except Exception as e:
    print(f"FAILED: Exception raised unexpectedly -> {type(e).__name__}: {e}")
