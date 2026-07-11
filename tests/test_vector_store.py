import tempfile
import os
import shutil

from api_docs_mcp.storage.vector_store import VectorStore

def test_get_metadata():
    temp_dir = tempfile.mkdtemp()
    try:
        vs = VectorStore(data_dir=temp_dir)
        
        collection_name = "test_collection"
        ids = ["id1", "id2", "id3"]
        documents = ["doc1", "doc2", "doc3"]
        embeddings = [[0.1, 0.2], [0.2, 0.3], [0.3, 0.4]]
        metadatas = [
            {"library": "tokio", "url": "url1", "hash": "hash1"},
            {"library": "tokio", "url": "url2", "hash": "hash2"},
            {"library": "other", "url": "url3", "hash": "hash3"},
        ]
        
        vs.upsert(
            collection_name=collection_name,
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        
        # Test get_metadata
        fetched_ids, fetched_metas = vs.get_metadata(collection_name, where={"library": "tokio"})
        
        assert set(fetched_ids) == {"id1", "id2"}
        assert len(fetched_metas) == 2
        urls = {m["url"] for m in fetched_metas}
        assert urls == {"url1", "url2"}
        
        print("1/1 passing, output pristine")
    finally:
        shutil.rmtree(temp_dir)

if __name__ == "__main__":
    test_get_metadata()
