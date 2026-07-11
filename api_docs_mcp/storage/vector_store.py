"""ChromaDB vector store wrapper.

Manages persistent collections (one per programming language).
Data stored at ~/.local/share/api-docs-mcp/ by default.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import chromadb

_UPSERT_BATCH_SIZE = 5000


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
        # ChromaDB has a batch size limit; process in chunks
        for i in range(0, len(ids), _UPSERT_BATCH_SIZE):
            end = i + _UPSERT_BATCH_SIZE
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
        except Exception as e:
            print(
                f"Warning: query failed for collection '{collection_name}': {e}",
                file=sys.stderr,
            )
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

    def get_metadata(self, collection_name: str, where: dict) -> tuple[list[str], list[dict]]:
        """Get metadata for matching documents without fetching the full content.

        Args:
            collection_name: Name of the collection.
            where: Metadata filter (e.g., {"library": "tokio"}).

        Returns:
            A tuple of (list of document IDs, list of metadata dicts).
        """
        try:
            collection = self._client.get_collection(collection_name)
        except Exception as e:
            print(
                f"Warning: get_metadata failed for collection '{collection_name}': {e}",
                file=sys.stderr,
            )
            return [], []

        try:
            results = collection.get(where=where, include=["metadatas"])
            ids = results.get("ids") or []
            metadatas = results.get("metadatas") or []
            return ids, metadatas
        except Exception as e:
            print(
                f"Warning: get_metadata query failed for collection '{collection_name}': {e}",
                file=sys.stderr,
            )
            return [], []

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
        except Exception as e:
            print(
                f"Warning: delete failed for collection '{collection_name}': {e}",
                file=sys.stderr,
            )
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
        except Exception as e:
            print(
                f"Warning: metadata query failed for collection '{collection_name}': {e}",
                file=sys.stderr,
            )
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
        except Exception as e:
            print(
                f"Warning: collection_exists check failed for '{name}': {e}",
                file=sys.stderr,
            )
            return False

    def get_metadata(
        self, collection_name: str, where: dict | None = None
    ) -> tuple[list[str], list[dict]]:
        """Get all IDs and metadata for documents matching a filter.

        Args:
            collection_name: Name of the collection.
            where: Optional metadata filter (e.g., {"library": "tokio"}).

        Returns:
            Tuple of (list_of_ids, list_of_metadata_dicts).
            Returns empty lists if the collection doesn't exist or is empty.
        """
        try:
            collection = self._client.get_collection(collection_name)
        except Exception as e:
            print(
                f"Warning: get_metadata failed for collection '{collection_name}': {e}",
                file=sys.stderr,
            )
            return [], []

        if collection.count() == 0:
            return [], []

        kwargs: dict = {"include": ["metadatas"]}
        if where:
            kwargs["where"] = where

        data = collection.get(**kwargs)
        return data["ids"] or [], data["metadatas"] or []

    def delete_by_ids(self, collection_name: str, ids: list[str]) -> int:
        """Delete documents by their IDs.

        Args:
            collection_name: Name of the collection.
            ids: List of document IDs to delete.

        Returns:
            Number of documents deleted.
        """
        if not ids:
            return 0

        try:
            collection = self._client.get_collection(collection_name)
        except Exception as e:
            print(
                f"Warning: delete_by_ids failed for collection '{collection_name}': {e}",
                file=sys.stderr,
            )
            return 0

        # ChromaDB may reject IDs that don't exist; filter to existing ones
        existing = collection.get(ids=ids, include=[])
        existing_ids = set(existing["ids"])
        to_delete = [iid for iid in ids if iid in existing_ids]

        if to_delete:
            collection.delete(ids=to_delete)
        return len(to_delete)
