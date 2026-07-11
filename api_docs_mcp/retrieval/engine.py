"""Retrieval engine for semantic search over indexed documentation.

Handles query embedding, ChromaDB filtered search, and result formatting
for all search-related MCP tools.
"""

from __future__ import annotations

from api_docs_mcp.embeddings.model import EmbeddingModel
from api_docs_mcp.storage.vector_store import QueryResult, VectorStore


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
        query_result: QueryResult,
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
        all_collections = self._store.list_collections()
        if not all_collections:
            return "No documentation has been indexed yet. Use add_documentation to get started."

        if language:
            collections = [c for c in all_collections if c.name == language]
            if not collections:
                all_names = ", ".join(c.name for c in all_collections)
                return (
                    f"No documentation indexed for '{language}'. "
                    f"Available languages: {all_names}"
                )
        else:
            collections = all_collections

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
        lib_word = "library" if total_libraries == 1 else "libraries"
        lines.append(
            f"Total: {total_chunks:,} chunks across "
            f"{len(collections)} language(s), {total_libraries} {lib_word}"
        )

        return "\n".join(lines)
