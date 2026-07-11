"""MCP Server for API Documentation search.

Exposes 5 tools via stdio MCP protocol:
- search_documentation: semantic search with language/library pre-filtering
- add_documentation: crawl and index a documentation site
- list_sources: list all indexed documentation sources
- get_code_examples: search specifically for code examples
- lookup_api_symbol: exact-match symbol lookup with semantic fallback
"""

from __future__ import annotations

import sys

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

from api_docs_mcp.embeddings.model import EmbeddingModel
from api_docs_mcp.storage.vector_store import VectorStore
from api_docs_mcp.retrieval.engine import RetrievalEngine
from api_docs_mcp.ingestion.processor import ingest_documentation


def _build_tools() -> list[Tool]:
    """Define the MCP tool schemas."""
    return [
        Tool(
            name="search_documentation",
            description=(
                "Search indexed API documentation for a specific programming language or library. "
                "Returns the most relevant documentation chunks ranked by semantic similarity."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "What to search for, without mentioning the language name "
                            "(e.g., 'how to iterate over a hashmap', 'async file I/O')"
                        ),
                    },
                    "language": {
                        "type": "string",
                        "description": "The programming language (e.g., 'rust', 'python', 'go', 'javascript')",
                    },
                    "library": {
                        "type": "string",
                        "description": (
                            "Optional: specific library to filter by (e.g., 'tokio', 'numpy', 'gin'). "
                            "Omit to search all libraries for the language."
                        ),
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of results to return (default: 5, max: 20)",
                    },
                },
                "required": ["query", "language"],
            },
        ),
        Tool(
            name="add_documentation",
            description=(
                "Crawl and index documentation from a URL. Recursively follows links "
                "within the same domain path. This may take several minutes for large doc sites."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The root URL of the documentation to index (e.g., 'https://doc.rust-lang.org/std/')",
                    },
                    "language": {
                        "type": "string",
                        "description": "The programming language (e.g., 'rust', 'python')",
                    },
                    "library": {
                        "type": "string",
                        "description": (
                            "The library name (e.g., 'std', 'tokio', 'numpy'). "
                            "Use 'std' or 'standard' for the language's standard library."
                        ),
                    },
                    "version": {
                        "type": "string",
                        "description": "Optional: version string (e.g., '3.12', '1.78'). Defaults to 'latest'.",
                    },
                    "max_pages": {
                        "type": "integer",
                        "description": "Maximum pages to crawl (default: 200)",
                    },
                    "max_depth": {
                        "type": "integer",
                        "description": "Maximum link depth from the starting URL (default: 3)",
                    },
                },
                "required": ["url", "language", "library"],
            },
        ),
        Tool(
            name="list_sources",
            description="List all indexed documentation sources with statistics (chunk count, languages, libraries).",
            inputSchema={
                "type": "object",
                "properties": {
                    "language": {
                        "type": "string",
                        "description": "Optional: filter to a specific language",
                    },
                },
            },
        ),
        Tool(
            name="get_code_examples",
            description=(
                "Search documentation specifically for code examples and snippets. "
                "Only returns chunks that contain code blocks."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to find examples for (e.g., 'reading a file line by line', 'HTTP GET request')",
                    },
                    "language": {
                        "type": "string",
                        "description": "The programming language",
                    },
                    "library": {
                        "type": "string",
                        "description": "Optional: specific library",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of results (default: 5)",
                    },
                },
                "required": ["query", "language"],
            },
        ),
        Tool(
            name="lookup_api_symbol",
            description=(
                "Look up a specific API symbol (function, class, method, type) by exact name. "
                "Faster and more precise than semantic search for known symbols."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "The symbol name (e.g., 'HashMap::insert', 'os.path.join', 'fmt.Println')",
                    },
                    "language": {
                        "type": "string",
                        "description": "The programming language",
                    },
                    "library": {
                        "type": "string",
                        "description": "Optional: specific library",
                    },
                },
                "required": ["symbol", "language"],
            },
        ),
    ]


async def run_server() -> None:
    """Start the MCP server with stdio transport."""
    print("Initializing api-docs-mcp server...", file=sys.stderr)

    # Load shared components
    embedding_model = EmbeddingModel.load()
    vector_store = VectorStore()
    engine = RetrievalEngine(embedding_model, vector_store)

    server = Server("api-docs-mcp")

    @server.list_tools()
    async def handle_list_tools():
        return _build_tools()

    @server.call_tool()
    async def handle_call_tool(name: str, arguments: dict):
        try:
            if name == "search_documentation":
                query = arguments.get("query", "")
                language = arguments.get("language", "").lower()
                library = arguments.get("library")
                top_k = int(arguments.get("top_k", 5))

                if not query or not language:
                    return [TextContent(type="text", text="Error: 'query' and 'language' are required.")]

                result = engine.search(
                    query=query,
                    language=language,
                    library=library.lower() if library else None,
                    top_k=top_k,
                )
                return [TextContent(type="text", text=result)]

            elif name == "add_documentation":
                url = arguments.get("url", "")
                language = arguments.get("language", "").lower()
                library = arguments.get("library", "").lower()
                version = arguments.get("version", "latest")
                max_pages = int(arguments.get("max_pages", 200))
                max_depth = int(arguments.get("max_depth", 3))

                if not url or not language or not library:
                    return [TextContent(type="text", text="Error: 'url', 'language', and 'library' are required.")]

                result = await ingest_documentation(
                    url=url,
                    language=language,
                    library=library,
                    version=version,
                    max_pages=max_pages,
                    max_depth=max_depth,
                    embedding_model=embedding_model,
                    vector_store=vector_store,
                )

                return [TextContent(
                    type="text",
                    text=(
                        f"Successfully indexed documentation!\n"
                        f"  Pages crawled: {result.pages_crawled}\n"
                        f"  Chunks stored: {result.chunks_stored}\n"
                        f"  Language: {result.language}\n"
                        f"  Library: {result.library}"
                    ),
                )]

            elif name == "list_sources":
                language = arguments.get("language")
                result = engine.list_sources(
                    language=language.lower() if language else None
                )
                return [TextContent(type="text", text=result)]

            elif name == "get_code_examples":
                query = arguments.get("query", "")
                language = arguments.get("language", "").lower()
                library = arguments.get("library")
                top_k = int(arguments.get("top_k", 5))

                if not query or not language:
                    return [TextContent(type="text", text="Error: 'query' and 'language' are required.")]

                result = engine.search_code_examples(
                    query=query,
                    language=language,
                    library=library.lower() if library else None,
                    top_k=top_k,
                )
                return [TextContent(type="text", text=result)]

            elif name == "lookup_api_symbol":
                symbol = arguments.get("symbol", "")
                language = arguments.get("language", "").lower()
                library = arguments.get("library")

                if not symbol or not language:
                    return [TextContent(type="text", text="Error: 'symbol' and 'language' are required.")]

                result = engine.lookup_symbol(
                    symbol=symbol,
                    language=language,
                    library=library.lower() if library else None,
                )
                return [TextContent(type="text", text=result)]

            else:
                return [TextContent(type="text", text=f"Unknown tool: {name}")]

        except Exception as e:
            error_msg = f"Error executing '{name}': {str(e)}"
            print(error_msg, file=sys.stderr)
            return [TextContent(type="text", text=error_msg)]

    print("api-docs-mcp server ready.", file=sys.stderr)

    async with stdio_server() as (read_stream, write_stream):
        init_options = server.create_initialization_options()
        await server.run(read_stream, write_stream, init_options)
