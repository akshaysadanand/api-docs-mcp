"""Click CLI for api-docs-mcp.

Provides command-line access to documentation ingestion, search,
and management. Also starts the MCP server via the 'serve' command.
"""

from __future__ import annotations

import asyncio
import sys

import click


@click.group()
def main():
    """API Documentation MCP Server — index and search API docs for LLMs."""
    pass


@main.command()
@click.argument("url")
@click.option("--language", "-l", required=True, help="Programming language (e.g., rust, python)")
@click.option("--library", "-L", required=True, help="Library name (e.g., std, tokio, numpy)")
@click.option("--version", "-v", default="latest", help="Version string (default: latest)")
@click.option("--max-pages", default=200, help="Maximum pages to crawl (default: 200)")
@click.option("--max-depth", default=3, help="Maximum link depth (default: 3)")
def add(url: str, language: str, library: str, version: str, max_pages: int, max_depth: int):
    """Crawl and index documentation from a URL.

    Example: api-docs-mcp add "https://doc.rust-lang.org/std/" -l rust -L std
    """
    from api_docs_mcp.ingestion.processor import ingest_documentation

    async def _run():
        result = await ingest_documentation(
            url=url,
            language=language.lower(),
            library=library.lower(),
            version=version,
            max_pages=max_pages,
            max_depth=max_depth,
        )
        click.echo(
            f"\nDone! Indexed {result.chunks_stored} chunks "
            f"from {result.pages_crawled} pages "
            f"into '{result.language}/{result.library}'."
        )

    asyncio.run(_run())


@main.command("list")
@click.option("--language", "-l", default=None, help="Filter to a specific language")
def list_sources(language: str | None):
    """List all indexed documentation sources."""
    from api_docs_mcp.embeddings.model import EmbeddingModel
    from api_docs_mcp.storage.vector_store import VectorStore
    from api_docs_mcp.retrieval.engine import RetrievalEngine

    model = EmbeddingModel.load()
    store = VectorStore()
    engine = RetrievalEngine(model, store)
    click.echo(engine.list_sources(language=language))


@main.command()
@click.argument("query")
@click.option("--language", "-l", required=True, help="Programming language")
@click.option("--library", "-L", default=None, help="Optional library filter")
@click.option("--top-k", "-k", default=5, help="Number of results (default: 5)")
def search(query: str, language: str, library: str | None, top_k: int):
    """Search indexed documentation.

    Example: api-docs-mcp search "parse json string" -l python
    """
    from api_docs_mcp.embeddings.model import EmbeddingModel
    from api_docs_mcp.storage.vector_store import VectorStore
    from api_docs_mcp.retrieval.engine import RetrievalEngine

    model = EmbeddingModel.load()
    store = VectorStore()
    engine = RetrievalEngine(model, store)
    click.echo(engine.search(query, language=language.lower(), library=library, top_k=top_k))


@main.command()
@click.option("--language", "-l", required=True, help="Programming language")
@click.option("--library", "-L", required=True, help="Library to remove")
def remove(language: str, library: str):
    """Remove indexed documentation for a specific library.

    Example: api-docs-mcp remove -l rust -L tokio
    """
    from api_docs_mcp.storage.vector_store import VectorStore

    store = VectorStore()
    deleted = store.delete_by_metadata(
        collection_name=language.lower(),
        where={"library": library.lower()},
    )
    if deleted > 0:
        click.echo(f"Removed {deleted} chunks for {language}/{library}.")
    else:
        click.echo(f"No indexed documentation found for {language}/{library}.")


@main.command()
def serve():
    """Start the MCP server (stdio protocol)."""
    from api_docs_mcp.server import run_server

    asyncio.run(run_server())
