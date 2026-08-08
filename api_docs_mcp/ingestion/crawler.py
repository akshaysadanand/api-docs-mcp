"""crawl4ai wrapper for crawling documentation sites.

Crawls a documentation site starting from a root URL, following links
that stay within the same URL path prefix. Returns clean markdown content
for each page and persists the discovered link graph.
"""

from __future__ import annotations

import asyncio
import sys
from collections import deque
from dataclasses import dataclass
from urllib.parse import urlparse, urljoin

from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode
from api_docs_mcp.ingestion.chunker import normalize_url

_CRAWL_DELAY_SECONDS = 1.0


@dataclass
class CrawlResult:
    """A single crawled documentation page."""

    url: str
    markdown: str
    title: str


def _extract_markdown(result) -> str:
    """Extract markdown content from a crawl4ai result.

    Handles API differences between crawl4ai versions.
    """
    if hasattr(result, "markdown_v2") and result.markdown_v2:
        return result.markdown_v2.raw_markdown
    return result.markdown


async def crawl_documentation(
    start_url: str,
    max_pages: int = 200,
    max_depth: int = 3,
    skip_urls: set[str] | None = None,
    initial_link_graph: dict[str, list[str]] | None = None,
) -> tuple[list[CrawlResult], dict[str, list[str]]]:
    """Crawl a documentation site and extract markdown content.

    Follows links that stay within the same domain and path prefix as the
    start_url. For example, starting at https://docs.python.org/3/library/
    will only follow links under /3/library/.

    When skip_urls and an initial_link_graph are provided, already-indexed
    pages are bypassed with ZERO HTTP requests and their child links are
    immediately replayed into the crawl frontier.

    Args:
        start_url: The root URL to start crawling from.
        max_pages: Maximum number of new pages to crawl.
        max_depth: Maximum link depth from the starting URL.
        skip_urls: Set of already-indexed URLs to skip during crawl.
                   Skipped URLs won't count toward max_pages.
        initial_link_graph: Persisted URL -> list[child_urls] mapping.

    Returns:
        Tuple of (list of CrawlResult, updated link_graph dict).
    """
    parsed_start = urlparse(start_url)
    base_domain = parsed_start.netloc
    base_path = parsed_start.path.rstrip("/")

    def _is_same_scope(url: str) -> bool:
        """Check if a URL is within the same domain and path prefix."""
        parsed = urlparse(url)
        if parsed.netloc != base_domain:
            return False
        return parsed.path.startswith(base_path)

    # Normalize all keys and values in the persisted link graph for consistent matching
    # (fixes key normalization mismatch defect)
    link_graph: dict[str, list[str]] = {}
    if initial_link_graph:
        for parent_url, child_urls in initial_link_graph.items():
            norm_parent = normalize_url(parent_url)
            norm_children = [normalize_url(c) for c in child_urls]
            link_graph[norm_parent] = norm_children

    visited: set[str] = set()
    results: list[CrawlResult] = []
    queue: deque[tuple[str, int]] = deque()
    skipped_indexed = 0

    norm_start = normalize_url(start_url)

    # 1. Pre-populate visited with all already-indexed URLs
    if skip_urls:
        visited.update(skip_urls)

    # 2. BFS over persisted link graph to compute correct depths,
    #    then seed queue with unvisited (new) pages at their proper depths
    # (fixes depth tracking loss and missing depth check defects)
    if skip_urls and link_graph:
        url_to_depth: dict[str, int] = {norm_start: 0}
        bfs_queue: deque[tuple[str, int]] = deque([(norm_start, 0)])

        while bfs_queue:
            parent, depth = bfs_queue.popleft()
            if depth >= max_depth:
                continue
            for child in link_graph.get(parent, []):
                if _is_same_scope(child) and child not in url_to_depth:
                    url_to_depth[child] = depth + 1
                    bfs_queue.append((child, depth + 1))

        replayed_count = 0
        for url, depth in url_to_depth.items():
            if url not in visited:
                queue.append((url, depth))
                visited.add(url)
                replayed_count += 1
        if replayed_count > 0:
            print(
                f"Replayed {replayed_count} unvisited links from persisted link graph (0 HTTP requests).",
                file=sys.stderr,
            )

    # 3. Add start_url to queue if it hasn't been visited/indexed
    if norm_start not in visited:
        queue.append((norm_start, 0))
        visited.add(norm_start)

    # 4. Fallback: if queue is empty because link graph was missing/empty for start_url,
    # enqueue start_url to bootstrap discovery (will fetch links without re-indexing content).
    if not queue and skip_urls and norm_start in skip_urls:
        queue.append((norm_start, 0))

    browser_config = BrowserConfig(
        headless=True,
        verbose=False,
    )
    crawl_config = CrawlerRunConfig(
        cache_mode=CacheMode.BYPASS,
        wait_until="networkidle",
    )

    print(f"Starting crawl of {start_url}", file=sys.stderr)
    print(f"  Scope: {base_domain}{base_path}/*", file=sys.stderr)
    print(f"  Max pages: {max_pages}, Max depth: {max_depth}", file=sys.stderr)

    async with AsyncWebCrawler(config=browser_config) as crawler:
        while queue and len(results) < max_pages:
            url, depth = queue.popleft()
            # Rate limit: be polite to documentation servers
            if results:
                await asyncio.sleep(_CRAWL_DELAY_SECONDS)

            try:
                result = await crawler.arun(url=url, config=crawl_config)

                if not result.success:
                    print(f"  SKIP (failed): {url}", file=sys.stderr)
                    continue

                # Extract and record child links into the link graph
                child_clean_urls: list[str] = []
                if result.links:
                    internal_links = result.links.get("internal", [])
                    for link_info in internal_links:
                        href = link_info.get("href", "") if isinstance(link_info, dict) else str(link_info)
                        if not href:
                            continue
                        absolute_url = urljoin(url, href)
                        clean_url = normalize_url(absolute_url)
                        if _is_same_scope(clean_url):
                            child_clean_urls.append(clean_url)
                            if depth < max_depth and clean_url not in visited:
                                queue.append((clean_url, depth + 1))
                                visited.add(clean_url)

                link_graph[url] = child_clean_urls

                # If this was a fallback bootstrap fetch for an already-indexed URL,
                # skip content extraction
                if skip_urls and url in skip_urls:
                    skipped_indexed += 1
                    continue

                markdown = _extract_markdown(result)
                if not markdown or len(markdown.strip()) < 100:
                    print(f"  SKIP (too short): {url}", file=sys.stderr)
                    continue

                title = result.metadata.get("title", "") if result.metadata else ""
                results.append(CrawlResult(url=url, markdown=markdown, title=title))
                print(
                    f"  [{len(results)}/{max_pages}] Crawled: {url} "
                    f"({len(markdown)} chars)",
                    file=sys.stderr,
                )

            except Exception as e:
                print(f"  ERROR: {url}: {e}", file=sys.stderr)
                continue

    # Count indexed URLs that were skipped (via graph replay or fetch-then-skip)
    indexed_skipped = len(skip_urls) if skip_urls else 0
    print(
        f"Crawl complete: {len(results)} pages crawled, "
        f"{indexed_skipped} indexed URLs skipped (0 HTTP), "
        f"{replayed_count} links replayed from graph",
        file=sys.stderr,
    )
    return results, link_graph
