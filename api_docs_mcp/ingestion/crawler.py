"""crawl4ai wrapper for crawling documentation sites.

Crawls a documentation site starting from a root URL, following links
that stay within the same URL path prefix. Returns clean markdown content
for each page.
"""

from __future__ import annotations

import asyncio
import sys
from collections import deque
from dataclasses import dataclass
from urllib.parse import urlparse, urljoin

from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode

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
) -> list[CrawlResult]:
    """Crawl a documentation site and extract markdown content.

    Follows links that stay within the same domain and path prefix as the
    start_url. For example, starting at https://docs.python.org/3/library/
    will only follow links under /3/library/.

    Args:
        start_url: The root URL to start crawling from.
        max_pages: Maximum number of pages to crawl.
        max_depth: Maximum link depth from the starting URL.

    Returns:
        List of CrawlResult with url, markdown content, and title.
    """
    parsed_start = urlparse(start_url)
    base_domain = parsed_start.netloc
    base_path = parsed_start.path.rstrip("/")

    def _is_same_scope(url: str) -> bool:
        """Check if a URL is within the same domain and path prefix."""
        parsed = urlparse(url)
        if parsed.netloc != base_domain:
            return False
        # Must be under the same path prefix
        return parsed.path.startswith(base_path)

    visited: set[str] = set()
    results: list[CrawlResult] = []
    # Queue entries: (url, depth) — use deque for O(1) popleft
    queue: deque[tuple[str, int]] = deque([(start_url, 0)])

    browser_config = BrowserConfig(
        headless=True,
        verbose=False,
    )
    crawl_config = CrawlerRunConfig(
        cache_mode=CacheMode.BYPASS,
        wait_until="domcontentloaded",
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

            # Normalize URL (strip fragment and trailing slash for dedup)
            parsed = urlparse(url)
            normalized = f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}"
            if normalized in visited:
                continue
            visited.add(normalized)

            try:
                result = await crawler.arun(url=url, config=crawl_config)

                if not result.success:
                    print(f"  SKIP (failed): {url}", file=sys.stderr)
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

                # Extract and queue links if we haven't reached max depth
                if depth < max_depth and result.links:
                    internal_links = result.links.get("internal", [])
                    for link_info in internal_links:
                        href = link_info.get("href", "") if isinstance(link_info, dict) else str(link_info)
                        if not href:
                            continue
                        absolute_url = urljoin(url, href)
                        # Strip fragment
                        abs_parsed = urlparse(absolute_url)
                        clean_url = f"{abs_parsed.scheme}://{abs_parsed.netloc}{abs_parsed.path}"
                        if _is_same_scope(clean_url) and clean_url not in visited:
                            queue.append((clean_url, depth + 1))
                    # Rate limit between pages
                    await asyncio.sleep(_CRAWL_DELAY_SECONDS)

            except Exception as e:
                print(f"  ERROR: {url}: {e}", file=sys.stderr)
                continue
            # Rate limit between pages
            await asyncio.sleep(_CRAWL_DELAY_SECONDS)

    print(
        f"Crawl complete: {len(results)} pages crawled, "
        f"{len(visited) - len(results)} skipped",
        file=sys.stderr,
    )
    return results
