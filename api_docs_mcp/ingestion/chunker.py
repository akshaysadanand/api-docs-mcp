"""Hybrid document chunker for markdown API documentation.

Strategy:
1. Split on h1/h2/h3 headings to preserve logical structure.
2. Build a breadcrumb heading path for each section (e.g., "std > HashMap > insert").
3. If a section exceeds max_chunk_tokens, sub-split at paragraph boundaries with overlap.
4. Skip chunks smaller than min_chunk_tokens.
5. Detect code blocks and tag chunks with has_code=True.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlparse


def normalize_url(url: str) -> str:
    """Normalize a URL for consistent comparison.

    Strips whitespace, query parameters, fragments, and trailing slashes.
    Always use this when comparing or storing URLs for deduplication.

    Args:
        url: The URL to normalize.

    Returns:
        Normalized URL string.
    """
    parsed = urlparse(url.strip())
    path = parsed.path.rstrip("/")
    return f"{parsed.scheme}://{parsed.netloc}{path}"


@dataclass
class Chunk:
    """A single chunk of documentation text."""

    text: str
    heading_path: str
    has_code: bool
    chunk_index: int


def _estimate_tokens(text: str) -> int:
    """Rough token count estimate (~4 chars per token for English)."""
    return len(text) // 4


def _has_code_block(text: str) -> bool:
    """Check if text contains a fenced code block (``` delimiters)."""
    return bool(re.search(r"^```", text, re.MULTILINE))


def _split_by_headings(markdown: str) -> list[tuple[str, int, str]]:
    """Split markdown into sections by h1/h2/h3 headings.

    Returns:
        List of (heading_text, heading_level, section_content) tuples.
        The first element may have heading_text="" if content precedes any heading.
    """
    # Match lines starting with #, ##, or ###
    heading_pattern = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)

    sections: list[tuple[str, int, str]] = []
    last_end = 0
    last_heading = ""
    last_level = 0

    for match in heading_pattern.finditer(markdown):
        # Capture content before this heading as the previous section
        content = markdown[last_end : match.start()].strip()
        if content or last_heading:
            sections.append((last_heading, last_level, content))

        last_heading = match.group(2).strip()
        last_level = len(match.group(1))
        last_end = match.end()

    # Capture remaining content after the last heading
    remaining = markdown[last_end:].strip()
    if remaining or last_heading:
        sections.append((last_heading, last_level, remaining))

    return sections


def _build_heading_paths(
    sections: list[tuple[str, int, str]],
) -> list[tuple[str, str]]:
    """Build breadcrumb heading paths for each section.

    For example, if sections are:
        h1: "std", h2: "collections", h3: "HashMap"
    The path for HashMap's content would be: "std > collections > HashMap"

    Returns:
        List of (heading_path, section_content) tuples.
    """
    heading_stack: list[tuple[int, str]] = []
    result: list[tuple[str, str]] = []

    for heading, level, content in sections:
        if heading:
            # Pop headings at same or deeper level
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, heading))

        path = " > ".join(h[1] for h in heading_stack) if heading_stack else ""
        result.append((path, content))

    return result


def _sub_split(
    text: str,
    max_tokens: int,
    overlap_tokens: int,
) -> list[str]:
    """Split text at paragraph boundaries if it exceeds max_tokens.

    Args:
        text: The text to potentially split.
        max_tokens: Maximum tokens per sub-chunk.
        overlap_tokens: Token overlap between consecutive sub-chunks.

    Returns:
        List of text sub-chunks.
    """
    if _estimate_tokens(text) <= max_tokens:
        return [text]

    # Split on double newlines (paragraph boundaries)
    paragraphs = re.split(r"\n\n+", text)
    if len(paragraphs) <= 1:
        # Can't split by paragraph; return as-is (oversized but coherent)
        return [text]

    chunks: list[str] = []
    current_paragraphs: list[str] = []
    current_tokens = 0

    for para in paragraphs:
        para_tokens = _estimate_tokens(para)

        if current_tokens + para_tokens > max_tokens and current_paragraphs:
            # Emit current chunk
            chunks.append("\n\n".join(current_paragraphs))

            # Keep overlap: walk backwards through current_paragraphs
            overlap_paras: list[str] = []
            overlap_count = 0
            for p in reversed(current_paragraphs):
                p_tokens = _estimate_tokens(p)
                if overlap_count + p_tokens > overlap_tokens:
                    break
                overlap_paras.insert(0, p)
                overlap_count += p_tokens

            current_paragraphs = overlap_paras
            current_tokens = overlap_count

        current_paragraphs.append(para)
        current_tokens += para_tokens

    # Emit final chunk
    if current_paragraphs:
        chunks.append("\n\n".join(current_paragraphs))

    return chunks


def chunk_document(
    markdown: str,
    max_chunk_tokens: int = 1500,
    min_chunk_tokens: int = 50,
    overlap_tokens: int = 100,
) -> list[Chunk]:
    """Chunk a markdown document using hybrid heading + size strategy.

    Args:
        markdown: The markdown text to chunk.
        max_chunk_tokens: Maximum tokens per chunk before sub-splitting.
        min_chunk_tokens: Minimum tokens; smaller chunks are skipped.
        overlap_tokens: Token overlap when sub-splitting large sections.

    Returns:
        List of Chunk objects with text, heading_path, has_code, and chunk_index.
    """
    if not markdown or not markdown.strip():
        return []

    sections = _split_by_headings(markdown)
    headed_sections = _build_heading_paths(sections)

    chunks: list[Chunk] = []
    chunk_index = 0

    for heading_path, content in headed_sections:
        if not content.strip():
            continue

        # Prepend heading path as breadcrumb prefix for better embedding context
        prefix = f"{heading_path}: " if heading_path else ""

        sub_chunks = _sub_split(content, max_chunk_tokens, overlap_tokens)

        for sub_text in sub_chunks:
            full_text = f"{prefix}{sub_text}" if prefix else sub_text

            if _estimate_tokens(full_text) < min_chunk_tokens:
                continue

            chunks.append(
                Chunk(
                    text=full_text,
                    heading_path=heading_path,
                    has_code=_has_code_block(sub_text),
                    chunk_index=chunk_index,
                )
            )
            chunk_index += 1

    return chunks
