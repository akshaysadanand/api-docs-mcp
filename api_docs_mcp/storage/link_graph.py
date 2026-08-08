"""Persistent link graph store for documentation crawling.

Stores directed URL graphs (url -> list of outgoing child URLs) as JSON
files in the api-docs-mcp data directory.
Enables instant, zero-HTTP crawl resumption when using --skip-indexed.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from api_docs_mcp.storage.vector_store import _default_data_dir


class LinkGraphStore:
    """JSON-backed persistent store for documentation link graphs."""

    def __init__(self, data_dir: str | None = None) -> None:
        self._data_dir = data_dir or _default_data_dir()
        self._graphs_dir = os.path.join(self._data_dir, "link_graphs")
        Path(self._graphs_dir).mkdir(parents=True, exist_ok=True)

    def _file_path(self, language: str, library: str) -> str:
        safe_lang = language.lower().replace("/", "_").replace("\\", "_")
        safe_lib = library.lower().replace("/", "_").replace("\\", "_")
        return os.path.join(self._graphs_dir, f"{safe_lang}_{safe_lib}.json")

    def load(self, language: str, library: str) -> dict[str, list[str]]:
        """Load the persisted link graph for a language/library.

        Args:
            language: Programming language.
            library: Library name.

        Returns:
            Dictionary mapping parent URLs to lists of outgoing child URLs.
            Returns an empty dict if no graph is stored.
        """
        path = self._file_path(language, library)
        if not os.path.exists(path):
            return {}

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return {k: list(v) for k, v in data.items() if isinstance(v, list)}
        except Exception as e:
            print(
                f"Warning: Failed to load link graph from {path}: {e}",
                file=sys.stderr,
            )
        return {}

    def save(
        self,
        language: str,
        library: str,
        graph: dict[str, list[str]],
    ) -> None:
        """Persist the link graph for a language/library.

        Args:
            language: Programming language.
            library: Library name.
            graph: Mapping of parent URLs to lists of outgoing child URLs.
        """
        path = self._file_path(language, library)
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(graph, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(
                f"Warning: Failed to save link graph to {path}: {e}",
                file=sys.stderr,
            )

    def delete(self, language: str, library: str) -> bool:
        """Delete the persisted link graph file for a language/library.

        Args:
            language: Programming language.
            library: Library name.

        Returns:
            True if file was deleted, False otherwise.
        """
        path = self._file_path(language, library)
        if os.path.exists(path):
            try:
                os.remove(path)
                return True
            except Exception as e:
                print(
                    f"Warning: Failed to delete link graph at {path}: {e}",
                    file=sys.stderr,
                )
        return False
