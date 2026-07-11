"""Sentence-transformers embedding model wrapper.

Loads all-MiniLM-L6-v2 (384-dim) lazily on first use.
The model is ~80MB and auto-downloaded on first run.
"""

from __future__ import annotations

import sys
from sentence_transformers import SentenceTransformer

_MODEL_NAME = "all-MiniLM-L6-v2"
_BATCH_SIZE = 32


class EmbeddingModel:
    """Wrapper around sentence-transformers for text embedding."""

    def __init__(self, model: SentenceTransformer) -> None:
        self._model = model

    @classmethod
    def load(cls) -> EmbeddingModel:
        """Load the embedding model. Downloads on first run (~80MB).

        Returns:
            An initialized EmbeddingModel ready for embedding.

        Raises:
            RuntimeError: If the model fails to load (network error, disk full, etc.).
        """
        print(f"Loading embedding model '{_MODEL_NAME}'...", file=sys.stderr)
        try:
            model = SentenceTransformer(_MODEL_NAME)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load embedding model '{_MODEL_NAME}': {e}"
            ) from e
        print("Embedding model loaded.", file=sys.stderr)
        return cls(model)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of text strings into 384-dim vectors.

        Args:
            texts: List of strings to embed.

        Returns:
            List of embedding vectors (each a list of 384 floats).
        """
        embeddings = self._model.encode(
            texts,
            batch_size=_BATCH_SIZE,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return embeddings.tolist()

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string.

        Args:
            text: The query string.

        Returns:
            A single 384-dim embedding vector.
        """
        return self.embed([text])[0]
