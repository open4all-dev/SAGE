"""Embedding client.

Uses Ollama's native embedding API so the whole stack runs on a local model
server with no PyTorch dependency. Vectors are L2-normalised, which turns
cosine similarity into a plain dot product.
"""

from __future__ import annotations

import logging

import httpx
import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingError(RuntimeError):
    """Raised when the embedding backend is unreachable or returns junk."""


class OllamaEmbedder:
    def __init__(
        self,
        model: str,
        host: str = "http://localhost:11434",
        batch_size: int = 32,
        timeout_s: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.batch_size = batch_size
        self._client = client or httpx.Client(timeout=timeout_s)

    # -- public API ---------------------------------------------------------
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed many texts; returns float32 array shaped (n, dim)."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            vectors.extend(self._embed_batch(batch))
            logger.debug("embedded %d/%d", min(start + len(batch), len(texts)), len(texts))
        return self._normalise(np.asarray(vectors, dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        vector = np.asarray(self._embed_batch([text])[0], dtype=np.float32)
        return self._normalise(vector.reshape(1, -1))[0]

    def close(self) -> None:
        self._client.close()

    # -- internals ----------------------------------------------------------
    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        if not batch:
            return []
        try:
            response = self._client.post(
                f"{self.host}/api/embed",
                json={"model": self.model, "input": batch},
            )
            response.raise_for_status()
            payload = response.json()
            embeddings = payload.get("embeddings")
            if not isinstance(embeddings, list) or len(embeddings) != len(batch):
                raise EmbeddingError("embedding backend returned an unexpected payload shape")
            return embeddings
        except httpx.HTTPError as exc:  # pragma: no cover - network failure
            raise EmbeddingError(
                f"embedding request to {self.host} failed: {exc}. Is `ollama serve` running?"
            ) from exc

    @staticmethod
    def _normalise(matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
        return matrix / np.clip(norms, 1e-8, None)
