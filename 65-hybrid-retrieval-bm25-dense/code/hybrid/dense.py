"""Exhaustive cosine index; the fixture corpus does not need an ANN structure."""

from __future__ import annotations

from .embedding import Embedder, cosine, mock_embed
from .types import ScoredDoc


class DenseIndex:
    """Flat deterministic vector index with stable doc-id tie-breaking."""

    def __init__(self, embed: Embedder = mock_embed) -> None:
        self._embed = embed
        self._docs: list[str] = []
        self._vectors: list[list[float]] = []
        self._ids: set[str] = set()
        self._dim: int | None = None

    def __len__(self) -> int:
        return len(self._docs)

    def add(self, doc_id: str, text: str) -> None:
        if doc_id in self._ids:
            raise ValueError(f"duplicate document id: {doc_id!r}")
        vector = self._embed(text)
        if self._dim is None:
            self._dim = len(vector)
        elif len(vector) != self._dim:
            raise ValueError(
                "embedding dimension mismatch: "
                f"expected {self._dim}, got {len(vector)}"
            )
        self._docs.append(doc_id)
        self._vectors.append(vector)
        self._ids.add(doc_id)

    def search(self, query: str, limit: int = 10) -> list[ScoredDoc]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if not self._docs:
            return []
        if self._dim is None:
            raise ValueError("index has no embedding dimension")
        query_vector = self._embed(query)
        if len(query_vector) != self._dim:
            raise ValueError(
                "query embedding dimension mismatch: "
                f"expected {self._dim}, got {len(query_vector)}"
            )
        scored = [
            ScoredDoc(doc_id=doc_id, score=cosine(query_vector, vector))
            for doc_id, vector in zip(self._docs, self._vectors, strict=True)
        ]
        scored.sort(key=lambda hit: (-hit.score, hit.doc_id))
        return scored[:limit]
