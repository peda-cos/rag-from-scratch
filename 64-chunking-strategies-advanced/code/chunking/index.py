"""A small deterministic dense index over chunks."""

from __future__ import annotations

from collections.abc import Iterable

from .embedding import Embedder, cosine, mock_embed
from .types import Chunk, Hit


class DenseIndex:
    """Exhaustive cosine index; small corpora make an ANN structure unnecessary."""

    def __init__(self, embed: Embedder = mock_embed) -> None:
        self._embed = embed
        self._chunks: list[Chunk] = []
        self._vectors: list[list[float]] = []
        self._dim: int | None = None

    def __len__(self) -> int:
        return len(self._chunks)

    def add(self, chunks: Iterable[Chunk]) -> None:
        for chunk in chunks:
            vector = self._embed(chunk.index_text)
            if self._dim is None:
                self._dim = len(vector)
            elif len(vector) != self._dim:
                raise ValueError(
                    "embedding dimension mismatch: "
                    f"expected {self._dim}, got {len(vector)}"
                )
            self._chunks.append(chunk)
            self._vectors.append(vector)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        if k < 1:
            raise ValueError("k must be at least 1")
        if not self._chunks:
            return []
        query_vector = self._embed(query)
        if self._dim is None:
            raise ValueError("index has no embedding dimension")
        if len(query_vector) != self._dim:
            raise ValueError(
                "query embedding dimension mismatch: "
                f"expected {self._dim}, got {len(query_vector)}"
            )
        scored = [
            Hit(chunk=chunk, score=cosine(query_vector, vector))
            for chunk, vector in zip(self._chunks, self._vectors, strict=True)
        ]
        scored.sort(
            key=lambda hit: (
                -hit.score,
                hit.chunk.doc_id,
                hit.chunk.start,
                hit.chunk.strategy,
            )
        )
        return scored[:k]
