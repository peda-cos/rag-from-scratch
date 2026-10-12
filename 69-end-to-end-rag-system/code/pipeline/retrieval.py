"""BM25, deterministic dense retrieval, RRF, and hybrid candidate generation."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Protocol

from .text import char_trigrams, tokenize
from .types import Candidate, Chunk

DEFAULT_FIELD_WEIGHTS: Mapping[str, float] = MappingProxyType(
    {"body": 1.0, "title": 2.0, "symbol": 3.0}
)
DEFAULT_EMBED_DIM = 128
RRF_K = 60


def _validate_limit(limit: int) -> None:
    if not isinstance(limit, int) or isinstance(limit, bool):
        raise ValueError("limit must be an integer")
    if limit < 1:
        raise ValueError("limit must be at least 1")


class BM25Index:
    """Field-weighted Okapi BM25 over chunk anchors."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        field_weights: Mapping[str, float] | None = None,
    ) -> None:
        k1_value = float(k1)
        b_value = float(b)
        if not math.isfinite(k1_value) or k1_value < 0.0:
            raise ValueError("k1 must be finite and non-negative")
        if not math.isfinite(b_value) or not 0.0 <= b_value <= 1.0:
            raise ValueError("b must be finite and between 0 and 1")
        weights = DEFAULT_FIELD_WEIGHTS if field_weights is None else field_weights
        if not weights:
            raise ValueError("field_weights must not be empty")
        validated: dict[str, float] = {}
        for field, raw_weight in weights.items():
            weight = float(raw_weight)
            if not math.isfinite(weight) or weight <= 0.0:
                raise ValueError(
                    f"field weight for {field!r} must be finite and positive"
                )
            validated[field] = weight
        self.k1 = k1_value
        self.b = b_value
        self.field_weights = validated
        self._chunks: list[Chunk] = []
        self._lengths: list[float] = []
        self._postings: dict[str, dict[int, float]] = {}
        self._total_length = 0.0
        self._anchors: set[str] = set()
        for chunk in chunks:
            self._add(chunk)

    def _add(self, chunk: Chunk) -> None:
        if chunk.anchor in self._anchors:
            raise ValueError(f"duplicate chunk anchor: {chunk.anchor!r}")
        self._anchors.add(chunk.anchor)
        weighted: dict[str, float] = {}
        fields: dict[str, str] = {"body": chunk.text, "title": chunk.title}
        if chunk.symbol is not None:
            fields["symbol"] = chunk.symbol
        for field, text in fields.items():
            weight = self.field_weights[field]
            for token, count in Counter(tokenize(text)).items():
                weighted[token] = weighted.get(token, 0.0) + weight * count
        index = len(self._chunks)
        length = sum(weighted.values())
        self._chunks.append(chunk)
        self._lengths.append(length)
        self._total_length += length
        for token, frequency in weighted.items():
            self._postings.setdefault(token, {})[index] = frequency

    def __len__(self) -> int:
        return len(self._chunks)

    def idf(self, token: str) -> float:
        """BM25 IDF for one token; unseen tokens get the maximum corpus IDF."""
        postings = self._postings.get(token)
        document_count = len(self._chunks)
        if document_count == 0:
            return 0.0
        if postings is None:
            return math.log(1.0 + (document_count + 0.5) / 0.5)
        frequency = len(postings)
        return math.log(
            1.0 + (document_count - frequency + 0.5) / (frequency + 0.5)
        )

    @property
    def default_idf(self) -> float:
        return self.idf("__out_of_vocabulary__")

    def search(self, query: str, limit: int) -> list[tuple[Chunk, float]]:
        _validate_limit(limit)
        query_counts = Counter(tokenize(query))
        document_count = len(self._chunks)
        if document_count == 0 or not query_counts:
            return []
        average_length = self._total_length / document_count
        if average_length == 0.0:
            return []

        candidates: set[int] = set()
        for token in query_counts:
            postings = self._postings.get(token)
            if postings is not None:
                candidates.update(postings)

        scored: list[tuple[Chunk, float]] = []
        for index in candidates:
            length = self._lengths[index]
            length_ratio = length / average_length
            score = 0.0
            for token, query_frequency in query_counts.items():
                postings = self._postings.get(token)
                if postings is None:
                    continue
                frequency = postings.get(index)
                if frequency is None:
                    continue
                document_frequency = len(postings)
                idf = math.log(
                    1.0
                    + (document_count - document_frequency + 0.5)
                    / (document_frequency + 0.5)
                )
                denominator = frequency + self.k1 * (
                    1.0 - self.b + self.b * length_ratio
                )
                score += (
                    query_frequency
                    * idf
                    * frequency
                    * (self.k1 + 1.0)
                    / denominator
                )
            if score > 0.0:
                scored.append((self._chunks[index], score))
        scored.sort(key=lambda item: (-item[1], item[0].anchor))
        return scored[:limit]


def mock_embed(text: str, dim: int = DEFAULT_EMBED_DIM) -> list[float]:
    """Deterministic hashed embedding over whole tokens and character trigrams."""
    if not isinstance(dim, int) or isinstance(dim, bool):
        raise ValueError("dim must be an integer")
    if dim <= 0:
        raise ValueError("dim must be positive")
    vector = [0.0] * dim
    for token, count in Counter(tokenize(text)).items():
        weight = 1.0 + math.log(count)
        digest = hashlib.blake2b(
            token.encode("utf-8"), digest_size=16, person=b"rag69-emb"
        ).digest()
        index = int.from_bytes(digest[:8], "big") % dim
        sign = 1.0 if digest[8] & 1 else -1.0
        vector[index] += sign * weight
    for trigram in char_trigrams(text):
        digest = hashlib.blake2b(
            trigram.encode("utf-8"), digest_size=16, person=b"rag69-tri"
        ).digest()
        index = int.from_bytes(digest[:8], "big") % dim
        sign = 1.0 if digest[8] & 1 else -1.0
        vector[index] += sign * 0.35
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return vector
    return [value / norm for value in vector]


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError(
            f"embedding dimension mismatch: {len(left)} != {len(right)}"
        )
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (left_norm * right_norm)))


class DenseIndex:
    """Exhaustive cosine index; the fixture corpus does not need an ANN."""

    def __init__(self, chunks: Sequence[Chunk], dim: int = DEFAULT_EMBED_DIM) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._chunks: list[Chunk] = []
        self._vectors: list[list[float]] = []
        seen: set[str] = set()
        for chunk in chunks:
            if chunk.anchor in seen:
                raise ValueError(f"duplicate chunk anchor: {chunk.anchor!r}")
            seen.add(chunk.anchor)
            self._chunks.append(chunk)
            self._vectors.append(mock_embed(chunk.index_text(), dim))
        self.dim = dim

    def __len__(self) -> int:
        return len(self._chunks)

    def search(self, query: str, limit: int) -> list[tuple[Chunk, float]]:
        _validate_limit(limit)
        if not self._chunks:
            return []
        query_vector = mock_embed(query, self.dim)
        scored = [
            (chunk, cosine(query_vector, vector))
            for chunk, vector in zip(self._chunks, self._vectors, strict=True)
        ]
        scored.sort(key=lambda item: (-item[1], item[0].anchor))
        return scored[:limit]


def rrf(
    rankings: Sequence[Sequence[str]],
    *,
    k: int = RRF_K,
    weights: Sequence[float] | None = None,
) -> list[tuple[str, float]]:
    """Weighted reciprocal rank fusion with per-list deduplication."""
    if k < 1:
        raise ValueError("k must be at least 1")
    if weights is None:
        active_weights = [1.0] * len(rankings)
    else:
        if len(weights) != len(rankings):
            raise ValueError(
                f"weights length {len(weights)} does not match "
                f"{len(rankings)} rankings"
            )
        active_weights = []
        for weight in weights:
            value = float(weight)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError("weights must be finite and non-negative")
            active_weights.append(value)
    if not any(weight > 0.0 for weight in active_weights):
        raise ValueError("at least one weight must be positive")

    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, active_weights, strict=True):
        seen: set[str] = set()
        rank = 0
        for anchor in ranking:
            if anchor in seen:
                continue
            seen.add(anchor)
            rank += 1
            scores[anchor] = scores.get(anchor, 0.0) + weight / (k + rank)
    fused = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return fused


def _anchor_ranks(hits: Sequence[tuple[Chunk, float]]) -> dict[str, int]:
    return {chunk.anchor: rank for rank, (chunk, _) in enumerate(hits, start=1)}


class HybridIndex:
    """BM25 plus dense candidates fused with RRF, then fused across rewrites."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            raise ValueError("at least one chunk is required")
        self.chunks = tuple(chunks)
        self._by_anchor = {chunk.anchor: chunk for chunk in self.chunks}
        self.bm25 = BM25Index(self.chunks)
        self.dense = DenseIndex(self.chunks)

    def search(self, query: str, limit: int) -> list[Candidate]:
        _validate_limit(limit)
        if not query.strip():
            return []
        bm25_hits = self.bm25.search(query, limit)
        dense_hits = self.dense.search(query, limit)
        bm25_ranks = _anchor_ranks(bm25_hits)
        dense_ranks = _anchor_ranks(dense_hits)
        fused = rrf(
            [
                [chunk.anchor for chunk, _ in bm25_hits],
                [chunk.anchor for chunk, _ in dense_hits],
            ],
            k=RRF_K,
            weights=(1.0, 1.0),
        )
        candidates: list[Candidate] = []
        for rank, (anchor, score) in enumerate(fused[:limit], start=1):
            chunk = self._by_anchor[anchor]
            candidates.append(
                Candidate(
                    chunk=chunk,
                    score=score,
                    retrieval_rank=rank,
                    bm25_rank=bm25_ranks.get(anchor),
                    dense_rank=dense_ranks.get(anchor),
                )
            )
        return candidates

    def search_many(
        self,
        queries: Sequence[str],
        weights: Sequence[float],
        limit: int,
    ) -> list[Candidate]:
        if not queries:
            raise ValueError("at least one query is required")
        if len(weights) != len(queries):
            raise ValueError("weights must match the number of queries")
        for query in queries:
            if not query.strip():
                raise ValueError("queries must not be empty")
        for weight in weights:
            if not math.isfinite(float(weight)) or float(weight) <= 0.0:
                raise ValueError("query weights must be finite and positive")
        _validate_limit(limit)

        per_query = [self.search(query, limit) for query in queries]
        fused = rrf(
            [[candidate.chunk.anchor for candidate in hits] for hits in per_query],
            k=RRF_K,
            weights=weights,
        )
        best_bm25: dict[str, int] = {}
        best_dense: dict[str, int] = {}
        for hits in per_query:
            for candidate in hits:
                anchor = candidate.chunk.anchor
                if candidate.bm25_rank is not None:
                    previous = best_bm25.get(anchor)
                    best_bm25[anchor] = (
                        candidate.bm25_rank
                        if previous is None
                        else min(previous, candidate.bm25_rank)
                    )
                if candidate.dense_rank is not None:
                    previous = best_dense.get(anchor)
                    best_dense[anchor] = (
                        candidate.dense_rank
                        if previous is None
                        else min(previous, candidate.dense_rank)
                    )
        candidates: list[Candidate] = []
        for rank, (anchor, score) in enumerate(fused[:limit], start=1):
            chunk = self._by_anchor[anchor]
            candidates.append(
                Candidate(
                    chunk=chunk,
                    score=score,
                    retrieval_rank=rank,
                    bm25_rank=best_bm25.get(anchor),
                    dense_rank=best_dense.get(anchor),
                )
            )
        return candidates


class Bm25Retriever:
    """The chunker-only ablation: BM25 rankings fused across rewrites."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            raise ValueError("at least one chunk is required")
        self.chunks = tuple(chunks)
        self.bm25 = BM25Index(self.chunks)
        self._by_anchor = {chunk.anchor: chunk for chunk in self.chunks}

    def search_many(
        self,
        queries: Sequence[str],
        weights: Sequence[float],
        limit: int,
    ) -> list[Candidate]:
        if not queries:
            raise ValueError("at least one query is required")
        if len(weights) != len(queries):
            raise ValueError("weights must match the number of queries")
        for query in queries:
            if not query.strip():
                raise ValueError("queries must not be empty")
        for weight in weights:
            if not math.isfinite(float(weight)) or float(weight) <= 0.0:
                raise ValueError("query weights must be finite and positive")
        _validate_limit(limit)

        per_query = [self.bm25.search(query, limit) for query in queries]
        fused = rrf(
            [[chunk.anchor for chunk, _ in hits] for hits in per_query],
            k=RRF_K,
            weights=weights,
        )
        best_bm25: dict[str, int] = {}
        for hits in per_query:
            for rank, (chunk, _) in enumerate(hits, start=1):
                previous = best_bm25.get(chunk.anchor)
                best_bm25[chunk.anchor] = (
                    rank if previous is None else min(previous, rank)
                )
        candidates: list[Candidate] = []
        for rank, (anchor, score) in enumerate(fused[:limit], start=1):
            candidates.append(
                Candidate(
                    chunk=self._by_anchor[anchor],
                    score=score,
                    retrieval_rank=rank,
                    bm25_rank=best_bm25.get(anchor),
                    dense_rank=None,
                )
            )
        return candidates


class HybridRetriever:
    """Adapter exposing HybridIndex through the Retriever protocol."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self.index = HybridIndex(chunks)
        self.chunks = self.index.chunks
        self.bm25 = self.index.bm25

    def search_many(
        self,
        queries: Sequence[str],
        weights: Sequence[float],
        limit: int,
    ) -> list[Candidate]:
        return self.index.search_many(queries, weights, limit)


class Retriever(Protocol):
    """First-stage retrieval contract used by the pipeline."""

    def search_many(
        self,
        queries: Sequence[str],
        weights: Sequence[float],
        limit: int,
    ) -> list[Candidate]: ...
