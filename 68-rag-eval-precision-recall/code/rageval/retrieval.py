"""BM25, deterministic dense retrieval, RRF, chunking, and reranking."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Mapping, Sequence

from .corpus import Document
from .pipelines import Retrieval
from .text import document_body_chunks, tokenize


class BM25Index:
    """Okapi BM25 over a fixed id -> text mapping."""

    def __init__(
        self,
        texts: Mapping[str, str],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if not texts:
            raise ValueError("BM25 needs at least one document")
        if not math.isfinite(k1) or k1 <= 0.0:
            raise ValueError("k1 must be finite and positive")
        if not math.isfinite(b) or not 0.0 <= b <= 1.0:
            raise ValueError("b must be finite and between 0 and 1")
        self._k1 = k1
        self._b = b
        self._term_counts = {
            doc_id: Counter(tokenize(text)) for doc_id, text in texts.items()
        }
        self._lengths = {
            doc_id: sum(counts.values())
            for doc_id, counts in self._term_counts.items()
        }
        self._avg_length = sum(self._lengths.values()) / len(self._lengths)
        self._document_frequency: Counter[str] = Counter()
        for counts in self._term_counts.values():
            self._document_frequency.update(counts.keys())
        self._documents = len(self._term_counts)

    def search(self, query: str, limit: int = 10) -> tuple[str, ...]:
        """Rank documents with a positive score, ties broken by document id."""
        if limit < 1:
            raise ValueError("limit must be at least 1")
        query_terms = Counter(tokenize(query))
        if not query_terms:
            return ()
        scored: list[tuple[str, float]] = []
        for doc_id, counts in self._term_counts.items():
            score = 0.0
            length = self._lengths[doc_id]
            for term, _query_frequency in query_terms.items():
                frequency = counts.get(term, 0)
                if frequency == 0:
                    continue
                df = self._document_frequency[term]
                idf = math.log(
                    1.0
                    + (self._documents - df + 0.5) / (df + 0.5)
                )
                denominator = frequency + self._k1 * (
                    1.0 - self._b + self._b * length / self._avg_length
                )
                score += idf * frequency * (self._k1 + 1.0) / denominator
            if score > 0.0:
                scored.append((doc_id, score))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return tuple(doc_id for doc_id, _score in scored[:limit])


def _embed(text: str, dimensions: int) -> tuple[float, ...]:
    vector = [0.0] * dimensions
    for token in tokenize(text):
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        hashed = int.from_bytes(digest, "big")
        vector[hashed % dimensions] += 1.0 if hashed & 1 else -1.0
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return tuple(vector)
    return tuple(value / norm for value in vector)


class DenseIndex:
    """Signed-hash embedding index with exhaustive cosine search."""

    def __init__(
        self, texts: Mapping[str, str], *, dimensions: int = 256
    ) -> None:
        if not texts:
            raise ValueError("dense index needs at least one document")
        if dimensions < 1:
            raise ValueError("dimensions must be at least 1")
        self._dimensions = dimensions
        self._vectors = {
            doc_id: _embed(text, dimensions) for doc_id, text in texts.items()
        }

    def search(self, query: str, limit: int = 10) -> tuple[str, ...]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        query_vector = _embed(query, self._dimensions)
        if not any(query_vector):
            return ()
        scored = [
            (
                doc_id,
                sum(a * b for a, b in zip(query_vector, vector, strict=True)),
            )
            for doc_id, vector in self._vectors.items()
        ]
        positive = [(doc_id, score) for doc_id, score in scored if score > 0.0]
        positive.sort(key=lambda item: (-item[1], item[0]))
        return tuple(doc_id for doc_id, _score in positive[:limit])


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    *,
    weights: Sequence[float] | None = None,
    k: int = 60,
    limit: int = 5,
) -> tuple[str, ...]:
    """Fuse ranked lists with weighted reciprocal rank fusion."""
    if k < 1:
        raise ValueError("RRF k must be at least 1")
    if limit < 1:
        raise ValueError("limit must be at least 1")
    if weights is not None and len(weights) != len(rankings):
        raise ValueError("weights must match the number of rankings")
    uses = [1.0] * len(rankings) if weights is None else list(weights)
    if any(not math.isfinite(weight) or weight < 0.0 for weight in uses):
        raise ValueError("weights must be finite and non-negative")
    scores: dict[str, float] = {}
    for weight, ranking in zip(uses, rankings, strict=True):
        for rank, doc_id in enumerate(dict.fromkeys(ranking), start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return tuple(doc_id for doc_id, _score in ordered[:limit])


class ChunkRetriever:
    """Fixed body-only chunks scored by BM25, mapped back to documents."""

    def __init__(self, documents: Sequence[Document], *, size: int = 24) -> None:
        if not documents:
            raise ValueError("chunk retriever needs at least one document")
        if size < 1:
            raise ValueError("chunk size must be at least 1")
        self._size = size
        self._contexts: dict[str, str] = {}
        self._parents: dict[str, str] = {}
        for document in documents:
            for index, chunk in enumerate(
                document_body_chunks(document.body, size)
            ):
                chunk_id = f"{document.doc_id}#{index:02d}"
                self._contexts[chunk_id] = chunk
                self._parents[chunk_id] = document.doc_id
        self._index = BM25Index(self._contexts)

    def retrieve(self, query: str, k: int = 5) -> Retrieval:
        if k < 1:
            raise ValueError("k must be at least 1")
        ordered: list[str] = []
        best_chunk: dict[str, str] = {}
        for chunk_id in self._index.search(query, limit=len(self._contexts)):
            doc_id = self._parents[chunk_id]
            best_chunk.setdefault(doc_id, chunk_id)
            if doc_id not in ordered:
                ordered.append(doc_id)
            if len(ordered) == k:
                break
        return Retrieval(
            doc_ids=tuple(ordered),
            contexts=tuple(self._contexts[best_chunk[doc_id]] for doc_id in ordered),
        )


class HybridRetriever:
    """BM25 plus dense retrieval fused with weighted RRF."""

    def __init__(
        self,
        documents: Sequence[Document],
        *,
        pool: int = 10,
        rrf_k: int = 60,
    ) -> None:
        if not documents:
            raise ValueError("hybrid retriever needs at least one document")
        if pool < 1:
            raise ValueError("pool must be at least 1")
        if rrf_k < 1:
            raise ValueError("rrf_k must be at least 1")
        self._pool = pool
        self._rrf_k = rrf_k
        self._documents = {document.doc_id: document for document in documents}
        texts = {document.doc_id: document.text() for document in documents}
        self._bm25 = BM25Index(texts)
        self._dense = DenseIndex(texts)

    def retrieve(self, query: str, k: int = 5) -> Retrieval:
        if k < 1:
            raise ValueError("k must be at least 1")
        lexical = self._bm25.search(query, limit=self._pool)
        dense = self._dense.search(query, limit=self._pool)
        ranked = reciprocal_rank_fusion(
            (lexical, dense), k=self._rrf_k, limit=k
        )
        return Retrieval(
            doc_ids=ranked,
            contexts=tuple(self._documents[doc_id].text() for doc_id in ranked),
        )


class LexicalReranker:
    """Joint query-document lexical scorer used as a reranker stand-in."""

    def __init__(self, documents: Sequence[Document]) -> None:
        if not documents:
            raise ValueError("reranker needs at least one document")
        self._documents = {document.doc_id: document for document in documents}
        document_frequency: Counter[str] = Counter()
        for document in documents:
            document_frequency.update(set(tokenize(document.text())))
        count = len(documents)
        self._idf = {
            term: math.log(1.0 + (count - df + 0.5) / (df + 0.5))
            for term, df in document_frequency.items()
        }

    def text_for(self, doc_id: str) -> str:
        """Full document text for a reranked candidate."""
        return self._documents[doc_id].text()

    def _coverage(self, query: set[str], document: set[str]) -> float:
        denominator = sum(self._idf.get(token, 1.0) for token in query)
        if denominator == 0.0:
            return 0.0
        overlap = sum(
            self._idf.get(token, 1.0)
            for token in query
            if token in document
        )
        return overlap / denominator

    def rerank(
        self,
        query: str,
        candidate_ids: Sequence[str],
        *,
        limit: int = 5,
    ) -> tuple[str, ...]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        query_tokens = tokenize(query)
        query_set = set(query_tokens)
        query_bigrams = set(zip(query_tokens, query_tokens[1:]))
        scored: list[tuple[str, float]] = []
        for position, doc_id in enumerate(dict.fromkeys(candidate_ids), start=1):
            try:
                document = self._documents[doc_id]
            except KeyError as error:
                raise ValueError(f"unknown candidate doc id: {doc_id!r}") from error
            title_tokens = set(tokenize(document.title))
            symbol_tokens = (
                set(tokenize(document.symbol)) if document.symbol else set()
            )
            body_tokens = set(tokenize(document.body))
            all_text = tokenize(document.text())
            all_tokens = set(all_text)
            document_bigrams = set(zip(all_text, all_text[1:]))
            bigram_overlap = (
                len(query_bigrams & document_bigrams) / len(query_bigrams)
                if query_bigrams
                else 0.0
            )
            score = (
                3.0 * self._coverage(query_set, all_tokens)
                + 3.0 * self._coverage(query_set, title_tokens)
                + 2.0 * self._coverage(query_set, symbol_tokens)
                + 1.0 * self._coverage(query_set, body_tokens)
                + 2.0 * bigram_overlap
                + 0.5 * (1.0 / position)
            )
            scored.append((doc_id, score))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return tuple(doc_id for doc_id, _score in scored[:limit])


class RerankRetriever:
    """Rerank a hybrid candidate pool without changing hybrid recall."""

    def __init__(
        self,
        hybrid: HybridRetriever,
        reranker: LexicalReranker,
        *,
        candidate_pool: int = 8,
    ) -> None:
        if candidate_pool < 1:
            raise ValueError("candidate_pool must be at least 1")
        self._hybrid = hybrid
        self._reranker = reranker
        self._candidate_pool = candidate_pool

    def retrieve(self, query: str, k: int = 5) -> Retrieval:
        if k < 1:
            raise ValueError("k must be at least 1")
        depth = max(k, self._candidate_pool)
        candidates = self._hybrid.retrieve(query, k=depth).doc_ids
        ranked = self._reranker.rerank(query, candidates, limit=k)
        return Retrieval(
            doc_ids=ranked,
            contexts=tuple(self._reranker.text_for(doc_id) for doc_id in ranked),
        )
