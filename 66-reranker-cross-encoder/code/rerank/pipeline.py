"""Two-stage rerank pipeline, score cache, and the model scorer adapter."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Protocol

from .model import CrossEncoder
from .retrieval import Retriever
from .tokenization import tokenize_pair
from .types import Candidate, PipelineResult, RerankHit


class Scorer(Protocol):
    """Score candidate texts against one query; higher is more relevant."""

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        ...


class ScoreCache:
    """Per-process cache keyed by (query, document id).

    A document id must keep the same text for the lifetime of the cache,
    otherwise a cached score can be stale.  The fixture corpus is immutable.
    """

    def __init__(self) -> None:
        self._scores: dict[tuple[str, str], float] = {}
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._scores)

    def get(self, query: str, doc_id: str) -> float | None:
        key = (query, doc_id)
        value = self._scores.get(key)
        if value is None:
            self.misses += 1
            return None
        self.hits += 1
        return value

    def put(self, query: str, doc_id: str, score: float) -> None:
        if not math.isfinite(score):
            raise ValueError("cached scores must be finite")
        self._scores[(query, doc_id)] = float(score)


class CrossEncoderScorer:
    """Adapt the local cross-encoder to the pipeline scorer protocol."""

    def __init__(self, model: CrossEncoder) -> None:
        self.model = model

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        pairs = [
            tokenize_pair(
                query,
                text,
                vocab_size=self.model.config.vocab_size,
                max_length=self.model.config.max_length,
            )
            for text in texts
        ]
        return [float(score) for score in self.model.predict(pairs)]


class Reranker:
    """Production interface: rerank top-N candidates and expose the pipeline."""

    def __init__(self, scorer: Scorer, *, cache: ScoreCache | None = None) -> None:
        self.scorer = scorer
        self.cache = cache

    def rerank(
        self,
        query: str,
        candidates: Sequence[Candidate],
        top_k: int,
    ) -> list[RerankHit]:
        if not query.strip():
            raise ValueError("query must not be empty")
        if not candidates:
            raise ValueError("at least one candidate is required")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        seen: set[str] = set()
        for candidate in candidates:
            if candidate.doc_id in seen:
                raise ValueError(f"duplicate candidate id: {candidate.doc_id!r}")
            seen.add(candidate.doc_id)

        scores: list[float | None] = [None] * len(candidates)
        missing: list[int] = []
        for index, candidate in enumerate(candidates):
            cached = (
                self.cache.get(query, candidate.doc_id)
                if self.cache is not None
                else None
            )
            if cached is None:
                missing.append(index)
            else:
                scores[index] = cached

        if missing:
            fresh = self.scorer.score(
                query, [candidates[index].text for index in missing]
            )
            if len(fresh) != len(missing):
                raise ValueError(
                    "scorer returned "
                    f"{len(fresh)} scores for {len(missing)} candidates"
                )
            for index, score in zip(missing, fresh, strict=True):
                value = float(score)
                if not math.isfinite(value):
                    raise ValueError("scorer returned a non-finite score")
                scores[index] = value
                if self.cache is not None:
                    self.cache.put(query, candidates[index].doc_id, value)

        resolved = [score for score in scores if score is not None]
        if len(resolved) != len(candidates):
            raise RuntimeError("internal error: unresolved candidate score")

        hits = [
            RerankHit(
                doc_id=candidate.doc_id,
                score=resolved[index],
                retrieval_rank=index + 1,
            )
            for index, candidate in enumerate(candidates)
        ]
        hits.sort(key=lambda hit: (-hit.score, hit.doc_id))
        return hits[: min(top_k, len(hits))]

    def pipeline(
        self,
        query: str,
        retriever: Retriever,
        top_n: int,
        top_k: int,
    ) -> PipelineResult:
        if not query.strip():
            raise ValueError("query must not be empty")
        if top_n < 1:
            raise ValueError("top_n must be at least 1")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if top_k > top_n:
            raise ValueError("top_k must not exceed top_n")

        hits_before = self.cache.hits if self.cache is not None else 0
        misses_before = self.cache.misses if self.cache is not None else 0
        started = time.perf_counter()
        retrieved = list(retriever.search(query, limit=top_n))[:top_n]
        retrieved_at = time.perf_counter()
        if retrieved:
            ranked = tuple(self.rerank(query, retrieved, top_k))
        else:
            ranked = ()
        finished = time.perf_counter()
        hits_after = self.cache.hits if self.cache is not None else 0
        misses_after = self.cache.misses if self.cache is not None else 0
        cache_hits = hits_after - hits_before
        return PipelineResult(
            query=query,
            retrieved=tuple(retrieved),
            ranked=ranked,
            retrieve_seconds=retrieved_at - started,
            rerank_seconds=finished - retrieved_at,
            scored_pairs=len(retrieved) - cache_hits,
            cache_hits=cache_hits,
            cache_misses=misses_after - misses_before,
        )
