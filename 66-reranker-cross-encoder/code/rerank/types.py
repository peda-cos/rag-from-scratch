"""Shared immutable values for the reranker pipeline."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Document:
    """One indexable document with an optional API symbol."""

    doc_id: str
    title: str
    body: str
    symbol: str | None = None

    def text(self) -> str:
        parts = [self.title]
        if self.symbol is not None:
            parts.append(self.symbol)
        parts.append(self.body)
        return " ".join(parts)

    def dense_text(self) -> str:
        return self.text()


@dataclass(frozen=True, slots=True)
class Candidate:
    """A first-stage hit passed to the cross-encoder."""

    doc_id: str
    text: str
    retrieval_score: float


@dataclass(frozen=True, slots=True)
class RerankHit:
    """A cross-encoder hit retaining its first-stage provenance."""

    doc_id: str
    score: float
    retrieval_rank: int


@dataclass(frozen=True, slots=True)
class TrainingTriple:
    """One hand-labeled (query, document, relevance) observation."""

    query: str
    document: str
    relevance: float


@dataclass(frozen=True, slots=True)
class PipelineResult:
    """The two-stage output and its measured stage costs."""

    query: str
    retrieved: tuple[Candidate, ...]
    ranked: tuple[RerankHit, ...]
    retrieve_seconds: float
    rerank_seconds: float
    scored_pairs: int
    cache_hits: int
    cache_misses: int
