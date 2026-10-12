"""Shared immutable records for ingestion, retrieval, reranking, and generation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Document:
    """One source document with optional structural metadata."""

    doc_id: str
    title: str
    text: str
    symbol: str | None = None


@dataclass(frozen=True, slots=True)
class Chunk:
    """A source slice plus the anchor metadata carried through every stage."""

    doc_id: str
    chunk_index: int
    text: str
    start: int
    end: int
    title: str
    symbol: str | None
    strategy: str

    @property
    def anchor(self) -> str:
        return f"{self.doc_id}:{self.chunk_index}"

    def index_text(self) -> str:
        parts = [self.title]
        if self.symbol is not None:
            parts.append(self.symbol)
        parts.append(self.text)
        return " ".join(parts)


@dataclass(frozen=True, slots=True)
class Qrel:
    """One labeled query over chunk anchors."""

    qid: str
    query: str
    gold_anchors: tuple[str, ...]
    graded_relevance: dict[str, int]
    gold_answer_substring: str


@dataclass(frozen=True, slots=True)
class TrainingGroup:
    """One listwise reranker group resolved to concrete chunks."""

    query: str
    candidates: tuple[tuple[Chunk, float], ...]


@dataclass(frozen=True, slots=True)
class Candidate:
    """A first-stage hit with its retrieval provenance."""

    chunk: Chunk
    score: float
    retrieval_rank: int
    bm25_rank: int | None
    dense_rank: int | None


@dataclass(frozen=True, slots=True)
class RankedChunk:
    """A reranked hit with a calibrated confidence used for refusal."""

    chunk: Chunk
    confidence: float
    raw_score: float
    retrieval_rank: int


@dataclass(frozen=True, slots=True)
class RewriteResult:
    """One rewriter's output and the weighted queries to retrieve with."""

    strategy: str
    original: str
    queries: tuple[str, ...]
    weights: tuple[float, ...]
    hypothetical: str | None = None


@dataclass(frozen=True, slots=True)
class Result:
    """The full output of one pipeline query."""

    question: str
    answer: str
    rewrite: RewriteResult
    candidates: tuple[Candidate, ...]
    ranked: tuple[RankedChunk, ...]
    latency_ms_per_stage: dict[str, float]

    @property
    def top_k(self) -> tuple[RankedChunk, ...]:
        """The reranked top-k chunks handed to the generator."""
        return self.ranked

    @property
    def anchors(self) -> tuple[str, ...]:
        return tuple(hit.chunk.anchor for hit in self.ranked)
