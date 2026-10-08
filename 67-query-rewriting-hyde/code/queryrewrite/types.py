"""Shared immutable value types for retrieval and query rewriting."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Document:
    """One indexable documentation record with an optional symbol name."""

    doc_id: str
    title: str
    body: str
    symbol: str | None = None

    def fields(self) -> dict[str, str]:
        fields = {"title": self.title, "body": self.body}
        if self.symbol is not None:
            fields["symbol"] = self.symbol
        return fields

    def dense_text(self) -> str:
        parts = [self.title]
        if self.symbol is not None:
            parts.append(self.symbol)
        parts.append(self.body)
        return " ".join(parts)


@dataclass(frozen=True, slots=True)
class ScoredDoc:
    doc_id: str
    score: float


@dataclass(frozen=True, slots=True)
class FusionHit:
    doc_id: str
    score: float
    ranks: tuple[int | None, ...]


@dataclass(frozen=True, slots=True)
class HybridHit:
    doc_id: str
    score: float
    bm25_rank: int | None
    dense_rank: int | None
    bm25_score: float | None
    dense_score: float | None


@dataclass(frozen=True, slots=True)
class RewriteResult:
    """One rewriter's output and the queries the retriever should run."""

    strategy: str
    original: str
    queries: tuple[str, ...]
    hypothetical: str | None = None
    dropped: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RewriteRun:
    rewrite: RewriteResult
    per_query: tuple[tuple[HybridHit, ...], ...]
    fused: tuple[FusionHit, ...]

    @property
    def ranking(self) -> tuple[str, ...]:
        return tuple(hit.doc_id for hit in self.fused)
