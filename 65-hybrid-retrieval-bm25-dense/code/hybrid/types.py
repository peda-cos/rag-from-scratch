"""Shared immutable value types for hybrid retrieval."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Document:
    """One indexable documentation record with optional symbol name."""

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
