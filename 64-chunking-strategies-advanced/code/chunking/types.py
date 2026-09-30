"""Shared value objects for chunks and retrieval hits."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Chunk:
    """A source slice plus the metadata needed to index and attribute it."""

    text: str
    start: int
    end: int
    strategy: str
    doc_id: str = ""
    context: str = ""

    @property
    def index_text(self) -> str:
        """Text embedded for retrieval; structural chunks add their heading path."""
        if self.context:
            return f"{self.context}\n\n{self.text}"
        return self.text


@dataclass(frozen=True, slots=True)
class Hit:
    """A scored chunk returned by :class:`DenseIndex`."""

    chunk: Chunk
    score: float
