"""Deterministic citation generator with refuse-on-low-confidence."""

from __future__ import annotations

import math
from collections.abc import Sequence

from .text import REFUSAL, content_tokens, coverage, sentences
from .types import RankedChunk


class CitationGenerator:
    """Quote up to two retrieved sentences and attach their chunk anchors."""

    def __init__(
        self,
        refuse_threshold: float,
        max_chunks: int = 2,
        min_sentence_overlap: float = 0.15,
    ) -> None:
        if not math.isfinite(refuse_threshold):
            raise ValueError("refuse_threshold must be finite")
        if not 1 <= max_chunks <= 3:
            raise ValueError("max_chunks must be between 1 and 3")
        if not 0.0 <= min_sentence_overlap <= 1.0:
            raise ValueError("min_sentence_overlap must be in [0, 1]")
        self.refuse_threshold = refuse_threshold
        self.max_chunks = max_chunks
        self.min_sentence_overlap = min_sentence_overlap

    def generate(self, question: str, ranked: Sequence[RankedChunk]) -> str:
        if not question.strip():
            raise ValueError("question must not be empty")
        seen: set[str] = set()
        for hit in ranked:
            if hit.chunk.anchor in seen:
                raise ValueError(f"duplicate ranked anchor: {hit.chunk.anchor!r}")
            seen.add(hit.chunk.anchor)
        if not ranked:
            return REFUSAL
        best_context_overlap = max(
            coverage(question, hit.chunk.index_text()) for hit in ranked
        )
        if (
            ranked[0].confidence < self.refuse_threshold
            or best_context_overlap == 0.0
        ):
            return REFUSAL

        selected: list[tuple[float, int, str, str]] = []
        for order, hit in enumerate(ranked):
            best_sentence = ""
            best_overlap = 0.0
            for sentence in sentences(hit.chunk.text):
                overlap = coverage(question, sentence)
                if overlap > best_overlap:
                    best_sentence = sentence
                    best_overlap = overlap
            if best_sentence and best_overlap >= self.min_sentence_overlap:
                selected.append(
                    (best_overlap, order, best_sentence, hit.chunk.anchor)
                )
        if not selected:
            return REFUSAL
        selected.sort(key=lambda item: (-item[0], item[1], item[3]))
        chosen = selected[: self.max_chunks]
        return " ".join(
            f"{sentence} [{anchor}]" for _, _, sentence, anchor in chosen
        )


def claim_overlap(claim: str, context: str) -> float:
    """Content-token coverage of a claim by its context, used by metrics."""
    if not content_tokens(claim):
        return 0.0
    return coverage(claim, context)
