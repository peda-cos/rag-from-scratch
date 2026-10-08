"""Query rewriters: HyDE, multi-query expansion, decomposition, and identity."""

from __future__ import annotations

from typing import Protocol

from .llm import LLM
from .text import cap_sentences, jaccard, mean_pairwise_jaccard
from .types import RewriteResult


class Rewriter(Protocol):
    """A strategy that maps one user query to retrieval queries."""

    name: str

    def rewrite(self, query: str) -> RewriteResult: ...


def _clean_query(query: str) -> str:
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("query must not be empty")
    return cleaned


class IdentityRewriter:
    """No-rewrite baseline: retrieve with the user's query."""

    name = "none"

    def rewrite(self, query: str) -> RewriteResult:
        cleaned = _clean_query(query)
        return RewriteResult(strategy=self.name, original=cleaned, queries=(cleaned,))


class HyDERewriter:
    """Write a hypothetical answer and retrieve with it instead of the query."""

    name = "hyde"

    def __init__(
        self,
        llm: LLM,
        *,
        max_sentences: int = 2,
        max_chars: int = 280,
    ) -> None:
        if max_sentences < 1:
            raise ValueError("max_sentences must be at least 1")
        if max_chars < 1:
            raise ValueError("max_chars must be at least 1")
        self._llm = llm
        self._max_sentences = max_sentences
        self._max_chars = max_chars

    def rewrite(self, query: str) -> RewriteResult:
        cleaned = _clean_query(query)
        raw = self._llm.hypothetical_document(cleaned)
        hypothetical = cap_sentences(
            raw, self._max_sentences, self._max_chars
        ).strip()
        if not hypothetical:
            raise RuntimeError("HyDE produced an empty hypothetical document")
        return RewriteResult(
            strategy=self.name,
            original=cleaned,
            queries=(hypothetical,),
            hypothetical=hypothetical,
        )


class MultiQueryRewriter:
    """Expand one query into several paraphrases, declining near-duplicates."""

    name = "multi-query"

    def __init__(
        self,
        llm: LLM,
        *,
        count: int = 3,
        duplicate_threshold: float = 0.75,
    ) -> None:
        if not 1 <= count <= 10:
            raise ValueError("count must be between 1 and 10")
        if not 0.0 < duplicate_threshold <= 1.0:
            raise ValueError("duplicate_threshold must be in (0, 1]")
        self._llm = llm
        self._count = count
        self._duplicate_threshold = duplicate_threshold

    def rewrite(self, query: str) -> RewriteResult:
        cleaned = _clean_query(query)
        candidates = [
            paraphrase.strip()
            for paraphrase in self._llm.paraphrases(cleaned, self._count)
            if paraphrase.strip()
        ]
        kept: list[str] = []
        dropped: list[str] = []
        for candidate in candidates:
            if any(
                jaccard(candidate, existing) >= self._duplicate_threshold
                for existing in kept
            ):
                dropped.append(candidate)
            else:
                kept.append(candidate)
        if not kept:
            kept = [cleaned]
        elif len(kept) == 1 and jaccard(kept[0], cleaned) >= self._duplicate_threshold:
            dropped.append(kept[0])
            kept = [cleaned]
        return RewriteResult(
            strategy=self.name,
            original=cleaned,
            queries=tuple(kept),
            dropped=tuple(dropped),
        )


class DecomposeRewriter:
    """Split a multi-topic query into sub-questions, collapsing over-splits."""

    name = "decompose"

    def __init__(
        self,
        llm: LLM,
        *,
        max_subquestions: int = 4,
        duplicate_threshold: float = 0.8,
        over_split_threshold: float = 0.5,
    ) -> None:
        if not 1 <= max_subquestions <= 10:
            raise ValueError("max_subquestions must be between 1 and 10")
        for name, value in (
            ("duplicate_threshold", duplicate_threshold),
            ("over_split_threshold", over_split_threshold),
        ):
            if not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be in (0, 1]")
        self._llm = llm
        self._max_subquestions = max_subquestions
        self._duplicate_threshold = duplicate_threshold
        self._over_split_threshold = over_split_threshold

    def rewrite(self, query: str) -> RewriteResult:
        cleaned = _clean_query(query)
        candidates = [
            question.strip()
            for question in self._llm.decompose(cleaned)
            if question.strip()
        ]
        kept: list[str] = []
        dropped: list[str] = []
        for candidate in candidates:
            if any(
                jaccard(candidate, existing) >= self._duplicate_threshold
                for existing in kept
            ):
                dropped.append(candidate)
            else:
                kept.append(candidate)
        if len(kept) > self._max_subquestions:
            dropped.extend(kept[self._max_subquestions :])
            kept = kept[: self._max_subquestions]
        if kept and len(kept) > 1 and mean_pairwise_jaccard(kept) >= self._over_split_threshold:
            dropped.extend(kept)
            kept = [cleaned]
        if not kept:
            kept = [cleaned]
        return RewriteResult(
            strategy=self.name,
            original=cleaned,
            queries=tuple(kept),
            dropped=tuple(dropped),
        )
