"""Shared retrieval output, extractive answer, and RAG pipeline wrapper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .text import sentences, tokenize


@dataclass(frozen=True, slots=True)
class Retrieval:
    doc_ids: tuple[str, ...]
    contexts: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PipelineOutput:
    query: str
    retrieved: tuple[str, ...]
    contexts: tuple[str, ...]
    answer: str


class Retriever(Protocol):
    def retrieve(self, query: str, k: int = 5) -> Retrieval:
        """Return ranked document ids and aligned contexts."""
        ...


def extractive_answer(query: str, contexts: tuple[str, ...]) -> str:
    """Select the title line and one answer-bearing body sentence."""
    if not contexts:
        return ""
    context_sentences = sentences(contexts[0])
    if not context_sentences:
        return ""
    chosen = [context_sentences[0]]
    if len(context_sentences) > 1:
        query_tokens = set(tokenize(query))
        second = context_sentences[1]
        best_index = max(
            range(1, len(context_sentences)),
            key=lambda index: (
                len(query_tokens & set(tokenize(context_sentences[index]))),
                -index,
            ),
        )
        best = context_sentences[best_index]
        if len(query_tokens & set(tokenize(best))) > len(
            query_tokens & set(tokenize(second))
        ):
            second = best
        chosen.append(second)
    return " ".join(chosen)


class RagPipeline:
    """Same extractive generator over one of the three retrievers."""

    def __init__(self, retriever: Retriever, *, k: int = 5) -> None:
        if k < 1:
            raise ValueError("k must be at least 1")
        self._retriever = retriever
        self._k = k

    def __call__(self, query: str) -> PipelineOutput:
        retrieval = self._retriever.retrieve(query, k=self._k)
        answer = extractive_answer(query, retrieval.contexts)
        return PipelineOutput(
            query=query,
            retrieved=retrieval.doc_ids,
            contexts=retrieval.contexts,
            answer=answer,
        )
