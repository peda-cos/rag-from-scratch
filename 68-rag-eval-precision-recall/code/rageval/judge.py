"""Judge contract and the deterministic lexical judge used by the demo."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from .text import tokenize


class Judge(Protocol):
    """A judge answers two independent questions about a RAG output."""

    def supports(self, claim: str, context: str) -> bool:
        """Whether a claim is supported by the retrieved context."""
        ...

    def addresses(self, question: str, answer: str) -> bool:
        """Whether an answer addresses the question's intent."""
        ...


@dataclass(frozen=True, slots=True)
class MockJudge:
    """Deterministic token-overlap stand-in for an LLM-as-judge.

    The judge is lexical: it can confirm that the words in a claim appear in
    the context, but it cannot detect a semantic contradiction built from the
    same words. Numeric tokens must match exactly, which catches changed
    thresholds and quoted values.
    """

    support_threshold: float = 0.8
    relevance_threshold: float = 0.75

    def __post_init__(self) -> None:
        for name, value in (
            ("support_threshold", self.support_threshold),
            ("relevance_threshold", self.relevance_threshold),
        ):
            if not math.isfinite(value) or not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be finite and in (0, 1]")

    def supports(self, claim: str, context: str) -> bool:
        claim_tokens = set(tokenize(claim))
        if not claim_tokens:
            return False
        context_tokens = set(tokenize(context))
        coverage = len(claim_tokens & context_tokens) / len(claim_tokens)
        numbers = {token for token in claim_tokens if token.isdigit()}
        return coverage >= self.support_threshold and numbers <= context_tokens

    def addresses(self, question: str, answer: str) -> bool:
        question_tokens = set(tokenize(question))
        if not question_tokens:
            return False
        answer_tokens = set(tokenize(answer))
        coverage = len(question_tokens & answer_tokens) / len(question_tokens)
        return coverage >= self.relevance_threshold
