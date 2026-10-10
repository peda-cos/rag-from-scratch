"""Claim extraction, faithfulness, and answer relevance."""

from __future__ import annotations

from collections.abc import Sequence

from .judge import Judge
from .text import sentences


def extract_claims(answer: str) -> tuple[str, ...]:
    """Split an answer into sentence-shaped claims."""
    return sentences(answer)


def faithfulness(
    claims: Sequence[str],
    context_texts: Sequence[str],
    judge: Judge,
) -> float:
    """Fraction of claims judged supported by the retrieved context."""
    if not claims:
        return 0.0
    context = "\n\n".join(context_texts)
    supported = sum(1 for claim in claims if judge.supports(claim, context))
    return supported / len(claims)


def answer_relevance(question: str, answer: str, judge: Judge) -> float:
    """1.0 when the answer addresses the question, else 0.0."""
    if not answer.strip():
        return 0.0
    return 1.0 if judge.addresses(question, answer) else 0.0
