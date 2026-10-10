"""Retrieval metrics: precision@k, recall@k, MRR, and nDCG@k."""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence


def _require_k(k: int) -> None:
    if k < 1:
        raise ValueError("k must be at least 1")


def _require_gold(gold: Collection[str]) -> None:
    if not gold:
        raise ValueError("gold must contain at least one document id")


def _unique(items: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(items))


def precision_at_k(
    retrieved: Sequence[str], gold: Collection[str], k: int
) -> float:
    """Fraction of the top-k retrieval slots occupied by gold documents.

    The denominator is ``k`` even when fewer than ``k`` documents were
    returned, so missing slots are non-relevant. Duplicate retrieved ids count
    once.
    """
    _require_k(k)
    _require_gold(gold)
    gold_set = set(gold)
    top = _unique(retrieved)[:k]
    return sum(1 for doc_id in top if doc_id in gold_set) / k


def recall_at_k(
    retrieved: Sequence[str], gold: Collection[str], k: int
) -> float:
    """Fraction of the gold documents present in the top-k retrieval."""
    _require_k(k)
    _require_gold(gold)
    gold_set = set(gold)
    top = _unique(retrieved)[:k]
    return sum(1 for doc_id in top if doc_id in gold_set) / len(gold_set)


def mean_reciprocal_rank(
    retrieved_rankings: Sequence[Sequence[str]],
    gold_sets: Sequence[Collection[str]],
) -> float:
    """Mean of 1 / rank of the first gold document per query."""
    if not retrieved_rankings:
        raise ValueError("at least one retrieval ranking is required")
    if len(retrieved_rankings) != len(gold_sets):
        raise ValueError("retrieved_rankings and gold_sets must have equal length")
    total = 0.0
    for retrieved, gold in zip(retrieved_rankings, gold_sets, strict=True):
        _require_gold(gold)
        gold_set = set(gold)
        for rank, doc_id in enumerate(retrieved, start=1):
            if doc_id in gold_set:
                total += 1.0 / rank
                break
    return total / len(retrieved_rankings)


def ndcg_at_k(
    retrieved: Sequence[str],
    graded_relevance: Mapping[str, int],
    k: int,
) -> float:
    """Exponential-gain normalized discounted cumulative gain at k.

    ``DCG = sum((2**rel - 1) / log2(rank + 1))``. The ideal DCG uses every
    graded document, not only the retrieved ones, so missing a high-grade gold
    document lowers the score. Binary relevance reduces to
    ``1 / log2(rank + 1)``.
    """
    _require_k(k)
    if any(grade < 0 for grade in graded_relevance.values()):
        raise ValueError("graded relevance must be non-negative")
    gains = sorted(graded_relevance.values(), reverse=True)[:k]
    ideal = 0.0
    for rank, grade in enumerate(gains, start=1):
        ideal += float((2**grade) - 1) / math.log2(rank + 1)
    if ideal == 0.0:
        return 0.0
    top = _unique(retrieved)[:k]
    actual = 0.0
    for rank, doc_id in enumerate(top, start=1):
        grade = graded_relevance.get(doc_id, 0)
        actual += float((2**grade) - 1) / math.log2(rank + 1)
    return actual / ideal
