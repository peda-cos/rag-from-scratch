"""Retrieval metrics over a labeled query suite."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

CATEGORIES = ("literal", "paraphrase", "ambiguous")


@dataclass(frozen=True, slots=True)
class LabeledQuery:
    query: str
    gold_doc_id: str
    category: str


@dataclass(frozen=True, slots=True)
class Metrics:
    recall: float
    mrr: float
    ndcg: float
    top1: float


@dataclass(frozen=True, slots=True)
class QueryResult:
    query: str
    category: str
    gold_doc_id: str
    rank: int | None


@dataclass(frozen=True, slots=True)
class Evaluation:
    k: int
    overall: Metrics
    by_category: dict[str, Metrics]
    per_query: tuple[QueryResult, ...]


def _metrics(ranks: Sequence[int | None]) -> Metrics:
    total = len(ranks)
    hits = [rank for rank in ranks if rank is not None]
    return Metrics(
        recall=len(hits) / total,
        mrr=sum(1.0 / rank for rank in hits) / total,
        ndcg=sum(1.0 / math.log2(rank + 1.0) for rank in hits) / total,
        top1=sum(1 for rank in ranks if rank == 1) / total,
    )


def evaluate(
    queries: Sequence[LabeledQuery],
    retrieve: Callable[[str], Sequence[str]],
    k: int = 5,
) -> Evaluation:
    """Compute hit-rate, MRR, nDCG, and top-1 over one gold document per query."""
    if not queries:
        raise ValueError("at least one labeled query is required")
    if k < 1:
        raise ValueError("k must be at least 1")
    for labeled in queries:
        if labeled.category not in CATEGORIES:
            raise ValueError(f"unknown query category: {labeled.category!r}")

    results: list[QueryResult] = []
    for labeled in queries:
        retrieved = list(retrieve(labeled.query))[:k]
        rank: int | None = None
        for position, doc_id in enumerate(retrieved, start=1):
            if doc_id == labeled.gold_doc_id:
                rank = position
                break
        results.append(
            QueryResult(
                query=labeled.query,
                category=labeled.category,
                gold_doc_id=labeled.gold_doc_id,
                rank=rank,
            )
        )

    by_category: dict[str, Metrics] = {}
    for category in CATEGORIES:
        category_ranks = [
            result.rank for result in results if result.category == category
        ]
        if category_ranks:
            by_category[category] = _metrics(category_ranks)

    return Evaluation(
        k=k,
        overall=_metrics([result.rank for result in results]),
        by_category=by_category,
        per_query=tuple(results),
    )
