"""Retrieval metrics for single- and multi-gold labeled cases."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LabeledCase:
    case_id: str
    query: str
    gold: tuple[str, ...]
    category: str


@dataclass(frozen=True, slots=True)
class CaseEvaluation:
    case_id: str
    strategy: str
    ranking: tuple[str, ...]
    best_rank: int | None
    complete_rank: int | None
    recall: float
    mrr: float


@dataclass(frozen=True, slots=True)
class StrategySummary:
    strategy: str
    recall: float
    mrr: float
    top1: float
    complete_rate: float


def evaluate_case(
    case: LabeledCase,
    strategy: str,
    ranking: Sequence[str],
    k: int = 5,
) -> CaseEvaluation:
    """Compute ranks and coverage for one strategy on one labeled case."""
    if k < 1:
        raise ValueError("k must be at least 1")
    if not case.gold:
        raise ValueError("a labeled case needs at least one gold document")
    if len(set(case.gold)) != len(case.gold):
        raise ValueError("gold document ids must be unique")
    top = tuple(ranking[:k])
    positions: dict[str, int] = {}
    for position, doc_id in enumerate(top, start=1):
        positions.setdefault(doc_id, position)
    found = [positions[doc_id] for doc_id in case.gold if doc_id in positions]
    best_rank = min(found) if found else None
    complete_rank: int | None = None
    seen: set[str] = set()
    for position, doc_id in enumerate(top, start=1):
        if doc_id in case.gold:
            seen.add(doc_id)
        if len(seen) == len(case.gold):
            complete_rank = position
            break
    recall = sum(1 for doc_id in case.gold if doc_id in positions) / len(case.gold)
    mrr = sum(
        (1.0 / positions[doc_id] if doc_id in positions else 0.0)
        for doc_id in case.gold
    ) / len(case.gold)
    return CaseEvaluation(
        case_id=case.case_id,
        strategy=strategy,
        ranking=top,
        best_rank=best_rank,
        complete_rank=complete_rank,
        recall=recall,
        mrr=mrr,
    )


def summarize(evaluations: Sequence[CaseEvaluation]) -> tuple[StrategySummary, ...]:
    """Aggregate each strategy's per-case metrics; first-seen order is retained."""
    if not evaluations:
        raise ValueError("at least one evaluation is required")
    grouped: dict[str, list[CaseEvaluation]] = {}
    for evaluation in evaluations:
        grouped.setdefault(evaluation.strategy, []).append(evaluation)
    summaries: list[StrategySummary] = []
    for strategy, rows in grouped.items():
        total = len(rows)
        summaries.append(
            StrategySummary(
                strategy=strategy,
                recall=sum(row.recall for row in rows) / total,
                mrr=sum(row.mrr for row in rows) / total,
                top1=sum(1 for row in rows if row.best_rank == 1) / total,
                complete_rate=sum(
                    1 for row in rows if row.complete_rank is not None
                ) / total,
            )
        )
    return tuple(summaries)


def _winner_key(evaluation: CaseEvaluation) -> tuple[float, float, float, float]:
    complete = (
        float(evaluation.complete_rank)
        if evaluation.complete_rank is not None
        else math.inf
    )
    best = (
        float(evaluation.best_rank) if evaluation.best_rank is not None else math.inf
    )
    return (
        round(evaluation.recall, 12),
        -complete,
        -best,
        round(evaluation.mrr, 12),
    )


def case_winners(
    evaluations: Sequence[CaseEvaluation],
) -> dict[str, tuple[str, ...]]:
    """Pick every strategy tied for the best coverage/rank key per case."""
    if not evaluations:
        raise ValueError("at least one evaluation is required")
    grouped: dict[str, list[CaseEvaluation]] = {}
    for evaluation in evaluations:
        grouped.setdefault(evaluation.case_id, []).append(evaluation)
    winners: dict[str, tuple[str, ...]] = {}
    for case_id, rows in grouped.items():
        best_key = max(_winner_key(row) for row in rows)
        winners[case_id] = tuple(
            row.strategy for row in rows if _winner_key(row) == best_key
        )
    return winners
