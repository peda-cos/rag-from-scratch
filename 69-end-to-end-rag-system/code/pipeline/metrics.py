"""Six-metric evaluation over chunk anchors, including lexical judge proxies."""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from .pipeline import Pipeline
from .text import (
    REFUSAL,
    content_tokens,
    coverage,
    extract_claims,
    mean,
    numbers,
    strip_citations,
    unique_content,
)
from .types import Qrel


def _require_k(k: int) -> None:
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be an integer of at least 1")


def _require_gold(gold: Collection[str]) -> None:
    if not gold:
        raise ValueError("gold must contain at least one anchor")


def _unique(items: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(items))


def precision_at_k(
    retrieved: Sequence[str], gold: Collection[str], k: int
) -> float:
    _require_k(k)
    _require_gold(gold)
    gold_set = set(gold)
    top = _unique(retrieved)[:k]
    return sum(1 for anchor in top if anchor in gold_set) / k


def recall_at_k(
    retrieved: Sequence[str], gold: Collection[str], k: int
) -> float:
    _require_k(k)
    _require_gold(gold)
    gold_set = set(gold)
    top = _unique(retrieved)[:k]
    return sum(1 for anchor in top if anchor in gold_set) / len(gold_set)


def reciprocal_rank(retrieved: Sequence[str], gold: Collection[str]) -> float:
    _require_gold(gold)
    gold_set = set(gold)
    for rank, anchor in enumerate(_unique(retrieved), start=1):
        if anchor in gold_set:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(
    retrieved_rankings: Sequence[Sequence[str]],
    gold_sets: Sequence[Collection[str]],
) -> float:
    if not retrieved_rankings:
        raise ValueError("at least one ranking is required")
    if len(retrieved_rankings) != len(gold_sets):
        raise ValueError("rankings and gold sets must have equal length")
    return mean(
        [
            reciprocal_rank(retrieved, gold)
            for retrieved, gold in zip(
                retrieved_rankings, gold_sets, strict=True
            )
        ]
    )


def ndcg_at_k(
    retrieved: Sequence[str],
    graded_relevance: Mapping[str, int],
    k: int,
) -> float:
    _require_k(k)
    if any(grade < 0 for grade in graded_relevance.values()):
        raise ValueError("graded relevance must be non-negative")
    gains = sorted(graded_relevance.values(), reverse=True)[:k]
    ideal = 0.0
    for rank, grade in enumerate(gains, start=1):
        ideal += float((2**grade) - 1) / math.log2(rank + 1)
    if ideal == 0.0:
        return 0.0
    actual = 0.0
    for rank, anchor in enumerate(_unique(retrieved)[:k], start=1):
        grade = graded_relevance.get(anchor, 0)
        actual += float((2**grade) - 1) / math.log2(rank + 1)
    return actual / ideal


def faithfulness(answer: str, contexts: Sequence[str]) -> float:
    """Supported claims / claims; uncited or empty answers score zero."""
    claims = extract_claims(answer)
    if not claims:
        return 0.0
    context = "\n\n".join(contexts)
    context_numbers = set(numbers(context))
    supported = 0
    for claim in claims:
        if coverage(claim, context) < 0.8:
            continue
        claim_numbers = numbers(claim)
        if any(number not in context_numbers for number in claim_numbers):
            continue
        supported += 1
    return supported / len(claims)


def answer_relevance(question: str, answer: str) -> float:
    cleaned = strip_citations(answer)
    if not cleaned or cleaned.casefold() == REFUSAL.casefold():
        return 0.0
    wanted = unique_content(question)
    if not wanted:
        return 0.0
    present = set(content_tokens(cleaned))
    return sum(1 for token in wanted if token in present) / len(wanted)


@dataclass(frozen=True, slots=True)
class QueryEvaluation:
    qid: str
    question: str
    gold_anchors: tuple[str, ...]
    retrieved_anchors: tuple[str, ...]
    answer: str
    precision: float
    recall: float
    reciprocal_rank: float
    ndcg: float
    faithfulness: float
    answer_relevance: float
    first_gold_rank: int | None


@dataclass(frozen=True, slots=True)
class AggregateMetrics:
    precision: float
    recall: float
    mrr: float
    ndcg: float
    faithfulness: float
    answer_relevance: float

    def as_dict(self, k: int) -> dict[str, float]:
        return {
            f"precision@{k}": self.precision,
            f"recall@{k}": self.recall,
            "mrr": self.mrr,
            f"ndcg@{k}": self.ndcg,
            "faithfulness": self.faithfulness,
            "answer_relevance": self.answer_relevance,
        }


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    k: int
    queries: tuple[QueryEvaluation, ...]
    metrics: AggregateMetrics


def evaluate(
    pipeline: Pipeline,
    qrels: Sequence[Qrel],
    k: int = 4,
) -> EvaluationReport:
    _require_k(k)
    if not qrels:
        raise ValueError("qrels must not be empty")
    seen: set[str] = set()
    rows: list[QueryEvaluation] = []
    for qrel in qrels:
        if qrel.qid in seen:
            raise ValueError(f"duplicate qid: {qrel.qid!r}")
        seen.add(qrel.qid)
        result = pipeline.query(qrel.query)
        retrieved = result.anchors
        contexts = tuple(hit.chunk.text for hit in result.ranked)
        first_rank: int | None = None
        gold_set = set(qrel.gold_anchors)
        for rank, anchor in enumerate(retrieved, start=1):
            if anchor in gold_set:
                first_rank = rank
                break
        rows.append(
            QueryEvaluation(
                qid=qrel.qid,
                question=qrel.query,
                gold_anchors=qrel.gold_anchors,
                retrieved_anchors=retrieved,
                answer=result.answer,
                precision=precision_at_k(retrieved, qrel.gold_anchors, k),
                recall=recall_at_k(retrieved, qrel.gold_anchors, k),
                reciprocal_rank=reciprocal_rank(
                    retrieved, qrel.gold_anchors
                ),
                ndcg=ndcg_at_k(retrieved, qrel.graded_relevance, k),
                faithfulness=faithfulness(result.answer, contexts),
                answer_relevance=answer_relevance(qrel.query, result.answer),
                first_gold_rank=first_rank,
            )
        )
    metrics = AggregateMetrics(
        precision=mean([row.precision for row in rows]),
        recall=mean([row.recall for row in rows]),
        mrr=mean([row.reciprocal_rank for row in rows]),
        ndcg=mean([row.ndcg for row in rows]),
        faithfulness=mean([row.faithfulness for row in rows]),
        answer_relevance=mean([row.answer_relevance for row in rows]),
    )
    return EvaluationReport(k=k, queries=tuple(rows), metrics=metrics)
