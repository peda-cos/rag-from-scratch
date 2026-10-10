"""Six-metric orchestration, aggregation, and failure attribution."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .claims import answer_relevance, extract_claims
from .judge import Judge, MockJudge
from .metrics import ndcg_at_k, precision_at_k, recall_at_k
from .pipelines import PipelineOutput
from .qrels import Qrel


@dataclass(frozen=True, slots=True)
class QueryEvaluation:
    qrel: Qrel
    retrieved: tuple[str, ...]
    answer: str
    claims: tuple[str, ...]
    supported: tuple[bool, ...]
    precision: dict[int, float]
    recall: dict[int, float]
    ndcg: dict[int, float]
    reciprocal_rank: float
    faithfulness: float
    answer_relevance: float


@dataclass(frozen=True, slots=True)
class AggregateMetrics:
    precision: float
    recall: float
    ndcg: float
    mrr: float


@dataclass(frozen=True, slots=True)
class Diagnosis:
    retrieval: int
    ranking: int
    grounding: int
    relevance: int
    primary: str


@dataclass(frozen=True, slots=True)
class PipelineReport:
    ks: tuple[int, ...]
    queries: tuple[QueryEvaluation, ...]
    metrics: dict[int, AggregateMetrics]
    faithfulness: float
    answer_relevance: float
    diagnosis: Diagnosis


def _validate_ks(ks: Sequence[int]) -> tuple[int, ...]:
    if not ks:
        raise ValueError("ks must contain at least one cutoff")
    if any(k < 1 for k in ks):
        raise ValueError("every k must be at least 1")
    if len(set(ks)) != len(ks):
        raise ValueError("ks must not contain duplicates")
    return tuple(ks)


def _reciprocal_rank(retrieved: Sequence[str], gold: Sequence[str]) -> float:
    gold_set = set(gold)
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in gold_set:
            return 1.0 / rank
    return 0.0


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _diagnose(queries: Sequence[QueryEvaluation], k: int) -> Diagnosis:
    retrieval = 0
    ranking = 0
    grounding = 0
    relevance = 0
    for query in queries:
        if query.recall[k] < 1.0:
            retrieval += 1
        elif query.ndcg[k] < 1.0:
            ranking += 1
        if query.faithfulness < 1.0:
            grounding += 1
        if query.answer_relevance < 1.0:
            relevance += 1
    primary = "healthy"
    for name, count in (
        ("retrieval", retrieval),
        ("ranking", ranking),
        ("grounding", grounding),
        ("relevance", relevance),
    ):
        if count:
            primary = name
            break
    return Diagnosis(retrieval, ranking, grounding, relevance, primary)


def evaluate_pipeline(
    pipeline_fn: Callable[[str], PipelineOutput],
    qrels: Sequence[Qrel],
    ks: Sequence[int] = (5,),
    judge: Judge | None = None,
) -> PipelineReport:
    """Run a pipeline over qrels and compute every metric and diagnosis."""
    if not qrels:
        raise ValueError("qrels must contain at least one query")
    cutoffs = _validate_ks(ks)
    active_judge = MockJudge() if judge is None else judge
    evaluations: list[QueryEvaluation] = []
    for qrel in qrels:
        output = pipeline_fn(qrel.query)
        if len(output.retrieved) != len(output.contexts):
            raise ValueError(
                f"pipeline returned {len(output.retrieved)} ids but "
                f"{len(output.contexts)} contexts for {qrel.qid!r}"
            )
        claims = extract_claims(output.answer)
        context = "\n\n".join(output.contexts)
        supported = tuple(
            active_judge.supports(claim, context) for claim in claims
        )
        precision = {
            k: precision_at_k(output.retrieved, qrel.gold_doc_ids, k)
            for k in cutoffs
        }
        recall = {
            k: recall_at_k(output.retrieved, qrel.gold_doc_ids, k)
            for k in cutoffs
        }
        ndcg = {
            k: ndcg_at_k(output.retrieved, qrel.graded_relevance, k)
            for k in cutoffs
        }
        evaluations.append(
            QueryEvaluation(
                qrel=qrel,
                retrieved=output.retrieved,
                answer=output.answer,
                claims=claims,
                supported=supported,
                precision=precision,
                recall=recall,
                ndcg=ndcg,
                reciprocal_rank=_reciprocal_rank(
                    output.retrieved, qrel.gold_doc_ids
                ),
                faithfulness=(
                    sum(supported) / len(supported) if supported else 0.0
                ),
                answer_relevance=answer_relevance(
                    qrel.query, output.answer, active_judge
                ),
            )
        )
    metrics = {
        k: AggregateMetrics(
            precision=_mean([query.precision[k] for query in evaluations]),
            recall=_mean([query.recall[k] for query in evaluations]),
            ndcg=_mean([query.ndcg[k] for query in evaluations]),
            mrr=_mean([query.reciprocal_rank for query in evaluations]),
        )
        for k in cutoffs
    }
    return PipelineReport(
        ks=cutoffs,
        queries=tuple(evaluations),
        metrics=metrics,
        faithfulness=_mean(
            [query.faithfulness for query in evaluations]
        ),
        answer_relevance=_mean(
            [query.answer_relevance for query in evaluations]
        ),
        diagnosis=_diagnose(evaluations, max(cutoffs)),
    )
