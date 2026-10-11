"""Six-metric orchestration, diagnosis, and the fixture headline."""

from __future__ import annotations

import math

import pytest

from rageval.evaluation import (
    QueryEvaluation,
    _diagnose,
    evaluate_pipeline,
)
from rageval.judge import MockJudge
from rageval.pipelines import PipelineOutput, RagPipeline
from rageval.qrels import Qrel

GOLD_QREL = Qrel(
    "q",
    "what is gold answer",
    ("gold",),
    {"gold": 3},
    "gold answer",
)


def _output(
    retrieved: tuple[str, ...] = ("other", "gold"),
    contexts: tuple[str, ...] = ("other context", "gold answer"),
    answer: str = "gold answer.",
) -> PipelineOutput:
    return PipelineOutput("what is gold answer", retrieved, contexts, answer)


def test_evaluate_pipeline_computes_all_six_metrics() -> None:
    report = evaluate_pipeline(
        lambda query: _output(), (GOLD_QREL,), ks=(2,), judge=MockJudge()
    )
    metrics = report.metrics[2]
    assert metrics.precision == 0.5
    assert metrics.recall == 1.0
    assert metrics.mrr == 0.5
    assert metrics.ndcg == pytest.approx(1.0 / math.log2(3))
    assert report.faithfulness == 1.0
    assert report.answer_relevance == 1.0
    query = report.queries[0]
    assert query.reciprocal_rank == 0.5
    assert query.supported == (True,)


def test_evaluate_pipeline_per_k_values() -> None:
    report = evaluate_pipeline(
        lambda query: _output(), (GOLD_QREL,), ks=(1, 2), judge=MockJudge()
    )
    assert report.metrics[1].precision == 0.0
    assert report.metrics[1].recall == 0.0
    assert report.metrics[1].ndcg == 0.0
    assert report.metrics[2].precision == 0.5
    assert report.metrics[2].recall == 1.0
    assert report.metrics[2].mrr == 0.5


def test_empty_answer_scores_zero_answer_metrics() -> None:
    report = evaluate_pipeline(
        lambda query: _output(answer=""),
        (GOLD_QREL,),
        ks=(2,),
        judge=MockJudge(),
    )
    assert report.faithfulness == 0.0
    assert report.answer_relevance == 0.0
    assert report.queries[0].claims == ()


def test_diagnosis_counts_and_precedence() -> None:
    qrel = Qrel("q", "query", ("gold",), {"gold": 3}, "gold")

    def row(
        qid: str,
        *,
        recall: float,
        ndcg: float,
        faith: float,
        relevance: float,
    ) -> QueryEvaluation:
        return QueryEvaluation(
            qrel=qrel,
            retrieved=("gold",),
            answer="answer",
            claims=("answer",),
            supported=(True,),
            precision={5: 1.0},
            recall={5: recall},
            ndcg={5: ndcg},
            reciprocal_rank=1.0,
            faithfulness=faith,
            answer_relevance=relevance,
        )

    diagnosis = _diagnose(
        (
            row("r", recall=0.0, ndcg=0.0, faith=0.5, relevance=0.0),
            row("k", recall=1.0, ndcg=0.5, faith=1.0, relevance=1.0),
            row("g", recall=1.0, ndcg=1.0, faith=0.5, relevance=1.0),
            row("v", recall=1.0, ndcg=1.0, faith=1.0, relevance=0.0),
        ),
        5,
    )
    assert diagnosis.retrieval == 1
    assert diagnosis.ranking == 1
    assert diagnosis.grounding == 2
    assert diagnosis.relevance == 2
    assert diagnosis.primary == "retrieval"

    healthy = _diagnose(
        (row("h", recall=1.0, ndcg=1.0, faith=1.0, relevance=1.0),), 5
    )
    assert healthy.primary == "healthy"


def test_validation_of_cutoffs_and_output_shape() -> None:
    with pytest.raises(ValueError):
        evaluate_pipeline(lambda query: _output(), (GOLD_QREL,), ks=())
    with pytest.raises(ValueError):
        evaluate_pipeline(lambda query: _output(), (GOLD_QREL,), ks=(0,))
    with pytest.raises(ValueError):
        evaluate_pipeline(lambda query: _output(), (GOLD_QREL,), ks=(2, 2))
    with pytest.raises(ValueError):
        evaluate_pipeline(
            lambda query: _output(contexts=("only one",)),
            (GOLD_QREL,),
            ks=(2,),
        )
    with pytest.raises(ValueError):
        evaluate_pipeline(lambda query: _output(), (), ks=(2,))


def test_fixture_headline_outcomes(
    pipelines: dict[str, RagPipeline], qrels: tuple[Qrel, ...]
) -> None:
    reports = {
        name: evaluate_pipeline(
            pipelines[name], qrels, ks=(5,), judge=MockJudge()
        )
        for name in ("chunker", "hybrid", "hybrid+rerank")
    }
    chunk = reports["chunker"].metrics[5]
    hybrid = reports["hybrid"].metrics[5]
    rerank = reports["hybrid+rerank"].metrics[5]

    assert chunk.recall == 0.875
    assert hybrid.recall == 1.0
    assert chunk.mrr == pytest.approx(19 / 24)
    assert hybrid.mrr == pytest.approx(15 / 16)
    assert rerank.mrr == 1.0
    assert reports["hybrid+rerank"].metrics[5].ndcg == 1.0
    assert hybrid.recall > chunk.recall
    assert rerank.mrr > hybrid.mrr

    assert reports["chunker"].diagnosis.primary == "retrieval"
    assert reports["hybrid"].diagnosis.primary == "ranking"
    assert reports["hybrid+rerank"].diagnosis.primary == "healthy"
    assert reports["chunker"].diagnosis.retrieval == 1
    assert reports["chunker"].diagnosis.ranking == 2
    assert reports["chunker"].diagnosis.grounding == 1
    assert reports["chunker"].diagnosis.relevance == 6
