from __future__ import annotations

from typing import Any, cast

import pytest

from pipeline.metrics import (
    AggregateMetrics,
    answer_relevance,
    evaluate,
    faithfulness,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from pipeline.types import Qrel, Result, RewriteResult


def test_precision_denominator_and_duplicates() -> None:
    assert precision_at_k(["a"], {"a"}, 2) == 0.5
    assert precision_at_k(["a", "a", "b"], {"a"}, 3) == pytest.approx(1 / 3)
    assert precision_at_k([], {"a"}, 2) == 0.0
    with pytest.raises(ValueError):
        precision_at_k(["a"], {"a"}, 0)
    with pytest.raises(ValueError):
        precision_at_k(["a"], set(), 1)


def test_recall_and_reciprocal_rank() -> None:
    assert recall_at_k(["a", "b"], {"a", "c"}, 2) == 0.5
    assert reciprocal_rank(["x", "a"], {"a"}) == 0.5
    assert reciprocal_rank(["x"], {"a"}) == 0.0
    assert mean_reciprocal_rank([["a"], ["x"]], [{"a"}, {"a"}]) == 0.5


def test_ndcg_graded_and_missing_high_grade() -> None:
    grades = {"a": 3, "b": 1}
    assert ndcg_at_k(["a", "b"], grades, 2) == pytest.approx(1.0)
    assert ndcg_at_k(["b", "a"], grades, 2) < 1.0
    assert ndcg_at_k(["x"], grades, 2) == 0.0
    with pytest.raises(ValueError):
        ndcg_at_k(["a"], {"a": -1}, 1)


def test_faithfulness_supported_and_unsupported_claims() -> None:
    context = "The alpha token is present. The timeout is 200 ms."
    assert faithfulness("The alpha token is present. [d:0]", [context]) == 1.0
    assert faithfulness("The alpha token is missing. [d:0]", [context]) == 0.0
    assert faithfulness("The timeout is 500 ms. [d:0]", [context]) == 0.0
    assert faithfulness("I do not know", [context]) == 0.0
    mixed = "The alpha token is present. [d:0] The timeout is 500 ms. [d:1]"
    assert faithfulness(mixed, [context]) == 0.5


def test_answer_relevance_and_refusal() -> None:
    assert answer_relevance("alpha token", "The alpha token is present. [d:0]") == 1.0
    assert answer_relevance("alpha token", "Alpha only. [d:0]") == 0.5
    assert answer_relevance("alpha token", "I do not know") == 0.0
    assert answer_relevance("", "anything") == 0.0


def test_aggregate_metric_keys() -> None:
    metrics = AggregateMetrics(0.5, 0.75, 0.8, 0.9, 1.0, 0.6)
    assert metrics.as_dict(4) == {
        "precision@4": 0.5,
        "recall@4": 0.75,
        "mrr": 0.8,
        "ndcg@4": 0.9,
        "faithfulness": 1.0,
        "answer_relevance": 0.6,
    }


def test_evaluate_aggregates_per_query_rows() -> None:
    qrels = (
        Qrel("q1", "alpha", ("doc-a:0",), {"doc-a:0": 3}, "alpha"),
        Qrel("q2", "beta", ("doc-b:0",), {"doc-b:0": 3}, "beta"),
    )
    chunks = _chunks_for_fake()

    class Fake:
        def query(self, question: str) -> Result:
            if question == "alpha":
                chunk = chunks[0]
                from pipeline.types import RankedChunk

                ranked = (RankedChunk(chunk, 1.0, 1.0, 1),)
                answer = f"The alpha token is present. [{chunk.anchor}]"
            else:
                ranked = ()
                answer = "I do not know"
            return Result(
                question=question,
                answer=answer,
                rewrite=RewriteResult("none", question, (question,), (1.0,)),
                candidates=(),
                ranked=ranked,
                latency_ms_per_stage={
                    "rewrite": 0.0,
                    "retrieve": 0.0,
                    "rerank": 0.0,
                    "generate": 0.0,
                },
            )

    report = evaluate(cast(Any, Fake()), qrels, k=2)
    assert report.k == 2
    assert [row.qid for row in report.queries] == ["q1", "q2"]
    assert report.queries[0].precision == 0.5
    assert report.queries[1].precision == 0.0
    assert report.queries[0].answer_relevance == 1.0
    assert report.queries[1].answer_relevance == 0.0
    assert report.metrics.recall == 0.5
    assert report.metrics.faithfulness == 0.5


def _chunks_for_fake() -> tuple[Any, ...]:
    from pipeline.chunking import Chunker
    from pipeline.types import Document

    return Chunker(target_chars=500).chunk_documents(
        (
            Document("doc-a", "Alpha", "The alpha token is present.", "A"),
            Document("doc-b", "Beta", "The beta token is present.", "B"),
        )
    )
