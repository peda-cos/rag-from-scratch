import math

import pytest

from hybrid.evaluation import LabeledQuery, evaluate


def test_metrics_cover_rank_one_rank_three_and_miss() -> None:
    queries = [
        LabeledQuery("q1", "a", "literal"),
        LabeledQuery("q2", "b", "literal"),
        LabeledQuery("q3", "c", "paraphrase"),
    ]
    rankings = {
        "q1": ["a", "x", "y"],
        "q2": ["x", "y", "b"],
        "q3": ["x", "y", "z"],
    }

    evaluation = evaluate(queries, lambda query: rankings[query], k=3)
    assert evaluation.overall.recall == pytest.approx(2 / 3)
    assert evaluation.overall.mrr == pytest.approx((1.0 + 1 / 3) / 3)
    assert evaluation.overall.ndcg == pytest.approx(
        (1.0 + 1 / math.log2(4)) / 3
    )
    assert evaluation.overall.top1 == pytest.approx(1 / 3)
    assert evaluation.by_category["literal"].recall == 1.0
    assert evaluation.by_category["literal"].top1 == pytest.approx(0.5)
    assert evaluation.by_category["paraphrase"].recall == 0.0
    assert evaluation.per_query[1].rank == 3
    assert evaluation.per_query[2].rank is None


def test_evaluate_truncates_candidates_at_k() -> None:
    queries = [LabeledQuery("q", "gold", "literal")]
    evaluation = evaluate(queries, lambda _: ["x", "y", "gold"], k=2)
    assert evaluation.overall.recall == 0.0
    assert evaluation.per_query[0].rank is None


def test_evaluate_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="at least one"):
        evaluate([], lambda _: [])
    with pytest.raises(ValueError, match="k must"):
        evaluate([LabeledQuery("q", "a", "literal")], lambda _: ["a"], k=0)
    with pytest.raises(ValueError, match="unknown query category"):
        evaluate(
            [LabeledQuery("q", "a", "semantic")], lambda _: ["a"], k=1
        )
