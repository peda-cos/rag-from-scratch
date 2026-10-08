"""Metric definitions, aggregation, and winner tie tests."""

from __future__ import annotations

import pytest

from queryrewrite.evaluation import (
    CaseEvaluation,
    LabeledCase,
    case_winners,
    evaluate_case,
    summarize,
)


def _case(gold: tuple[str, ...] = ("gold",), case_id: str = "case") -> LabeledCase:
    return LabeledCase(case_id, "query", gold, "test")


def test_single_gold_metrics() -> None:
    result = evaluate_case(_case(), "s", ["other", "gold", "later"], k=5)
    assert result.best_rank == 2
    assert result.complete_rank == 2
    assert result.recall == 1.0
    assert result.mrr == 0.5
    assert result.ranking == ("other", "gold", "later")


def test_missing_gold_metrics() -> None:
    result = evaluate_case(_case(), "s", ["other"], k=5)
    assert result.best_rank is None
    assert result.complete_rank is None
    assert result.recall == 0.0
    assert result.mrr == 0.0


def test_multi_gold_complete_rank_and_mrr() -> None:
    result = evaluate_case(
        _case(("a", "b")), "s", ["x", "a", "b"], k=5
    )
    assert result.best_rank == 2
    assert result.complete_rank == 3
    assert result.recall == 1.0
    assert result.mrr == pytest.approx((1 / 2 + 1 / 3) / 2)


def test_k_truncates_candidates() -> None:
    result = evaluate_case(_case(), "s", ["a", "b", "c", "d", "e", "gold"], k=5)
    assert result.best_rank is None
    assert result.recall == 0.0


def test_evaluate_case_validation() -> None:
    with pytest.raises(ValueError):
        evaluate_case(_case(), "s", ["gold"], k=0)
    with pytest.raises(ValueError):
        evaluate_case(LabeledCase("c", "q", (), "test"), "s", ["gold"])
    with pytest.raises(ValueError):
        evaluate_case(_case(("a", "a")), "s", ["a"])


def test_summarize_means() -> None:
    rows = [
        CaseEvaluation("c1", "s", ("a",), 1, 1, 1.0, 1.0),
        CaseEvaluation("c2", "s", ("b",), None, None, 0.0, 0.0),
        CaseEvaluation("c1", "t", ("a",), 1, 1, 1.0, 1.0),
    ]
    summaries = summarize(rows)
    by_strategy = {summary.strategy: summary for summary in summaries}
    assert by_strategy["s"].recall == 0.5
    assert by_strategy["s"].mrr == 0.5
    assert by_strategy["s"].top1 == 0.5
    assert by_strategy["s"].complete_rate == 0.5
    assert by_strategy["t"].recall == 1.0
    with pytest.raises(ValueError):
        summarize([])


def test_winner_priority_and_ties() -> None:
    rows = [
        CaseEvaluation("c", "coverage", ("a",), 1, 5, 1.0, 0.5),
        CaseEvaluation("c", "early", ("a",), 1, 2, 0.5, 0.5),
        CaseEvaluation("c", "tie-a", ("a",), 1, 2, 1.0, 0.6),
        CaseEvaluation("c", "tie-b", ("a",), 1, 2, 1.0, 0.6),
    ]
    winners = case_winners(rows)
    assert winners["c"] == ("tie-a", "tie-b")
    with pytest.raises(ValueError):
        case_winners([])


def test_winner_prefers_better_rank_then_mrr() -> None:
    rows = [
        CaseEvaluation("c", "rank-one", ("a",), 1, 2, 1.0, 0.6),
        CaseEvaluation("c", "rank-two", ("a",), 2, 2, 1.0, 0.5),
        CaseEvaluation("c", "mrr-high", ("a",), 1, 2, 1.0, 0.7),
    ]
    assert case_winners(rows)["c"] == ("mrr-high",)
