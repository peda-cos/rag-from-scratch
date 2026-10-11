"""Retrieval metric formulas, edge cases, and validation."""

from __future__ import annotations

import math

import pytest

from rageval.metrics import (
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def test_precision_at_k_uses_k_denominator_and_deduplicates() -> None:
    assert precision_at_k(["a", "b", "x"], {"a", "b"}, 3) == pytest.approx(2 / 3)
    assert precision_at_k(["a", "a", "x"], {"a"}, 3) == pytest.approx(1 / 3)
    assert precision_at_k(["a"], {"a"}, 3) == pytest.approx(1 / 3)
    assert precision_at_k([], {"a"}, 3) == 0.0


def test_recall_at_k_uses_gold_denominator() -> None:
    assert recall_at_k(["a", "x"], {"a", "b"}, 2) == 0.5
    assert recall_at_k(["b", "a"], {"a", "b"}, 2) == 1.0
    assert recall_at_k(["a"], {"a", "b"}, 5) == 0.5


def test_mean_reciprocal_rank_means_queries_and_misses() -> None:
    value = mean_reciprocal_rank([["x", "a"], ["b"]], [{"a"}, {"b"}])
    assert value == pytest.approx(0.75)
    assert mean_reciprocal_rank([["x"], ["y"]], [{"a"}, {"b"}]) == 0.0


def test_ndcg_perfect_binary_and_graded() -> None:
    assert ndcg_at_k(["a", "b"], {"a": 1, "b": 1}, 2) == pytest.approx(1.0)
    graded = ndcg_at_k(["b", "a"], {"a": 3, "b": 1}, 2)
    assert 0.0 < graded < 1.0
    assert ndcg_at_k(["a"], {"a": 3, "b": 3}, 2) < 0.7
    assert ndcg_at_k(["x", "a"], {"a": 1}, 2) == pytest.approx(
        1.0 / math.log2(3)
    )


def test_ndcg_duplicate_ids_are_counted_once() -> None:
    assert ndcg_at_k(["a", "a"], {"a": 1}, 2) == pytest.approx(1.0)


def test_metric_validation() -> None:
    with pytest.raises(ValueError):
        precision_at_k(["a"], {"a"}, 0)
    with pytest.raises(ValueError):
        recall_at_k(["a"], set(), 1)
    with pytest.raises(ValueError):
        mean_reciprocal_rank([], [])
    with pytest.raises(ValueError):
        mean_reciprocal_rank([["a"]], [{"a"}, {"b"}])
    with pytest.raises(ValueError):
        ndcg_at_k(["a"], {"a": -1}, 1)
    with pytest.raises(ValueError):
        ndcg_at_k(["a"], {"a": 0}, 0)


def test_ndcg_empty_grades_is_zero() -> None:
    assert ndcg_at_k(["a"], {}, 1) == 0.0
