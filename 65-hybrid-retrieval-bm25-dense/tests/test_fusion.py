import math

import pytest

from hybrid.fusion import rrf, score_fuse
from hybrid.types import ScoredDoc


def test_rrf_matches_published_formula() -> None:
    hits = rrf([["a", "b", "c"], ["b", "a"]], k=60)
    scores = {hit.doc_id: hit.score for hit in hits}
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["c"] == pytest.approx(1 / 63)
    assert [hit.doc_id for hit in hits][:2] == ["a", "b"]
    ranks = {hit.doc_id: hit.ranks for hit in hits}
    assert ranks["a"] == (1, 2)
    assert ranks["b"] == (2, 1)
    assert ranks["c"] == (3, None)


def test_rrf_weights_shift_the_winner() -> None:
    hits = rrf([["a", "b"], ["b", "a"]], k=60, weights=[2.0, 1.0])
    a_score = 2 / 61 + 1 / 62
    b_score = 2 / 62 + 1 / 61
    assert a_score > b_score
    assert [hit.doc_id for hit in hits] == ["a", "b"]


def test_rrf_deduplicates_a_document_without_consuming_rank() -> None:
    hits = rrf([["a", "a", "b"], ["b"]], k=60)
    scores = {hit.doc_id: hit.score for hit in hits}
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    ranks = {hit.doc_id: hit.ranks for hit in hits}
    assert ranks["a"] == (1, None)
    assert ranks["b"] == (2, 1)


def test_rrf_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="k must"):
        rrf([["a"]], k=0)
    with pytest.raises(ValueError, match="weights length"):
        rrf([["a"], ["b"]], weights=[1.0])
    with pytest.raises(ValueError, match="non-negative"):
        rrf([["a"]], weights=[-1.0])
    with pytest.raises(ValueError, match="non-negative"):
        rrf([["a"]], weights=[math.inf])
    assert rrf([]) == []


def test_score_fuse_min_max_normalizes_each_modality() -> None:
    rankings = [
        [ScoredDoc("a", 10.0), ScoredDoc("b", 5.0)],
        [ScoredDoc("b", 0.9), ScoredDoc("a", 0.1)],
    ]
    fused = score_fuse(rankings, weights=[2.0, 1.0])
    scores = {hit.doc_id: hit.score for hit in fused}
    assert scores["a"] == pytest.approx(2.0)
    assert scores["b"] == pytest.approx(1.0)
    assert [hit.doc_id for hit in fused] == ["a", "b"]


def test_score_fuse_includes_missing_docs_and_handles_constant_scores() -> None:
    rankings = [
        [ScoredDoc("a", 1.0), ScoredDoc("b", 1.0)],
        [ScoredDoc("c", 0.5)],
    ]
    fused = score_fuse(rankings)
    scores = {hit.doc_id: hit.score for hit in fused}
    assert scores["a"] == 0.0
    assert scores["b"] == 0.0
    assert scores["c"] == 0.0
    assert [hit.doc_id for hit in fused] == ["a", "b", "c"]
