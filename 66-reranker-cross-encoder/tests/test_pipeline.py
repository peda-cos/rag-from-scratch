"""Two-stage pipeline, batching, cache, and failure-mode tests."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from rerank import (
    Candidate,
    Reranker,
    ScoreCache,
)


class StaticRetriever:
    def __init__(self, candidates: Sequence[Candidate]) -> None:
        self.candidates = list(candidates)

    def search(self, query: str, limit: int = 10) -> list[Candidate]:
        return self.candidates[:limit]


class DictScorer:
    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        self.calls.append((query, list(texts)))
        return [self.scores[text] for text in texts]


def _candidates() -> list[Candidate]:
    return [
        Candidate("a", "doc a", 0.9),
        Candidate("b", "doc b", 0.8),
        Candidate("c", "doc c", 0.7),
    ]


def test_rerank_sorts_by_joint_score_and_keeps_provenance() -> None:
    scorer = DictScorer({"doc a": 0.1, "doc b": 0.9, "doc c": 0.5})
    hits = Reranker(scorer).rerank("q", _candidates(), top_k=2)
    assert [hit.doc_id for hit in hits] == ["b", "c"]
    assert [hit.retrieval_rank for hit in hits] == [2, 3]
    assert hits[0].score == 0.9
    assert scorer.calls == [("q", ["doc a", "doc b", "doc c"])]


def test_rerank_rejects_duplicate_and_empty_candidates() -> None:
    scorer = DictScorer({"doc a": 0.1})
    with pytest.raises(ValueError, match="duplicate"):
        Reranker(scorer).rerank(
            "q",
            [
                Candidate("a", "doc a", 0.9),
                Candidate("a", "doc a", 0.8),
            ],
            1,
        )
    with pytest.raises(ValueError, match="at least one"):
        Reranker(scorer).rerank("q", [], 1)


def test_rerank_rejects_nonfinite_scores() -> None:
    scorer = DictScorer({"doc a": float("nan")})
    with pytest.raises(ValueError, match="non-finite"):
        Reranker(scorer).rerank("q", [Candidate("a", "doc a", 0.9)], 1)


def test_pipeline_promotes_a_candidate_outside_stage1_top_k(
    reranker: Reranker, retriever
) -> None:
    query = "how do we handle cancelled uploads"
    gold = "abort-upload"
    result = reranker.pipeline(query, retriever, top_n=20, top_k=5)
    stage1_ids = [candidate.doc_id for candidate in result.retrieved]
    assert stage1_ids.index(gold) + 1 > 5
    assert result.ranked[0].doc_id == gold
    assert result.scored_pairs == len(result.retrieved)
    assert result.cache_hits == 0
    assert result.retrieve_seconds >= 0.0
    assert result.rerank_seconds >= 0.0


def test_pipeline_rejects_bad_budgets_and_queries(
    reranker: Reranker, retriever
) -> None:
    with pytest.raises(ValueError, match="top_k must not exceed"):
        reranker.pipeline("q", retriever, top_n=3, top_k=4)
    with pytest.raises(ValueError, match="top_n"):
        reranker.pipeline("q", retriever, top_n=0, top_k=1)
    with pytest.raises(ValueError, match="top_k"):
        reranker.pipeline("q", retriever, top_n=1, top_k=0)
    with pytest.raises(ValueError, match="query"):
        reranker.pipeline(" ", retriever, top_n=3, top_k=1)


def test_pipeline_reuses_cached_scores() -> None:
    candidates = _candidates()
    scorer = DictScorer({"doc a": 0.1, "doc b": 0.9, "doc c": 0.5})
    cache = ScoreCache()
    reranker = Reranker(scorer, cache=cache)
    retriever = StaticRetriever(candidates)

    first = reranker.pipeline("q", retriever, top_n=3, top_k=2)
    assert first.cache_hits == 0
    assert first.cache_misses == 3
    assert first.scored_pairs == 3
    second = reranker.pipeline("q", retriever, top_n=3, top_k=2)
    assert second.cache_hits == 3
    assert second.cache_misses == 0
    assert second.scored_pairs == 0
    assert [hit.doc_id for hit in first.ranked] == [
        hit.doc_id for hit in second.ranked
    ]
    assert len(scorer.calls) == 1


def test_pipeline_with_n_equal_k_cannot_add_candidates(
    reranker: Reranker, retriever
) -> None:
    result = reranker.pipeline("resume an interrupted upload", retriever, 3, 3)
    retrieved = {candidate.doc_id for candidate in result.retrieved}
    reranked = {hit.doc_id for hit in result.ranked}
    assert reranked == retrieved


def test_pipeline_handles_an_empty_retrieval() -> None:
    scorer = DictScorer({})
    result = Reranker(scorer).pipeline(
        "q", StaticRetriever([]), top_n=5, top_k=2
    )
    assert result.retrieved == ()
    assert result.ranked == ()
    assert result.scored_pairs == 0
    assert scorer.calls == []


def test_scorer_must_return_one_score_per_candidate() -> None:
    class ShortScorer:
        def score(self, query: str, texts: Sequence[str]) -> list[float]:
            return []

    with pytest.raises(ValueError, match="scorer returned"):
        Reranker(ShortScorer()).rerank(
            "q", [Candidate("a", "doc a", 0.9)], top_k=1
        )
