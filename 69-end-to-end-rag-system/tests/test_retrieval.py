from __future__ import annotations

import pytest

from pipeline.chunking import Chunker
from pipeline.retrieval import (
    Bm25Retriever,
    BM25Index,
    DenseIndex,
    HybridIndex,
    cosine,
    mock_embed,
    rrf,
)
from pipeline.types import Document


def _chunks() -> tuple[object, ...]:
    documents = (
        Document(
            "alpha",
            "Alpha token",
            "The alpha token appears exactly here. Shared common word.",
            "TOKEN_ALPHA",
        ),
        Document(
            "beta",
            "Beta token",
            "The beta token appears exactly here. Shared common word.",
            "TOKEN_BETA",
        ),
        Document(
            "gamma",
            "Gamma",
            "Unrelated gamma content about something else.",
            None,
        ),
    )
    return Chunker(target_chars=500).chunk_documents(documents)


def test_bm25_exact_symbol_ranks_first() -> None:
    chunks = _chunks()
    index = BM25Index(chunks)
    hits = index.search("TOKEN_ALPHA", 3)
    assert hits
    assert hits[0][0].doc_id == "alpha"
    assert hits[0][1] > 0.0


def test_bm25_returns_nothing_for_unseen_terms() -> None:
    index = BM25Index(_chunks())
    assert index.search("zzzz-not-present", 3) == []


def test_dense_search_is_deterministic() -> None:
    chunks = _chunks()
    index = DenseIndex(chunks)
    first = index.search("alpha token", 3)
    second = index.search("alpha token", 3)
    assert [chunk.anchor for chunk, _ in first] == [
        chunk.anchor for chunk, _ in second
    ]
    assert first


def test_cosine_handles_zero_and_dimension_mismatch() -> None:
    assert cosine([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert cosine([0.0, 0.0], [1.0, 0.0]) == 0.0
    with pytest.raises(ValueError, match="dimension mismatch"):
        cosine([1.0], [1.0, 2.0])


def test_mock_embedding_is_normalized() -> None:
    vector = mock_embed("alpha beta gamma")
    norm = sum(value * value for value in vector) ** 0.5
    assert norm == pytest.approx(1.0)
    with pytest.raises(ValueError):
        mock_embed("alpha", 0)


def test_rrf_formula_and_tie_break() -> None:
    fused = rrf([["a", "b"], ["b", "a"]], k=60)
    assert [anchor for anchor, _ in fused] == ["a", "b"]
    expected = 1 / 61 + 1 / 62
    assert dict(fused)["a"] == pytest.approx(expected)
    assert dict(fused)["b"] == pytest.approx(expected)


def test_rrf_dedupes_within_ranking_and_validates_weights() -> None:
    fused = dict(rrf([["a", "a", "b"], ["a"]], k=10))
    assert fused["a"] == pytest.approx(1 / 11 + 1 / 11)
    assert fused["b"] == pytest.approx(1 / 12)
    with pytest.raises(ValueError):
        rrf([["a"]], weights=[0.0])
    with pytest.raises(ValueError):
        rrf([["a"]], weights=[1.0, 2.0])
    with pytest.raises(ValueError):
        rrf([["a"]], weights=[-1.0])


def test_hybrid_candidates_keep_provenance_and_are_unique() -> None:
    chunks = _chunks()
    index = HybridIndex(chunks)
    candidates = index.search("alpha token shared", 4)
    assert candidates
    anchors = [candidate.chunk.anchor for candidate in candidates]
    assert len(anchors) == len(set(anchors))
    for candidate in candidates:
        assert candidate.retrieval_rank >= 1
        assert candidate.bm25_rank is not None or candidate.dense_rank is not None


def test_hybrid_search_many_fuses_rewrites() -> None:
    index = HybridIndex(_chunks())
    candidates = index.search_many(
        ["alpha token", "shared common word"], [1.0, 0.7], 3
    )
    assert candidates
    assert len(candidates) <= 3
    anchors = [candidate.chunk.anchor for candidate in candidates]
    assert len(anchors) == len(set(anchors))
    assert candidates[0].retrieval_rank == 1


def test_bm25_retriever_fuses_queries() -> None:
    retriever = Bm25Retriever(_chunks())
    candidates = retriever.search_many(["alpha", "beta"], [1.0, 0.7], 2)
    assert candidates
    assert all(candidate.dense_rank is None for candidate in candidates)


def test_retrieval_validation_errors() -> None:
    chunks = _chunks()
    index = HybridIndex(chunks)
    with pytest.raises(ValueError):
        index.search("alpha", 0)
    with pytest.raises(ValueError):
        index.search_many([], [], 2)
    with pytest.raises(ValueError):
        index.search_many(["alpha"], [1.0, 2.0], 2)
    with pytest.raises(ValueError):
        index.search_many(["   "], [1.0], 2)
    with pytest.raises(ValueError):
        index.search_many(["alpha"], [0.0], 2)
    with pytest.raises(ValueError):
        HybridIndex(())
