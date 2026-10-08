"""BM25, dense, RRF, and hybrid retriever tests."""

from __future__ import annotations

import pytest

from queryrewrite.bm25 import BM25Index
from queryrewrite.dense import DenseIndex
from queryrewrite.embedding import cosine, hash_embed
from queryrewrite.fusion import rrf
from queryrewrite.retriever import HybridRetriever, build_retriever
from queryrewrite.types import HybridHit


def test_bm25_finds_exact_identifier(retriever: HybridRetriever) -> None:
    hits = retriever.bm25.search("AbortMultipartOnFail", limit=3)
    assert hits[0].doc_id == "abort-upload"


def test_bm25_symbol_field_outranks_body() -> None:
    index = BM25Index()
    index.add("symbol-doc", {"symbol": "zeta", "title": "", "body": ""})
    index.add("body-doc", {"title": "", "body": "zeta"})
    hits = index.search("zeta")
    assert [hit.doc_id for hit in hits] == ["symbol-doc", "body-doc"]
    assert hits[0].score > hits[1].score


def test_bm25_validates_duplicate_ids_and_parameters() -> None:
    index = BM25Index()
    index.add("a", {"body": "text"})
    with pytest.raises(ValueError):
        index.add("a", {"body": "other"})
    with pytest.raises(ValueError):
        BM25Index(b=1.5)
    with pytest.raises(ValueError):
        BM25Index(k1=-1.0)
    with pytest.raises(ValueError):
        index.search("text", limit=0)


def test_bm25_empty_query_and_corpus() -> None:
    index = BM25Index()
    assert index.search("anything") == []
    index.add("a", {"body": "hello"})
    assert index.search("...") == []


def test_hash_embedding_is_deterministic_and_normalized() -> None:
    first = hash_embed("uploads fail and the budget is gone")
    second = hash_embed("uploads fail and the budget is gone")
    assert first == second
    assert abs(sum(value * value for value in first) - 1.0) < 1e-12
    assert hash_embed("the and of") == [0.0] * 128


def test_cosine_dimension_and_zero_handling() -> None:
    with pytest.raises(ValueError):
        cosine([1.0], [1.0, 2.0])
    assert cosine([0.0, 0.0], [1.0, 0.0]) == 0.0
    assert cosine([1.0, 0.0], [1.0, 0.0]) == 1.0


def test_dense_index_ranks_and_validates() -> None:
    index = DenseIndex()
    index.add("a", "alpha beta")
    index.add("b", "gamma delta")
    hits = index.search("alpha", limit=1)
    assert hits[0].doc_id == "a"
    with pytest.raises(ValueError):
        index.add("a", "duplicate")

    def flaky(text: str) -> list[float]:
        return [1.0, 0.0] if text != "query" else [1.0, 0.0, 0.0]

    flaky_index = DenseIndex(embed=flaky)
    flaky_index.add("x", "doc")
    with pytest.raises(ValueError):
        flaky_index.search("query")


def test_rrf_dedupes_and_exposes_ranks() -> None:
    fused = rrf([["a", "a", "b"], ["b", "c"]], k=60)
    assert [hit.doc_id for hit in fused] == ["b", "a", "c"]
    by_id = {hit.doc_id: hit for hit in fused}
    assert by_id["a"].ranks == (1, None)
    assert by_id["b"].ranks == (2, 1)


def test_rrf_weights_and_ties() -> None:
    weighted = rrf([["a"], ["b"]], weights=[2.0, 0.0])
    assert weighted[0].doc_id == "a"
    assert weighted[0].score == pytest.approx(2.0 / 61.0)
    tied = rrf([["b"], ["a"]])
    assert [hit.doc_id for hit in tied] == ["a", "b"]
    with pytest.raises(ValueError):
        rrf([["a"]], k=0)
    with pytest.raises(ValueError):
        rrf([["a"], ["b"]], weights=[1.0])


def test_hybrid_records_provenance(retriever: HybridRetriever) -> None:
    hit = retriever.search("AbortMultipartOnFail", limit=1)[0]
    assert hit.doc_id == "abort-upload"
    assert hit.bm25_rank is not None
    assert hit.dense_rank is not None
    assert hit.bm25_score is not None
    assert hit.dense_score is not None


def test_weight_override_changes_fusion(retriever: HybridRetriever) -> None:
    default = [hit.doc_id for hit in retriever.search("AbortMultipartOnFail", limit=5)]
    dense_only = [
        hit.doc_id
        for hit in retriever.search(
            "AbortMultipartOnFail", limit=5, bm25_weight=0.0
        )
    ]
    assert default != dense_only


def test_hybrid_validation() -> None:
    with pytest.raises(ValueError):
        HybridRetriever(BM25Index(), DenseIndex(), depth=0)
    with pytest.raises(ValueError):
        HybridRetriever(BM25Index(), DenseIndex(), bm25_weight=-1.0)
    with pytest.raises(ValueError):
        HybridRetriever(BM25Index(), DenseIndex()).search("q", limit=0)


def test_build_retriever_indexes_every_document() -> None:
    from queryrewrite.corpus import DOCUMENTS

    built = build_retriever(DOCUMENTS)
    assert len(built.bm25) == len(DOCUMENTS) == 14
    assert len(built.dense) == len(DOCUMENTS)
    assert isinstance(built.search("upload", limit=1)[0], HybridHit)
