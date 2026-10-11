"""BM25, dense retrieval, RRF, chunking, and the reranker promotion case."""

from __future__ import annotations

import pytest

from rageval.corpus import DOCUMENTS, Document
from rageval.retrieval import (
    BM25Index,
    ChunkRetriever,
    DenseIndex,
    HybridRetriever,
    LexicalReranker,
    reciprocal_rank_fusion,
)
from rageval.text import document_body_chunks


def test_bm25_ranks_exact_identifier_and_filters_zero_scores() -> None:
    index = BM25Index(
        {
            "identifier": "MAX_PART_CONCURRENCY",
            "generic": "part upload part",
        }
    )
    assert index.search("MAX_PART_CONCURRENCY") == ("identifier",)
    assert index.search("unmatchedtoken") == ()


def test_bm25_stable_ties_and_empty_query() -> None:
    index = BM25Index({"b": "alpha", "a": "alpha"})
    assert index.search("alpha", limit=5) == ("a", "b")
    assert index.search("the") == ()
    with pytest.raises(ValueError):
        index.search("alpha", limit=0)


def test_dense_index_is_deterministic_and_ranks_shared_tokens_first() -> None:
    texts = {"shared": "alpha beta", "other": "gamma delta"}
    first = DenseIndex(texts)
    second = DenseIndex(texts)
    assert first.search("alpha beta") == second.search("alpha beta")
    assert first.search("alpha beta")[0] == "shared"


def test_dense_ties_break_by_doc_id() -> None:
    index = DenseIndex({"b": "alpha beta", "a": "alpha beta"})
    assert index.search("alpha beta") == ("a", "b")


def test_rrf_dedupes_and_respects_weights() -> None:
    rankings = [["a", "b", "a"], ["b", "a"]]
    assert reciprocal_rank_fusion(rankings, limit=2) == ("a", "b")
    assert reciprocal_rank_fusion(
        rankings, weights=[1.0, 0.0], limit=2
    ) == ("a", "b")
    with pytest.raises(ValueError):
        reciprocal_rank_fusion(rankings, weights=[1.0], limit=2)


def test_chunker_uses_fixed_body_windows_without_title() -> None:
    body = " ".join(f"t{index}" for index in range(30))
    chunks = document_body_chunks(body, 24)
    assert len(chunks) == 2
    assert len(chunks[0].split()) == 24
    assert len(chunks[1].split()) == 6
    document = Document("d", "TITLE", "SYM", body)
    retrieval = ChunkRetriever((document,), size=24).retrieve("t0", k=1)
    assert retrieval.doc_ids == ("d",)
    assert "TITLE" not in retrieval.contexts[0]


def test_fixture_chunker_cannot_see_symbol_only_query() -> None:
    retrieval = ChunkRetriever(DOCUMENTS).retrieve(
        "MAX_PART_CONCURRENCY", k=5
    )
    assert retrieval.doc_ids == ()


def test_fixture_hybrid_and_reranker_headline_ranks() -> None:
    hybrid = HybridRetriever(DOCUMENTS, pool=10, rrf_k=60)
    direct = hybrid.retrieve("MAX_PART_CONCURRENCY", k=5)
    assert direct.doc_ids[0] == "concurrency"

    candidates = hybrid.retrieve("presigned URL lifetime", k=8)
    assert candidates.doc_ids[0] == "presign-cache"
    reranker = LexicalReranker(DOCUMENTS)
    reranked = reranker.rerank(
        "presigned URL lifetime", candidates.doc_ids, limit=5
    )
    assert reranked[0] == "presign-ttl"


def test_reranker_rejects_unknown_candidate() -> None:
    reranker = LexicalReranker(DOCUMENTS)
    with pytest.raises(ValueError):
        reranker.rerank("query", ("not-a-doc",), limit=1)
