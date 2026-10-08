"""Pipeline fusion, provenance, and rewriter contract tests."""

from __future__ import annotations

import pytest

from queryrewrite.corpus import DOCUMENTS, MOCK_OUTPUTS
from queryrewrite.llm import MockEntry, MockLLM
from queryrewrite.pipeline import retrieve_with_rewriter
from queryrewrite.retriever import build_retriever
from queryrewrite.rewriters import HyDERewriter, IdentityRewriter, MultiQueryRewriter
from queryrewrite.types import HybridHit, RewriteResult


class FixedRewriter:
    name = "fixed"

    def __init__(self, queries: tuple[str, ...]) -> None:
        self.queries = queries

    def rewrite(self, query: str) -> RewriteResult:
        return RewriteResult(self.name, query, self.queries)


class StubRetriever:
    rrf_k = 60

    def __init__(self, rankings: dict[str, list[str]]) -> None:
        self.rankings = rankings
        self.calls: list[tuple[str, float | None, float | None]] = []

    def search(
        self,
        query: str,
        limit: int = 5,
        *,
        bm25_weight: float | None = None,
        dense_weight: float | None = None,
    ) -> list[HybridHit]:
        self.calls.append((query, bm25_weight, dense_weight))
        return [
            HybridHit(doc_id, 1.0, None, None, None, None)
            for doc_id in self.rankings.get(query, [])[:limit]
        ]


def test_identity_matches_direct_retrieval() -> None:
    retriever = build_retriever(DOCUMENTS)
    query = "AbortMultipartOnFail"
    run = retrieve_with_rewriter(IdentityRewriter(), retriever, query, limit=5)
    direct = tuple(hit.doc_id for hit in retriever.search(query, limit=5))
    assert run.ranking == direct


def test_multi_query_fusion_promotes_twice_seen_document() -> None:
    stub = StubRetriever({"q1": ["a", "x"], "q2": ["b", "x"]})
    run = retrieve_with_rewriter(FixedRewriter(("q1", "q2")), stub, "user", limit=5)
    assert run.per_query[0][0].doc_id == "a"
    assert run.per_query[1][0].doc_id == "b"
    assert run.ranking[0] == "x"


def test_per_query_provenance_count() -> None:
    retriever = build_retriever(DOCUMENTS)
    llm = MockLLM(MOCK_OUTPUTS)
    run = retrieve_with_rewriter(MultiQueryRewriter(llm), retriever, "uploads fail")
    assert len(run.per_query) == len(run.rewrite.queries) == 3
    assert run.ranking


def test_hyde_weight_override_is_forwarded() -> None:
    stub = StubRetriever({"hypothetical": ["a"]})
    llm = MockLLM(
        {"query": MockEntry("hypothetical", ("p",), ("q",))}
    )
    run = retrieve_with_rewriter(
        HyDERewriter(llm), stub, "query", limit=3, bm25_weight=0.5
    )
    assert run.rewrite.queries == ("hypothetical",)
    assert stub.calls == [("hypothetical", 0.5, None)]


def test_pipeline_validates_inputs() -> None:
    stub = StubRetriever({})
    with pytest.raises(ValueError):
        retrieve_with_rewriter(IdentityRewriter(), stub, "   ")
    with pytest.raises(ValueError):
        retrieve_with_rewriter(IdentityRewriter(), stub, "query", limit=0)
    with pytest.raises(RuntimeError):
        retrieve_with_rewriter(FixedRewriter(()), stub, "query")
