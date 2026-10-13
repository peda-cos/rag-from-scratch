from __future__ import annotations

import re
from collections.abc import Sequence

import pytest

from main import REFUSE_THRESHOLD, THRESHOLDS, DemoReport, run_demo
from pipeline.chunking import Chunker
from pipeline.pipeline import Pipeline
from pipeline.types import (
    Candidate,
    Chunk,
    Document,
    RankedChunk,
    Result,
    RewriteResult,
)


def _chunks() -> tuple[Chunk, ...]:
    return Chunker(target_chars=500).chunk_documents(
        (
            Document("doc-a", "Alpha", "The alpha token is here.", "A"),
            Document("doc-b", "Beta", "The beta token is here.", "B"),
        )
    )


class FakeRewriter:
    name = "fake"

    def __init__(self, queries: tuple[str, ...] = ("alpha",)) -> None:
        self.queries = queries

    def rewrite(self, query: str) -> RewriteResult:
        return RewriteResult("fake", query, self.queries, (1.0,) * len(self.queries))


class FakeRetriever:
    def __init__(self, candidates: Sequence[Candidate]) -> None:
        self.candidates = tuple(candidates)
        self.calls: list[tuple[tuple[str, ...], tuple[float, ...], int]] = []

    def search_many(
        self,
        queries: Sequence[str],
        weights: Sequence[float],
        limit: int,
    ) -> list[Candidate]:
        self.calls.append((tuple(queries), tuple(weights), limit))
        return list(self.candidates[:limit])


class FakeReranker:
    def rerank(
        self,
        query: str,
        candidates: Sequence[Candidate],
        top_k: int,
    ) -> list[RankedChunk]:
        return [
            RankedChunk(candidate.chunk, 0.9, 1.0, candidate.retrieval_rank)
            for candidate in candidates[:top_k]
        ]


class FakeGenerator:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    def generate(self, question: str, ranked: Sequence[RankedChunk]) -> str:
        self.calls.append((question, tuple(hit.chunk.anchor for hit in ranked)))
        if not ranked:
            return "I do not know"
        return f"answer [{ranked[0].chunk.anchor}]"


def _pipeline(
    candidates: Sequence[Candidate] | None = None,
) -> tuple[Pipeline, FakeRetriever, FakeGenerator]:
    chunks = _chunks()
    if candidates is None:
        candidates = (
            Candidate(chunks[0], 0.5, 1, 1, 1),
            Candidate(chunks[1], 0.4, 2, 2, 2),
        )
    retriever = FakeRetriever(candidates)
    generator = FakeGenerator()
    pipeline = Pipeline(
        chunker=Chunker(),
        retriever=retriever,
        rewriter=FakeRewriter(),
        reranker=FakeReranker(),
        generator=generator,
        chunks=chunks,
        top_n=4,
        top_k=1,
    )
    return pipeline, retriever, generator


def test_pipeline_query_runs_five_stages() -> None:
    pipeline, retriever, generator = _pipeline()
    result = pipeline.query("  alpha   token  ")
    assert isinstance(result, Result)
    assert result.question == "alpha token"
    assert result.answer == "answer [doc-a:0]"
    assert result.anchors == ("doc-a:0",)
    assert result.top_k == result.ranked
    assert set(result.latency_ms_per_stage) == {
        "rewrite",
        "retrieve",
        "rerank",
        "generate",
    }
    assert all(value >= 0.0 for value in result.latency_ms_per_stage.values())
    assert retriever.calls == [(("alpha",), (1.0,), 4)]
    assert generator.calls == [("alpha token", ("doc-a:0",))]


def test_pipeline_empty_retrieval_refuses() -> None:
    pipeline, _, generator = _pipeline(candidates=())
    result = pipeline.query("alpha")
    assert result.ranked == ()
    assert result.answer == "I do not know"
    assert generator.calls == [("alpha", ())]


def test_pipeline_validates_query_and_budget() -> None:
    pipeline, _, _ = _pipeline()
    with pytest.raises(ValueError):
        pipeline.query("   ")
    with pytest.raises(ValueError):
        Pipeline(
            chunker=Chunker(),
            retriever=FakeRetriever(()),
            rewriter=FakeRewriter(),
            reranker=FakeReranker(),
            generator=FakeGenerator(),
            chunks=_chunks(),
            top_n=2,
            top_k=3,
        )


def test_pipeline_rejects_mismatched_rewrite_weights() -> None:
    pipeline, _, _ = _pipeline()

    class BrokenRewriter:
        name = "broken"

        def rewrite(self, query: str) -> RewriteResult:
            return RewriteResult("broken", query, ("a", "b"), (1.0,))

    pipeline.rewriter = BrokenRewriter()
    with pytest.raises(ValueError, match="mismatched"):
        pipeline.query("alpha")


def test_pipeline_from_documents_uses_dense_and_bm25() -> None:
    chunks = _chunks()
    documents = (
        Document("doc-a", "Alpha", "The alpha token is here.", "A"),
        Document("doc-b", "Beta", "The beta token is here.", "B"),
    )
    dense = Pipeline.from_documents(
        documents,
        chunker=Chunker(),
        rewriter=FakeRewriter(),
        reranker=FakeReranker(),
        generator=FakeGenerator(),
        use_dense=True,
        top_n=4,
        top_k=1,
    )
    sparse = Pipeline.from_documents(
        documents,
        chunker=Chunker(),
        rewriter=FakeRewriter(),
        reranker=FakeReranker(),
        generator=FakeGenerator(),
        use_dense=False,
        top_n=4,
        top_k=1,
    )
    assert len(dense.chunks) == len(chunks)
    assert len(sparse.chunks) == len(chunks)


def test_demo_report_passes_and_dominates(demo_report: DemoReport) -> None:
    assert demo_report.status == "pass"
    assert demo_report.failures == ()
    assert demo_report.strict_wins >= 5
    assert demo_report.off_topic_answer == "I do not know"
    full = demo_report.evaluations["full"].metrics.as_dict(4)
    for metric, threshold in THRESHOLDS.items():
        assert full[metric] >= threshold
    for name in ("chunker", "hybrid", "hybrid+rewrite"):
        other = demo_report.evaluations[name].metrics.as_dict(4)
        for metric, value in full.items():
            assert value >= other[metric]


def test_demo_answers_cite_retrieved_chunks(demo_report: DemoReport) -> None:
    for row in demo_report.evaluations["full"].queries:
        assert row.answer != "I do not know"
        anchors = re.findall(r"\[([^\]]+)\]", row.answer)
        assert anchors
        assert all(anchor in row.retrieved_anchors for anchor in anchors)


def test_impossible_threshold_fails_with_named_metric() -> None:
    report = run_demo(thresholds={"mrr": 2.0})
    assert report.status == "fail"
    assert any("threshold mrr" in failure for failure in report.failures)
    assert REFUSE_THRESHOLD > 0.0
