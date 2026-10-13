"""The single orchestrator that wires the five stages into one query path."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Protocol

from .chunking import Chunker
from .retrieval import Bm25Retriever, HybridRetriever, Retriever
from .types import (
    Candidate,
    Chunk,
    Document,
    RankedChunk,
    Result,
    RewriteResult,
)


class Rewriter(Protocol):
    name: str

    def rewrite(self, query: str) -> RewriteResult: ...


class Reranker(Protocol):
    def rerank(
        self,
        query: str,
        candidates: Sequence[Candidate],
        top_k: int,
    ) -> list[RankedChunk]: ...


class Generator(Protocol):
    def generate(self, question: str, ranked: Sequence[RankedChunk]) -> str: ...


class Pipeline:
    """Five replaceable stages plus the ingested chunk set."""

    def __init__(
        self,
        *,
        chunker: Chunker,
        retriever: Retriever,
        rewriter: Rewriter,
        reranker: Reranker,
        generator: Generator,
        chunks: Sequence[Chunk],
        top_n: int = 8,
        top_k: int = 4,
    ) -> None:
        if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1:
            raise ValueError("top_n must be an integer of at least 1")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be an integer of at least 1")
        if top_k > top_n:
            raise ValueError("top_k must not exceed top_n")
        if not chunks:
            raise ValueError("at least one ingested chunk is required")
        self.chunker = chunker
        self.retriever = retriever
        self.rewriter = rewriter
        self.reranker = reranker
        self.generator = generator
        self.chunks = tuple(chunks)
        self.top_n = top_n
        self.top_k = top_k

    @classmethod
    def from_documents(
        cls,
        documents: Sequence[Document],
        *,
        chunker: Chunker,
        rewriter: Rewriter,
        reranker: Reranker,
        generator: Generator,
        use_dense: bool = True,
        top_n: int = 8,
        top_k: int = 4,
    ) -> Pipeline:
        chunks = chunker.chunk_documents(documents)
        if not chunks:
            raise ValueError("documents produced no chunks")
        retriever: Retriever = (
            HybridRetriever(chunks) if use_dense else Bm25Retriever(chunks)
        )
        return cls(
            chunker=chunker,
            retriever=retriever,
            rewriter=rewriter,
            reranker=reranker,
            generator=generator,
            chunks=chunks,
            top_n=top_n,
            top_k=top_k,
        )

    def query(self, question: str) -> Result:
        cleaned = " ".join(question.split())
        if not cleaned:
            raise ValueError("question must not be empty")

        started = time.perf_counter()
        rewrite = self.rewriter.rewrite(cleaned)
        if len(rewrite.queries) != len(rewrite.weights):
            raise ValueError("rewriter returned mismatched query weights")
        after_rewrite = time.perf_counter()

        candidates = tuple(
            self.retriever.search_many(
                rewrite.queries, rewrite.weights, self.top_n
            )
        )
        after_retrieve = time.perf_counter()

        if candidates:
            ranked = tuple(
                self.reranker.rerank(cleaned, candidates, self.top_k)
            )[: self.top_k]
        else:
            ranked = ()
        after_rerank = time.perf_counter()

        answer = self.generator.generate(cleaned, ranked)
        after_generate = time.perf_counter()

        def elapsed_ms(start: float, end: float) -> float:
            return (end - start) * 1000.0

        return Result(
            question=cleaned,
            answer=answer,
            rewrite=rewrite,
            candidates=candidates,
            ranked=ranked,
            latency_ms_per_stage={
                "rewrite": elapsed_ms(started, after_rewrite),
                "retrieve": elapsed_ms(after_rewrite, after_retrieve),
                "rerank": elapsed_ms(after_retrieve, after_rerank),
                "generate": elapsed_ms(after_rerank, after_generate),
            },
        )
