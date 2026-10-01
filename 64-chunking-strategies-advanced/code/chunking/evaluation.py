"""Recall@k evaluation against exact gold character spans."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace

from .corpus import Corpus, Document, Query
from .embedding import Embedder, mock_embed
from .index import DenseIndex
from .types import Chunk

Strategy = Callable[[str], list[Chunk]]


def chunk_document(strategy: Strategy, document: Document) -> list[Chunk]:
    """Run a strategy on one document and attach its id to every chunk."""
    return [
        replace(chunk, doc_id=document.doc_id)
        for chunk in strategy(document.text)
    ]


def _validated_documents(
    corpus: Sequence[Document], queries: Sequence[Query]
) -> dict[str, Document]:
    if not queries:
        raise ValueError("queries must not be empty")
    documents = {document.doc_id: document for document in corpus}
    for query in queries:
        document = documents.get(query.doc_id)
        if document is None:
            raise ValueError(
                f"query {query.query_id!r} references unknown document "
                f"{query.doc_id!r}"
            )
        if not 0 <= query.gold_start < query.gold_end <= len(document.text):
            raise ValueError(
                f"query {query.query_id!r} has an invalid gold span "
                f"[{query.gold_start}, {query.gold_end})"
            )
    return documents


def _ranks(
    strategy: Strategy,
    documents: Sequence[Document],
    queries: Sequence[Query],
    max_k: int,
    embed: Embedder,
) -> list[int | None]:
    if max_k < 1:
        raise ValueError("k must be at least 1")
    _validated_documents(documents, queries)
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(chunk_document(strategy, document))
    index = DenseIndex(embed)
    index.add(chunks)
    ranks: list[int | None] = []
    for query in queries:
        first_overlap: int | None = None
        for rank, hit in enumerate(index.search(query.text, max_k), start=1):
            chunk = hit.chunk
            if (
                chunk.doc_id == query.doc_id
                and chunk.start < query.gold_end
                and chunk.end > query.gold_start
            ):
                first_overlap = rank
                break
        ranks.append(first_overlap)
    return ranks


def eval_recall(
    strategy: Strategy,
    corpus: Sequence[Document],
    queries: Sequence[Query],
    k: int,
    *,
    embed: Embedder = mock_embed,
) -> float:
    """Fraction of queries with an overlapping chunk in the top k."""
    ranks = _ranks(strategy, corpus, queries, k, embed)
    recalled = sum(1 for rank in ranks if rank is not None and rank <= k)
    return recalled / len(ranks)


def evaluate_corpus(
    corpus: Corpus,
    strategy: Strategy,
    ks: Sequence[int],
    *,
    embed: Embedder = mock_embed,
) -> dict[int, float]:
    """Build the index once and report recall at every requested k."""
    if not ks:
        raise ValueError("ks must not be empty")
    if any(k < 1 for k in ks):
        raise ValueError("all k values must be at least 1")
    requested = list(dict.fromkeys(ks))
    ranks = _ranks(
        strategy,
        corpus.documents,
        corpus.queries,
        max(requested),
        embed,
    )
    return {
        k: sum(1 for rank in ranks if rank is not None and rank <= k)
        / len(ranks)
        for k in requested
    }
