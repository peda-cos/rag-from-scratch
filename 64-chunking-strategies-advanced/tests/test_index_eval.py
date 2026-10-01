from functools import partial

import pytest

from chunking.corpus import Document, Query, all_corpora, markdown_corpus
from chunking.embedding import mock_embed
from chunking.evaluation import chunk_document, eval_recall
from chunking.index import DenseIndex
from chunking.strategies import (
    DEFAULT_SEPARATORS,
    fixed_window,
    recursive_split,
    semantic_chunks,
    sentence_chunks,
    structural_markdown,
)
from chunking.types import Chunk


def test_dense_index_ranks_relevant_chunk_first() -> None:
    chunks = [
        Chunk(
            text="The budget abort threshold is 0.15 of the allocation.",
            start=0,
            end=52,
            strategy="fixed_window",
            doc_id="d1",
        ),
        Chunk(
            text="Cache warmup completes in 90 seconds.",
            start=53,
            end=89,
            strategy="fixed_window",
            doc_id="d2",
        ),
    ]
    index = DenseIndex(mock_embed)
    index.add(chunks)
    assert len(index) == 2
    hits = index.search("budget abort threshold", k=1)
    assert hits[0].chunk.text.startswith("The budget abort threshold")
    assert hits[0].score > 0.0
    assert index.search("budget abort threshold", k=99)[0].chunk == chunks[0]
    with pytest.raises(ValueError, match="k"):
        index.search("budget", k=0)


def test_dense_index_rejects_mixed_dimensions() -> None:
    def uneven_embed(text: str) -> list[float]:
        return [1.0, 0.0] if text.startswith("a") else [1.0, 0.0, 0.0]

    index = DenseIndex(uneven_embed)
    with pytest.raises(ValueError, match="dimension mismatch"):
        index.add(
            [
                Chunk(text="alpha", start=0, end=5, strategy="fake"),
                Chunk(text="beta", start=6, end=10, strategy="fake"),
            ]
        )


def test_eval_recall_is_document_local_and_overlap_based() -> None:
    def same_chunks(text: str) -> list[Chunk]:
        return [Chunk(text=text, start=0, end=len(text), strategy="fake")]

    query = Query(
        query_id="q",
        doc_id="a",
        text="alpha",
        gold_start=0,
        gold_end=5,
    )
    documents = [
        Document(doc_id="0b", title="B", text="alpha answer"),
        Document(doc_id="a", title="A", text="alpha answer"),
    ]
    # Both chunks score identically; tie-breaking puts document "0b" first.
    assert eval_recall(same_chunks, documents, [query], 1) == 0.0
    assert eval_recall(same_chunks, documents, [query], 2) == 1.0


def test_structural_markdown_beats_fixed_window_on_markdown_fixture() -> None:
    corpus = markdown_corpus()
    structural = eval_recall(
        partial(structural_markdown, target=800),
        corpus.documents,
        corpus.queries,
        1,
    )
    fixed = eval_recall(
        partial(fixed_window, size=500, overlap=100),
        corpus.documents,
        corpus.queries,
        1,
    )
    # R@3 saturates on this 10-query fixture; R@1 is the discriminating column.
    assert structural > fixed


def test_all_strategies_cover_all_fixture_documents() -> None:
    strategies = {
        "fixed_window": partial(fixed_window, size=500, overlap=100),
        "sentence": partial(sentence_chunks, target=500),
        "recursive_split": partial(recursive_split, separators=DEFAULT_SEPARATORS, target=800),
        "semantic": partial(semantic_chunks, similarity_threshold=0.12, max_chars=800),
        "structural_markdown": partial(structural_markdown, target=800),
    }
    for corpus in all_corpora():
        for document in corpus.documents:
            for strategy in strategies.values():
                chunks = chunk_document(strategy, document)
                assert chunks, f"{corpus.name}/{document.doc_id} produced no chunks"
                assert all(
                    0 <= chunk.start < chunk.end <= len(document.text)
                    for chunk in chunks
                )
