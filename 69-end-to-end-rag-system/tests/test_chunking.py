from __future__ import annotations

import pytest

from pipeline.chunking import (
    DEFAULT_SEPARATORS,
    Chunker,
    _hard_split_span,
)
from pipeline.types import Document


def _document(text: str, doc_id: str = "doc") -> Document:
    return Document(doc_id, "Title", text, "SYMBOL")


def test_recursive_chunking_covers_text_in_order() -> None:
    text = (
        "First sentence with several words. Second sentence follows here. "
        "Third sentence closes the paragraph."
    )
    chunks = Chunker(target_chars=45).chunk_document(_document(text))
    assert len(chunks) > 1
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.text == text[chunk.start : chunk.end] for chunk in chunks)
    assert "".join("".join(chunk.text.split()) for chunk in chunks) == "".join(
        text.split()
    )


def test_recursive_chunking_respects_target_bound() -> None:
    text = "x" * 600
    chunks = Chunker(target_chars=50).chunk_document(_document(text))
    assert chunks
    assert all(len(chunk.text) <= 50 for chunk in chunks)
    assert "".join(chunk.text for chunk in chunks) == text


def test_hard_split_prefers_word_boundaries() -> None:
    text = "alpha beta gamma delta epsilon zeta eta theta"
    spans = _hard_split_span(text, 0, len(text), 18)
    assert spans
    assert all(end - start <= 18 for start, end in spans)
    assert "".join(
        "".join(text[start:end].split()) for start, end in spans
    ) == "".join(text.split())


def test_chunker_lock_is_exact() -> None:
    chunker = Chunker()
    assert chunker.lock == {
        "strategy": "recursive",
        "target_chars": 260,
        "overlap": 0,
        "separators": list(DEFAULT_SEPARATORS),
    }
    assert Chunker(target_chars=200).lock != chunker.lock


def test_sentence_strategy_packs_whole_sentences() -> None:
    text = "One short. Two short. Three short."
    chunks = Chunker(strategy="sentence", target_chars=24).chunk_document(
        _document(text)
    )
    assert chunks
    assert all(chunk.text.endswith(".") for chunk in chunks)
    assert "".join("".join(chunk.text.split()) for chunk in chunks) == "".join(
        text.split()
    )


def test_fixed_strategy_supports_overlap() -> None:
    text = "abcdefghij"
    chunks = Chunker(strategy="fixed", target_chars=4, overlap=2).chunk_document(
        _document(text)
    )
    assert [chunk.text for chunk in chunks] == [
        "abcd",
        "cdef",
        "efgh",
        "ghij",
    ]
    assert all(chunk.strategy == "fixed" for chunk in chunks)


def test_invalid_chunker_configurations() -> None:
    with pytest.raises(ValueError):
        Chunker(strategy="unknown")
    with pytest.raises(ValueError):
        Chunker(target_chars=0)
    with pytest.raises(ValueError):
        Chunker(strategy="fixed", target_chars=4, overlap=4)
    with pytest.raises(ValueError):
        Chunker(strategy="recursive", overlap=1)
    with pytest.raises(ValueError):
        Chunker(separators=())


def test_chunk_documents_rejects_duplicate_ids() -> None:
    with pytest.raises(ValueError, match="duplicate document id"):
        Chunker().chunk_documents(
            [_document("one.", "same"), _document("two.", "same")]
        )


def test_empty_document_produces_no_chunks() -> None:
    assert Chunker().chunk_document(_document("   ")) == ()
