from __future__ import annotations

import pytest

from pipeline.chunking import Chunker
from pipeline.generate import CitationGenerator, claim_overlap
from pipeline.text import REFUSAL
from pipeline.types import Chunk, Document, RankedChunk


def _chunks() -> tuple[Chunk, ...]:
    return Chunker(target_chars=500).chunk_documents(
        (
            Document(
                "alpha",
                "Alpha",
                "The alpha token is the answer. A second alpha sentence follows.",
                "ALPHA",
            ),
            Document(
                "beta",
                "Beta",
                "Beta content is unrelated to the question.",
                "BETA",
            ),
            Document(
                "gamma",
                "Gamma",
                "Gamma repeats the alpha token in another sentence.",
                "GAMMA",
            ),
        )
    )


def _ranked(chunks: tuple[Chunk, ...], confidences: tuple[float, ...]) -> list[RankedChunk]:
    return [
        RankedChunk(chunk, confidence, confidence, index)
        for index, (chunk, confidence) in enumerate(
            zip(chunks, confidences, strict=True), start=1
        )
    ]


def test_answer_cites_each_sentence_with_its_anchor() -> None:
    chunks = _chunks()
    ranked = _ranked(chunks[:2], (0.9, 0.2))
    answer = CitationGenerator(0.5).generate("what is the alpha token", ranked)
    assert answer != REFUSAL
    assert "[alpha:0]" in answer
    assert "The alpha token is the answer." in answer
    assert "[beta:0]" not in answer


def test_generator_uses_at_most_two_chunks() -> None:
    chunks = _chunks()
    ranked = _ranked(chunks, (0.9, 0.9, 0.9))
    answer = CitationGenerator(0.5, max_chunks=2).generate(
        "alpha token", ranked
    )
    assert answer.count("[") == 2
    assert "[alpha:0]" in answer
    assert "[gamma:0]" in answer


def test_generator_refuses_below_score_threshold() -> None:
    chunks = _chunks()
    ranked = _ranked(chunks[:1], (0.2,))
    assert CitationGenerator(0.5).generate("alpha", ranked) == REFUSAL


def test_generator_refuses_without_content_overlap() -> None:
    chunks = _chunks()
    ranked = _ranked((chunks[1],), (0.99,))
    assert CitationGenerator(0.0).generate("alpha token", ranked) == REFUSAL


def test_generator_refuses_empty_ranking() -> None:
    assert CitationGenerator(0.0).generate("alpha", []) == REFUSAL


def test_generator_picks_sentence_with_highest_overlap() -> None:
    chunk = Chunk(
        doc_id="doc",
        chunk_index=0,
        text="Unrelated first sentence. The remote cache timeout falls back to a build.",
        start=0,
        end=70,
        title="Remote cache",
        symbol=None,
        strategy="recursive",
    )
    ranked = [RankedChunk(chunk, 0.9, 1.0, 1)]
    answer = CitationGenerator(0.0).generate(
        "what does a remote cache timeout fall back to", ranked
    )
    assert "falls back to a build" in answer
    assert "Unrelated first sentence" not in answer


def test_generator_validation() -> None:
    with pytest.raises(ValueError):
        CitationGenerator(float("nan"))
    with pytest.raises(ValueError):
        CitationGenerator(0.0, max_chunks=0)
    with pytest.raises(ValueError):
        CitationGenerator(0.0, min_sentence_overlap=1.5)
    chunks = _chunks()
    ranked = _ranked(chunks[:1], (0.9,))
    with pytest.raises(ValueError):
        CitationGenerator(0.0).generate("   ", ranked)
    with pytest.raises(ValueError, match="duplicate"):
        CitationGenerator(0.0).generate("alpha", [ranked[0], ranked[0]])


def test_claim_overlap() -> None:
    assert claim_overlap("alpha token", "the alpha token") == 1.0
    assert claim_overlap("alpha token", "beta content") == 0.0
    assert claim_overlap("", "beta") == 0.0
