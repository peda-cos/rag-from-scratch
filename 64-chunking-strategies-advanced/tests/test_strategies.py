import pytest

from chunking.strategies import (
    fixed_window,
    recursive_split,
    semantic_chunks,
    sentence_chunks,
    split_sentences,
    structural_markdown,
)


def _covered_non_whitespace(text: str, chunks: list) -> set[int]:
    covered: set[int] = set()
    for chunk in chunks:
        covered.update(
            index
            for index in range(chunk.start, chunk.end)
            if not text[index].isspace()
        )
    return covered


def test_fixed_window_offsets_and_overlap() -> None:
    chunks = fixed_window("abcdefghij", size=4, overlap=1)
    assert [(chunk.start, chunk.end) for chunk in chunks] == [
        (0, 4),
        (3, 7),
        (6, 10),
    ]
    assert [chunk.text for chunk in chunks] == ["abcd", "defg", "ghij"]
    assert all(chunk.strategy == "fixed_window" for chunk in chunks)


def test_fixed_window_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="size"):
        fixed_window("text", size=0, overlap=0)
    with pytest.raises(ValueError, match="overlap"):
        fixed_window("text", size=10, overlap=-1)
    with pytest.raises(ValueError, match="overlap"):
        fixed_window("text", size=10, overlap=10)
    assert fixed_window("", size=10, overlap=0) == []


def test_split_sentences_handles_decimals_abbreviations_and_quotes() -> None:
    text = 'Dr. Smith paid 3.50 on Jan. 5. "Next sentence!" It is fine.'
    sentences = [text[start:end] for start, end in split_sentences(text)]
    assert sentences == [
        "Dr. Smith paid 3.50 on Jan. 5.",
        '"Next sentence!"',
        "It is fine.",
    ]

    example = "Use e.g. this example. Then stop."
    assert [example[start:end] for start, end in split_sentences(example)] == [
        "Use e.g. this example.",
        "Then stop.",
    ]


def test_sentence_chunks_fit_target_and_cover_non_whitespace() -> None:
    text = (
        "First sentence here. Second sentence here. Third sentence here.\n\n"
        "Fourth paragraph sentence."
    )
    chunks = sentence_chunks(text, target=45)
    assert chunks
    assert all(chunk.end - chunk.start <= 45 for chunk in chunks)
    assert _covered_non_whitespace(text, chunks) == {
        index for index, character in enumerate(text) if not character.isspace()
    }
    assert all(chunk.strategy == "sentence" for chunk in chunks)


def test_recursive_split_prefers_paragraph_boundaries() -> None:
    text = "alpha one.\n\nbeta two.\n\ngamma three."
    chunks = recursive_split(text, ("\n\n", ""), target=20)
    assert [chunk.text for chunk in chunks] == [
        "alpha one.\n\n",
        "beta two.\n\n",
        "gamma three.",
    ]
    assert all(chunk.end - chunk.start <= 20 for chunk in chunks)


def test_recursive_split_hard_splits_unbroken_text() -> None:
    text = "x" * 250
    chunks = recursive_split(text, ("\n\n", ""), target=100)
    assert [(chunk.start, chunk.end) for chunk in chunks] == [
        (0, 100),
        (100, 200),
        (200, 250),
    ]
    assert all(chunk.text for chunk in chunks)


def test_semantic_chunks_respect_max_chars_and_split_on_topic_shift() -> None:
    text = (
        "The budget abort threshold is 0.15 of the allocation. "
        "The budget abort threshold freezes queued jobs. "
        "The budget abort threshold needs human approval. "
        "The cache warmup completes in 90 seconds. "
        "The cache warmup preloads product pages. "
        "The cache warmup fails when the origin is down."
    )
    chunks = semantic_chunks(text, similarity_threshold=0.1, max_chars=180)
    assert len(chunks) == 2
    assert all(chunk.end - chunk.start <= 180 for chunk in chunks)
    assert "budget abort threshold" in chunks[0].text
    assert "cache warmup" in chunks[1].text
    assert chunks[0].end < chunks[1].start


def test_semantic_chunks_hard_split_long_sentence() -> None:
    text = "alpha " * 50 + "omega."
    chunks = semantic_chunks(text, similarity_threshold=0.0, max_chars=60)
    assert len(chunks) > 1
    assert all(chunk.end - chunk.start <= 60 for chunk in chunks)
    assert _covered_non_whitespace(text, chunks) == {
        index for index, character in enumerate(text) if not character.isspace()
    }


def test_structural_markdown_uses_heading_path_and_drops_header_only() -> None:
    text = (
        "# Doc\n\nIntro.\n\n"
        "## Alpha\n\nAlpha body.\n\n"
        "### Deprecated\n\n"
        "### Beta\n\nBeta body about tokens."
    )
    chunks = structural_markdown(text)
    assert all(
        chunk.text.strip() != "### Deprecated" for chunk in chunks
    )
    beta = next(chunk for chunk in chunks if "Beta body" in chunk.text)
    assert beta.context == "Doc > Alpha"
    alpha = next(chunk for chunk in chunks if "Alpha body" in chunk.text)
    assert alpha.context == "Doc"
    assert all(chunk.strategy == "structural_markdown" for chunk in chunks)


def test_structural_markdown_falls_back_without_headings() -> None:
    text = "One paragraph here.\n\nTwo paragraph here."
    chunks = structural_markdown(text, target=20)
    assert chunks
    assert all(chunk.strategy == "structural_markdown" for chunk in chunks)
    assert all(chunk.text.strip() for chunk in chunks)
    assert "One paragraph" in chunks[0].text
    assert "Two paragraph" in chunks[-1].text
    assert all(chunk.context == "" for chunk in chunks)
