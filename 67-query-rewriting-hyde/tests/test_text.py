"""Tokenizer, stemmer, Jaccard, and sentence-cap tests."""

from __future__ import annotations

import pytest

from queryrewrite.text import (
    cap_sentences,
    content_words,
    jaccard,
    mean_pairwise_jaccard,
    stem,
    tokenize,
)


def test_tokenize_keeps_compound_and_subwords() -> None:
    tokens = tokenize("AbortMultipartOnFail uploads")
    assert "abortmultipartonfail" in tokens
    assert {"abort", "multipart", "on", "fail"}.issubset(tokens)
    assert tokens.count("upload") == 1
    assert "uploads" in tokens


def test_stem_normalizes_common_inflections() -> None:
    assert stem("fails") == "fail"
    assert stem("uploads") == "upload"
    assert stem("replicas") == "replica"
    assert stem("encrypted") == "encrypt"
    assert stem("policies") == "policy"
    assert stem("aged") == "aged"
    assert stem("class") == "class"


def test_content_words_drop_stopwords_and_dedupe() -> None:
    assert content_words("the upload and the upload") == ["upload"]
    assert content_words("PresignUrl") == ["presign", "url"]


def test_jaccard_edges() -> None:
    assert jaccard("alpha beta", "alpha beta") == 1.0
    assert jaccard("alpha beta", "gamma delta") == 0.0
    assert jaccard("...", "...") == 1.0
    assert jaccard("...", "alpha") == 0.0
    assert 0.0 < jaccard("alpha beta", "alpha gamma") < 1.0


def test_mean_pairwise_jaccard() -> None:
    assert mean_pairwise_jaccard([]) == 0.0
    assert mean_pairwise_jaccard(["alpha beta"]) == 0.0
    assert mean_pairwise_jaccard(["alpha beta", "alpha beta"]) == 1.0
    assert mean_pairwise_jaccard(["alpha beta", "gamma delta"]) == 0.0


def test_cap_sentences_keeps_leading_sentences() -> None:
    text = "First sentence. Second sentence. Third sentence."
    assert cap_sentences(text, 2, 280) == "First sentence. Second sentence."
    assert "Third" not in cap_sentences(text, 2, 280)


def test_cap_sentences_hard_caps_characters() -> None:
    capped = cap_sentences("One. Two. Three.", 2, 7)
    assert capped == "One."
    assert cap_sentences("", 2, 280) == ""
    assert len(cap_sentences("word " * 50, 1, 20)) <= 20


def test_cap_sentences_validates_limits() -> None:
    with pytest.raises(ValueError):
        cap_sentences("text", 0, 10)
    with pytest.raises(ValueError):
        cap_sentences("text", 1, 0)
