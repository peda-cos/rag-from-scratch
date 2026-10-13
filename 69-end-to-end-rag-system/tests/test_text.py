from __future__ import annotations

import math

import pytest

from pipeline.text import (
    REFUSAL,
    char_trigrams,
    content_tokens,
    coverage,
    extract_claims,
    floor3,
    jaccard,
    numbers,
    sentences,
    sigmoid,
    stem,
    strip_citations,
    tokenize,
    trigram_jaccard,
    unique_content,
)


def test_tokenize_keeps_identifier_and_parts() -> None:
    tokens = tokenize("CACHE_TOKEN_TTL returns 401")
    assert "cache_token_ttl" in tokens
    assert {"cache", "token", "ttl"} <= set(tokens)
    assert "401" in tokens


def test_content_tokens_remove_stopwords_and_stem() -> None:
    tokens = content_tokens("The caches are deleted and reused")
    assert "cach" in tokens
    assert "delet" in tokens
    assert "reus" in tokens
    assert "the" not in tokens
    assert "are" not in tokens


def test_stem_handles_common_forms() -> None:
    assert stem("entries") == "entry"
    assert stem("deleting") == "delet"
    assert stem("deletion") == "delet"
    assert stem("expired") == "expir"
    assert stem("expire") == "expir"


def test_sentences_split() -> None:
    assert sentences("One. Two? Three!") == ("One.", "Two?", "Three!")
    assert sentences("   ") == ()
    assert sentences("single sentence") == ("single sentence",)


def test_coverage_uses_unique_query_tokens() -> None:
    assert coverage("remote cache timeout", "remote cache lookup") == pytest.approx(2 / 3)
    assert coverage("remote remote", "remote") == 1.0
    assert coverage("", "anything") == 0.0


def test_jaccard_and_unique_content() -> None:
    assert jaccard("alpha beta", "alpha beta gamma") == pytest.approx(2 / 3)
    assert jaccard("", "alpha") == 0.0
    assert unique_content("alpha alpha beta") == ("alpha", "beta")


def test_strip_citations_and_extract_claims() -> None:
    answer = "One claim. [doc:0] Another claim. [doc:1]"
    assert strip_citations(answer) == "One claim. Another claim."
    assert extract_claims(answer) == ("One claim.", "Another claim.")
    assert extract_claims(REFUSAL) == ()


def test_numbers_and_char_trigrams() -> None:
    assert numbers("returns 401 after 15 minutes") == ("401", "15")
    assert "abc" in char_trigrams("abc")
    assert trigram_jaccard("abcdef", "abcdef") == 1.0
    assert trigram_jaccard("abcdef", "uvwxyz") == 0.0


def test_sigmoid_and_floor3() -> None:
    assert sigmoid(0.0) == 0.5
    assert 0.0 < sigmoid(-10.0) < 1.0
    assert floor3(0.8169) == 0.816
    assert floor3(1.0) == 1.0
    assert math.isclose(sigmoid(10.0) + sigmoid(-10.0), 1.0, rel_tol=1e-12)
