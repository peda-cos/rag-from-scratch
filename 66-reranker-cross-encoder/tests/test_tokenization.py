"""Offline tests for packing and deterministic token ids."""

from __future__ import annotations

import pytest

from rerank import (
    CLS_ID,
    SEP_ID,
    content_tokens,
    split_parts,
    token_id,
    tokenize_pair,
)


def test_pair_layout_and_segment_boundary() -> None:
    pair = tokenize_pair("resume upload", "resume from the last part")
    assert pair.ids[0] == CLS_ID
    assert pair.ids[-1] == SEP_ID
    assert pair.ids.count(SEP_ID) == 2
    boundary = pair.ids.index(SEP_ID)
    assert pair.type_ids[boundary] == 0
    assert pair.type_ids[boundary + 1] == 1
    assert pair.type_ids == (0,) * (boundary + 1) + (1,) * (
        len(pair.ids) - boundary - 1
    )
    assert len(pair.ids) == len(pair.type_ids)


def test_packing_is_deterministic_and_case_insensitive() -> None:
    lower = tokenize_pair("resume upload", "restart from the last part")
    upper = tokenize_pair("Resume Upload", "Restart from the last part")
    assert lower == upper
    assert tokenize_pair("resume upload", "restart from the last part") == lower


def test_query_keeps_budget_before_document_under_truncation() -> None:
    query = "resume interrupted multipart upload transfer"
    pair = tokenize_pair(query, "a much longer document body " * 8, max_length=8)
    assert len(pair.ids) == 8
    boundary = pair.ids.index(SEP_ID)
    assert boundary == 5
    assert pair.ids[-1] == SEP_ID
    assert all(token > SEP_ID for token in pair.ids[1:boundary])
    assert pair.ids[boundary + 1] > SEP_ID
    assert pair.type_ids == (0,) * 6 + (1,) * 2


def test_empty_document_keeps_a_final_separator() -> None:
    pair = tokenize_pair("resume", "", max_length=16)
    assert pair.ids[0] == CLS_ID
    assert pair.ids[-1] == SEP_ID
    assert pair.ids[-2] == SEP_ID
    assert pair.type_ids == (0, 0, 0, 1)


def test_common_inflections_share_one_token() -> None:
    assert content_tokens("cancelled uploads") == ["cancel", "upload"]
    assert content_tokens("resume an interrupted transfer") == [
        "resume",
        "an",
        "interrupt",
        "transfer",
    ]


def test_compound_identifiers_keep_whole_and_parts() -> None:
    tokens = content_tokens("AbortMultipartOnFail")
    assert "abortmultipartonfail" in tokens
    assert {"abort", "multipart", "on", "fail"} <= set(tokens)
    assert split_parts("RetryBackoff") == ["retry", "backoff"]


def test_token_id_is_stable_and_inside_the_table() -> None:
    first = token_id("resume", vocab_size=128)
    second = token_id("resume", vocab_size=128)
    assert first == second
    assert 3 <= first < 128
    assert token_id("upload", vocab_size=128) != first


def test_invalid_tokenizer_sizes_are_rejected() -> None:
    with pytest.raises(ValueError):
        tokenize_pair("q", "d", vocab_size=3)
    with pytest.raises(ValueError):
        tokenize_pair("q", "d", max_length=2)
    with pytest.raises(ValueError, match="too small"):
        tokenize_pair("q", "d", max_length=4)
    with pytest.raises(ValueError):
        token_id("q", vocab_size=3)
