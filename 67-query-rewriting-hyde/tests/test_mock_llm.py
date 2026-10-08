"""Deterministic mock LLM and synonym fallback tests."""

from __future__ import annotations

import pytest

from queryrewrite.corpus import CASES, MOCK_OUTPUTS
from queryrewrite.llm import MockEntry, MockLLM


def test_every_case_query_has_a_complete_mock_entry(llm: MockLLM) -> None:
    for case in CASES:
        hypothetical = llm.hypothetical_document(case.query)
        paraphrases = llm.paraphrases(case.query, 3)
        subquestions = llm.decompose(case.query)
        assert hypothetical
        assert len(paraphrases) == 3
        assert subquestions
        assert case.query in MOCK_OUTPUTS


def test_unknown_query_uses_synonym_expansion(llm: MockLLM) -> None:
    hypothetical = llm.hypothetical_document("uploads fail and budget gone")
    lowered = hypothetical.lower()
    assert "abort" in lowered
    assert "retry budget" in lowered
    assert "exhausted" in lowered
    assert llm.hypothetical_document("uploads fail and budget gone") == hypothetical


def test_paraphrase_count_is_exact_for_known_and_unknown(llm: MockLLM) -> None:
    known = llm.paraphrases(CASES[0].query, 5)
    unknown = llm.paraphrases("uploads fail and budget gone", 3)
    assert len(known) == 5
    assert len(unknown) == 3
    assert unknown == llm.paraphrases("uploads fail and budget gone", 3)


def test_unknown_multi_clause_query_decomposes(llm: MockLLM) -> None:
    questions = llm.decompose(
        "what happens when uploads fail and the retry budget is exhausted?"
    )
    assert len(questions) == 2
    assert all(question.endswith("?") for question in questions)
    assert "retry budget" in questions[1].lower()


def test_unknown_atomic_query_is_unchanged(llm: MockLLM) -> None:
    query = "why does PresignUrl return 403?"
    assert llm.decompose(query) == [query]


def test_custom_entry_is_filled_to_requested_count() -> None:
    model = MockLLM({"q": MockEntry("hypothesis", ("first paraphrase",), ("q",))})
    paraphrases = model.paraphrases("q", 3)
    assert len(paraphrases) == 3
    assert paraphrases[0] == "first paraphrase"


def test_mock_validation() -> None:
    with pytest.raises(ValueError):
        MockLLM({})
    with pytest.raises(ValueError):
        MockLLM({"q": MockEntry("", ("p",), ("q",))})
    with pytest.raises(ValueError):
        MockLLM({"q": MockEntry("h", (), ("q",))})
    model = MockLLM({"q": MockEntry("h", ("p",), ("q",))})
    with pytest.raises(ValueError):
        model.hypothetical_document("   ")
    with pytest.raises(ValueError):
        model.paraphrases("q", 0)
    with pytest.raises(ValueError):
        model.paraphrases("q", 11)
