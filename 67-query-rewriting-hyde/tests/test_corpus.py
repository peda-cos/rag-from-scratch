"""Fixture integrity: ids, labels, categories, and mock coverage."""

from __future__ import annotations

from queryrewrite.corpus import (
    ATOMIC_QUERY,
    CASES,
    DOCUMENTS,
    MOCK_OUTPUTS,
    MULTI_TOPIC_QUERY,
    PARAPHRASE_QUERY,
    PHRASING_QUERY,
)


def test_document_ids_are_unique_and_complete() -> None:
    assert len(DOCUMENTS) == 14
    ids = [document.doc_id for document in DOCUMENTS]
    assert len(set(ids)) == len(ids)
    assert "abort-upload" in ids
    assert "presign-ttl" in ids


def test_cases_reference_existing_gold_documents() -> None:
    ids = {document.doc_id for document in DOCUMENTS}
    assert len(CASES) == 4
    for case in CASES:
        assert case.gold
        assert all(doc_id in ids for doc_id in case.gold)
    assert {case.category for case in CASES} == {
        "phrasing",
        "paraphrase",
        "multi-topic",
        "atomic",
    }


def test_mock_table_covers_every_case_query() -> None:
    queries = {case.query for case in CASES}
    assert set(MOCK_OUTPUTS) == queries
    assert queries == {
        PHRASING_QUERY,
        PARAPHRASE_QUERY,
        MULTI_TOPIC_QUERY,
        ATOMIC_QUERY,
    }


def test_mock_entries_are_complete() -> None:
    for entry in MOCK_OUTPUTS.values():
        assert entry.hypothetical.strip()
        assert len(entry.paraphrases) >= 3
        assert all(paraphrase.strip() for paraphrase in entry.paraphrases)
        assert entry.subquestions
    assert len(MOCK_OUTPUTS[PHRASING_QUERY].subquestions) == 1
    assert len(MOCK_OUTPUTS[PARAPHRASE_QUERY].subquestions) == 1
    assert len(MOCK_OUTPUTS[ATOMIC_QUERY].subquestions) == 1
    assert len(MOCK_OUTPUTS[MULTI_TOPIC_QUERY].subquestions) == 2
