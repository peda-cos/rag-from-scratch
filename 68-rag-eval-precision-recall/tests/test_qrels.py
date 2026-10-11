"""Qrels fixture shape, schema validation, and corpus consistency."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from rageval.corpus import DOCUMENTS
from rageval.qrels import (
    Qrel,
    load_qrels,
    validate_qrels_against_corpus,
)


def _record(**overrides: object) -> dict[str, Any]:
    record: dict[str, Any] = {
        "qid": "q-test",
        "query": "what is the abort threshold",
        "gold_doc_ids": ["abort-threshold"],
        "graded_relevance": {"abort-threshold": 3},
        "gold_answer_substring": "three failed parts",
    }
    record.update(overrides)
    return record


def _write(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_fixture_loads_and_matches_corpus(qrels: tuple[Qrel, ...]) -> None:
    assert len(qrels) == 8
    first = qrels[0]
    assert first.qid == "q1"
    assert first.gold_doc_ids == ("abort-threshold",)
    assert first.graded_relevance == {"abort-threshold": 3}
    assert first.gold_answer_substring == "three failed parts"
    validate_qrels_against_corpus(qrels, DOCUMENTS)


def test_malformed_json_and_missing_keys_raise(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_qrels(bad)
    with pytest.raises(ValueError):
        load_qrels(tmp_path / "missing.json")

    payload = {"version": 1, "queries": [_record()]}
    payload["queries"][0].pop("query")
    with pytest.raises(ValueError):
        load_qrels(_write(tmp_path / "missing-key.json", payload))

    with pytest.raises(ValueError):
        load_qrels(_write(tmp_path / "version.json", {"version": 2, "queries": []}))


def test_duplicate_qid_raises(tmp_path: Path) -> None:
    payload = {"version": 1, "queries": [_record(), _record()]}
    with pytest.raises(ValueError):
        load_qrels(_write(tmp_path / "duplicate.json", payload))


def test_graded_relevance_must_match_gold_and_be_positive(tmp_path: Path) -> None:
    mismatched = _record(graded_relevance={"another-doc": 3})
    with pytest.raises(ValueError):
        load_qrels(
            _write(
                tmp_path / "mismatch.json",
                {"version": 1, "queries": [mismatched]},
            )
        )

    zero = _record(graded_relevance={"abort-threshold": 0})
    with pytest.raises(ValueError):
        load_qrels(
            _write(
                tmp_path / "zero.json",
                {"version": 1, "queries": [zero]},
            )
        )


def test_duplicate_gold_ids_raise(tmp_path: Path) -> None:
    duplicate = _record(
        gold_doc_ids=["abort-threshold", "abort-threshold"],
        graded_relevance={"abort-threshold": 3},
    )
    with pytest.raises(ValueError):
        load_qrels(
            _write(
                tmp_path / "duplicates.json",
                {"version": 1, "queries": [duplicate]},
            )
        )


def test_unknown_record_key_raises(tmp_path: Path) -> None:
    record = _record()
    record["unexpected"] = True
    with pytest.raises(ValueError):
        load_qrels(
            _write(tmp_path / "unknown.json", {"version": 1, "queries": [record]})
        )


def test_corpus_validation_rejects_unknown_id_and_missing_substring(
    qrels: tuple[Qrel, ...],
) -> None:
    unknown = replace(
        qrels[0],
        gold_doc_ids=("not-a-doc",),
        graded_relevance={"not-a-doc": 3},
    )
    with pytest.raises(ValueError):
        validate_qrels_against_corpus((unknown,), DOCUMENTS)

    missing = replace(qrels[0], gold_answer_substring="this text is not present")
    with pytest.raises(ValueError):
        validate_qrels_against_corpus((missing,), DOCUMENTS)
