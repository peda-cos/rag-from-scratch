"""Qrels file schema, validation, and corpus consistency checks."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from .corpus import Document

_RECORD_KEYS = frozenset(
    {
        "qid",
        "query",
        "gold_doc_ids",
        "graded_relevance",
        "gold_answer_substring",
    }
)
_TOP_LEVEL_KEYS = frozenset({"version", "queries"})


@dataclass(frozen=True, slots=True)
class Qrel:
    qid: str
    query: str
    gold_doc_ids: tuple[str, ...]
    graded_relevance: dict[str, int]
    gold_answer_substring: str


def _required_string(record: Mapping[str, object], key: str, context: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context}: {key} must be a non-empty string")
    return value


def _string_list(value: object, context: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{context}: gold_doc_ids must be a non-empty list")
    result: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item:
            raise ValueError(f"{context}: every gold doc id must be a non-empty string")
        result.append(item)
    if len(set(result)) != len(result):
        raise ValueError(f"{context}: gold_doc_ids must not contain duplicates")
    return tuple(result)


def _grades(value: object, gold: tuple[str, ...], context: str) -> dict[str, int]:
    if not isinstance(value, dict):
        raise ValueError(f"{context}: graded_relevance must be an object")
    grades: dict[str, int] = {}
    for doc_id, grade in value.items():
        if not isinstance(doc_id, str) or not doc_id:
            raise ValueError(f"{context}: graded relevance keys must be doc ids")
        if not isinstance(grade, int) or isinstance(grade, bool) or grade < 1:
            raise ValueError(f"{context}: every grade must be a positive integer")
        grades[doc_id] = grade
    if set(grades) != set(gold):
        raise ValueError(
            f"{context}: graded_relevance keys must equal gold_doc_ids"
        )
    return grades


def load_qrels(path: Path) -> tuple[Qrel, ...]:
    """Load and validate a qrels JSON file."""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ValueError(f"could not read qrels file {path}: {error}") from error
    try:
        parsed: object = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"qrels file {path} is not valid JSON: {error}") from error
    if not isinstance(parsed, dict):
        raise ValueError("qrels root must be an object")
    payload = cast(dict[str, object], parsed)
    if set(payload) != _TOP_LEVEL_KEYS:
        raise ValueError(
            "qrels root must contain exactly 'version' and 'queries'"
        )
    version = payload.get("version")
    if not isinstance(version, int) or isinstance(version, bool) or version != 1:
        raise ValueError("qrels version must be 1")
    queries = payload.get("queries")
    if not isinstance(queries, list) or not queries:
        raise ValueError("qrels queries must be a non-empty list")

    result: list[Qrel] = []
    seen_qids: set[str] = set()
    for index, record_obj in enumerate(cast(list[object], queries)):
        context = f"qrels query {index}"
        if not isinstance(record_obj, dict):
            raise ValueError(f"{context}: entry must be an object")
        record = cast(dict[str, object], record_obj)
        if set(record) != _RECORD_KEYS:
            raise ValueError(
                f"{context}: entry must contain exactly {sorted(_RECORD_KEYS)}"
            )
        qid = _required_string(record, "qid", context)
        context = f"qrels query {qid!r}"
        if qid in seen_qids:
            raise ValueError(f"{context}: duplicate qid")
        seen_qids.add(qid)
        query = _required_string(record, "query", context)
        gold = _string_list(record.get("gold_doc_ids"), context)
        grades = _grades(record.get("graded_relevance"), gold, context)
        substring = _required_string(record, "gold_answer_substring", context)
        result.append(Qrel(qid, query, gold, grades, substring))
    return tuple(result)


def validate_qrels_against_corpus(
    qrels: Sequence[Qrel], documents: Sequence[Document]
) -> None:
    """Check gold ids and answer substrings against the authored corpus."""
    by_id = {doc.doc_id: doc for doc in documents}
    for qrel in qrels:
        for doc_id in qrel.gold_doc_ids:
            if doc_id not in by_id:
                raise ValueError(
                    f"qrels query {qrel.qid!r}: unknown gold doc id {doc_id!r}"
                )
        needle = qrel.gold_answer_substring.casefold()
        if not any(
            needle in by_id[doc_id].text().casefold()
            for doc_id in qrel.gold_doc_ids
        ):
            raise ValueError(
                f"qrels query {qrel.qid!r}: gold answer substring does not "
                "appear in any gold document"
            )
