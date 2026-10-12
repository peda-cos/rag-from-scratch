"""Strict JSON loading and cross-file validation for the fixture corpus."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from .chunking import Chunker
from .text import jaccard
from .types import Chunk, Document, Qrel, TrainingGroup

_CORPUS_ROOT_KEYS = frozenset({"version", "documents"})
_DOCUMENT_KEYS = frozenset({"doc_id", "title", "text", "symbol"})
_QRELS_ROOT_KEYS = frozenset({"version", "chunker", "queries"})
_LOCK_KEYS = frozenset({"strategy", "target_chars", "overlap", "separators"})
_QREL_KEYS = frozenset(
    {"qid", "query", "gold_anchors", "graded_relevance", "gold_answer_substring"}
)
_TRAINING_ROOT_KEYS = frozenset({"version", "groups"})
_TRAINING_GROUP_KEYS = frozenset({"query", "candidates"})
_TRAINING_CANDIDATE_KEYS = frozenset({"anchor", "relevance"})

# Lexical guard only: it catches reused and near-duplicate eval phrasings, but
# it cannot prove semantic disjointness on a single-domain corpus.
MAX_TRAINING_EVAL_JACCARD = 0.33


@dataclass(frozen=True, slots=True)
class QrelsFile:
    """The labeled queries plus the chunker configuration they were built for."""

    queries: tuple[Qrel, ...]
    chunker_lock: dict[str, object]


def _read_json(path: Path) -> object:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ValueError(f"could not read {path}: {error}") from error
    try:
        return json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} is not valid JSON: {error}") from error


def _mapping(value: object, context: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{context}: expected an object")
    return cast(Mapping[str, object], value)


def _list(value: object, context: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{context}: expected a list")
    return cast(list[object], value)


def _string(value: object, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context}: expected a non-empty string")
    return value


def _separator(value: object, context: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{context}: expected a string separator")
    return value


def _integer(value: object, context: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{context}: expected an integer")
    return value


def _number(value: object, context: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{context}: expected a number")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{context}: expected a finite number")
    return converted


def _exact_keys(
    payload: Mapping[str, object], expected: frozenset[str], context: str
) -> None:
    actual = set(payload)
    if actual != expected:
        missing = sorted(expected - actual)
        unknown = sorted(actual - expected)
        raise ValueError(
            f"{context}: keys mismatch (missing={missing}, unknown={unknown})"
        )


def parse_anchor(anchor: str) -> tuple[str, int]:
    """Parse and canonicalize a ``doc_id:chunk_index`` anchor."""
    if not isinstance(anchor, str) or ":" not in anchor:
        raise ValueError(f"invalid anchor: {anchor!r}")
    doc_id, raw_index = anchor.rsplit(":", 1)
    if not doc_id or not raw_index:
        raise ValueError(f"invalid anchor: {anchor!r}")
    if not raw_index.isdigit():
        raise ValueError(f"invalid anchor index: {anchor!r}")
    index = int(raw_index)
    if str(index) != raw_index:
        raise ValueError(f"non-canonical anchor: {anchor!r}")
    return doc_id, index


def chunk_map(chunks: Sequence[Chunk]) -> dict[str, Chunk]:
    mapping: dict[str, Chunk] = {}
    for chunk in chunks:
        if chunk.anchor in mapping:
            raise ValueError(f"duplicate chunk anchor: {chunk.anchor!r}")
        mapping[chunk.anchor] = chunk
    return mapping


def require_anchor_exists(
    anchor: str, chunks: Mapping[str, Chunk], context: str
) -> Chunk:
    parse_anchor(anchor)
    chunk = chunks.get(anchor)
    if chunk is None:
        raise ValueError(f"{context}: unknown anchor {anchor!r}")
    return chunk


def load_corpus(path: Path) -> tuple[Document, ...]:
    payload = _mapping(_read_json(path), "corpus")
    _exact_keys(payload, _CORPUS_ROOT_KEYS, "corpus")
    if _integer(payload.get("version"), "corpus.version") != 1:
        raise ValueError("corpus.version must be 1")
    records = _list(payload.get("documents"), "corpus.documents")
    if not records:
        raise ValueError("corpus.documents must not be empty")

    documents: list[Document] = []
    seen: set[str] = set()
    for index, item in enumerate(records):
        context = f"corpus.documents[{index}]"
        record = _mapping(item, context)
        _exact_keys(record, _DOCUMENT_KEYS, context)
        doc_id = _string(record.get("doc_id"), f"{context}.doc_id")
        if doc_id in seen:
            raise ValueError(f"{context}: duplicate doc_id {doc_id!r}")
        seen.add(doc_id)
        title = _string(record.get("title"), f"{context}.title")
        text = _string(record.get("text"), f"{context}.text")
        raw_symbol = record.get("symbol")
        symbol = None if raw_symbol is None else _string(
            raw_symbol, f"{context}.symbol"
        )
        documents.append(Document(doc_id, title, text, symbol))
    return tuple(documents)


def load_qrels(path: Path) -> QrelsFile:
    payload = _mapping(_read_json(path), "qrels")
    _exact_keys(payload, _QRELS_ROOT_KEYS, "qrels")
    if _integer(payload.get("version"), "qrels.version") != 1:
        raise ValueError("qrels.version must be 1")

    raw_lock = _mapping(payload.get("chunker"), "qrels.chunker")
    _exact_keys(raw_lock, _LOCK_KEYS, "qrels.chunker")
    strategy = _string(raw_lock.get("strategy"), "qrels.chunker.strategy")
    target = _integer(raw_lock.get("target_chars"), "qrels.chunker.target_chars")
    overlap = _integer(raw_lock.get("overlap"), "qrels.chunker.overlap")
    raw_separators = _list(
        raw_lock.get("separators"), "qrels.chunker.separators"
    )
    separators = [
        _separator(item, "qrels.chunker.separators[]")
        for item in raw_separators
    ]
    lock: dict[str, object] = {
        "strategy": strategy,
        "target_chars": target,
        "overlap": overlap,
        "separators": separators,
    }

    records = _list(payload.get("queries"), "qrels.queries")
    if not records:
        raise ValueError("qrels.queries must not be empty")
    queries: list[Qrel] = []
    seen_qids: set[str] = set()
    for index, item in enumerate(records):
        context = f"qrels.queries[{index}]"
        record = _mapping(item, context)
        _exact_keys(record, _QREL_KEYS, context)
        qid = _string(record.get("qid"), f"{context}.qid")
        if qid in seen_qids:
            raise ValueError(f"{context}: duplicate qid {qid!r}")
        seen_qids.add(qid)
        query = _string(record.get("query"), f"{context}.query")
        raw_gold = _list(record.get("gold_anchors"), f"{context}.gold_anchors")
        gold = tuple(
            _string(anchor, f"{context}.gold_anchors[]") for anchor in raw_gold
        )
        if len(set(gold)) != len(gold):
            raise ValueError(f"{context}: gold_anchors must be unique")
        for anchor in gold:
            parse_anchor(anchor)

        raw_grades = _mapping(
            record.get("graded_relevance"), f"{context}.graded_relevance"
        )
        grades: dict[str, int] = {}
        for anchor, raw_grade in raw_grades.items():
            if not isinstance(anchor, str) or not anchor:
                raise ValueError(
                    f"{context}: graded_relevance keys must be anchors"
                )
            parse_anchor(anchor)
            grade = _integer(raw_grade, f"{context}.graded_relevance[{anchor}]")
            if grade < 1:
                raise ValueError(
                    f"{context}: grade for {anchor!r} must be positive"
                )
            grades[anchor] = grade
        if set(grades) != set(gold):
            raise ValueError(
                f"{context}: graded_relevance keys must equal gold_anchors"
            )

        substring = _string(
            record.get("gold_answer_substring"),
            f"{context}.gold_answer_substring",
        )
        queries.append(Qrel(qid, query, gold, grades, substring))
    return QrelsFile(tuple(queries), lock)


def validate_qrels(
    qrels: Sequence[Qrel],
    chunks: Sequence[Chunk],
    chunker_lock: Mapping[str, object],
    active_chunker: Chunker,
) -> None:
    """Fail when anchors, labels, or the locked chunker configuration drift."""
    if not qrels:
        raise ValueError("qrels must not be empty")
    expected = {
        "strategy": active_chunker.strategy,
        "target_chars": active_chunker.target_chars,
        "overlap": active_chunker.overlap,
        "separators": list(active_chunker.separators),
    }
    if dict(chunker_lock) != expected:
        raise ValueError(
            "chunker configuration mismatch: qrels lock is "
            f"{dict(chunker_lock)!r}, active chunker is {expected!r}"
        )
    mapping = chunk_map(chunks)
    for qrel in qrels:
        for anchor in qrel.gold_anchors:
            require_anchor_exists(anchor, mapping, f"qrels {qrel.qid!r}")
        gold_text = " ".join(mapping[anchor].text for anchor in qrel.gold_anchors)
        if qrel.gold_answer_substring.casefold() not in gold_text.casefold():
            raise ValueError(
                f"qrels {qrel.qid!r}: gold answer substring "
                f"{qrel.gold_answer_substring!r} is absent from the gold chunks"
            )


def load_training(
    path: Path,
    chunks: Sequence[Chunk],
    qrels: Sequence[Qrel],
) -> tuple[TrainingGroup, ...]:
    payload = _mapping(_read_json(path), "training")
    _exact_keys(payload, _TRAINING_ROOT_KEYS, "training")
    if _integer(payload.get("version"), "training.version") != 1:
        raise ValueError("training.version must be 1")
    records = _list(payload.get("groups"), "training.groups")
    if not records:
        raise ValueError("training.groups must not be empty")
    mapping = chunk_map(chunks)
    eval_queries = [qrel.query for qrel in qrels]

    groups: list[TrainingGroup] = []
    seen_queries: set[str] = set()
    for index, item in enumerate(records):
        context = f"training.groups[{index}]"
        record = _mapping(item, context)
        _exact_keys(record, _TRAINING_GROUP_KEYS, context)
        query = _string(record.get("query"), f"{context}.query")
        if query in seen_queries:
            raise ValueError(f"{context}: duplicate query {query!r}")
        seen_queries.add(query)
        for eval_query in eval_queries:
            similarity = jaccard(query, eval_query)
            if similarity >= MAX_TRAINING_EVAL_JACCARD:
                raise ValueError(
                    f"{context}: query {query!r} leaks into eval query "
                    f"{eval_query!r} (Jaccard {similarity:.3f} >= "
                    f"{MAX_TRAINING_EVAL_JACCARD:.2f})"
                )
        raw_candidates = _list(
            record.get("candidates"), f"{context}.candidates"
        )
        if len(raw_candidates) < 2:
            raise ValueError(f"{context}: needs at least two candidates")
        candidates: list[tuple[Chunk, float]] = []
        seen_anchors: set[str] = set()
        labels: set[float] = set()
        for candidate_index, raw_candidate in enumerate(raw_candidates):
            candidate_context = f"{context}.candidates[{candidate_index}]"
            candidate = _mapping(raw_candidate, candidate_context)
            _exact_keys(candidate, _TRAINING_CANDIDATE_KEYS, candidate_context)
            anchor = _string(candidate.get("anchor"), f"{candidate_context}.anchor")
            if anchor in seen_anchors:
                raise ValueError(
                    f"{candidate_context}: duplicate anchor {anchor!r}"
                )
            seen_anchors.add(anchor)
            chunk = require_anchor_exists(anchor, mapping, candidate_context)
            relevance = _number(
                candidate.get("relevance"), f"{candidate_context}.relevance"
            )
            if not 0.0 <= relevance <= 1.0:
                raise ValueError(
                    f"{candidate_context}: relevance must be between 0 and 1"
                )
            labels.add(relevance)
            candidates.append((chunk, relevance))
        if len(labels) < 2:
            raise ValueError(f"{context}: relevance labels must not all match")
        groups.append(TrainingGroup(query, tuple(candidates)))
    return tuple(groups)


def build_chunks(
    documents: Sequence[Document], chunker: Chunker
) -> tuple[Chunk, ...]:
    chunks = chunker.chunk_documents(documents)
    if not chunks:
        raise ValueError("corpus produced no chunks")
    seen: set[str] = set()
    for document in documents:
        if not chunker.chunk_document(document):
            raise ValueError(f"document {document.doc_id!r} produced no chunks")
    for chunk in chunks:
        if chunk.anchor in seen:
            raise ValueError(f"duplicate chunk anchor: {chunk.anchor!r}")
        seen.add(chunk.anchor)
    return chunks
