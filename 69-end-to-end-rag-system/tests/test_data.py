from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipeline.chunking import Chunker
from pipeline.data import (
    QrelsFile,
    build_chunks,
    load_corpus,
    load_qrels,
    load_training,
    parse_anchor,
    validate_qrels,
)
from pipeline.types import Document, TrainingGroup

DATA = Path(__file__).resolve().parents[1] / "data"


def _read(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(tmp_path: Path, name: str, payload: dict[str, object]) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.fixture
def fixture() -> tuple[
    tuple[Document, ...],
    QrelsFile,
    tuple[TrainingGroup, ...],
    Chunker,
]:
    documents = load_corpus(DATA / "corpus.json")
    qrels_file = load_qrels(DATA / "qrels.json")
    chunker = Chunker()
    chunks = build_chunks(documents, chunker)
    training = load_training(
        DATA / "rerank_train.json", chunks, qrels_file.queries
    )
    return documents, qrels_file, training, chunker


def test_fixture_loads_and_validates(fixture: tuple[tuple[Document, ...], QrelsFile, tuple[TrainingGroup, ...], Chunker]) -> None:
    documents, qrels_file, training, chunker = fixture
    assert len(documents) == 18
    assert len(qrels_file.queries) == 4
    assert len(training) == 7
    chunks = build_chunks(documents, chunker)
    assert len(chunks) == 19
    validate_qrels(qrels_file.queries, chunks, qrels_file.chunker_lock, chunker)
    assert any(chunk.anchor == "cache-key:0" for chunk in chunks)


def test_parse_anchor_rejects_noncanonical() -> None:
    assert parse_anchor("cache-key:0") == ("cache-key", 0)
    with pytest.raises(ValueError):
        parse_anchor("cache-key:00")
    with pytest.raises(ValueError):
        parse_anchor("cache-key")
    with pytest.raises(ValueError):
        parse_anchor(":0")


def test_qrels_lock_mismatch_is_rejected(
    fixture: tuple[tuple[Document, ...], QrelsFile, tuple[TrainingGroup, ...], Chunker],
    tmp_path: Path,
) -> None:
    documents, _qrels_file, _, chunker = fixture
    payload = _read(DATA / "qrels.json")
    lock = payload["chunker"]
    assert isinstance(lock, dict)
    lock["target_chars"] = 999
    path = _write(tmp_path, "qrels.json", payload)
    changed = load_qrels(path)
    chunks = build_chunks(documents, chunker)
    with pytest.raises(ValueError, match="chunker configuration mismatch"):
        validate_qrels(changed.queries, chunks, changed.chunker_lock, chunker)


def test_unknown_gold_anchor_is_rejected(fixture: object) -> None:
    documents, qrels_file, _, chunker = fixture
    first = qrels_file.queries[0]
    broken = first.__class__(
        first.qid,
        first.query,
        ("missing:0",),
        {"missing:0": 3},
        first.gold_answer_substring,
    )
    chunks = build_chunks(documents, chunker)
    with pytest.raises(ValueError, match="unknown anchor"):
        validate_qrels(
            [broken], chunks, qrels_file.chunker_lock, chunker
        )


def test_gold_substring_must_appear_in_gold_chunk(fixture: object) -> None:
    documents, qrels_file, _, chunker = fixture
    first = qrels_file.queries[0]
    broken = first.__class__(
        first.qid,
        first.query,
        first.gold_anchors,
        first.graded_relevance,
        "definitely absent phrase",
    )
    chunks = build_chunks(documents, chunker)
    with pytest.raises(ValueError, match="gold answer substring"):
        validate_qrels(
            [broken], chunks, qrels_file.chunker_lock, chunker
        )


def test_grades_must_match_gold_anchors(tmp_path: Path) -> None:
    payload = _read(DATA / "qrels.json")
    queries = payload["queries"]
    assert isinstance(queries, list)
    first = queries[0]
    assert isinstance(first, dict)
    first["graded_relevance"] = {"other:0": 3}
    path = _write(tmp_path, "qrels.json", payload)
    with pytest.raises(ValueError, match="must equal gold_anchors"):
        load_qrels(path)


def test_duplicate_qid_is_rejected(tmp_path: Path) -> None:
    payload = _read(DATA / "qrels.json")
    queries = payload["queries"]
    assert isinstance(queries, list)
    queries.append(queries[0])
    path = _write(tmp_path, "qrels.json", payload)
    with pytest.raises(ValueError, match="duplicate qid"):
        load_qrels(path)


def test_malformed_corpus_is_rejected(tmp_path: Path) -> None:
    payload = _read(DATA / "corpus.json")
    documents = payload["documents"]
    assert isinstance(documents, list)
    first = documents[0]
    assert isinstance(first, dict)
    del first["title"]
    path = _write(tmp_path, "corpus.json", payload)
    with pytest.raises(ValueError, match="keys mismatch"):
        load_corpus(path)


def test_training_requires_two_candidates(tmp_path: Path) -> None:
    payload = _read(DATA / "rerank_train.json")
    groups = payload["groups"]
    assert isinstance(groups, list)
    first = groups[0]
    assert isinstance(first, dict)
    first["candidates"] = first["candidates"][:1]
    path = _write(tmp_path, "train.json", payload)
    chunks = build_chunks(load_corpus(DATA / "corpus.json"), Chunker())
    qrels = load_qrels(DATA / "qrels.json")
    with pytest.raises(ValueError, match="at least two candidates"):
        load_training(path, chunks, qrels.queries)


def test_training_requires_distinct_labels(tmp_path: Path) -> None:
    payload = _read(DATA / "rerank_train.json")
    groups = payload["groups"]
    assert isinstance(groups, list)
    first = groups[0]
    assert isinstance(first, dict)
    for candidate in first["candidates"]:
        candidate["relevance"] = 1.0
    path = _write(tmp_path, "train.json", payload)
    chunks = build_chunks(load_corpus(DATA / "corpus.json"), Chunker())
    qrels = load_qrels(DATA / "qrels.json")
    with pytest.raises(ValueError, match="must not all match"):
        load_training(path, chunks, qrels.queries)


def test_training_query_leak_is_rejected(tmp_path: Path) -> None:
    payload = _read(DATA / "rerank_train.json")
    groups = payload["groups"]
    assert isinstance(groups, list)
    first = groups[0]
    assert isinstance(first, dict)
    first["query"] = "why can a stale artifact be reused when the lock hash is missing"
    path = _write(tmp_path, "train.json", payload)
    chunks = build_chunks(load_corpus(DATA / "corpus.json"), Chunker())
    qrels = load_qrels(DATA / "qrels.json")
    with pytest.raises(ValueError, match="leaks into eval"):
        load_training(path, chunks, qrels.queries)


def test_training_near_duplicate_is_rejected(tmp_path: Path) -> None:
    payload = _read(DATA / "rerank_train.json")
    groups = payload["groups"]
    assert isinstance(groups, list)
    first = groups[0]
    assert isinstance(first, dict)
    # The previous fixture trained on this paraphrase of q1.
    first["query"] = "why can an outdated artifact be served when the lock hash is absent"
    path = _write(tmp_path, "train.json", payload)
    chunks = build_chunks(load_corpus(DATA / "corpus.json"), Chunker())
    qrels = load_qrels(DATA / "qrels.json")
    with pytest.raises(ValueError, match="leaks into eval"):
        load_training(path, chunks, qrels.queries)


def test_training_unknown_anchor_is_rejected(tmp_path: Path) -> None:
    payload = _read(DATA / "rerank_train.json")
    groups = payload["groups"]
    assert isinstance(groups, list)
    first = groups[0]
    assert isinstance(first, dict)
    first["candidates"][0]["anchor"] = "missing:0"
    path = _write(tmp_path, "train.json", payload)
    chunks = build_chunks(load_corpus(DATA / "corpus.json"), Chunker())
    qrels = load_qrels(DATA / "qrels.json")
    with pytest.raises(ValueError, match="unknown anchor"):
        load_training(path, chunks, qrels.queries)


def test_build_chunks_rejects_empty_document() -> None:
    with pytest.raises(ValueError, match="produced no chunks"):
        build_chunks([Document("empty", "Empty", "   ")], Chunker())
