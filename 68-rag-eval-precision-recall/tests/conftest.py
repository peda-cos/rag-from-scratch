"""Shared offline fixtures for the evaluation tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from main import build_pipelines
from rageval.corpus import DOCUMENTS
from rageval.pipelines import RagPipeline
from rageval.qrels import Qrel, load_qrels, validate_qrels_against_corpus

MODULE_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def qrels() -> tuple[Qrel, ...]:
    loaded = load_qrels(MODULE_ROOT / "data" / "qrels.json")
    validate_qrels_against_corpus(loaded, DOCUMENTS)
    return loaded


@pytest.fixture(scope="session")
def pipelines() -> dict[str, RagPipeline]:
    return build_pipelines(k=5)
