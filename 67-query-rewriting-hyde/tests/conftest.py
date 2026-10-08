"""Shared offline fixtures for the query-rewriting tests."""

from __future__ import annotations

import pytest

from queryrewrite.corpus import DOCUMENTS, MOCK_OUTPUTS
from queryrewrite.llm import MockLLM
from queryrewrite.retriever import HybridRetriever, build_retriever
from queryrewrite.types import Document


@pytest.fixture(scope="session")
def retriever() -> HybridRetriever:
    return build_retriever(DOCUMENTS)


@pytest.fixture(scope="session")
def llm() -> MockLLM:
    return MockLLM(MOCK_OUTPUTS)


@pytest.fixture
def tiny_documents() -> tuple[Document, ...]:
    return (
        Document("alpha", "Alpha", "alpha beta"),
        Document("beta", "Beta", "beta beta"),
        Document("gamma", "Gamma", "gamma delta"),
        Document("delta", "Delta", "delta epsilon"),
    )
