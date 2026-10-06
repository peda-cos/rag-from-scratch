"""Shared deterministic fixtures for the reranker tests."""

from __future__ import annotations

import pytest

from rerank import (
    CrossEncoder,
    CrossEncoderScorer,
    DenseRetriever,
    ModelConfig,
    Reranker,
    TRAIN_TRIPLES,
    train_tiny,
)
from rerank.corpus import DOCUMENTS


@pytest.fixture(scope="session")
def trained_model() -> CrossEncoder:
    return train_tiny(TRAIN_TRIPLES)


@pytest.fixture(scope="session")
def retriever() -> DenseRetriever:
    return DenseRetriever(DOCUMENTS)


@pytest.fixture(scope="session")
def scorer(trained_model: CrossEncoder) -> CrossEncoderScorer:
    return CrossEncoderScorer(trained_model)


@pytest.fixture
def reranker(scorer: CrossEncoderScorer) -> Reranker:
    return Reranker(scorer)


@pytest.fixture
def tiny_model() -> CrossEncoder:
    return CrossEncoder(
        ModelConfig(
            vocab_size=128,
            max_length=32,
            d_model=8,
            n_heads=2,
            d_ff=16,
            seed=7,
        )
    )
