"""Validation and learning-signal tests for the one-pass trainer."""

from __future__ import annotations

import numpy as np
import pytest

from rerank import (
    TRAIN_QUERIES,
    TRAIN_TRIPLES,
    CrossEncoder,
    TrainingTriple,
    group_triples,
    tokenize_pair,
    train_tiny,
)


def _triple(query: str, document: str, relevance: float) -> TrainingTriple:
    return TrainingTriple(query=query, document=document, relevance=relevance)


def test_group_triples_requires_a_rankable_group() -> None:
    with pytest.raises(ValueError, match="at least one"):
        group_triples([])
    with pytest.raises(ValueError, match="at least two"):
        group_triples([_triple("q", "a", 1.0)])
    with pytest.raises(ValueError, match="distinct"):
        group_triples([_triple("q", "a", 1.0), _triple("q", "b", 1.0)])


def test_group_triples_rejects_duplicate_pairs() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        group_triples([_triple("q", "a", 1.0), _triple("q", "a", 1.0)])
    with pytest.raises(ValueError, match="conflicting"):
        group_triples([_triple("q", "a", 1.0), _triple("q", "a", 0.0)])


def test_group_triples_rejects_bad_text_and_labels() -> None:
    with pytest.raises(ValueError, match="relevance"):
        group_triples([_triple("q", "a", -0.1), _triple("q", "b", 1.0)])
    with pytest.raises(ValueError, match="queries"):
        group_triples([_triple(" ", "a", 0.0), _triple(" ", "b", 1.0)])
    with pytest.raises(ValueError, match="documents"):
        group_triples([_triple("q", " ", 0.0), _triple("q", "b", 1.0)])


def test_one_pass_training_separates_positive_from_negative(
    trained_model: CrossEncoder,
) -> None:
    positive = [
        trained_model.score_pair(triple.query, triple.document)
        for triple in TRAIN_TRIPLES
        if triple.relevance == 1.0
    ]
    negative = [
        trained_model.score_pair(triple.query, triple.document)
        for triple in TRAIN_TRIPLES
        if triple.relevance == 0.0
    ]
    assert np.mean(positive) > np.mean(negative) + 0.2
    assert len(positive) > 0 and len(negative) > 0


def test_training_is_reproducible_from_the_seed() -> None:
    queries = set(TRAIN_QUERIES[:3])
    subset = [triple for triple in TRAIN_TRIPLES if triple.query in queries]
    left = train_tiny(subset, seed=123)
    right = train_tiny(subset, seed=123)
    pair = tokenize_pair(
        subset[0].query,
        subset[0].document,
        vocab_size=left.config.vocab_size,
        max_length=left.config.max_length,
    )
    np.testing.assert_allclose(left.predict([pair]), right.predict([pair]))


def test_training_updates_a_supplied_model(tiny_model: CrossEncoder) -> None:
    queries = set(TRAIN_QUERIES[:3])
    subset = [triple for triple in TRAIN_TRIPLES if triple.query in queries]
    pair = tokenize_pair(
        subset[0].query,
        subset[0].document,
        vocab_size=tiny_model.config.vocab_size,
        max_length=tiny_model.config.max_length,
    )
    before = tiny_model.predict([pair])
    train_tiny(subset, model=tiny_model, lr=0.001)
    after = tiny_model.predict([pair])
    assert not np.allclose(before, after)


def test_invalid_hyperparameters_are_rejected() -> None:
    with pytest.raises(ValueError, match="epochs"):
        train_tiny([], epochs=0)
    with pytest.raises(ValueError, match="lr"):
        train_tiny([], lr=0.0)
    with pytest.raises(ValueError, match="lr"):
        train_tiny([], lr=float("nan"))
    with pytest.raises(ValueError, match="clip_norm"):
        train_tiny([], clip_norm=0.0)
