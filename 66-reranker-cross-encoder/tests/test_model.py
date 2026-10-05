"""Forward, backward, and packing tests for the from-scratch cross-encoder."""

from __future__ import annotations

import numpy as np
import pytest

from rerank import (
    DOCUMENT_BY_ID,
    TRAIN_TRIPLES,
    CrossEncoder,
    ModelConfig,
    group_triples,
    tokenize_pair,
)


def _pair(model: CrossEncoder, query: str, document: str):
    return tokenize_pair(
        query,
        document,
        vocab_size=model.config.vocab_size,
        max_length=model.config.max_length,
    )


def test_scores_are_deterministic_and_finite(tiny_model: CrossEncoder) -> None:
    pairs = [
        _pair(tiny_model, "resume upload", "restart from the last part"),
        _pair(tiny_model, "abort upload", "cancel a failed part"),
    ]
    first = tiny_model.predict(pairs)
    second = tiny_model.predict(pairs)
    assert first.shape == (2,)
    assert np.isfinite(first).all()
    np.testing.assert_array_equal(first, second)


def test_batch_matches_single_pair_scoring(tiny_model: CrossEncoder) -> None:
    pairs = [
        _pair(tiny_model, "resume upload", "restart from the last part"),
        _pair(tiny_model, "abort upload", "cancel a failed part"),
        _pair(
            tiny_model,
            "presigned URL",
            "temporary links expire and return 403",
        ),
    ]
    batched = tiny_model.predict(pairs)
    singles = np.asarray(
        [tiny_model.predict([pair])[0] for pair in pairs], dtype=np.float64
    )
    np.testing.assert_allclose(batched, singles, atol=1e-10)


def test_seed_reproduces_initialization(tiny_model: CrossEncoder) -> None:
    same = CrossEncoder(
        ModelConfig(
            vocab_size=128,
            max_length=32,
            d_model=8,
            n_heads=2,
            d_ff=16,
            seed=7,
        )
    )
    pair = _pair(tiny_model, "resume upload", "restart from the last part")
    np.testing.assert_allclose(tiny_model.predict([pair]), same.predict([pair]))
    different = CrossEncoder(
        ModelConfig(
            vocab_size=128,
            max_length=32,
            d_model=8,
            n_heads=2,
            d_ff=16,
            seed=8,
        )
    )
    assert not np.allclose(tiny_model.predict([pair]), different.predict([pair]))


def test_query_first_order_changes_the_score(trained_model: CrossEncoder) -> None:
    document = DOCUMENT_BY_ID["abort-upload"].text()
    forward = trained_model.score_pair("AbortMultipartOnFail", document)
    swapped = trained_model.score_pair(document, "AbortMultipartOnFail")
    assert abs(forward - swapped) > 1e-6


def test_backward_matches_finite_differences(tiny_model: CrossEncoder) -> None:
    query, group = group_triples(TRAIN_TRIPLES)[0]
    pairs = [_pair(tiny_model, query, triple.document) for triple in group]
    ids, type_ids = tiny_model._batch_encode(pairs)
    scores, cache = tiny_model.forward(ids, type_ids)
    relevance = np.asarray([triple.relevance for triple in group])
    target = relevance / relevance.sum()

    def loss() -> float:
        current, _ = tiny_model.forward(ids, type_ids)
        shifted = current - current.max()
        normalizer = float(np.log(np.exp(shifted).sum()) + current.max())
        return float(normalizer - (current * target).sum())

    shifted = scores - scores.max()
    normalizer = float(np.log(np.exp(shifted).sum()) + scores.max())
    probabilities = np.exp(scores - normalizer)
    gradients = tiny_model.backward(cache, probabilities - target)

    for name, parameter in tiny_model.params.items():
        flat = parameter.reshape(-1)
        shown = sorted({0, flat.size // 2, flat.size - 1})
        for index in shown:
            original = float(flat[index])
            flat[index] = original + 1e-5
            upper = loss()
            flat[index] = original - 1e-5
            lower = loss()
            flat[index] = original
            numeric = (upper - lower) / 2e-5
            analytic = float(gradients[name].reshape(-1)[index])
            assert abs(numeric - analytic) < 1e-5, (
                f"{name}[{index}] numeric={numeric} analytic={analytic}"
            )


def test_empty_segments_are_rejected(tiny_model: CrossEncoder) -> None:
    with pytest.raises(ValueError, match="content tokens"):
        tiny_model.predict([_pair(tiny_model, "", "a document")])
    with pytest.raises(ValueError, match="content tokens"):
        tiny_model.predict([_pair(tiny_model, "a query", "")])


def test_forward_rejects_bad_shapes_and_ids(tiny_model: CrossEncoder) -> None:
    pair = _pair(tiny_model, "resume", "restart")
    ids = np.asarray([pair.ids], dtype=np.int64)
    type_ids = np.asarray([pair.type_ids], dtype=np.int64)
    with pytest.raises(ValueError, match="same shape"):
        tiny_model.forward(ids, type_ids[:, :-1])
    with pytest.raises(ValueError, match="type ids"):
        tiny_model.forward(ids, type_ids + 2)
    with pytest.raises(ValueError, match="outside the embedding table"):
        tiny_model.forward(ids + 10_000, type_ids)
    with pytest.raises(ValueError, match="non-pad"):
        tiny_model.forward(
            np.zeros((1, 3), dtype=np.int64), np.zeros((1, 3), dtype=np.int64)
        )
