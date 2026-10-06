"""One-pass supervised training for the toy cross-encoder."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

import numpy as np

from .model import CrossEncoder, FloatArray, ModelConfig
from .tokenization import tokenize_pair
from .types import TrainingTriple

DEFAULT_LR = 0.0005


def group_triples(
    triples: Sequence[TrainingTriple],
) -> list[tuple[str, tuple[TrainingTriple, ...]]]:
    """Group triples by query and validate that each group can be ranked."""
    if not triples:
        raise ValueError("at least one training triple is required")

    grouped: dict[str, list[TrainingTriple]] = {}
    seen: dict[tuple[str, str], float] = {}
    for triple in triples:
        relevance = float(triple.relevance)
        if not math.isfinite(relevance) or not 0.0 <= relevance <= 1.0:
            raise ValueError("relevance must be finite and between 0 and 1")
        if not triple.query.strip():
            raise ValueError("training queries must not be empty")
        if not triple.document.strip():
            raise ValueError("training documents must not be empty")
        key = (triple.query, triple.document)
        previous = seen.get(key)
        if previous is not None:
            if previous != relevance:
                raise ValueError(
                    "conflicting relevance labels for a duplicate "
                    f"(query, document) pair: {previous} != {relevance}"
                )
            raise ValueError("duplicate (query, document) pair in training data")
        seen[key] = relevance
        grouped.setdefault(triple.query, []).append(
            TrainingTriple(triple.query, triple.document, relevance)
        )

    result: list[tuple[str, tuple[TrainingTriple, ...]]] = []
    for query, group in grouped.items():
        if len(group) < 2:
            raise ValueError("each query group needs at least two candidates")
        relevances = [triple.relevance for triple in group]
        if min(relevances) == max(relevances):
            raise ValueError("each query group needs distinct relevance labels")
        result.append((query, tuple(group)))
    return result


def _clip_gradients(gradients: dict[str, FloatArray], clip_norm: float) -> None:
    norm = math.sqrt(
        sum(float((gradient * gradient).sum()) for gradient in gradients.values())
    )
    if norm <= clip_norm or norm == 0.0:
        return
    scale = clip_norm / norm
    for gradient in gradients.values():
        gradient *= scale


def train_tiny(
    triples: Sequence[TrainingTriple],
    *,
    model: CrossEncoder | None = None,
    epochs: int = 1,
    lr: float = DEFAULT_LR,
    seed: int = 66,
    clip_norm: float = 2.0,
) -> CrossEncoder:
    """Train the cross-encoder with listwise cross-entropy.

    The default is a single pass over the hand-labeled triples, as the lesson
    specifies.  ``epochs`` exists for the ten-epoch exercise and never changes
    the default behavior.
    """
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    if not math.isfinite(lr) or lr <= 0.0:
        raise ValueError("lr must be finite and positive")
    if not math.isfinite(clip_norm) or clip_norm <= 0.0:
        raise ValueError("clip_norm must be finite and positive")

    groups = group_triples(triples)
    encoder = CrossEncoder(ModelConfig(seed=seed)) if model is None else model
    first_moment = {
        name: np.zeros_like(value) for name, value in encoder.params.items()
    }
    second_moment = {
        name: np.zeros_like(value) for name, value in encoder.params.items()
    }
    beta1 = 0.9
    beta2 = 0.999
    adam_eps = 1e-8
    step = 0

    for epoch in range(epochs):
        order = list(range(len(groups)))
        random.Random(seed + epoch).shuffle(order)
        for group_index in order:
            query, group = groups[group_index]
            pairs = [
                tokenize_pair(
                    query,
                    triple.document,
                    vocab_size=encoder.config.vocab_size,
                    max_length=encoder.config.max_length,
                )
                for triple in group
            ]
            ids, type_ids = encoder._batch_encode(pairs)
            scores, cache = encoder.forward(ids, type_ids)
            relevance = np.asarray(
                [triple.relevance for triple in group], dtype=np.float64
            )
            target = relevance / relevance.sum()
            shifted = scores - scores.max()
            log_normalizer = float(np.log(np.exp(shifted).sum())) + float(
                scores.max()
            )
            probabilities = np.exp(scores - log_normalizer)
            d_scores = probabilities - target

            gradients = encoder.backward(cache, d_scores)
            _clip_gradients(gradients, clip_norm)
            step += 1
            for name, parameter in encoder.params.items():
                gradient = gradients[name]
                first_moment[name] = (
                    beta1 * first_moment[name] + (1.0 - beta1) * gradient
                )
                second_moment[name] = (
                    beta2 * second_moment[name] + (1.0 - beta2) * gradient**2
                )
                first_hat = first_moment[name] / (1.0 - beta1**step)
                second_hat = second_moment[name] / (1.0 - beta2**step)
                parameter -= lr * first_hat / (np.sqrt(second_hat) + adam_eps)

    return encoder
