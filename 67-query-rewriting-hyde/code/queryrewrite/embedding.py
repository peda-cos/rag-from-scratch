"""Deterministic signed-hash embeddings; a lexical proxy, not a learned model."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Callable, Sequence

from .text import embedding_tokenize

DEFAULT_DIM = 128
Embedder = Callable[[str], list[float]]


def hash_embed(text: str, dim: int = DEFAULT_DIM) -> list[float]:
    """Hash each token into three signed dimensions and L2-normalize."""
    if dim <= 0:
        raise ValueError("dim must be positive")
    vector = [0.0] * dim
    for token, frequency in Counter(embedding_tokenize(text)).items():
        weight = 1.0 + math.log(frequency)
        encoded = token.encode("utf-8")
        for projection in range(3):
            digest = hashlib.blake2b(
                encoded,
                digest_size=16,
                person=f"omp-qr-{projection}".encode("ascii"),
            ).digest()
            index = int.from_bytes(digest[:8], "big") % dim
            sign = 1.0 if digest[8] & 1 else -1.0
            vector[index] += sign * weight
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return vector
    return [value / norm for value in vector]


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    """Cosine similarity with explicit dimension and zero-vector handling."""
    if len(left) != len(right):
        raise ValueError(f"embedding dimension mismatch: {len(left)} != {len(right)}")
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (left_norm * right_norm)))
