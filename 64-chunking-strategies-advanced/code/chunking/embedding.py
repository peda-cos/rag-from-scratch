"""Deterministic hash embeddings used to run the whole benchmark offline."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Callable, Sequence

DEFAULT_DIM = 512

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")

# Function words carry little topical signal and would otherwise dominate the
# hashed bag of words.
STOPWORDS = frozenset(
    """
    a an the and or but if then than that this these those of to in on for
    with without by as at from into over under is are was were be been being
    it its their our your we you they he she them his her not no can could
    should would may might will just very more most less least about across
    after before during out up down off again further once here there when
    where why how all any both each few other some such only own same so too
    also i
    """.split()
)

Embedder = Callable[[str], list[float]]


def tokenize(text: str) -> list[str]:
    """Lowercase, split on word-ish runs, and drop English function words."""
    return [token for token in TOKEN_RE.findall(text.lower()) if token not in STOPWORDS]


def mock_embed(text: str, dim: int = DEFAULT_DIM) -> list[float]:
    """Hash each token into three signed dimensions and L2-normalize.

    The result is a deterministic lexical proxy: related text shares tokens and
    therefore gets a positive cosine, but this is not a learned semantic model.
    """
    if dim <= 0:
        raise ValueError("dim must be positive")
    vector = [0.0] * dim
    counts = Counter(tokenize(text))
    for token, frequency in counts.items():
        weight = 1.0 + math.log(frequency)
        encoded = token.encode("utf-8")
        for projection in range(3):
            digest = hashlib.blake2b(
                encoded,
                digest_size=16,
                person=f"omp-emb-{projection}".encode("ascii"),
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
        raise ValueError(
            f"embedding dimension mismatch: {len(left)} != {len(right)}"
        )
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    score = dot / (left_norm * right_norm)
    return max(-1.0, min(1.0, score))
