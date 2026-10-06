"""Deterministic bi-encoder retrieval over the authored fixture."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Protocol

import numpy as np
import numpy.typing as npt

from .types import Candidate, Document

FloatArray = npt.NDArray[np.float64]

DEFAULT_DIM = 96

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

_IDENT_RE = re.compile(r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*")
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def _embedding_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _IDENT_RE.findall(text):
        spaced = _CAMEL_BOUNDARY.sub(" ", match)
        tokens.extend(
            part.lower()
            for part in re.split(r"[^A-Za-z0-9]+", spaced)
            if part
        )
    return [token for token in tokens if token not in STOPWORDS]


def mock_embed(text: str, dim: int = DEFAULT_DIM) -> FloatArray:
    """Sum three signed hash projections per token and L2-normalize."""
    if dim <= 0:
        raise ValueError("dim must be positive")
    vector = np.zeros(dim, dtype=np.float64)
    for token, frequency in Counter(_embedding_tokens(text)).items():
        weight = 1.0 + math.log(frequency)
        encoded = token.encode("utf-8")
        for projection in range(3):
            digest = hashlib.blake2b(
                encoded,
                digest_size=16,
                person=f"omp-rerank-{projection}".encode("ascii"),
            ).digest()
            index = int.from_bytes(digest[:8], "big") % dim
            sign = 1.0 if digest[8] & 1 else -1.0
            vector[index] += sign * weight
    norm = float(np.sqrt(np.dot(vector, vector)))
    if norm == 0.0:
        return vector
    return vector / norm


class Retriever(Protocol):
    """A first-stage retriever suitable for the two-stage pipeline."""

    def search(self, query: str, limit: int = 10) -> list[Candidate]:
        ...


class DenseRetriever:
    """Exhaustive cosine search with deterministic doc-id tie-breaking."""

    def __init__(
        self, documents: Sequence[Document], *, dim: int = DEFAULT_DIM
    ) -> None:
        if not documents:
            raise ValueError("at least one document is required")
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self._doc_ids: list[str] = []
        self._texts: list[str] = []
        self._vectors: list[FloatArray] = []
        seen: set[str] = set()
        for document in documents:
            if document.doc_id in seen:
                raise ValueError(f"duplicate document id: {document.doc_id!r}")
            seen.add(document.doc_id)
            vector = mock_embed(document.dense_text(), dim=dim)
            self._doc_ids.append(document.doc_id)
            self._texts.append(document.text())
            self._vectors.append(vector)

    def __len__(self) -> int:
        return len(self._doc_ids)

    def search(self, query: str, limit: int = 10) -> list[Candidate]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        query_vector = mock_embed(query, dim=self.dim)
        scored: list[Candidate] = []
        for doc_id, text, vector in zip(
            self._doc_ids, self._texts, self._vectors, strict=True
        ):
            score = float(np.dot(query_vector, vector))
            scored.append(Candidate(doc_id=doc_id, text=text, retrieval_score=score))
        scored.sort(key=lambda candidate: (-candidate.retrieval_score, candidate.doc_id))
        return scored[:limit]
