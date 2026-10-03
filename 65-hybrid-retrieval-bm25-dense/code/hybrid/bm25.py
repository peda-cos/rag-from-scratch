"""Field-weighted Okapi BM25 built from a small in-process inverted index."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .tokenization import tokenize
from .types import ScoredDoc

DEFAULT_FIELD_WEIGHTS: Mapping[str, float] = MappingProxyType(
    {"symbol": 3.0, "title": 2.0, "body": 1.0}
)


@dataclass(slots=True)
class _IndexedDoc:
    doc_id: str
    length: float


def _validate_weights(weights: Mapping[str, float]) -> dict[str, float]:
    if not weights:
        raise ValueError("field_weights must contain at least one field")
    validated: dict[str, float] = {}
    for field, weight in weights.items():
        value = float(weight)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"field weight for {field!r} must be finite and positive")
        validated[field] = value
    return validated


class BM25Index:
    """Weighted-term-frequency BM25 with an inverted index.

    Field weights multiply term counts during indexing, so the scoring formula
    stays the plain single-field BM25 formula.
    """

    def __init__(
        self,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        field_weights: Mapping[str, float] | None = None,
    ) -> None:
        k1_value = float(k1)
        b_value = float(b)
        if not math.isfinite(k1_value) or k1_value < 0.0:
            raise ValueError("k1 must be finite and non-negative")
        if not math.isfinite(b_value) or not 0.0 <= b_value <= 1.0:
            raise ValueError("b must be finite and between 0 and 1")
        self.k1 = k1_value
        self.b = b_value
        self.field_weights = _validate_weights(
            DEFAULT_FIELD_WEIGHTS if field_weights is None else field_weights
        )
        self._docs: list[_IndexedDoc] = []
        self._doc_ids: set[str] = set()
        self._postings: dict[str, dict[int, float]] = {}
        self._total_length = 0.0

    def __len__(self) -> int:
        return len(self._docs)

    def add(self, doc_id: str, fields: Mapping[str, str]) -> None:
        if doc_id in self._doc_ids:
            raise ValueError(f"duplicate document id: {doc_id!r}")
        if not fields:
            raise ValueError("a document must contain at least one field")
        unknown = set(fields) - set(self.field_weights)
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"unknown field(s): {names}")

        weighted_tf: dict[str, float] = {}
        for field, text in fields.items():
            weight = self.field_weights[field]
            for token, count in Counter(tokenize(text)).items():
                weighted_tf[token] = weighted_tf.get(token, 0.0) + weight * count

        index = len(self._docs)
        length = sum(weighted_tf.values())
        self._docs.append(_IndexedDoc(doc_id=doc_id, length=length))
        self._doc_ids.add(doc_id)
        self._total_length += length
        for token, frequency in weighted_tf.items():
            self._postings.setdefault(token, {})[index] = frequency

    def search(self, query: str, limit: int = 10) -> list[ScoredDoc]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        query_counts = Counter(tokenize(query))
        doc_count = len(self._docs)
        if doc_count == 0 or not query_counts:
            return []

        avgdl = self._total_length / doc_count
        if avgdl == 0.0:
            return []

        candidates: set[int] = set()
        for term in query_counts:
            postings = self._postings.get(term)
            if postings is not None:
                candidates.update(postings)

        scored: list[ScoredDoc] = []
        for index in candidates:
            doc = self._docs[index]
            length_ratio = doc.length / avgdl
            score = 0.0
            for term, query_frequency in query_counts.items():
                postings = self._postings.get(term)
                if postings is None:
                    continue
                term_frequency = postings.get(index)
                if term_frequency is None:
                    continue
                document_frequency = len(postings)
                idf = math.log(
                    1.0
                    + (doc_count - document_frequency + 0.5)
                    / (document_frequency + 0.5)
                )
                denominator = term_frequency + self.k1 * (
                    1.0 - self.b + self.b * length_ratio
                )
                score += (
                    query_frequency
                    * idf
                    * term_frequency
                    * (self.k1 + 1.0)
                    / denominator
                )
            if score > 0.0:
                scored.append(ScoredDoc(doc_id=doc.doc_id, score=score))

        scored.sort(key=lambda hit: (-hit.score, hit.doc_id))
        return scored[:limit]
