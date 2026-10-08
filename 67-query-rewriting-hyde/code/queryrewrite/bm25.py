"""Field-weighted Okapi BM25 with a small in-process inverted index."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .text import tokenize
from .types import ScoredDoc

DEFAULT_FIELD_WEIGHTS: Mapping[str, float] = MappingProxyType(
    {"symbol": 3.0, "title": 2.0, "body": 1.0}
)


@dataclass(slots=True)
class _IndexedDoc:
    doc_id: str
    length: float


def _validate_field_weights(weights: Mapping[str, float]) -> dict[str, float]:
    if not weights:
        raise ValueError("field_weights must contain at least one field")
    validated: dict[str, float] = {}
    for field, weight in weights.items():
        value = float(weight)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("field weights must be finite and non-negative")
        validated[field] = value
    return validated


class BM25Index:
    """Weighted-term-frequency BM25; field weights are applied at index time."""

    def __init__(
        self,
        *,
        field_weights: Mapping[str, float] = DEFAULT_FIELD_WEIGHTS,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self._weights = _validate_field_weights(field_weights)
        k1_value = float(k1)
        b_value = float(b)
        if not math.isfinite(k1_value) or k1_value < 0.0:
            raise ValueError("k1 must be finite and non-negative")
        if not math.isfinite(b_value) or not 0.0 <= b_value <= 1.0:
            raise ValueError("b must be finite and between 0 and 1")
        self._k1 = k1_value
        self._b = b_value
        self._docs: list[_IndexedDoc] = []
        self._doc_ids: set[str] = set()
        self._postings: dict[str, dict[int, float]] = {}
        self._total_length = 0.0

    def __len__(self) -> int:
        return len(self._docs)

    def add(self, doc_id: str, fields: Mapping[str, str]) -> None:
        if doc_id in self._doc_ids:
            raise ValueError(f"duplicate document id: {doc_id!r}")
        weighted: dict[str, float] = {}
        for field, text in fields.items():
            weight = self._weights.get(field)
            if weight is None:
                continue
            for token in tokenize(text):
                weighted[token] = weighted.get(token, 0.0) + weight
        length = float(sum(weighted.values()))
        index = len(self._docs)
        self._docs.append(_IndexedDoc(doc_id=doc_id, length=length))
        self._doc_ids.add(doc_id)
        self._total_length += length
        for token, frequency in weighted.items():
            self._postings.setdefault(token, {})[index] = frequency

    def search(self, query: str, limit: int = 10) -> list[ScoredDoc]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if not self._docs:
            return []
        query_terms = Counter(tokenize(query))
        if not query_terms:
            return []
        total = len(self._docs)
        average_length = self._total_length / total
        scores: dict[int, float] = {}
        for token, query_frequency in query_terms.items():
            postings = self._postings.get(token)
            if not postings:
                continue
            document_frequency = len(postings)
            idf = math.log(
                1.0
                + (total - document_frequency + 0.5) / (document_frequency + 0.5)
            )
            for doc_index, term_frequency in postings.items():
                document = self._docs[doc_index]
                length_ratio = (
                    document.length / average_length if average_length > 0.0 else 0.0
                )
                denominator = term_frequency + self._k1 * (
                    1.0 - self._b + self._b * length_ratio
                )
                contribution = (
                    query_frequency
                    * idf
                    * (term_frequency * (self._k1 + 1.0) / denominator)
                )
                scores[doc_index] = scores.get(doc_index, 0.0) + contribution
        scored = [
            ScoredDoc(doc_id=self._docs[index].doc_id, score=score)
            for index, score in scores.items()
            if score > 0.0
        ]
        scored.sort(key=lambda hit: (-hit.score, hit.doc_id))
        return scored[:limit]
