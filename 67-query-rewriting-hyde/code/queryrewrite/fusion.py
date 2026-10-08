"""Reciprocal rank fusion with optional per-list weights."""

from __future__ import annotations

import math
from collections.abc import Sequence

from .types import FusionHit


def _weights_for(total: int, weights: Sequence[float] | None) -> list[float]:
    if weights is None:
        return [1.0] * total
    if len(weights) != total:
        raise ValueError(f"weights length {len(weights)} does not match {total} rankings")
    result: list[float] = []
    for weight in weights:
        value = float(weight)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("weights must be finite and non-negative")
        result.append(value)
    return result


def rrf(
    rankings: Sequence[Sequence[str]],
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[FusionHit]:
    """Weighted reciprocal rank fusion with within-list dedupe and stable ties."""
    if k < 1:
        raise ValueError("k must be at least 1")
    list_weights = _weights_for(len(rankings), weights)
    scores: dict[str, float] = {}
    ranks: dict[str, list[int | None]] = {}
    for list_index, ranking in enumerate(rankings):
        seen: set[str] = set()
        rank = 0
        for doc_id in ranking:
            if doc_id in seen:
                continue
            seen.add(doc_id)
            rank += 1
            scores[doc_id] = scores.get(doc_id, 0.0) + list_weights[list_index] / (
                k + rank
            )
            per_list = ranks.setdefault(doc_id, [None] * len(rankings))
            per_list[list_index] = rank
    fused = [
        FusionHit(doc_id=doc_id, score=score, ranks=tuple(ranks[doc_id]))
        for doc_id, score in scores.items()
    ]
    fused.sort(key=lambda hit: (-hit.score, hit.doc_id))
    return fused
