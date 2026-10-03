"""Rank-based and score-based fusion primitives."""

from __future__ import annotations

import math
from collections.abc import Sequence

from .types import FusionHit, ScoredDoc


def _weights_for(total: int, weights: Sequence[float] | None) -> list[float]:
    if weights is None:
        return [1.0] * total
    if len(weights) != total:
        raise ValueError(
            f"weights length {len(weights)} does not match {total} rankings"
        )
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
    """Weighted reciprocal rank fusion exactly as published, with dedupe."""
    if k < 1:
        raise ValueError("k must be at least 1")
    modality_weights = _weights_for(len(rankings), weights)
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
            scores[doc_id] = scores.get(doc_id, 0.0) + modality_weights[list_index] / (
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


def score_fuse(
    rankings: Sequence[Sequence[ScoredDoc]],
    weights: Sequence[float] | None = None,
) -> list[ScoredDoc]:
    """Min-max score interpolation baseline; not used by the hybrid retriever."""
    modality_weights = _weights_for(len(rankings), weights)
    scores: dict[str, float] = {}
    for list_index, ranking in enumerate(rankings):
        if not ranking:
            continue
        values = [hit.score for hit in ranking]
        low = min(values)
        high = max(values)
        span = high - low
        for hit in ranking:
            normalized = (hit.score - low) / span if span > 0.0 else 0.0
            scores[hit.doc_id] = scores.get(hit.doc_id, 0.0) + (
                modality_weights[list_index] * normalized
            )
    fused = [ScoredDoc(doc_id=doc_id, score=score) for doc_id, score in scores.items()]
    fused.sort(key=lambda hit: (-hit.score, hit.doc_id))
    return fused
