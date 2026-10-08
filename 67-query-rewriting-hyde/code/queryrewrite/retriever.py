"""Hybrid BM25 + dense retrieval with rank provenance."""

from __future__ import annotations

import math
from collections.abc import Sequence

from .bm25 import BM25Index
from .dense import DenseIndex
from .embedding import Embedder, hash_embed
from .fusion import rrf
from .types import Document, HybridHit


def _validated_weight(name: str, value: float) -> float:
    weight = float(value)
    if not math.isfinite(weight) or weight < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return weight


class HybridRetriever:
    """Run BM25 and dense retrieval, then fuse their ranks with weighted RRF."""

    def __init__(
        self,
        bm25: BM25Index,
        dense: DenseIndex,
        *,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
        depth: int = 10,
    ) -> None:
        if depth < 1:
            raise ValueError("depth must be at least 1")
        self.bm25 = bm25
        self.dense = dense
        self.rrf_k = rrf_k
        self.bm25_weight = _validated_weight("bm25_weight", bm25_weight)
        self.dense_weight = _validated_weight("dense_weight", dense_weight)
        self.depth = depth

    def search(
        self,
        query: str,
        limit: int = 5,
        *,
        bm25_weight: float | None = None,
        dense_weight: float | None = None,
    ) -> list[HybridHit]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        bm25_value = (
            self.bm25_weight
            if bm25_weight is None
            else _validated_weight("bm25_weight", bm25_weight)
        )
        dense_value = (
            self.dense_weight
            if dense_weight is None
            else _validated_weight("dense_weight", dense_weight)
        )
        bm25_hits = self.bm25.search(query, limit=self.depth)
        dense_hits = self.dense.search(query, limit=self.depth)
        fused = rrf(
            [[hit.doc_id for hit in bm25_hits], [hit.doc_id for hit in dense_hits]],
            k=self.rrf_k,
            weights=[bm25_value, dense_value],
        )
        bm25_map = {
            hit.doc_id: (rank, hit.score)
            for rank, hit in enumerate(bm25_hits, start=1)
        }
        dense_map = {
            hit.doc_id: (rank, hit.score)
            for rank, hit in enumerate(dense_hits, start=1)
        }
        results: list[HybridHit] = []
        for fused_hit in fused[:limit]:
            bm25_rank, bm25_score = bm25_map.get(fused_hit.doc_id, (None, None))
            dense_rank, dense_score = dense_map.get(fused_hit.doc_id, (None, None))
            results.append(
                HybridHit(
                    doc_id=fused_hit.doc_id,
                    score=fused_hit.score,
                    bm25_rank=bm25_rank,
                    dense_rank=dense_rank,
                    bm25_score=bm25_score,
                    dense_score=dense_score,
                )
            )
        return results


def build_retriever(
    documents: Sequence[Document],
    *,
    embed: Embedder = hash_embed,
    rrf_k: int = 60,
    bm25_weight: float = 1.0,
    dense_weight: float = 1.0,
    depth: int = 10,
    k1: float = 1.5,
    b: float = 0.75,
) -> HybridRetriever:
    """Index documents into both arms and return a fused retriever."""
    bm25 = BM25Index(k1=k1, b=b)
    dense = DenseIndex(embed=embed)
    for document in documents:
        bm25.add(document.doc_id, document.fields())
        dense.add(document.doc_id, document.dense_text())
    return HybridRetriever(
        bm25,
        dense,
        rrf_k=rrf_k,
        bm25_weight=bm25_weight,
        dense_weight=dense_weight,
        depth=depth,
    )
