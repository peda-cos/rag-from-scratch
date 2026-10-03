"""Two-modality hybrid retriever with rank provenance."""

from __future__ import annotations

import math

from .bm25 import BM25Index
from .dense import DenseIndex
from .fusion import rrf
from .types import HybridHit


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
        for name, value in (
            ("bm25_weight", bm25_weight),
            ("dense_weight", dense_weight),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        self.bm25 = bm25
        self.dense = dense
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.depth = depth

    def search(self, query: str, limit: int = 5) -> list[HybridHit]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        bm25_hits = self.bm25.search(query, limit=self.depth)
        dense_hits = self.dense.search(query, limit=self.depth)
        fused = rrf(
            [[hit.doc_id for hit in bm25_hits], [hit.doc_id for hit in dense_hits]],
            k=self.rrf_k,
            weights=[self.bm25_weight, self.dense_weight],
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
            bm25_rank, bm25_score = bm25_map.get(
                fused_hit.doc_id, (None, None)
            )
            dense_rank, dense_score = dense_map.get(
                fused_hit.doc_id, (None, None)
            )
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
