"""Run a rewriter, retrieve for every rewritten query, and fuse with RRF."""

from __future__ import annotations

from .fusion import rrf
from .retriever import HybridRetriever
from .rewriters import Rewriter
from .types import RewriteRun


def retrieve_with_rewriter(
    rewriter: Rewriter,
    retriever: HybridRetriever,
    query: str,
    *,
    limit: int = 5,
    bm25_weight: float | None = None,
    dense_weight: float | None = None,
) -> RewriteRun:
    """Retrieve per rewritten query and merge the ranked lists with RRF."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("query must not be empty")
    if limit < 1:
        raise ValueError("limit must be at least 1")
    rewrite = rewriter.rewrite(cleaned)
    if not rewrite.queries:
        raise RuntimeError("rewriter returned no retrieval queries")
    per_query = tuple(
        tuple(
            retriever.search(
                retrieval_query,
                limit=limit,
                bm25_weight=bm25_weight,
                dense_weight=dense_weight,
            )
        )
        for retrieval_query in rewrite.queries
    )
    fused = rrf(
        [[hit.doc_id for hit in hits] for hits in per_query],
        k=retriever.rrf_k,
    )
    return RewriteRun(
        rewrite=rewrite,
        per_query=per_query,
        fused=tuple(fused[:limit]),
    )
