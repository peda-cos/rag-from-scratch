"""Public surface for the query-rewriting module."""

from __future__ import annotations

from .llm import LLM, MockEntry, MockLLM
from .pipeline import retrieve_with_rewriter
from .retriever import HybridRetriever, build_retriever
from .rewriters import (
    DecomposeRewriter,
    HyDERewriter,
    IdentityRewriter,
    MultiQueryRewriter,
    Rewriter,
)
from .types import (
    Document,
    FusionHit,
    HybridHit,
    RewriteResult,
    RewriteRun,
    ScoredDoc,
)

__all__ = [
    "LLM",
    "MockEntry",
    "MockLLM",
    "Document",
    "FusionHit",
    "HybridHit",
    "RewriteResult",
    "RewriteRun",
    "ScoredDoc",
    "HybridRetriever",
    "build_retriever",
    "Rewriter",
    "IdentityRewriter",
    "HyDERewriter",
    "MultiQueryRewriter",
    "DecomposeRewriter",
    "retrieve_with_rewriter",
]
