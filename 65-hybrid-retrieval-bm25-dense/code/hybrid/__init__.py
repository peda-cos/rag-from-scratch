"""Offline hybrid retrieval: field-weighted BM25, dense index, weighted RRF."""

from __future__ import annotations

from .bm25 import BM25Index
from .dense import DenseIndex
from .embedding import DEFAULT_DIM, Embedder, cosine, mock_embed
from .fusion import rrf, score_fuse
from .hybrid import HybridRetriever
from .tokenization import embedding_tokenize, tokenize
from .types import Document, FusionHit, HybridHit, ScoredDoc

__all__ = [
    "BM25Index",
    "DEFAULT_DIM",
    "DenseIndex",
    "Document",
    "Embedder",
    "FusionHit",
    "HybridHit",
    "HybridRetriever",
    "ScoredDoc",
    "cosine",
    "embedding_tokenize",
    "mock_embed",
    "rrf",
    "score_fuse",
    "tokenize",
]
