"""Offline two-stage retrieval and cross-encoder reranking."""

from __future__ import annotations

from .corpus import (
    DEMO_QUERIES,
    DOCUMENT_BY_ID,
    DOCUMENTS,
    LABELED_QUERIES,
    TRAIN_QUERIES,
    TRAIN_TRIPLES,
)
from .evaluation import (
    CATEGORIES,
    Evaluation,
    LabeledQuery,
    Metrics,
    QueryResult,
    evaluate,
)
from .model import CrossEncoder, ForwardCache, ModelConfig
from .pipeline import CrossEncoderScorer, Reranker, ScoreCache, Scorer
from .provider import TeiReranker
from .retrieval import DEFAULT_DIM, DenseRetriever, Retriever, mock_embed
from .tokenization import (
    CLS_ID,
    PAD_ID,
    SEP_ID,
    PackedPair,
    content_tokens,
    split_parts,
    token_id,
    tokenize_pair,
)
from .training import DEFAULT_LR, group_triples, train_tiny
from .types import (
    Candidate,
    Document,
    PipelineResult,
    RerankHit,
    TrainingTriple,
)

__all__ = [
    "CATEGORIES",
    "CLS_ID",
    "Candidate",
    "CrossEncoder",
    "CrossEncoderScorer",
    "DEFAULT_DIM",
    "DEFAULT_LR",
    "DEMO_QUERIES",
    "DOCUMENT_BY_ID",
    "DOCUMENTS",
    "DenseRetriever",
    "Document",
    "Evaluation",
    "ForwardCache",
    "LABELED_QUERIES",
    "LabeledQuery",
    "Metrics",
    "ModelConfig",
    "PAD_ID",
    "PackedPair",
    "PipelineResult",
    "QueryResult",
    "RerankHit",
    "Reranker",
    "Retriever",
    "SEP_ID",
    "ScoreCache",
    "Scorer",
    "TRAIN_QUERIES",
    "TRAIN_TRIPLES",
    "TeiReranker",
    "TrainingTriple",
    "content_tokens",
    "evaluate",
    "group_triples",
    "mock_embed",
    "split_parts",
    "token_id",
    "tokenize_pair",
    "train_tiny",
]
