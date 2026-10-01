"""Public API for the chunking-strategy comparison."""

from .corpus import Corpus, Document, Query, all_corpora, markdown_corpus, mixed_corpus, prose_corpus
from .diagnostics import (
    ChunkStats,
    Diagnostics,
    FailureReport,
    analyze,
    chunk_stats,
    failure_report,
)
from .embedding import DEFAULT_DIM, Embedder, cosine, mock_embed, tokenize
from .evaluation import Strategy, chunk_document, eval_recall, evaluate_corpus
from .index import DenseIndex
from .provider import OpenAICompatibleEmbedder
from .strategies import (
    DEFAULT_SEPARATORS,
    fixed_window,
    recursive_split,
    semantic_chunks,
    sentence_chunks,
    split_sentences,
    structural_markdown,
)
from .types import Chunk, Hit

__all__ = [
    "DEFAULT_DIM",
    "DEFAULT_SEPARATORS",
    "Chunk",
    "ChunkStats",
    "Corpus",
    "DenseIndex",
    "Diagnostics",
    "Document",
    "Embedder",
    "FailureReport",
    "Hit",
    "OpenAICompatibleEmbedder",
    "Query",
    "Strategy",
    "all_corpora",
    "analyze",
    "chunk_document",
    "chunk_stats",
    "cosine",
    "eval_recall",
    "evaluate_corpus",
    "failure_report",
    "fixed_window",
    "markdown_corpus",
    "mixed_corpus",
    "mock_embed",
    "prose_corpus",
    "recursive_split",
    "semantic_chunks",
    "sentence_chunks",
    "split_sentences",
    "structural_markdown",
    "tokenize",
]
