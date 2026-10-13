"""End-to-end RAG pipeline package."""

from .chunking import Chunker
from .generate import CitationGenerator
from .metrics import evaluate
from .pipeline import Pipeline
from .rerank import CrossEncoder, CrossEncoderReranker, CrossEncoderScorer, FeatureExtractor
from .retrieval import Bm25Retriever, HybridIndex, HybridRetriever
from .rewrite import HeuristicRewriter, IdentityRewriter, MockLLM
from .types import Chunk, Document, Qrel, RankedChunk, Result

__all__ = [
    "Bm25Retriever",
    "Chunk",
    "Chunker",
    "CitationGenerator",
    "CrossEncoder",
    "CrossEncoderReranker",
    "CrossEncoderScorer",
    "Document",
    "FeatureExtractor",
    "HeuristicRewriter",
    "HybridIndex",
    "HybridRetriever",
    "IdentityRewriter",
    "MockLLM",
    "Pipeline",
    "Qrel",
    "RankedChunk",
    "Result",
    "evaluate",
]
