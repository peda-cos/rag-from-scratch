"""Demo and CLI for the six-metric RAG evaluation harness."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from rageval.claims import answer_relevance, extract_claims, faithfulness
from rageval.corpus import DOCUMENTS
from rageval.evaluation import PipelineReport, evaluate_pipeline
from rageval.judge import Judge, MockJudge
from rageval.metrics import (
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from rageval.pipelines import RagPipeline
from rageval.provider import OpenAICompatibleJudge
from rageval.qrels import Qrel, load_qrels, validate_qrels_against_corpus
from rageval.retrieval import (
    ChunkRetriever,
    HybridRetriever,
    LexicalReranker,
    RerankRetriever,
)

__all__ = [
    "answer_relevance",
    "evaluate_pipeline",
    "extract_claims",
    "faithfulness",
    "main",
    "mean_reciprocal_rank",
    "MockJudge",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
]

DEFAULT_QRELS = Path(__file__).resolve().parents[1] / "data" / "qrels.json"
CHUNK_SIZE = 24
HYBRID_POOL = 10
RRF_K = 60
CANDIDATE_POOL = 8
VARIANTS = ("chunker", "hybrid", "hybrid+rerank")


def build_pipelines(k: int = 5) -> dict[str, RagPipeline]:
    """Build the three retrieval variants over the authored corpus."""
    hybrid_retriever = HybridRetriever(
        DOCUMENTS, pool=HYBRID_POOL, rrf_k=RRF_K
    )
    reranker = LexicalReranker(DOCUMENTS)
    rerank_retriever = RerankRetriever(
        hybrid_retriever, reranker, candidate_pool=CANDIDATE_POOL
    )
    return {
        "chunker": RagPipeline(
            ChunkRetriever(DOCUMENTS, size=CHUNK_SIZE), k=k
        ),
        "hybrid": RagPipeline(hybrid_retriever, k=k),
        "hybrid+rerank": RagPipeline(rerank_retriever, k=k),
    }


def evaluate_variants(
    pipelines: dict[str, RagPipeline],
    qrels: Sequence[Qrel],
    k: int,
    judge: Judge,
) -> dict[str, PipelineReport]:
    return {
        name: evaluate_pipeline(pipelines[name], qrels, ks=(k,), judge=judge)
        for name in VARIANTS
    }


def _query_payload(report: PipelineReport, k: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for query in report.queries:
        rows.append(
            {
                "qid": query.qrel.qid,
                "query": query.qrel.query,
                "gold_doc_ids": list(query.qrel.gold_doc_ids),
                "retrieved": list(query.retrieved),
                "answer": query.answer,
                "claims": list(query.claims),
                "supported": list(query.supported),
                "faithfulness": query.faithfulness,
                "answer_relevance": query.answer_relevance,
                "precision": query.precision[k],
                "recall": query.recall[k],
                "ndcg": query.ndcg[k],
                "reciprocal_rank": query.reciprocal_rank,
            }
        )
    return rows


def build_payload(
    reports: dict[str, PipelineReport], *, k: int, judge_name: str
) -> dict[str, Any]:
    variants: list[dict[str, Any]] = []
    for name in VARIANTS:
        report = reports[name]
        metrics = report.metrics[k]
        variants.append(
            {
                "name": name,
                "metrics": {
                    "precision": metrics.precision,
                    "recall": metrics.recall,
                    "mrr": metrics.mrr,
                    "ndcg": metrics.ndcg,
                    "faithfulness": report.faithfulness,
                    "answer_relevance": report.answer_relevance,
                },
                "diagnosis": asdict(report.diagnosis),
                "queries": _query_payload(report, k),
            }
        )
    return {
        "k": k,
        "corpus_size": len(DOCUMENTS),
        "qrels_count": len(reports[VARIANTS[0]].queries),
        "chunk_size": CHUNK_SIZE,
        "rrf_k": RRF_K,
        "candidate_pool": CANDIDATE_POOL,
        "judge": judge_name,
        "variants": variants,
    }


def print_demo(payload: dict[str, Any]) -> None:
    k = payload["k"]
    print(
        f"RAG evaluation: {payload['qrels_count']} labeled queries, "
        f"{payload['corpus_size']} documents, k={k}"
    )
    print(
        f"{'variant':<16}{'P@' + str(k):>8}{'R@' + str(k):>8}"
        f"{'MRR@' + str(k):>8}{'nDCG@' + str(k):>9}{'Faith':>8}{'Rel':>8}"
    )
    for variant in payload["variants"]:
        metrics = variant["metrics"]
        print(
            f"{variant['name']:<16}"
            f"{metrics['precision']:>8.3f}{metrics['recall']:>8.3f}"
            f"{metrics['mrr']:>8.3f}{metrics['ndcg']:>9.3f}"
            f"{metrics['faithfulness']:>8.3f}"
            f"{metrics['answer_relevance']:>8.3f}"
        )
    print("Diagnosis (queries affected):")
    for variant in payload["variants"]:
        diagnosis = variant["diagnosis"]
        counts = [
            f"{axis}={diagnosis[axis]}"
            for axis in ("retrieval", "ranking", "grounding", "relevance")
            if diagnosis[axis]
        ]
        detail = ", ".join(counts) if counts else "no failures"
        print(f"  {variant['name']:<16} {diagnosis['primary']}: {detail}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--qrels", type=Path, default=None)
    parser.add_argument(
        "--judge", choices=("mock", "provider"), default="mock"
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.k < 1:
        print("error: k must be at least 1", file=sys.stderr)
        return 2
    qrels_path: Path = DEFAULT_QRELS if args.qrels is None else args.qrels
    try:
        qrels = load_qrels(qrels_path)
        validate_qrels_against_corpus(qrels, DOCUMENTS)
        judge: Judge
        judge = (
            MockJudge()
            if args.judge == "mock"
            else OpenAICompatibleJudge.from_env()
        )
        pipelines = build_pipelines(k=args.k)
        reports = evaluate_variants(pipelines, qrels, args.k, judge)
        payload = build_payload(reports, k=args.k, judge_name=args.judge)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print_demo(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
