"""Demo and tuning CLI for the hybrid retriever."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from typing import Any

from hybrid import (
    DEFAULT_DIM,
    BM25Index,
    DenseIndex,
    Embedder,
    HybridHit,
    HybridRetriever,
    mock_embed,
    rrf,
    score_fuse,
)
from hybrid.corpus import DEMO_QUERIES, DOCUMENTS, LABELED_QUERIES
from hybrid.evaluation import Evaluation, LabeledQuery, evaluate
from hybrid.provider import OpenAICompatibleEmbedder
from hybrid.types import ScoredDoc

K1 = 1.5
B = 0.75
RRF_K = 60
BM25_WEIGHT = 1.0
DENSE_WEIGHT = 1.0
DEPTH = 10
LIMIT = 5
RRF_K_VALUES = (10, 30, 60, 100, 200)
WEIGHT_GRID = (
    (1.0, 1.0),
    (1.2, 1.0),
    (1.0, 1.2),
    (2.0, 1.0),
    (1.0, 2.0),
)
ALPHAS = (0.25, 0.5, 0.75)


def build_indexes(
    embedder: Embedder, *, k1: float = K1, b: float = B
) -> tuple[BM25Index, DenseIndex]:
    bm25 = BM25Index(k1=k1, b=b)
    dense = DenseIndex(embedder)
    for document in DOCUMENTS:
        bm25.add(document.doc_id, document.fields())
        dense.add(document.doc_id, document.dense_text())
    return bm25, dense


def build_retriever(
    bm25: BM25Index,
    dense: DenseIndex,
    *,
    rrf_k: int = RRF_K,
    bm25_weight: float = BM25_WEIGHT,
    dense_weight: float = DENSE_WEIGHT,
) -> HybridRetriever:
    return HybridRetriever(
        bm25,
        dense,
        rrf_k=rrf_k,
        bm25_weight=bm25_weight,
        dense_weight=dense_weight,
        depth=DEPTH,
    )


def _eval_index(index: BM25Index | DenseIndex, queries: Sequence[LabeledQuery]) -> Evaluation:
    return evaluate(
        queries,
        lambda query: [hit.doc_id for hit in index.search(query, limit=LIMIT)],
        k=LIMIT,
    )


def _eval_hybrid(
    retriever: HybridRetriever, queries: Sequence[LabeledQuery]
) -> Evaluation:
    return evaluate(
        queries,
        lambda query: [hit.doc_id for hit in retriever.search(query, limit=LIMIT)],
        k=LIMIT,
    )


def _eval_score_fusion(
    bm25: BM25Index,
    dense: DenseIndex,
    queries: Sequence[LabeledQuery],
    alpha: float = 0.5,
) -> Evaluation:
    def retrieve(query: str) -> list[str]:
        bm25_hits = bm25.search(query, limit=DEPTH)
        dense_hits = dense.search(query, limit=DEPTH)
        fused = score_fuse([bm25_hits, dense_hits], weights=[alpha, 1.0 - alpha])
        return [hit.doc_id for hit in fused[:LIMIT]]

    return evaluate(queries, retrieve, k=LIMIT)


def _evaluation_dict(evaluation: Evaluation) -> dict[str, Any]:
    return {
        "overall": asdict(evaluation.overall),
        "by_category": {
            category: asdict(metrics)
            for category, metrics in evaluation.by_category.items()
        },
    }


def _hit_dict(hit: ScoredDoc) -> dict[str, Any]:
    return {"doc_id": hit.doc_id, "score": hit.score}


def _fused_dict(hit: HybridHit) -> dict[str, Any]:
    return asdict(hit)


def build_payload(
    bm25: BM25Index,
    dense: DenseIndex,
    retriever: HybridRetriever,
    *,
    params: dict[str, Any],
) -> dict[str, Any]:
    demo: list[dict[str, Any]] = []
    for labeled in DEMO_QUERIES:
        bm25_hits = bm25.search(labeled.query, limit=LIMIT)
        dense_hits = dense.search(labeled.query, limit=LIMIT)
        fused_hits = retriever.search(labeled.query, limit=LIMIT)
        demo.append(
            {
                "query": labeled.query,
                "category": labeled.category,
                "gold": labeled.gold_doc_id,
                "bm25": [_hit_dict(hit) for hit in bm25_hits],
                "dense": [_hit_dict(hit) for hit in dense_hits],
                "fused": [_fused_dict(hit) for hit in fused_hits],
            }
        )
    return {
        "corpus": {
            "documents": len(DOCUMENTS),
            "field_weights": dict(bm25.field_weights),
        },
        "params": params,
        "demo": demo,
        "evaluation": {
            "bm25": _evaluation_dict(_eval_index(bm25, LABELED_QUERIES)),
            "dense": _evaluation_dict(_eval_index(dense, LABELED_QUERIES)),
            "hybrid": _evaluation_dict(_eval_hybrid(retriever, LABELED_QUERIES)),
            "score_fusion": _evaluation_dict(
                _eval_score_fusion(bm25, dense, LABELED_QUERIES)
            ),
        },
    }


def _row(evaluation: Evaluation) -> dict[str, float]:
    return {
        "top1": evaluation.overall.top1,
        "mrr": evaluation.overall.mrr,
        "ndcg": evaluation.overall.ndcg,
    }


def _rankings(
    bm25: BM25Index, dense: DenseIndex, queries: Sequence[LabeledQuery]
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    bm25_rankings = {
        labeled.query: [hit.doc_id for hit in bm25.search(labeled.query, limit=DEPTH)]
        for labeled in queries
    }
    dense_rankings = {
        labeled.query: [hit.doc_id for hit in dense.search(labeled.query, limit=DEPTH)]
        for labeled in queries
    }
    return bm25_rankings, dense_rankings


def build_sweep_payload(
    bm25: BM25Index, dense: DenseIndex, queries: Sequence[LabeledQuery]
) -> dict[str, Any]:
    bm25_rankings, dense_rankings = _rankings(bm25, dense, queries)

    rrf_rows: list[dict[str, Any]] = []
    for k in RRF_K_VALUES:
        fused_by_query = {
            labeled.query: [
                hit.doc_id
                for hit in rrf(
                    [bm25_rankings[labeled.query], dense_rankings[labeled.query]],
                    k=k,
                )
            ]
            for labeled in queries
        }
        evaluation = evaluate(
            queries, lambda query: fused_by_query[query], k=LIMIT
        )
        rrf_rows.append({"k": k, **_row(evaluation)})

    weight_rows: list[dict[str, Any]] = []
    for bm25_weight, dense_weight in WEIGHT_GRID:
        weighted_by_query = {
            labeled.query: [
                hit.doc_id
                for hit in rrf(
                    [bm25_rankings[labeled.query], dense_rankings[labeled.query]],
                    k=RRF_K,
                    weights=[bm25_weight, dense_weight],
                )
            ]
            for labeled in queries
        }
        evaluation = evaluate(
            queries, lambda query: weighted_by_query[query], k=LIMIT
        )
        weight_rows.append(
            {
                "bm25_weight": bm25_weight,
                "dense_weight": dense_weight,
                **_row(evaluation),
            }
        )

    linear_rows: list[dict[str, Any]] = []
    for alpha in ALPHAS:
        linear_by_query: dict[str, list[str]] = {}
        for labeled in queries:
            bm25_hits = bm25.search(labeled.query, limit=DEPTH)
            dense_hits = dense.search(labeled.query, limit=DEPTH)
            fused = score_fuse(
                [bm25_hits, dense_hits], weights=[alpha, 1.0 - alpha]
            )
            linear_by_query[labeled.query] = [hit.doc_id for hit in fused[:LIMIT]]
        evaluation = evaluate(
            queries, lambda query: linear_by_query[query], k=LIMIT
        )
        linear_rows.append({"alpha": alpha, **_row(evaluation)})

    return {
        "rrf_k": rrf_rows,
        "weights": weight_rows,
        "linear_score": linear_rows,
    }


def _cell(doc_id: str | None, score: float | None, gold: str) -> str:
    if doc_id is None:
        return "-"
    marker = "*" if doc_id == gold else ""
    if score is None:
        return f"{doc_id}{marker}"
    return f"{doc_id}{marker} ({score:.3f})"


def _fused_cell(hit: HybridHit, gold: str) -> str:
    marker = "*" if hit.doc_id == gold else ""
    bm25_rank = "-" if hit.bm25_rank is None else str(hit.bm25_rank)
    dense_rank = "-" if hit.dense_rank is None else str(hit.dense_rank)
    return f"{hit.doc_id}{marker} (#{bm25_rank}/#{dense_rank})"


def print_demo(payload: dict[str, Any]) -> None:
    print(
        f"Corpus: {payload['corpus']['documents']} documents; "
        f"field weights {payload['corpus']['field_weights']}"
    )
    print(f"Params: {payload['params']}")
    for item in payload["demo"]:
        print()
        print(f"[{item['category']}] {item['query']}  (gold: {item['gold']})")
        print(f"  {'#':>2}  {'BM25':<38} {'Dense':<38} Fused (bm25/dense)")
        for index in range(LIMIT):
            bm25_hit = item["bm25"][index] if index < len(item["bm25"]) else None
            dense_hit = item["dense"][index] if index < len(item["dense"]) else None
            fused_hit = item["fused"][index] if index < len(item["fused"]) else None
            bm25_text = _cell(
                bm25_hit["doc_id"] if bm25_hit else None,
                bm25_hit["score"] if bm25_hit else None,
                item["gold"],
            )
            dense_text = _cell(
                dense_hit["doc_id"] if dense_hit else None,
                dense_hit["score"] if dense_hit else None,
                item["gold"],
            )
            fused_text = (
                _fused_cell(
                    HybridHit(**fused_hit),
                    item["gold"],
                )
                if fused_hit
                else "-"
            )
            print(
                f"  {index + 1:>2}  {bm25_text:<38} {dense_text:<38} {fused_text}"
            )
    print()
    print(f"{'Retriever':<14} {'Top-1':>7} {'MRR@5':>7} {'nDCG@5':>7}")
    for name, key in (
        ("BM25", "bm25"),
        ("Dense", "dense"),
        ("Hybrid", "hybrid"),
        ("Score fuse", "score_fusion"),
    ):
        overall = payload["evaluation"][key]["overall"]
        print(
            f"{name:<14} {overall['top1']:>7.3f} {overall['mrr']:>7.3f} "
            f"{overall['ndcg']:>7.3f}"
        )


def print_sweep(payload: dict[str, Any]) -> None:
    print("RRF k sweep (equal modality weights)")
    print(f"{'k':>4} {'Top-1':>7} {'MRR@5':>7} {'nDCG@5':>7}")
    for row in payload["rrf_k"]:
        print(
            f"{row['k']:>4} {row['top1']:>7.3f} {row['mrr']:>7.3f} "
            f"{row['ndcg']:>7.3f}"
        )
    print()
    print("RRF weight grid (k=60)")
    print(f"{'BM25':>5} {'Dense':>6} {'Top-1':>7} {'MRR@5':>7} {'nDCG@5':>7}")
    for row in payload["weights"]:
        print(
            f"{row['bm25_weight']:>5.2f} {row['dense_weight']:>6.2f} "
            f"{row['top1']:>7.3f} {row['mrr']:>7.3f} {row['ndcg']:>7.3f}"
        )
    print()
    print("Linear score fusion (min-max normalization)")
    print(f"{'alpha':>6} {'Top-1':>7} {'MRR@5':>7} {'nDCG@5':>7}")
    for row in payload["linear_score"]:
        print(
            f"{row['alpha']:>6.2f} {row['top1']:>7.3f} {row['mrr']:>7.3f} "
            f"{row['ndcg']:>7.3f}"
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit JSON")
    parser.add_argument("--sweep", action="store_true", help="print tuning tables")
    parser.add_argument("--rrf-k", type=int, default=RRF_K)
    parser.add_argument("--bm25-weight", type=float, default=BM25_WEIGHT)
    parser.add_argument("--dense-weight", type=float, default=DENSE_WEIGHT)
    parser.add_argument("--k1", type=float, default=K1)
    parser.add_argument("--b", type=float, default=B)
    parser.add_argument("--dim", type=int, default=DEFAULT_DIM)
    parser.add_argument(
        "--embedder",
        choices=("mock", "provider"),
        default="mock",
        help="mock is offline; provider calls an OpenAI-compatible endpoint",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.rrf_k < 1:
            raise ValueError("rrf-k must be at least 1")
        if args.dim <= 0:
            raise ValueError("dim must be positive")
        embedder: Embedder
        if args.embedder == "provider":
            embedder = OpenAICompatibleEmbedder.from_env()
        else:
            embedder = lambda text: mock_embed(text, dim=args.dim)
        bm25, dense = build_indexes(embedder, k1=args.k1, b=args.b)
        retriever = build_retriever(
            bm25,
            dense,
            rrf_k=args.rrf_k,
            bm25_weight=args.bm25_weight,
            dense_weight=args.dense_weight,
        )
        params = {
            "embedder": args.embedder,
            "dim": args.dim if args.embedder == "mock" else None,
            "k1": args.k1,
            "b": args.b,
            "rrf_k": args.rrf_k,
            "bm25_weight": args.bm25_weight,
            "dense_weight": args.dense_weight,
            "depth": DEPTH,
            "limit": LIMIT,
        }
        if args.sweep:
            payload = build_sweep_payload(bm25, dense, LABELED_QUERIES)
            if args.json:
                print(json.dumps(payload, indent=2))
            else:
                print_sweep(payload)
        else:
            payload = build_payload(bm25, dense, retriever, params=params)
            if args.json:
                print(json.dumps(payload, indent=2))
            else:
                print_demo(payload)
    except (ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
