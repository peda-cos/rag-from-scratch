"""Demo and tuning CLI for the two-stage reranker."""

from __future__ import annotations

import argparse
import json
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any

from rerank import (
    DEFAULT_LR,
    DEMO_QUERIES,
    DOCUMENTS,
    LABELED_QUERIES,
    TRAIN_QUERIES,
    TRAIN_TRIPLES,
    CrossEncoder,
    CrossEncoderScorer,
    DenseRetriever,
    Evaluation,
    Metrics,
    Reranker,
    ScoreCache,
    Scorer,
    TeiReranker,
    evaluate,
    train_tiny,
)

DEFAULT_TOP_N = 20
DEFAULT_TOP_K = 5
DEFAULT_EPOCHS = 1
SWEEP_N = (5, 8, 10, 12, 15, 20, 22)


def _metrics_dict(metrics: Metrics) -> dict[str, float]:
    return asdict(metrics)


def _evaluation_dict(evaluation: Evaluation) -> dict[str, Any]:
    return {
        "k": evaluation.k,
        "overall": _metrics_dict(evaluation.overall),
        "by_category": {
            category: _metrics_dict(metrics)
            for category, metrics in evaluation.by_category.items()
        },
    }


def _evaluate_rankings(
    rankings: Mapping[str, Sequence[str]], k: int
) -> Evaluation:
    return evaluate(
        LABELED_QUERIES,
        lambda query: rankings[query],
        k=k,
    )


def _build_local(epochs: int) -> tuple[DenseRetriever, CrossEncoder]:
    retriever = DenseRetriever(DOCUMENTS)
    model = train_tiny(TRAIN_TRIPLES, epochs=epochs, lr=DEFAULT_LR)
    return retriever, model


def _model_config(model: CrossEncoder) -> dict[str, Any]:
    return {
        "vocab_size": model.config.vocab_size,
        "max_length": model.config.max_length,
        "d_model": model.config.d_model,
        "n_heads": model.config.n_heads,
        "d_ff": model.config.d_ff,
        "seed": model.config.seed,
        "parameters": model.parameter_count(),
    }


def _milliseconds(seconds: float) -> float:
    return seconds * 1000.0


def _run_demo(
    retriever: DenseRetriever,
    reranker: Reranker,
    *,
    top_n: int,
    top_k: int,
) -> dict[str, Any]:
    demo: list[dict[str, Any]] = []
    stage1_rankings: dict[str, list[str]] = {}
    stage2_rankings: dict[str, list[str]] = {}
    stage1_recall_at_n = 0

    results = {
        labeled.query: reranker.pipeline(labeled.query, retriever, top_n, top_k)
        for labeled in LABELED_QUERIES
    }
    for labeled in LABELED_QUERIES:
        result = results[labeled.query]
        stage1_ids = [candidate.doc_id for candidate in result.retrieved]
        stage1_rankings[labeled.query] = stage1_ids
        stage2_rankings[labeled.query] = [hit.doc_id for hit in result.ranked]
        if labeled.gold_doc_id in stage1_ids:
            stage1_recall_at_n += 1

    for labeled in DEMO_QUERIES:
        result = results[labeled.query]
        stage1_ids = stage1_rankings[labeled.query]
        stage2_ids = stage2_rankings[labeled.query]
        demo.append(
            {
                "query": labeled.query,
                "category": labeled.category,
                "gold": labeled.gold_doc_id,
                "gold_retrieval_rank": (
                    stage1_ids.index(labeled.gold_doc_id) + 1
                    if labeled.gold_doc_id in stage1_ids
                    else None
                ),
                "gold_rerank_rank": (
                    stage2_ids.index(labeled.gold_doc_id) + 1
                    if labeled.gold_doc_id in stage2_ids
                    else None
                ),
                "retrieved": [
                    {
                        "rank": rank,
                        "doc_id": candidate.doc_id,
                        "score": candidate.retrieval_score,
                    }
                    for rank, candidate in enumerate(result.retrieved, start=1)
                ],
                "reranked": [
                    {
                        "rank": rank,
                        "doc_id": hit.doc_id,
                        "score": hit.score,
                        "retrieval_rank": hit.retrieval_rank,
                    }
                    for rank, hit in enumerate(result.ranked, start=1)
                ],
                "retrieve_ms": _milliseconds(result.retrieve_seconds),
                "rerank_ms": _milliseconds(result.rerank_seconds),
                "scored_pairs": result.scored_pairs,
                "cache_hits": result.cache_hits,
                "cache_misses": result.cache_misses,
            }
        )

    stage1 = _evaluate_rankings(stage1_rankings, top_k)
    stage2 = _evaluate_rankings(stage2_rankings, top_k)
    return {
        "config": {"top_n": top_n, "top_k": top_k},
        "demo": demo,
        "stage1_recall_at_n": stage1_recall_at_n / len(LABELED_QUERIES),
        "stage1": _evaluation_dict(stage1),
        "reranked": _evaluation_dict(stage2),
    }


def _run_sweep(
    retriever: DenseRetriever,
    scorer: Scorer,
    *,
    top_k: int,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for n in SWEEP_N:
        reranker = Reranker(scorer)
        stage1_rankings: dict[str, list[str]] = {}
        stage2_rankings: dict[str, list[str]] = {}
        retrieve_times: list[float] = []
        rerank_times: list[float] = []
        scored_pairs: list[int] = []
        candidates: list[int] = []
        stage1_recall_at_n = 0

        for labeled in LABELED_QUERIES:
            result = reranker.pipeline(labeled.query, retriever, n, top_k)
            stage1_ids = [candidate.doc_id for candidate in result.retrieved]
            stage1_rankings[labeled.query] = stage1_ids
            stage2_rankings[labeled.query] = [hit.doc_id for hit in result.ranked]
            if labeled.gold_doc_id in stage1_ids:
                stage1_recall_at_n += 1
            retrieve_times.append(result.retrieve_seconds)
            rerank_times.append(result.rerank_seconds)
            scored_pairs.append(result.scored_pairs)
            candidates.append(len(result.retrieved))

        stage1 = _evaluate_rankings(stage1_rankings, top_k)
        stage2 = _evaluate_rankings(stage2_rankings, top_k)
        rows.append(
            {
                "n": n,
                "stage1_recall_at_n": stage1_recall_at_n / len(LABELED_QUERIES),
                "stage1": _evaluation_dict(stage1),
                "reranked": _evaluation_dict(stage2),
                "retrieve_ms_median": _milliseconds(
                    statistics.median(retrieve_times)
                ),
                "rerank_ms_median": _milliseconds(statistics.median(rerank_times)),
                "retrieve_ms_mean": _milliseconds(statistics.mean(retrieve_times)),
                "rerank_ms_mean": _milliseconds(statistics.mean(rerank_times)),
                "mean_candidates": statistics.mean(candidates),
                "mean_scored_pairs": statistics.mean(scored_pairs),
            }
        )

    return {
        "config": {"top_k": top_k, "sweep_n": list(SWEEP_N)},
        "rows": rows,
    }


def _format_metrics(metrics: dict[str, float]) -> str:
    return (
        f"{metrics['top1']:.3f}  {metrics['recall']:.3f}  "
        f"{metrics['mrr']:.3f}  {metrics['ndcg']:.3f}"
    )


def _print_demo(payload: dict[str, Any]) -> None:
    config = payload["config"]
    print("== Cross-encoder reranker demo ==")
    print(
        f"Corpus: {len(DOCUMENTS)} documents | "
        f"train: {len(TRAIN_QUERIES)} queries / {len(TRAIN_TRIPLES)} pairs | "
        f"eval: {len(LABELED_QUERIES)} held-out queries"
    )
    print(
        f"Config: top_n={config['top_n']} top_k={config['top_k']} | "
        f"stage-1 recall@N={payload['stage1_recall_at_n']:.3f}"
    )
    for item in payload["demo"]:
        print()
        print(f"Query: {item['query']}  [{item['category']}]")
        print(f"Gold:  {item['gold']}")
        print("  stage 1 top-N                         stage 2 top-K")
        retrieved = item["retrieved"][: config["top_k"]]
        reranked = item["reranked"]
        for index in range(max(len(retrieved), len(reranked))):
            left = ""
            if index < len(retrieved):
                hit = retrieved[index]
                left = f"{hit['rank']:>2}. {hit['doc_id']:<22} {hit['score']: .3f}"
            right = ""
            if index < len(reranked):
                hit = reranked[index]
                right = (
                    f"{hit['rank']:>2}. {hit['doc_id']:<22} "
                    f"{hit['score']: .3f} (stage-1 #{hit['retrieval_rank']})"
                )
            print(f"  {left:<42} {right}")
        print(
            f"  gold rank: stage 1 #{item['gold_retrieval_rank']} -> "
            f"stage 2 #{item['gold_rerank_rank']} | "
            f"retrieve {item['retrieve_ms']:.3f} ms | "
            f"rerank {item['rerank_ms']:.3f} ms | "
            f"{item['scored_pairs']} pairs scored"
        )

    print()
    print("== Metrics ==")
    print("System                         Top-1  Recall@K  MRR@K  nDCG@K")
    print(f"bi-encoder @K                 {_format_metrics(payload['stage1']['overall'])}")
    print(f"cross-encoder rerank @K       {_format_metrics(payload['reranked']['overall'])}")
    print(
        "Stage-1 ceiling: "
        f"recall@{config['top_n']} = {payload['stage1_recall_at_n']:.3f}"
    )


def _print_sweep(payload: dict[str, Any]) -> None:
    print("== Candidate-budget sweep (cold cache) ==")
    print(
        "N   stage1 R@N  stage1 T1@K  rerank T1  rerank R@K  MRR@K  nDCG@K  "
        "ret ms  rerank ms  pairs"
    )
    for row in payload["rows"]:
        stage1 = row["stage1"]["overall"]
        reranked = row["reranked"]["overall"]
        print(
            f"{row['n']:>2}  {row['stage1_recall_at_n']:>10.3f}  "
            f"{stage1['top1']:>10.3f}  {reranked['top1']:>9.3f}  "
            f"{reranked['recall']:>9.3f}  {reranked['mrr']:>6.3f}  "
            f"{reranked['ndcg']:>6.3f}  {row['retrieve_ms_median']:>6.3f}  "
            f"{row['rerank_ms_median']:>9.3f}  {row['mean_scored_pairs']:>5.1f}"
        )


def _make_payload(
    *,
    provider: str,
    top_n: int,
    top_k: int,
    epochs: int,
    sweep: bool,
) -> dict[str, Any]:
    model: CrossEncoder | None = None
    if provider == "tei":
        retriever = DenseRetriever(DOCUMENTS)
        scorer: Scorer = TeiReranker.from_env()
    else:
        retriever, model = _build_local(epochs)
        scorer = CrossEncoderScorer(model)

    config: dict[str, Any] = {
        "provider": provider,
        "top_n": top_n,
        "top_k": top_k,
        "epochs": epochs if provider == "local" else 0,
        "lr": DEFAULT_LR if provider == "local" else None,
        "batched_rerank": True,
    }
    if model is not None:
        config["model"] = _model_config(model)
    corpus = {
        "documents": len(DOCUMENTS),
        "train_queries": len(TRAIN_QUERIES),
        "train_pairs": len(TRAIN_TRIPLES),
        "eval_queries": len(LABELED_QUERIES),
    }
    payload: dict[str, Any] = {
        "config": config,
        "corpus": corpus,
    }
    if sweep:
        payload["sweep"] = _run_sweep(
            retriever,
            scorer,
            top_k=top_k,
        )
    else:
        reranker = Reranker(scorer, cache=ScoreCache())
        payload["demo"] = _run_demo(
            retriever,
            reranker,
            top_n=top_n,
            top_k=top_k,
        )
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Two-stage bi-encoder retrieval and cross-encoder reranking."
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="sweep the stage-2 candidate budget N",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit machine-readable JSON instead of tables",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=DEFAULT_TOP_N,
        help=f"first-stage candidates (default {DEFAULT_TOP_N})",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"stage-2 results to return (default {DEFAULT_TOP_K})",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help=f"training passes (default {DEFAULT_EPOCHS})",
    )
    parser.add_argument(
        "--provider",
        choices=("local", "tei"),
        default="local",
        help="local from-scratch model or a TEI /rerank endpoint",
    )
    args = parser.parse_args(argv)
    if args.top_n < 1 or args.top_k < 1:
        parser.error("--top-n and --top-k must be at least 1")
    if args.top_k > args.top_n:
        parser.error("--top-k must not exceed --top-n")
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    payload = _make_payload(
        provider=args.provider,
        top_n=args.top_n,
        top_k=args.top_k,
        epochs=args.epochs,
        sweep=args.sweep,
    )
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    elif args.sweep:
        _print_sweep(payload["sweep"])
    else:
        _print_demo(payload["demo"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
