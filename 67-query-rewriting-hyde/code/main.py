"""Demo and CLI comparing query-rewriting strategies on one fixture."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from typing import Any

from queryrewrite.corpus import CASES, DOCUMENTS, MOCK_OUTPUTS
from queryrewrite.evaluation import (
    CaseEvaluation,
    case_winners,
    evaluate_case,
    summarize,
)
from queryrewrite.llm import LLM, MockLLM
from queryrewrite.pipeline import retrieve_with_rewriter
from queryrewrite.provider import OpenAICompatibleLLM
from queryrewrite.retriever import build_retriever
from queryrewrite.rewriters import (
    DecomposeRewriter,
    HyDERewriter,
    IdentityRewriter,
    MultiQueryRewriter,
    Rewriter,
)

LIMIT = 5
HYDE_BM25_WEIGHT = 0.5
MULTI_QUERY_COUNT = 3


def _strategies(llm: LLM) -> list[tuple[Rewriter, float | None]]:
    return [
        (IdentityRewriter(), None),
        (HyDERewriter(llm), HYDE_BM25_WEIGHT),
        (MultiQueryRewriter(llm, count=MULTI_QUERY_COUNT), None),
        (DecomposeRewriter(llm), None),
    ]


def _summary_rows(
    evaluations: list[CaseEvaluation],
    cases: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for summary in summarize(evaluations):
        strategy_rows = [
            strategy
            for case in cases
            for strategy in case["strategies"]
            if strategy["strategy"] == summary.strategy
        ]
        retrieval_calls = (
            sum(row["retrieval_calls"] for row in strategy_rows) / len(strategy_rows)
            if strategy_rows
            else 0.0
        )
        row = asdict(summary)
        row["llm_calls"] = 0 if summary.strategy == "none" else 1
        row["retrieval_calls"] = retrieval_calls
        rows.append(row)
    return rows


def run_demo(llm: LLM, *, limit: int = LIMIT) -> dict[str, Any]:
    """Run every strategy on every labeled case and return a JSON-ready payload."""
    if limit < 1:
        raise ValueError("limit must be at least 1")
    retriever = build_retriever(DOCUMENTS)
    evaluations: list[CaseEvaluation] = []
    cases_payload: list[dict[str, Any]] = []
    for case in CASES:
        case_evaluations: list[CaseEvaluation] = []
        strategy_payload: list[dict[str, Any]] = []
        for rewriter, hyde_bm25_weight in _strategies(llm):
            run = retrieve_with_rewriter(
                rewriter,
                retriever,
                case.query,
                limit=limit,
                bm25_weight=hyde_bm25_weight,
            )
            evaluation = evaluate_case(
                case, rewriter.name, run.ranking, k=limit
            )
            evaluations.append(evaluation)
            case_evaluations.append(evaluation)
            strategy_payload.append(
                {
                    "strategy": rewriter.name,
                    "rewrite_queries": list(run.rewrite.queries),
                    "hypothetical": run.rewrite.hypothetical,
                    "dropped": list(run.rewrite.dropped),
                    "ranking": list(run.ranking),
                    "best_rank": evaluation.best_rank,
                    "complete_rank": evaluation.complete_rank,
                    "recall": evaluation.recall,
                    "mrr": evaluation.mrr,
                    "llm_calls": 0 if rewriter.name == "none" else 1,
                    "retrieval_calls": len(run.rewrite.queries),
                }
            )
        winners = case_winners(case_evaluations)[case.case_id]
        cases_payload.append(
            {
                "case_id": case.case_id,
                "query": case.query,
                "gold": list(case.gold),
                "winner": list(winners),
                "strategies": strategy_payload,
            }
        )
    return {
        "corpus_size": len(DOCUMENTS),
        "limit": limit,
        "cases": cases_payload,
        "summary": _summary_rows(evaluations, cases_payload),
    }


def _rank_text(value: object) -> str:
    return "-" if value is None else str(value)


def _top_one(row: dict[str, Any], gold: set[str]) -> str:
    ranking = row["ranking"]
    if not ranking:
        return "-"
    doc_id = str(ranking[0])
    return doc_id + ("*" if doc_id in gold else "")


def print_demo(payload: dict[str, Any]) -> None:
    """Render the payload as compact per-case tables and an aggregate summary."""
    print("Query rewriting on a 14-document fixture (top-5)")
    print("Strategies: none, hyde, multi-query, decompose; * marks a gold document")
    for case in payload["cases"]:
        gold = set(case["gold"])
        print()
        print(f"[{case['case_id']}] {case['query']}")
        print(f"  gold: {', '.join(case['gold'])}")
        print(
            f"  {'strategy':<12} {'rewrites':>8} {'best':>5} {'complete':>8} "
            f"{'recall':>6} {'MRR':>5}  top-1"
        )
        for row in case["strategies"]:
            print(
                f"  {row['strategy']:<12} {len(row['rewrite_queries']):>8} "
                f"{_rank_text(row['best_rank']):>5} "
                f"{_rank_text(row['complete_rank']):>8} "
                f"{row['recall']:>6.2f} {row['mrr']:>5.3f}  "
                f"{_top_one(row, gold)}"
            )
            hypothetical = row["hypothetical"]
            if hypothetical is not None:
                text = str(hypothetical)
                if len(text) > 80:
                    text = text[:77] + "..."
                print(f"      hypothetical: {text}")
        print(f"  winner: {', '.join(case['winner'])}")
    print()
    print("Summary (mean over cases; retr = mean retrieval calls)")
    print(
        f"  {'strategy':<12} {'recall':>6} {'MRR':>6} {'top1':>6} "
        f"{'complete':>8} {'LLM':>4} {'retr':>5}"
    )
    for row in payload["summary"]:
        print(
            f"  {row['strategy']:<12} {row['recall']:>6.2f} {row['mrr']:>6.3f} "
            f"{row['top1']:>6.2f} {row['complete_rate']:>8.2f} "
            f"{row['llm_calls']:>4} {row['retrieval_calls']:>5.1f}"
        )


def build_llm(kind: str) -> LLM:
    if kind == "mock":
        return MockLLM(MOCK_OUTPUTS)
    if kind == "provider":
        return OpenAICompatibleLLM.from_env()
    raise ValueError(f"unknown LLM kind: {kind!r}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json", action="store_true", help="emit the complete demo payload as JSON"
    )
    parser.add_argument(
        "--llm",
        choices=("mock", "provider"),
        default="mock",
        help="mock (offline) or an OpenAI-compatible chat endpoint",
    )
    parser.add_argument(
        "--limit", type=int, default=LIMIT, help="retrieval depth and top-k"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.limit < 1:
        print("error: limit must be at least 1", file=sys.stderr)
        return 2
    try:
        llm = build_llm(args.llm)
        payload = run_demo(llm, limit=args.limit)
    except (RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print_demo(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
