"""Run every chunking strategy against the fixture corpora."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from functools import partial
from typing import Any

from chunking import (
    DEFAULT_DIM,
    DEFAULT_SEPARATORS,
    Chunk,
    Diagnostics,
    Embedder,
    Strategy,
    analyze,
    chunk_document,
    evaluate_corpus,
    fixed_window,
    mock_embed,
    recursive_split,
    semantic_chunks,
    sentence_chunks,
    structural_markdown,
)
from chunking.corpus import all_corpora
from chunking.diagnostics import FailureReport, chunk_stats, merge_reports
from chunking.provider import OpenAICompatibleEmbedder

FIXED_SIZE = 500
FIXED_OVERLAP = 100
SENTENCE_TARGET = 500
RECURSIVE_TARGET = 800
SEMANTIC_MAX_CHARS = 800
STRUCTURAL_TARGET = 800
DEFAULT_KS = (1, 3, 5)
DEFAULT_SEMANTIC_THRESHOLD = 0.12


@dataclass(frozen=True, slots=True)
class StrategyResult:
    recall: dict[int, float]
    diagnostics: Diagnostics


@dataclass(frozen=True, slots=True)
class RunResult:
    corpora: dict[str, dict[str, StrategyResult]]
    aggregate_recall: dict[str, dict[int, float]]
    aggregate_diagnostics: dict[str, Diagnostics]
    query_counts: dict[str, int]


def _strategies(threshold: float) -> tuple[tuple[str, Strategy], ...]:
    """Build the fixed-parameter strategy table in display order."""
    return (
        ("fixed_window", partial(fixed_window, size=FIXED_SIZE, overlap=FIXED_OVERLAP)),
        ("sentence", partial(sentence_chunks, target=SENTENCE_TARGET)),
        (
            "recursive_split",
            partial(
                recursive_split,
                separators=DEFAULT_SEPARATORS,
                target=RECURSIVE_TARGET,
            ),
        ),
        (
            "semantic",
            partial(
                semantic_chunks,
                similarity_threshold=threshold,
                max_chars=SEMANTIC_MAX_CHARS,
            ),
        ),
        ("structural_markdown", partial(structural_markdown, target=STRUCTURAL_TARGET)),
    )


def _run(
    embedder: Embedder, threshold: float, ks: tuple[int, ...]
) -> RunResult:
    strategies = _strategies(threshold)
    corpora = all_corpora()
    results: dict[str, dict[str, StrategyResult]] = {}
    query_counts: dict[str, int] = {}
    total_queries = sum(len(corpus.queries) for corpus in corpora)
    aggregate_recall: dict[str, dict[int, float]] = {
        name: {k: 0.0 for k in ks} for name, _ in strategies
    }
    aggregate_chunks: dict[str, list[Chunk]] = {name: [] for name, _ in strategies}
    aggregate_failures: dict[str, list[FailureReport]] = {
        name: [] for name, _ in strategies
    }

    for corpus in corpora:
        query_counts[corpus.name] = len(corpus.queries)
        corpus_results: dict[str, StrategyResult] = {}
        for name, strategy in strategies:
            recall = evaluate_corpus(corpus, strategy, ks, embed=embedder)
            chunks_by_doc = {
                document.doc_id: chunk_document(strategy, document)
                for document in corpus.documents
            }
            diagnostics = analyze(corpus, chunks_by_doc)
            corpus_results[name] = StrategyResult(
                recall=recall, diagnostics=diagnostics
            )
            for k in ks:
                aggregate_recall[name][k] += (
                    recall[k] * len(corpus.queries) / total_queries
                )
            aggregate_chunks[name].extend(
                chunk
                for chunks in chunks_by_doc.values()
                for chunk in chunks
            )
            aggregate_failures[name].append(diagnostics.failures)
        results[corpus.name] = corpus_results

    aggregate_diagnostics = {
        name: Diagnostics(
            stats=chunk_stats(aggregate_chunks[name]),
            failures=merge_reports(aggregate_failures[name]),
        )
        for name, _ in strategies
    }
    return RunResult(
        corpora=results,
        aggregate_recall=aggregate_recall,
        aggregate_diagnostics=aggregate_diagnostics,
        query_counts=query_counts,
    )


def _parse_ks(value: str) -> tuple[int, ...]:
    try:
        parsed = tuple(int(part) for part in value.split(",") if part.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError("ks must be comma-separated integers") from error
    if not parsed or any(k < 1 for k in parsed):
        raise argparse.ArgumentTypeError("ks must contain positive integers")
    return parsed


def _print_table(
    title: str,
    results: dict[str, StrategyResult],
    ks: tuple[int, ...],
) -> None:
    recall_headers = "".join(f"{'R@' + str(k):>8}" for k in ks)
    print(title)
    print(
        f"{'strategy':<20}{recall_headers}"
        f"{'chunks':>8}{'mean':>8}{'max':>8}"
        f"{'frag_start':>12}{'frag_end':>10}{'mid_token':>11}{'header_only':>12}"
    )
    for name, result in results.items():
        recalls = "".join(f"{result.recall[k]:>8.2f}" for k in ks)
        stats = result.diagnostics.stats
        failures = result.diagnostics.failures
        print(
            f"{name:<20}{recalls}"
            f"{stats.count:>8}{stats.mean_chars:>8.0f}{stats.max_chars:>8}"
            f"{failures.fragment_starts:>12}{failures.fragment_ends:>10}"
            f"{failures.mid_token_cuts:>11}{failures.header_only:>12}"
        )
    print()


def _json_payload(
    result: RunResult,
    *,
    embedder_name: str,
    threshold: float,
    ks: tuple[int, ...],
) -> dict[str, Any]:
    corpora: dict[str, Any] = {}
    for corpus_name, strategies in result.corpora.items():
        corpora[corpus_name] = {
            "queries": result.query_counts[corpus_name],
            "strategies": {
                strategy_name: {
                    "recall": {
                        str(k): round(value, 4)
                        for k, value in strategy_result.recall.items()
                    },
                    "stats": asdict(strategy_result.diagnostics.stats),
                    "failures": asdict(strategy_result.diagnostics.failures),
                }
                for strategy_name, strategy_result in strategies.items()
            },
        }
    return {
        "config": {
            "embedder": embedder_name,
            "dim": DEFAULT_DIM if embedder_name == "hash" else None,
            "ks": list(ks),
            "semantic_threshold": threshold,
            "parameters": {
                "fixed_window": {"size": FIXED_SIZE, "overlap": FIXED_OVERLAP},
                "sentence": {"target": SENTENCE_TARGET},
                "recursive_split": {"target": RECURSIVE_TARGET},
                "semantic": {"max_chars": SEMANTIC_MAX_CHARS},
                "structural_markdown": {"target": STRUCTURAL_TARGET},
            },
        },
        "corpora": corpora,
        "aggregate": {
            "recall": {
                name: {str(k): round(value, 4) for k, value in recalls.items()}
                for name, recalls in result.aggregate_recall.items()
            },
            "diagnostics": {
                name: {
                    "stats": asdict(diagnostics.stats),
                    "failures": asdict(diagnostics.failures),
                }
                for name, diagnostics in result.aggregate_diagnostics.items()
            },
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare five chunking strategies with recall@k"
    )
    parser.add_argument("--embedder", choices=("hash", "openai"), default="hash")
    parser.add_argument(
        "--semantic-threshold",
        type=float,
        default=DEFAULT_SEMANTIC_THRESHOLD,
        help="cosine threshold for semantic clustering (hash default: 0.12)",
    )
    parser.add_argument("--ks", type=_parse_ks, default=DEFAULT_KS)
    parser.add_argument("--json", action="store_true", help="emit machine-readable results")
    args = parser.parse_args(argv)

    if args.embedder == "openai":
        try:
            embedder: Embedder = OpenAICompatibleEmbedder.from_env()
        except RuntimeError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
    else:
        embedder = mock_embed

    result = _run(embedder, args.semantic_threshold, args.ks)
    if args.json:
        print(
            json.dumps(
                _json_payload(
                    result,
                    embedder_name=args.embedder,
                    threshold=args.semantic_threshold,
                    ks=args.ks,
                ),
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    print(
        f"embedder={args.embedder} semantic_threshold={args.semantic_threshold} "
        f"ks={','.join(str(k) for k in args.ks)}"
    )
    for corpus in all_corpora():
        _print_table(
            f"=== {corpus.name} "
            f"({len(corpus.documents)} docs, {len(corpus.queries)} queries) ===",
            result.corpora[corpus.name],
            args.ks,
        )
    aggregate_results = {
        name: StrategyResult(
            recall=recalls,
            diagnostics=result.aggregate_diagnostics[name],
        )
        for name, recalls in result.aggregate_recall.items()
    }
    _print_table("=== aggregate (query-weighted) ===", aggregate_results, args.ks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
