"""Self-terminating end-to-end RAG demo with a staged eval and threshold gate."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from pipeline.chunking import Chunker
from pipeline.data import (
    QrelsFile,
    build_chunks,
    load_corpus,
    load_qrels,
    load_training,
    validate_qrels,
)
from pipeline.generate import CitationGenerator
from pipeline.metrics import EvaluationReport, evaluate
from pipeline.pipeline import Generator, Pipeline
from pipeline.provider import OpenAICompatibleGenerator
from pipeline.rerank import (
    N_FEATURES,
    CrossEncoder,
    CrossEncoderReranker,
    CrossEncoderScorer,
    FeatureExtractor,
    IdentityReranker,
    build_feature_groups,
)
from pipeline.rewrite import HeuristicRewriter, IdentityRewriter, MockLLM
from pipeline.text import REFUSAL
from pipeline.types import Candidate, Document, Qrel, RankedChunk, TrainingGroup

# Pinned after the first full run; see README "Measured results". Deterministic
# fixture metrics, so these thresholds are regression gates, not benchmarks.
THRESHOLDS: dict[str, float] = {
    "precision@4": 0.375,
    "recall@4": 1.0,
    "mrr": 0.75,
    "ndcg@4": 0.816,
    "faithfulness": 1.0,
    "answer_relevance": 0.772,
}
REFUSE_THRESHOLD = 0.60
TRAINING_EPOCHS = 200
TOP_N = 8
TOP_K = 4
TRACE_QIDS = ("q1", "q2", "q3")
OFF_TOPIC_QUERY = "what is the airspeed velocity of an unladen swallow"


@dataclass(frozen=True, slots=True)
class DemoConfig:
    name: str
    use_dense: bool
    use_rewriter: bool
    use_reranker: bool


@dataclass(frozen=True, slots=True)
class Trace:
    qid: str
    question: str
    strategy: str
    queries: tuple[str, ...]
    candidates: tuple[Candidate, ...]
    ranked: tuple[RankedChunk, ...]
    answer: str
    latency_ms: dict[str, float]


@dataclass(frozen=True, slots=True)
class DemoReport:
    chunker_lock: dict[str, object]
    document_count: int
    chunk_count: int
    training: dict[str, object]
    traces: tuple[Trace, ...]
    evaluations: dict[str, EvaluationReport]
    thresholds: dict[str, float]
    off_topic_answer: str
    strict_wins: int
    failures: tuple[str, ...]

    @property
    def status(self) -> str:
        return "pass" if not self.failures else "fail"

    def to_json(self) -> dict[str, Any]:
        metrics: dict[str, Any] = {}
        for name, report in self.evaluations.items():
            metrics[name] = {
                "aggregate": report.metrics.as_dict(report.k),
                "queries": [
                    {
                        "qid": row.qid,
                        "question": row.question,
                        "gold_anchors": list(row.gold_anchors),
                        "retrieved_anchors": list(row.retrieved_anchors),
                        "answer": row.answer,
                        "precision": row.precision,
                        "recall": row.recall,
                        "reciprocal_rank": row.reciprocal_rank,
                        "ndcg": row.ndcg,
                        "faithfulness": row.faithfulness,
                        "answer_relevance": row.answer_relevance,
                        "first_gold_rank": row.first_gold_rank,
                    }
                    for row in report.queries
                ],
            }
        traces = [
            {
                "qid": trace.qid,
                "question": trace.question,
                "strategy": trace.strategy,
                "queries": list(trace.queries),
                "candidates": [
                    {
                        "rank": candidate.retrieval_rank,
                        "anchor": candidate.chunk.anchor,
                        "bm25_rank": candidate.bm25_rank,
                        "dense_rank": candidate.dense_rank,
                        "score": candidate.score,
                    }
                    for candidate in trace.candidates
                ],
                "ranked": [
                    {
                        "rank": index,
                        "anchor": hit.chunk.anchor,
                        "confidence": hit.confidence,
                        "raw_score": hit.raw_score,
                    }
                    for index, hit in enumerate(trace.ranked, start=1)
                ],
                "answer": trace.answer,
                "latency_ms_per_stage": trace.latency_ms,
            }
            for trace in self.traces
        ]
        full = self.evaluations["full"].metrics.as_dict(TOP_K)
        chunker = self.evaluations["chunker"].metrics.as_dict(TOP_K)
        dominance = {
            "strict_wins_over_chunker": self.strict_wins,
            "metrics": {
                key: {
                    "full": full[key],
                    "chunker": chunker[key],
                    "delta": full[key] - chunker[key],
                }
                for key in full
            },
        }
        return {
            "status": self.status,
            "chunker": self.chunker_lock,
            "corpus": {
                "documents": self.document_count,
                "chunks": self.chunk_count,
            },
            "training": self.training,
            "traces": traces,
            "metrics": metrics,
            "thresholds": self.thresholds,
            "dominance": dominance,
            "off_topic": {
                "question": OFF_TOPIC_QUERY,
                "answer": self.off_topic_answer,
                "refused": self.off_topic_answer == REFUSAL,
            },
            "failures": list(self.failures),
        }


CONFIGS = (
    DemoConfig("chunker", use_dense=False, use_rewriter=False, use_reranker=False),
    DemoConfig("hybrid", use_dense=True, use_rewriter=False, use_reranker=False),
    DemoConfig(
        "hybrid+rewrite", use_dense=True, use_rewriter=True, use_reranker=False
    ),
    DemoConfig("full", use_dense=True, use_rewriter=True, use_reranker=True),
)


def _data_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "data"


def _build_pipeline(
    config: DemoConfig,
    documents: Sequence[Document],
    chunker: Chunker,
    reranker: CrossEncoderReranker | IdentityReranker,
    generator: Generator,
) -> Pipeline:
    rewriter = (
        HeuristicRewriter(MockLLM()) if config.use_rewriter else IdentityRewriter()
    )
    return Pipeline.from_documents(
        documents,
        chunker=chunker,
        rewriter=rewriter,
        reranker=reranker,
        generator=generator,
        use_dense=config.use_dense,
        top_n=TOP_N,
        top_k=TOP_K,
    )


def _trace(
    full: Pipeline, qrels: Sequence[Qrel], qid: str
) -> Trace:
    qrel = next((item for item in qrels if item.qid == qid), None)
    if qrel is None:
        raise ValueError(f"unknown trace qid: {qid!r}")
    result = full.query(qrel.query)
    return Trace(
        qid=qid,
        question=qrel.query,
        strategy=result.rewrite.strategy,
        queries=result.rewrite.queries,
        candidates=result.candidates,
        ranked=result.ranked,
        answer=result.answer,
        latency_ms=result.latency_ms_per_stage,
    )


def _check_dominance(
    evaluations: Mapping[str, EvaluationReport],
) -> tuple[list[str], int]:
    failures: list[str] = []
    full = evaluations["full"].metrics.as_dict(TOP_K)
    for name in ("chunker", "hybrid", "hybrid+rewrite"):
        other = evaluations[name].metrics.as_dict(TOP_K)
        for metric, value in full.items():
            if value < other[metric] - 1e-9:
                failures.append(
                    f"full < {name} on {metric}: {value:.3f} < {other[metric]:.3f}"
                )
    chunker = evaluations["chunker"].metrics.as_dict(TOP_K)
    strict_wins = sum(
        1 for metric, value in full.items() if value > chunker[metric] + 1e-9
    )
    if strict_wins < 5:
        failures.append(
            f"full strictly beats chunker on only {strict_wins}/6 metrics; expected 5"
        )
    return failures, strict_wins


def run_demo(
    *,
    data_dir: Path | None = None,
    thresholds: Mapping[str, float] | None = None,
    generator: Generator | None = None,
) -> DemoReport:
    data = _data_dir() if data_dir is None else data_dir
    documents = load_corpus(data / "corpus.json")
    qrels_file: QrelsFile = load_qrels(data / "qrels.json")
    chunker = Chunker()
    chunks = build_chunks(documents, chunker)
    validate_qrels(
        qrels_file.queries, chunks, qrels_file.chunker_lock, chunker
    )
    training: tuple[TrainingGroup, ...] = load_training(
        data / "rerank_train.json", chunks, qrels_file.queries
    )

    extractor = FeatureExtractor(chunks)
    encoder = CrossEncoder(N_FEATURES, hidden=8, seed=69)
    feature_groups = build_feature_groups(training, extractor)
    loss_history = encoder.train(
        feature_groups, epochs=TRAINING_EPOCHS, lr=0.05, l2=1e-4
    )
    scorer = CrossEncoderScorer(encoder, extractor)
    active_generator = (
        CitationGenerator(REFUSE_THRESHOLD) if generator is None else generator
    )

    rerankers: dict[str, CrossEncoderReranker | IdentityReranker] = {
        config.name: (
            CrossEncoderReranker(scorer)
            if config.use_reranker
            else IdentityReranker()
        )
        for config in CONFIGS
    }
    pipelines: dict[str, Pipeline] = {
        config.name: _build_pipeline(
            config,
            documents,
            chunker,
            rerankers[config.name],
            active_generator,
        )
        for config in CONFIGS
    }
    evaluations = {
        name: evaluate(pipeline, qrels_file.queries, TOP_K)
        for name, pipeline in pipelines.items()
    }
    traces = tuple(
        _trace(pipelines["full"], qrels_file.queries, qid)
        for qid in TRACE_QIDS
    )
    off_topic = pipelines["full"].query(OFF_TOPIC_QUERY)

    active_thresholds = dict(THRESHOLDS)
    if thresholds is not None:
        active_thresholds.update(thresholds)
    full_metrics = evaluations["full"].metrics.as_dict(TOP_K)
    failures: list[str] = []
    for metric, threshold in active_thresholds.items():
        if metric not in full_metrics:
            raise ValueError(f"unknown threshold metric: {metric!r}")
        if full_metrics[metric] < threshold - 1e-9:
            failures.append(
                f"threshold {metric}: {full_metrics[metric]:.3f} < {threshold:.3f}"
            )
    dominance_failures, strict_wins = _check_dominance(evaluations)
    failures.extend(dominance_failures)
    if off_topic.answer != REFUSAL:
        failures.append(
            f"off-topic query did not refuse: {off_topic.answer!r}"
        )

    triples = sum(len(group.candidates) for group in training)
    training_info: dict[str, object] = {
        "groups": len(training),
        "triples": triples,
        "epochs": TRAINING_EPOCHS,
        "initial_loss": loss_history[0],
        "final_loss": loss_history[-1],
    }
    return DemoReport(
        chunker_lock=chunker.lock,
        document_count=len(documents),
        chunk_count=len(chunks),
        training=training_info,
        traces=traces,
        evaluations=evaluations,
        thresholds=active_thresholds,
        off_topic_answer=off_topic.answer,
        strict_wins=strict_wins,
        failures=tuple(failures),
    )


def _print_text(report: DemoReport) -> None:
    print("End-to-End RAG Demo")
    print(
        "Chunker: recursive target="
        f"{report.chunker_lock['target_chars']} chars "
        "(locked by data/qrels.json)"
    )
    print(
        f"Corpus: {report.document_count} documents -> "
        f"{report.chunk_count} chunks"
    )
    print(
        "Reranker: "
        f"{report.training['groups']} groups / "
        f"{report.training['triples']} triples, "
        f"{report.training['epochs']} epochs, loss "
        f"{float(cast(float, report.training['initial_loss'])):.4f} -> "
        f"{float(cast(float, report.training['final_loss'])):.4f}"
    )
    print(
        f"Qrels: {len(report.evaluations['full'].queries)} queries, "
        f"k={TOP_K}, candidate pool={TOP_N}"
    )
    print()
    for trace in report.traces:
        print(f"Query trace: {trace.qid} — {trace.question}")
        print(f"  Rewriter: {trace.strategy}")
        print("  Queries: " + " | ".join(trace.queries))
        print("  Candidates:")
        for candidate in trace.candidates[:5]:
            print(
                f"    #{candidate.retrieval_rank} {candidate.chunk.anchor} "
                f"bm25={candidate.bm25_rank} dense={candidate.dense_rank} "
                f"rrf={candidate.score:.4f}"
            )
        print("  Reranked:")
        for index, hit in enumerate(trace.ranked, start=1):
            print(
                f"    #{index} {hit.chunk.anchor} "
                f"confidence={hit.confidence:.3f} raw={hit.raw_score:.3f}"
            )
        print(f"  Answer: {trace.answer}")
        print(
            "  Latency ms: "
            + " ".join(
                f"{stage}={value:.2f}"
                for stage, value in trace.latency_ms.items()
            )
        )
        print()
    print("Evaluation (macro mean over four qrels)")
    print(
        f"{'Stage':<20} {'P@4':>6} {'R@4':>6} {'MRR':>6} "
        f"{'nDCG@4':>7} {'Faith':>6} {'AnswerRel':>9}"
    )
    for name, evaluation in report.evaluations.items():
        metrics = evaluation.metrics
        print(
            f"{name:<20} {metrics.precision:>6.3f} {metrics.recall:>6.3f} "
            f"{metrics.mrr:>6.3f} {metrics.ndcg:>7.3f} "
            f"{metrics.faithfulness:>6.3f} {metrics.answer_relevance:>9.3f}"
        )
    print()
    print(
        "Thresholds: "
        + ", ".join(
            f"{metric}>={value:.3f}"
            for metric, value in report.thresholds.items()
        )
    )
    print(
        f"Full strictly beats chunker on {report.strict_wins}/6 metrics "
        "(faithfulness ties at the extractive ceiling)."
    )
    print(f"Off-topic refusal: {'PASS' if report.off_topic_answer == REFUSAL else 'FAIL'}")
    for failure in report.failures:
        print(f"  FAIL: {failure}")
    print(f"Status: {report.status.upper()}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="End-to-end RAG demo")
    parser.add_argument(
        "--json", action="store_true", help="emit the report as JSON"
    )
    parser.add_argument(
        "--generator",
        choices=("mock", "provider"),
        default="mock",
        help="answer generator (provider requires OpenAI-compatible env vars)",
    )
    args = parser.parse_args(argv)

    generator: Generator | None = None
    if args.generator == "provider":
        try:
            generator = OpenAICompatibleGenerator.from_env(
                refuse_threshold=REFUSE_THRESHOLD
            )
        except RuntimeError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
    try:
        report = run_demo(generator=generator)
    except (ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report.to_json(), indent=2, sort_keys=True))
    else:
        _print_text(report)
    return 0 if report.status == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
