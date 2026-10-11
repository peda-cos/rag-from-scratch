"""Extractive generation and the three pipeline variants."""

from __future__ import annotations

import pytest

from rageval.claims import extract_claims
from rageval.judge import MockJudge
from rageval.pipelines import RagPipeline, extractive_answer
from rageval.qrels import Qrel


def test_extractive_answer_uses_title_and_answer_sentence() -> None:
    context = (
        "Abort threshold. An upload is cancelled automatically after three "
        "failed parts. Extra detail."
    )
    answer = extractive_answer("three failed parts", (context,))
    assert answer.startswith("Abort threshold.")
    assert "three failed parts" in answer


def test_extractive_answer_empty_contexts() -> None:
    assert extractive_answer("question", ()) == ""
    assert extractive_answer("question", ("   ",)) == ""


def test_pipeline_k_validation() -> None:
    with pytest.raises(ValueError):
        RagPipeline(object(), k=0)  # type: ignore[arg-type]


def test_variants_return_aligned_unique_results(
    pipelines: dict[str, RagPipeline], qrels: tuple[Qrel, ...]
) -> None:
    for pipeline in pipelines.values():
        for qrel in qrels:
            output = pipeline(qrel.query)
            assert len(output.retrieved) == len(output.contexts)
            assert len(set(output.retrieved)) == len(output.retrieved)
            assert all(context for context in output.contexts)


def test_every_non_empty_answer_is_grounded_in_its_retrieved_contexts(
    pipelines: dict[str, RagPipeline], qrels: tuple[Qrel, ...]
) -> None:
    judge = MockJudge()
    for pipeline in pipelines.values():
        for qrel in qrels:
            output = pipeline(qrel.query)
            if not output.answer:
                continue
            context = "\n\n".join(output.contexts)
            for claim in extract_claims(output.answer):
                assert judge.supports(claim, context), (qrel.qid, claim)


def test_chunker_has_no_answer_for_symbol_query(
    pipelines: dict[str, RagPipeline],
) -> None:
    assert pipelines["chunker"]("MAX_PART_CONCURRENCY").answer == ""
