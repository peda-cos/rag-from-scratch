"""Claim extraction, both answer metrics, and judge calibration."""

from __future__ import annotations

import math

import pytest

from rageval.claims import answer_relevance, extract_claims, faithfulness
from rageval.judge import MockJudge


class ScriptedJudge:
    def supports(self, claim: str, context: str) -> bool:
        return claim == "supported"

    def addresses(self, question: str, answer: str) -> bool:
        return answer == "relevant"


def test_extract_claims_splits_sentences_and_newlines() -> None:
    claims = extract_claims("First claim. Second claim!\nThird claim?")
    assert claims == ("First claim.", "Second claim!", "Third claim?")
    assert extract_claims("   ") == ()


def test_faithfulness_is_supported_fraction() -> None:
    judge = ScriptedJudge()
    assert faithfulness(("supported", "unsupported"), ("ctx",), judge) == 0.5
    assert faithfulness((), ("ctx",), judge) == 0.0


def test_answer_relevance_maps_verdict_and_blank_answer() -> None:
    judge = ScriptedJudge()
    assert answer_relevance("question", "relevant", judge) == 1.0
    assert answer_relevance("question", "off-topic", judge) == 0.0
    assert answer_relevance("question", "   ", judge) == 0.0


def test_mock_judge_supports_grounded_claim_and_rejects_wrong_number() -> None:
    judge = MockJudge()
    context = "A signed link expires after 900 seconds."
    assert judge.supports("A signed link expires after 900 seconds.", context)
    assert not judge.supports("A signed link expires after 600 seconds.", context)


def test_mock_judge_addresses_correct_topic_only() -> None:
    judge = MockJudge()
    answer = "Concurrent part uploads (MAX_PART_CONCURRENCY) limit parts to four."
    assert judge.addresses("MAX_PART_CONCURRENCY", answer)
    assert not judge.addresses(
        "MAX_PART_CONCURRENCY", "Encryption uses AES-256 by default."
    )


def test_answer_axes_can_diverge() -> None:
    judge = MockJudge()
    question = "MAX_PART_CONCURRENCY"
    context = "MAX_PART_CONCURRENCY is four."
    on_topic_ungrounded = "MAX_PART_CONCURRENCY is 99."
    assert answer_relevance(question, on_topic_ungrounded, judge) == 1.0
    assert (
        faithfulness(
            extract_claims(on_topic_ungrounded), (context,), judge
        )
        == 0.0
    )

    grounded_off_topic = "Encryption uses AES-256."
    assert answer_relevance(question, grounded_off_topic, judge) == 0.0
    assert (
        faithfulness(
            extract_claims(grounded_off_topic), (grounded_off_topic,), judge
        )
        == 1.0
    )


def test_mock_judge_validation_and_blank_inputs() -> None:
    with pytest.raises(ValueError):
        MockJudge(support_threshold=0.0)
    with pytest.raises(ValueError):
        MockJudge(relevance_threshold=1.1)
    with pytest.raises(ValueError):
        MockJudge(support_threshold=math.nan)
    judge = MockJudge()
    assert not judge.supports("", "context")
    assert not judge.addresses("", "answer")
