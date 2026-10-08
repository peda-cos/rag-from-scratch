"""HyDE caps, multi-query diversity, and decomposition over-split tests."""

from __future__ import annotations

import pytest

from queryrewrite.corpus import ATOMIC_QUERY, MOCK_OUTPUTS
from queryrewrite.llm import MockLLM
from queryrewrite.rewriters import (
    DecomposeRewriter,
    HyDERewriter,
    IdentityRewriter,
    MultiQueryRewriter,
)


class FixedLLM:
    def __init__(
        self,
        *,
        hypothetical: str = "A hypothetical passage.",
        paraphrases: tuple[str, ...] = (),
        subquestions: tuple[str, ...] = (),
    ) -> None:
        self.hypothetical = hypothetical
        self.paraphrase_list = paraphrases
        self.subquestion_list = subquestions

    def hypothetical_document(self, query: str) -> str:
        return self.hypothetical

    def paraphrases(self, query: str, count: int) -> list[str]:
        return list(self.paraphrase_list)[:count]

    def decompose(self, query: str) -> list[str]:
        return list(self.subquestion_list)


def test_identity_returns_original_query() -> None:
    result = IdentityRewriter().rewrite("  raw query  ")
    assert result.strategy == "none"
    assert result.queries == ("raw query",)
    assert result.hypothetical is None


def test_hyde_uses_capped_hypothetical_as_retrieval_query() -> None:
    model = FixedLLM(
        hypothetical="First sentence. Second sentence. Third sentence."
    )
    result = HyDERewriter(model, max_sentences=2, max_chars=280).rewrite("query")
    assert result.strategy == "hyde"
    assert result.queries == ("First sentence. Second sentence.",)
    assert result.hypothetical == result.queries[0]
    assert "Third" not in result.queries[0]


def test_hyde_character_cap() -> None:
    model = FixedLLM(hypothetical="word " * 100)
    result = HyDERewriter(model, max_sentences=1, max_chars=40).rewrite("query")
    assert len(result.queries[0]) <= 40


def test_hyde_empty_output_raises() -> None:
    with pytest.raises(RuntimeError):
        HyDERewriter(FixedLLM(hypothetical="   ")).rewrite("query")


def test_multi_query_drops_near_duplicates() -> None:
    model = FixedLLM(
        paraphrases=(
            "alpha beta gamma",
            "alpha beta gamma",
            "delta epsilon zeta",
        )
    )
    result = MultiQueryRewriter(model, count=3).rewrite("query")
    assert result.queries == ("alpha beta gamma", "delta epsilon zeta")
    assert result.dropped == ("alpha beta gamma",)


def test_multi_query_restatement_of_original_falls_back() -> None:
    query = "what does the retry budget do?"
    model = FixedLLM(paraphrases=(query, query, query))
    result = MultiQueryRewriter(model, count=3).rewrite(query)
    assert result.queries == (query,)
    assert len(result.dropped) == 3


def test_multi_query_empty_output_falls_back() -> None:
    result = MultiQueryRewriter(FixedLLM(), count=3).rewrite("query")
    assert result.queries == ("query",)


def test_decompose_caps_and_records_overflow() -> None:
    model = FixedLLM(
        subquestions=(
            "alpha beta",
            "gamma delta",
            "epsilon zeta",
            "eta theta",
        )
    )
    result = DecomposeRewriter(model, max_subquestions=2).rewrite("query")
    assert result.queries == ("alpha beta", "gamma delta")
    assert result.dropped == ("epsilon zeta", "eta theta")


def test_decompose_collapses_over_split() -> None:
    model = FixedLLM(
        subquestions=(
            "what is upload failure",
            "what is upload failure handling",
        )
    )
    result = DecomposeRewriter(model).rewrite("upload failure")
    assert result.queries == ("upload failure",)
    assert len(result.dropped) == 2


def test_decompose_atomic_passthrough() -> None:
    model = MockLLM(MOCK_OUTPUTS)
    result = DecomposeRewriter(model).rewrite(ATOMIC_QUERY)
    assert result.queries == (ATOMIC_QUERY,)
    assert result.dropped == ()


def test_rewriter_validation() -> None:
    model = FixedLLM()
    with pytest.raises(ValueError):
        HyDERewriter(model, max_sentences=0)
    with pytest.raises(ValueError):
        MultiQueryRewriter(model, count=0)
    with pytest.raises(ValueError):
        MultiQueryRewriter(model, duplicate_threshold=0.0)
    with pytest.raises(ValueError):
        DecomposeRewriter(model, max_subquestions=0)
    with pytest.raises(ValueError):
        DecomposeRewriter(model, over_split_threshold=1.5)
    with pytest.raises(ValueError):
        IdentityRewriter().rewrite("   ")
