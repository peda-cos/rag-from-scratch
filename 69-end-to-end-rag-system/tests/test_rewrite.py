from __future__ import annotations

import pytest

from pipeline.rewrite import (
    HeuristicRewriter,
    IdentityRewriter,
    MockLLM,
    weighted_queries,
)


def test_heuristic_strategy_selection() -> None:
    assert HeuristicRewriter.strategy_for("remote cache") == "hyde"
    assert (
        HeuristicRewriter.strategy_for(
            "why does an upload fail and how do I retry it"
        )
        == "decompose"
    )
    assert (
        HeuristicRewriter.strategy_for(
            "how long does garbage collection wait before deleting an object"
        )
        == "multi-query"
    )


def test_hyde_contains_query_tokens_and_sets_hypothetical() -> None:
    rewriter = HeuristicRewriter(MockLLM())
    result = rewriter.rewrite("remote cache")
    assert result.strategy == "hyde"
    assert result.hypothetical is not None
    assert result.queries == (result.hypothetical,)
    lowered = result.queries[0].lower()
    assert "remote" in lowered
    assert "cache" in lowered
    assert result.weights == (1.0,)


def test_multi_query_includes_original_and_is_distinct() -> None:
    rewriter = HeuristicRewriter(MockLLM())
    query = "how long does garbage collection wait before deleting an object"
    result = rewriter.rewrite(query)
    assert result.strategy == "multi-query"
    assert result.queries[0] == query
    assert len(result.queries) == 3
    assert len(set(result.queries)) == 3
    assert result.weights == (1.0, 0.7, 0.7)


def test_decompose_splits_conjunction() -> None:
    rewriter = HeuristicRewriter(MockLLM())
    result = rewriter.rewrite(
        "why does an upload fail and how do I retry the build"
    )
    assert result.strategy == "decompose"
    assert len(result.queries) >= 2
    assert any("upload" in query.lower() for query in result.queries)
    assert any("retry" in query.lower() for query in result.queries)


def test_decompose_falls_back_for_single_clause() -> None:
    llm = MockLLM()
    assert llm.decompose("remote cache") == ["remote cache"]
    rewriter = HeuristicRewriter(llm)
    result = rewriter.rewrite("remote cache")
    assert result.strategy == "hyde"


def test_identity_rewriter() -> None:
    result = IdentityRewriter().rewrite("  alpha   beta  ")
    assert result.strategy == "none"
    assert result.queries == ("alpha beta",)
    assert result.weights == (1.0,)


def test_mock_llm_paraphrases_are_deterministic() -> None:
    llm = MockLLM()
    first = llm.paraphrases("remote cache", 3)
    second = llm.paraphrases("remote cache", 3)
    assert first == second
    assert len(first) == 3
    assert len(set(first)) == 3
    assert all("remote cache" in item.lower() for item in first)


def test_rewriter_rejects_empty_query() -> None:
    with pytest.raises(ValueError):
        HeuristicRewriter(MockLLM()).rewrite("   ")
    with pytest.raises(ValueError):
        IdentityRewriter().rewrite("")


def test_weighted_queries_aligns() -> None:
    result = HeuristicRewriter(MockLLM()).rewrite("remote cache")
    assert weighted_queries(result) == tuple(
        zip(result.queries, result.weights, strict=True)
    )
