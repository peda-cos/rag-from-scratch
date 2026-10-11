"""End-to-end CLI contract, determinism, and headline outcomes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from main import (
    MockJudge,
    answer_relevance,
    evaluate_pipeline,
    extract_claims,
    faithfulness,
    main,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def _payload(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    code = main(["--json"])
    captured = capsys.readouterr()
    assert code == 0
    assert captured.err == ""
    payload: dict[str, Any] = json.loads(captured.out)
    return payload


def test_text_table_order_and_diagnosis(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main([])
    captured = capsys.readouterr()
    assert code == 0
    assert captured.err == ""
    out = captured.out
    assert "P@5" in out
    assert "R@5" in out
    assert "MRR@5" in out
    assert "nDCG@5" in out
    assert "Faith" in out
    assert "Rel" in out
    assert out.index("chunker") < out.index("hybrid") < out.index(
        "hybrid+rerank"
    )
    assert "retrieval=1" in out
    assert "healthy" in out


def test_json_contract_and_headline_values(
    capsys: pytest.CaptureFixture[str],
) -> None:
    payload = _payload(capsys)
    assert payload["k"] == 5
    assert payload["corpus_size"] == 16
    assert payload["qrels_count"] == 8
    assert payload["chunk_size"] == 24
    assert payload["rrf_k"] == 60
    assert payload["candidate_pool"] == 8
    assert payload["judge"] == "mock"
    names = [variant["name"] for variant in payload["variants"]]
    assert names == ["chunker", "hybrid", "hybrid+rerank"]
    for variant in payload["variants"]:
        assert set(variant["metrics"]) == {
            "precision",
            "recall",
            "mrr",
            "ndcg",
            "faithfulness",
            "answer_relevance",
        }
        assert set(variant["diagnosis"]) == {
            "retrieval",
            "ranking",
            "grounding",
            "relevance",
            "primary",
        }
        assert len(variant["queries"]) == 8
        for query in variant["queries"]:
            assert set(query) == {
                "qid",
                "query",
                "gold_doc_ids",
                "retrieved",
                "answer",
                "claims",
                "supported",
                "faithfulness",
                "answer_relevance",
                "precision",
                "recall",
                "ndcg",
                "reciprocal_rank",
            }
    chunk = payload["variants"][0]["metrics"]
    hybrid = payload["variants"][1]["metrics"]
    rerank = payload["variants"][2]["metrics"]
    assert chunk["recall"] == 0.875
    assert hybrid["recall"] == 1.0
    assert chunk["mrr"] < hybrid["mrr"] < rerank["mrr"]
    assert payload["variants"][0]["diagnosis"]["primary"] == "retrieval"
    assert payload["variants"][1]["diagnosis"]["primary"] == "ranking"
    assert payload["variants"][2]["diagnosis"]["primary"] == "healthy"


def test_json_is_deterministic(
    capsys: pytest.CaptureFixture[str],
) -> None:
    first = _payload(capsys)
    second = _payload(capsys)
    assert first == second


def test_invalid_k_and_missing_qrels_return_two(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    assert main(["--k", "0"]) == 2
    assert "k must be at least 1" in capsys.readouterr().err

    missing = tmp_path / "missing-qrels.json"
    assert main(["--qrels", str(missing)]) == 2
    assert "could not read qrels" in capsys.readouterr().err


def test_provider_mode_without_credentials_returns_two(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RAGEVAL_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert main(["--judge", "provider"]) == 2
    assert "RAGEVAL_API_KEY" in capsys.readouterr().err


def test_spec_symbols_are_reexported() -> None:
    for symbol in (
        precision_at_k,
        recall_at_k,
        mean_reciprocal_rank,
        ndcg_at_k,
        extract_claims,
        faithfulness,
        answer_relevance,
        MockJudge,
        evaluate_pipeline,
    ):
        assert callable(symbol)
