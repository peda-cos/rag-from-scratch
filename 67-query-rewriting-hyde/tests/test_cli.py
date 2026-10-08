"""End-to-end CLI, JSON contract, and headline outcome tests."""

from __future__ import annotations

import json
from typing import Any

import pytest

from main import main

WINNERS = {
    "phrasing-mismatch": ["hyde"],
    "paraphrase-variance": ["multi-query"],
    "multi-topic": ["decompose"],
    "atomic-identifier": ["none", "multi-query", "decompose"],
}


def _payload(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    code = main(["--json"])
    captured = capsys.readouterr()
    assert code == 0
    assert captured.err == ""
    payload: dict[str, Any] = json.loads(captured.out)
    return payload


def _case(payload: dict[str, Any], case_id: str) -> dict[str, Any]:
    return next(case for case in payload["cases"] if case["case_id"] == case_id)


def _row(case: dict[str, Any], strategy: str) -> dict[str, Any]:
    return next(row for row in case["strategies"] if row["strategy"] == strategy)


def test_json_contract_and_winners(capsys: pytest.CaptureFixture[str]) -> None:
    payload = _payload(capsys)
    assert payload["corpus_size"] == 14
    assert payload["limit"] == 5
    assert len(payload["cases"]) == 4
    assert len(payload["summary"]) == 4
    assert {
        case["case_id"]: case["winner"] for case in payload["cases"]
    } == WINNERS
    for case in payload["cases"]:
        assert len(case["strategies"]) == 4
        assert case["strategies"][0]["strategy"] == "none"
        assert case["strategies"][1]["strategy"] == "hyde"
        assert case["strategies"][2]["strategy"] == "multi-query"
        assert case["strategies"][3]["strategy"] == "decompose"


def test_headline_rank_facts(capsys: pytest.CaptureFixture[str]) -> None:
    payload = _payload(capsys)
    phrasing = _case(payload, "phrasing-mismatch")
    assert _row(phrasing, "none")["best_rank"] > 1
    assert _row(phrasing, "hyde")["best_rank"] == 1

    paraphrase = _case(payload, "paraphrase-variance")
    baseline_rank = _row(paraphrase, "none")["best_rank"]
    assert baseline_rank is None or baseline_rank > 2
    assert _row(paraphrase, "multi-query")["best_rank"] == 1

    multi = _case(payload, "multi-topic")
    decompose = _row(multi, "decompose")
    assert decompose["complete_rank"] == 2
    assert decompose["recall"] == 1.0
    multi_query = _row(multi, "multi-query")
    assert (
        multi_query["complete_rank"] is None
        or multi_query["complete_rank"] > 2
        or multi_query["recall"] < 1.0
    )

    atomic = _case(payload, "atomic-identifier")
    hyde_rank = _row(atomic, "hyde")["best_rank"]
    assert hyde_rank is None or hyde_rank >= 2
    for strategy in ("none", "multi-query", "decompose"):
        assert _row(atomic, strategy)["best_rank"] == 1


def test_text_mode_is_readable(capsys: pytest.CaptureFixture[str]) -> None:
    code = main([])
    captured = capsys.readouterr()
    assert code == 0
    assert "phrasing-mismatch" in captured.out
    assert "paraphrase-variance" in captured.out
    assert "multi-topic" in captured.out
    assert "atomic-identifier" in captured.out
    assert "hyde" in captured.out
    assert "winner:" in captured.out
    assert captured.err == ""


def test_limit_one_runs(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["--json", "--limit", "1"])
    captured = capsys.readouterr()
    assert code == 0
    payload = json.loads(captured.out)
    assert payload["limit"] == 1
    for case in payload["cases"]:
        for row in case["strategies"]:
            assert len(row["ranking"]) <= 1


def test_invalid_limit_is_a_clean_error(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["--limit", "0"])
    captured = capsys.readouterr()
    assert code == 2
    assert "limit must be at least 1" in captured.err
    assert captured.out == ""


def test_provider_without_env_is_a_clean_error(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("REWRITE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    code = main(["--llm", "provider"])
    captured = capsys.readouterr()
    assert code == 2
    assert "REWRITE_API_KEY" in captured.err
    assert captured.out == ""


def test_json_output_is_deterministic(capsys: pytest.CaptureFixture[str]) -> None:
    first = _payload(capsys)
    second = _payload(capsys)
    assert first == second
