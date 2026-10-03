import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "code/main.py", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_json_demo_has_three_queries_with_correct_fused_top1() -> None:
    result = _run("--json")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)

    assert payload["corpus"]["documents"] == 14
    assert len(payload["demo"]) == 3
    assert all(
        item["fused"][0]["doc_id"] == item["gold"] for item in payload["demo"]
    )
    assert all(
        {"bm25_rank", "dense_rank", "bm25_score", "dense_score"}
        <= set(item["fused"][0])
        for item in payload["demo"]
    )
    assert any(
        item["bm25"][0]["doc_id"] != item["gold"] for item in payload["demo"]
    )
    assert any(
        item["dense"][0]["doc_id"] != item["gold"] for item in payload["demo"]
    )


def test_sweep_json_reports_all_knobs() -> None:
    result = _run("--sweep", "--json")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)

    assert [row["k"] for row in payload["rrf_k"]] == [10, 30, 60, 100, 200]
    assert len(payload["weights"]) == 5
    assert len(payload["linear_score"]) == 3
    for group in ("rrf_k", "weights", "linear_score"):
        for row in payload[group]:
            assert 0.0 <= row["top1"] <= 1.0
            assert 0.0 <= row["mrr"] <= 1.0
            assert 0.0 <= row["ndcg"] <= 1.0


def test_cli_rejects_invalid_rrf_k() -> None:
    result = _run("--rrf-k", "0")
    assert result.returncode == 2
    assert "error:" in result.stderr


def test_provider_mode_without_key_fails_cleanly() -> None:
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"EMBEDDING_API_KEY", "OPENAI_API_KEY"}
    }
    result = _run("--embedder", "provider", env=env)
    assert result.returncode == 2
    assert "EMBEDDING_API_KEY" in result.stderr
