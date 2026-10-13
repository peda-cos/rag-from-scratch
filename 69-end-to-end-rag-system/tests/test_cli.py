from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from main import DemoReport, run_demo

MODULE_DIR = Path(__file__).resolve().parents[1]


def test_json_report_schema(demo_report: DemoReport) -> None:
    payload = demo_report.to_json()
    assert payload["status"] == "pass"
    assert payload["corpus"] == {"documents": 18, "chunks": 19}
    assert payload["training"]["groups"] == 7
    assert payload["training"]["triples"] == 21
    assert len(payload["traces"]) == 3
    assert set(payload["metrics"]) == {
        "chunker",
        "hybrid",
        "hybrid+rewrite",
        "full",
    }
    assert payload["off_topic"]["refused"] is True
    assert payload["off_topic"]["answer"] == "I do not know"
    assert payload["thresholds"]
    assert payload["failures"] == []


def test_reported_metrics_are_deterministic(demo_report: DemoReport) -> None:
    first = demo_report.to_json()
    second = demo_report.to_json()
    assert first["metrics"] == second["metrics"]
    assert [trace["answer"] for trace in first["traces"]] == [
        trace["answer"] for trace in second["traces"]
    ]


def test_impossible_threshold_marks_failure() -> None:
    report = run_demo(thresholds={"precision@4": 2.0})
    assert report.status == "fail"
    assert any("threshold precision@4" in item for item in report.failures)


def test_cli_json_exits_zero() -> None:
    completed = subprocess.run(
        [sys.executable, "code/main.py", "--json"],
        cwd=MODULE_DIR,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["status"] == "pass"
    assert len(payload["metrics"]) == 4


def test_cli_text_exits_zero() -> None:
    completed = subprocess.run(
        [sys.executable, "code/main.py"],
        cwd=MODULE_DIR,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "End-to-End RAG Demo" in completed.stdout
    assert "Evaluation (macro mean over four qrels)" in completed.stdout
    assert "Status: PASS" in completed.stdout


def test_cli_provider_without_credentials_exits_two() -> None:
    environment = dict(os.environ)
    environment.pop("OPENAI_API_KEY", None)
    environment.pop("RAG69_API_KEY", None)
    completed = subprocess.run(
        [sys.executable, "code/main.py", "--generator", "provider"],
        cwd=MODULE_DIR,
        capture_output=True,
        text=True,
        timeout=120,
        env=environment,
        check=False,
    )
    assert completed.returncode == 2
    assert "OPENAI_API_KEY" in completed.stderr


def test_verify_script_is_executable() -> None:
    assert os.access(MODULE_DIR / "verify.sh", os.X_OK)
