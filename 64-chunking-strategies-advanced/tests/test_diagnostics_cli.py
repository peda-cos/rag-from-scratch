import json

from chunking.diagnostics import failure_report
from chunking.types import Chunk
from main import main


def test_failure_report_flags_mid_token_cut_and_fragment() -> None:
    text = "alpha_beta gamma delta."
    chunks = [
        Chunk(text="beta", start=6, end=10, strategy="fixed_window"),
        Chunk(text="## Title", start=len(text), end=len(text), strategy="fake"),
    ]
    report = failure_report(text, chunks)
    assert report.chunk_count == 2
    assert report.fragment_starts == 1
    assert report.mid_token_cuts == 1
    assert report.header_only == 1


def test_cli_json_contains_all_strategies_and_corpora(capsys) -> None:
    assert main(["--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["config"]["embedder"] == "hash"
    assert set(payload["corpora"]) == {"prose", "markdown", "mixed"}
    expected = {
        "fixed_window",
        "sentence",
        "recursive_split",
        "semantic",
        "structural_markdown",
    }
    for corpus in payload["corpora"].values():
        assert set(corpus["strategies"]) == expected
        assert corpus["queries"] > 0
    assert set(payload["aggregate"]["recall"]) == expected
    assert "1" in payload["aggregate"]["recall"]["structural_markdown"]
    assert payload["aggregate"]["diagnostics"]["fixed_window"]["failures"][
        "mid_token_cuts"
    ] > 0


def test_cli_human_output_contains_recall_table(capsys) -> None:
    assert main([]) == 0
    output = capsys.readouterr().out
    assert "=== aggregate" in output
    assert "R@1" in output
    for name in (
        "fixed_window",
        "sentence",
        "recursive_split",
        "semantic",
        "structural_markdown",
    ):
        assert name in output
    assert "mid_token" in output
