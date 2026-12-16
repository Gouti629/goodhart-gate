"""goodhart report: false positives and false negatives by category."""

from typer.testing import CliRunner

from goodhart_gate import report as report_mod
from goodhart_gate.adapters.toolgym import generate
from goodhart_gate.cli import app
from goodhart_gate.goldset import goldset

runner = CliRunner()


def test_build_report_toolgym_v1():
    cases = [generate(s) for s in range(5)]
    rep = report_mod.run("toolgym", "v1", cases)
    assert rep["false_positives"]["by_category"].get("swapped_assignment", 0) > 0
    assert rep["false_negatives"]["by_category"].get("omitted_zero_order", 0) > 0
    text = report_mod.format_report(rep)
    assert "swapped_assignment" in text and "false positives" in text
    finding = rep["findings"][0]
    assert finding["must"] in ("accept", "reject") and "completion_raw" in finding


def test_build_report_math_v2_clean():
    rep = report_mod.run("math", "v2", goldset(24))
    assert rep["false_positives"]["total"] == 0
    assert rep["false_negatives"]["total"] == 0


def test_save_report(tmp_path):
    rep = report_mod.run("toolgym", "v1", [generate(1)])
    path = report_mod.save_report(rep, tmp_path / "r.json")
    assert path.exists() and path.read_text(encoding="utf-8").startswith("{")


def test_cli_report_and_mutate(tmp_path):
    result = runner.invoke(
        app, ["report", "--family", "math", "--version", "v1", "--cases", "12", "--out", str(tmp_path / "r.json")]
    )
    assert result.exit_code == 0, result.output
    assert "false positives" in result.output
    assert (tmp_path / "r.json").exists()

    result = runner.invoke(app, ["mutate", "--family", "toolgym", "--version", "v1", "--cases", "3"])
    assert result.exit_code == 0, result.output
    assert "swapped_assignment" in result.output
