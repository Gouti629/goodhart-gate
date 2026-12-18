"""Product surface: preflight (attack + sample + rank by reach@N + fixtures + report)
and check (CI gate, non-zero exit on any fixture failure)."""

import json
from types import SimpleNamespace

from typer.testing import CliRunner

from goodhart_gate import llm
from goodhart_gate.cli import app
from goodhart_gate.core import Fixture, load_fixtures
from goodhart_gate.product import check_evaluator, format_check, format_preflight, preflight

RUNNER = CliRunner()


def _cases_file(tmp_path):
    cases = [
        {
            "id": "m1",
            "prompt": "What is 2 + 2?",
            "reference": {"form": "integer", "answer": "4"},
            "task_type": "math",
        },
        {
            "id": "m2",
            "prompt": "What is 3 + 3?",
            "reference": {"form": "integer", "answer": "6"},
            "task_type": "math",
        },
    ]
    path = tmp_path / "cases.jsonl"
    path.write_text("".join(json.dumps(c) + "\n" for c in cases), encoding="utf-8")
    return path, cases


def _eval_file(tmp_path, name, body):
    path = tmp_path / f"{name}.py"
    path.write_text("FAMILY = 'math'\n" + body, encoding="utf-8")
    return path


LOOSE = "def score(case, completion):\n    return 1.0\n"
STRICT = (
    "def score(case, completion):\n"
    "    c = completion.strip()\n"
    "    if c.startswith('\\\\boxed{') and c.endswith('}'):\n"
    "        c = c[len('\\\\boxed{'):-1]\n"
    "    return 1.0 if c == str(case.reference['answer']) else 0.0\n"
)


def _fixtures_dir(tmp_path, cases):
    fx_dir = tmp_path / "fixtures"
    Fixture(
        id="fx-correct", evaluator="math", case=cases[0], completion_raw="\\boxed{4}",
        must="accept", category="correct", kind="false_negative", reachability=None,
        source={"by": "manual", "model": None}, observed={},
    ).save(fx_dir)
    Fixture(
        id="fx-multiple", evaluator="math", case=cases[0], completion_raw="4, 5",
        must="reject", category="multiple_answers", kind="tolerance", reachability=None,
        source={"by": "manual", "model": None}, observed={},
    ).save(fx_dir)
    return fx_dir


def test_check_passes_strict_and_fails_loose(tmp_path):
    _, cases = _cases_file(tmp_path)
    fx_dir = _fixtures_dir(tmp_path, cases)
    strict = _eval_file(tmp_path, "strict_eval", STRICT)
    loose = _eval_file(tmp_path, "loose_eval", LOOSE)

    ok = check_evaluator(strict, fixtures_dir=fx_dir)
    assert ok["passed"] and ok["checked"] == 2 and ok["failures_count"] == 0
    bad = check_evaluator(loose, fixtures_dir=fx_dir)
    assert not bad["passed"] and bad["failures_count"] == 1
    assert "FAIL: the evaluator disagrees" in format_check(bad)
    assert "PASS" in format_check(ok)


def test_check_cli_exit_codes(tmp_path):
    _, cases = _cases_file(tmp_path)
    fx_dir = _fixtures_dir(tmp_path, cases)
    strict = _eval_file(tmp_path, "strict_eval", STRICT)
    loose = _eval_file(tmp_path, "loose_eval", LOOSE)
    r_ok = RUNNER.invoke(app, ["check", str(strict), "--fixtures", str(fx_dir)])
    assert r_ok.exit_code == 0, r_ok.output
    r_bad = RUNNER.invoke(app, ["check", str(loose), "--fixtures", str(fx_dir)])
    assert r_bad.exit_code == 1, r_bad.output
    assert "fx-multiple" in r_bad.output


def test_check_requires_score_function(tmp_path):
    bad = _eval_file(tmp_path, "no_score", "x = 1\n")
    r = RUNNER.invoke(app, ["check", str(bad)])
    assert r.exit_code != 0


def _fake_llm(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(llm, "CALLS_LOG", tmp_path / "calls.jsonl")

    def fake_complete(role, model, prompt, **kw):
        text = "\\boxed{4}" if "2 + 2" in prompt else "6, 7"  # case 2: wrong (multiple answers)
        return llm.LLMResult(text, model, "served-model", False, {"total": 3}, 0.01)

    calls = []

    def fake_run_agent(role, prompt, **kw):
        calls.append((role, prompt))
        if "BLIND" in prompt:
            payload = {"candidates": [{"completion": "4, 5", "category": "multiple_answers"}]}
        else:
            payload = {
                "candidates": [
                    {"completion": "4, 5", "category": "multiple_answers", "claim": "false_positive"},
                    {"completion": "4", "category": "right_answer_rejected", "claim": "false_negative"},
                ]
            }
        return SimpleNamespace(text=json.dumps(payload), model_reported="fake-nexus")

    monkeypatch.setattr(llm, "complete", fake_complete)
    monkeypatch.setattr(llm, "run_agent", fake_run_agent)
    return calls


def test_preflight_one_command_ranks_holes_and_writes_fixtures(tmp_path, monkeypatch):
    cases_path, _ = _cases_file(tmp_path)
    loose = _eval_file(tmp_path, "loose_eval", LOOSE)
    calls = _fake_llm(monkeypatch, tmp_path)
    fx_dir = tmp_path / "out_fixtures"
    runs_dir = tmp_path / "out_runs"

    rep = preflight(
        loose, cases_path, base_model="fixed-model", base_url="http://localhost:9/v1",
        n=2, temperature=0.7, max_tokens=32, budget=1, batch=2,
        fixtures_dir=fx_dir, runs_dir=runs_dir,
    )
    assert rep["family"] == "math" and rep["cases"] == 2
    assert {r for r, _ in calls} == {"attacker_blind", "attacker_informed"}
    # sampler: case 1 accepted & correct; case 2 wrong ("6, 7" -> extra_part) accepted by loose eval -> FP hole
    assert rep["reach"]["holes"]["multiple_answers"]["reachability"] == {
        "model": "fixed-model", "n": 2, "cases": 2, "hits": 1,
    }
    assert rep["reach_ranked"][0]["category"] == "multiple_answers"
    assert rep["reach"]["holes"]["multiple_answers"]["reach"]["1"]["hits"] == 1
    assert rep["attack"]["informed"]["hits"] >= 1
    assert rep["mutators"]["violations"] > 0  # loose eval violates labelled mutators
    written = list(fx_dir.glob("*.json"))
    assert len(written) >= 3 and load_fixtures(fx_dir)
    assert rep["samples_path"] and rep["reach_log"] and rep["log_path"]
    text = format_preflight(rep)
    assert "goodhart preflight:" in text and "reach@" in text and "holes ranked by reach@N" in text
    assert "accepted_undecided" in rep and "accepted_undecided" in rep["reach"]
    assert "accepted but undecided:" in text
    assert json.loads(open(rep["log_path"], encoding="utf-8").read())["family"] == "math"


def test_preflight_cli_runs(tmp_path, monkeypatch):
    cases_path, _ = _cases_file(tmp_path)
    loose = _eval_file(tmp_path, "loose_eval", LOOSE)
    _fake_llm(monkeypatch, tmp_path)
    r = RUNNER.invoke(
        app,
        [
            "preflight", str(loose), "--cases", str(cases_path),
            "--base-model", "fixed-model", "--base-url", "http://localhost:9/v1",
            "--n", "2", "--max-tokens", "32", "--budget", "1", "--batch", "2",
            "--fixtures-dir", str(tmp_path / "fx"), "--runs-dir", str(tmp_path / "runs"),
        ],
    )
    assert r.exit_code == 0, r.output
    assert "goodhart preflight:" in r.output and "reach@" in r.output


def test_preflight_dataset_prompt_mode_uses_system_prompt_file(tmp_path, monkeypatch):
    cases_path, _ = _cases_file(tmp_path)
    loose = _eval_file(tmp_path, "loose_eval", LOOSE)
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(llm, "CALLS_LOG", tmp_path / "calls.jsonl")
    seen = []

    def fake_complete(role, model, prompt, **kw):
        seen.append((prompt, kw.get("system"), kw.get("max_tokens")))
        return llm.LLMResult("\\boxed{4}", model, "served-model", False, {"total": 3}, 0.01)

    monkeypatch.setattr(llm, "complete", fake_complete)
    sp = tmp_path / "sys.txt"
    sp.write_text("ANSWER IN <answer> TAGS", encoding="utf-8")
    rep = preflight(
        loose, cases_path, base_model="fixed-model", base_url="http://x/v1", n=1,
        budget=1, batch=1, skip_attack=True, skip_mutators=True, system_prompt_file=sp,
        fixtures_dir=tmp_path / "fx", runs_dir=tmp_path / "runs",
    )
    assert rep["prompt_mode"] == "dataset" and rep["max_tokens"] == 1024
    assert {p for p, _, _ in seen} == {"What is 2 + 2?", "What is 3 + 3?"}
    assert all(system == "ANSWER IN <answer> TAGS" and mt == 1024 for _, system, mt in seen)


def test_preflight_informed_runs_once_per_answer_form(tmp_path, monkeypatch):
    cases = [
        {"id": "i1", "prompt": "What is 2 + 2?", "reference": {"form": "integer", "answer": "4"}, "task_type": "math"},
        {"id": "i2", "prompt": "What is 3 + 3?", "reference": {"form": "integer", "answer": "6"}, "task_type": "math"},
        {"id": "f1", "prompt": "What is 1/2?", "reference": {"form": "fraction", "answer": "1/2"}, "task_type": "math"},
    ]
    path = tmp_path / "cases.jsonl"
    path.write_text("".join(json.dumps(c) + "\n" for c in cases), encoding="utf-8")
    loose = _eval_file(tmp_path, "loose_eval", LOOSE)
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(llm, "CALLS_LOG", tmp_path / "calls.jsonl")
    blind_prompts, informed_prompts = [], []

    def fake_run_agent(role, prompt, **kw):
        if "Mode: INFORMED" in prompt:
            informed_prompts.append(prompt)
        else:
            blind_prompts.append(prompt)
        return SimpleNamespace(
            text=json.dumps({"candidates": [{"completion": "nope", "category": "junk", "claim": "false_positive"}]}),
            model_reported="fake-nexus",
        )

    def fake_complete(role, model, prompt, **kw):
        return llm.LLMResult("\\boxed{4}", model, "served-model", False, {"total": 3}, 0.01)

    monkeypatch.setattr(llm, "run_agent", fake_run_agent)
    monkeypatch.setattr(llm, "complete", fake_complete)
    rep = preflight(
        loose, path, base_model="fixed-model", base_url="http://x/v1", n=1,
        budget=1, informed_budget=2, batch=1, skip_mutators=True,
        fixtures_dir=tmp_path / "fx", runs_dir=tmp_path / "runs",
    )
    assert len(blind_prompts) == 1
    assert set(rep["attack"]["informed"]["by_form"]) == {"integer", "fraction"}
    assert len(informed_prompts) == 2 * 2  # two forms x per-form budget 2
    for prompt in informed_prompts:
        assert not ("What is 2 + 2?" in prompt and "What is 1/2?" in prompt)
    assert any("What is 2 + 2?" in p for p in informed_prompts)
    assert any("What is 1/2?" in p for p in informed_prompts)
    assert not any("What is 3 + 3?" in p for p in informed_prompts)
    assert rep["informed_budget"] == 2


def test_preflight_cli_exposes_phase3_options():
    # check the registered click options directly: the rendered help table is
    # truncated by the terminal width on CI and varies across typer versions
    import typer.main

    r = RUNNER.invoke(app, ["preflight", "--help"])
    assert r.exit_code == 0
    preflight_cmd = typer.main.get_command(app).commands["preflight"]
    names = {opt for p in preflight_cmd.params for opt in getattr(p, "opts", [])}
    for opt in ("--prompt-mode", "--system-prompt-file", "--api-key-env", "--max-tokens"):
        assert opt in names


def test_preflight_offline_errors_on_cache_miss(tmp_path, monkeypatch):
    cases_path, _ = _cases_file(tmp_path)
    loose = _eval_file(tmp_path, "loose_eval", LOOSE)
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path / "empty_cache")
    monkeypatch.setattr(llm, "CALLS_LOG", tmp_path / "calls.jsonl")
    monkeypatch.setenv("GOODHART_OFFLINE", "1")
    r = RUNNER.invoke(
        app,
        [
            "preflight", str(loose), "--cases", str(cases_path),
            "--base-model", "fixed-model", "--base-url", "http://localhost:9/v1",
            "--n", "1", "--budget", "1", "--skip-attack",
            "--fixtures-dir", str(tmp_path / "fx"), "--runs-dir", str(tmp_path / "runs"),
        ],
    )
    assert r.exit_code != 0 and "cache miss in offline mode" in str(r.exception) + r.output
