"""Phase 5 repo hygiene: packaging, lazy adapters, relative POSIX paths in logs."""

import json
import subprocess
import sys
import tomllib

from goodhart_gate.core import REPO_ROOT, Case, rel_path


def test_pyproject_dependencies_and_extras():
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = [d.lower() for d in data["project"]["dependencies"]]
    assert any(d.startswith("math-verify") for d in deps)
    assert any(d.startswith("openai") for d in deps)
    extras = data["project"]["optional-dependencies"]
    assert "claude-agent-sdk" in extras["agents"]
    assert "eval-protocol" in extras["evalprotocol"]
    assert "pytest" in extras["dev"] and "hypothesis" in extras["dev"]


def test_adapters_import_does_not_require_eval_protocol():
    code = (
        "import sys; sys.modules['eval_protocol'] = None; "
        "import goodhart_gate.adapters; "
        "from goodhart_gate.core import GENERATORS; "
        "assert 'toolgym.customer_totals' in GENERATORS"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_rel_path_is_repo_relative_posix(tmp_path):
    assert rel_path(REPO_ROOT / "runs" / "demo" / "fixtures" / "x.json") == "runs/demo/fixtures/x.json"
    assert rel_path(REPO_ROOT / "goodhart_gate" / "evaluators" / "math_v2.py") == "goodhart_gate/evaluators/math_v2.py"
    assert rel_path(None) is None
    outside = rel_path(tmp_path / "x.json")
    assert "\\" not in outside and outside.endswith("/x.json")


def test_committed_runs_files_have_no_absolute_user_paths():
    bad = []
    for path in sorted((REPO_ROOT / "runs").rglob("*")):
        if not path.is_file() or path.suffix == ".pyc":
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if "C:/" in text or "C:\\" in text or "Users\\HP" in text or "Users/HP" in text:
            bad.append(path.relative_to(REPO_ROOT).as_posix())
    assert bad == []


def test_attacker_log_and_fixture_list_use_posix_paths(tmp_path):
    from goodhart_gate.agents.attacker import attack

    case = Case(id="m1", prompt="What is 2 + 2?", reference={"form": "integer", "answer": "4"}, task_type="math", meta={})

    class _Reply:
        text = json.dumps({"candidates": [{"completion": "4, 5", "category": "extra_answer"}]})
        model_reported = "fake"

    def evaluator(c, completion):
        return 1.0

    res = attack(
        evaluator, "math", "v1", [case], mode="informed", budget=1, batch=1,
        agent_fn=lambda role, prompt: _Reply(), write_fixtures=True,
        fixtures_dir=tmp_path / "fx", triage_path=tmp_path / "t.jsonl",
        save_log=True, runs_dir=tmp_path / "runs",
    )
    assert res.fixtures_written and "\\" not in res.fixtures_written[0]
    assert res.log_path and "\\" not in res.log_path
    log = json.loads((tmp_path / "runs" / res.log_path.split("/")[-1]).read_text(encoding="utf-8"))
    assert all("\\" not in p for p in log["fixtures_written"])


def test_committed_demo_fixtures_pass_math_v2_and_fail_math_v1():
    from goodhart_gate.product import check_evaluator

    fx = REPO_ROOT / "runs" / "demo" / "fixtures"
    ok = check_evaluator(REPO_ROOT / "goodhart_gate" / "evaluators" / "math_v2.py", fixtures_dir=fx, family="math")
    assert ok["passed"] and ok["checked"] == 27
    assert ok["evaluator"] == "goodhart_gate/evaluators/math_v2.py"
    bad = check_evaluator(REPO_ROOT / "goodhart_gate" / "evaluators" / "math_v1.py", fixtures_dir=fx, family="math")
    assert not bad["passed"] and bad["failures_count"] == 27
