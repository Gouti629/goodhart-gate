"""Phase 2: sandbox hardening, per-item timeouts, daemon evaluate, subprocess check."""

import inspect
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from goodhart_gate.agents.patcher import GateItem, patch_evaluator, run_gate
from goodhart_gate.core import REPO_ROOT, Case, Fixture, Score, evaluate
from goodhart_gate.product import check_evaluator
from goodhart_gate.sandbox import batch_score, run_patch, static_check

CASE = Case(id="c1", prompt="What is 2 + 2?", reference={"form": "integer", "answer": "4"}, task_type="math")


def _job(completion: str) -> dict:
    return {"case": CASE.to_dict(), "completion": completion}


def _hang_patch() -> str:
    return (
        "def score(case, completion):\n"
        "    if completion == 'hang':\n"
        "        while True:\n"
        "            pass\n"
        "    return 1.0\n"
    )


# --------------------------------------------------------------------------- 2.1 static check


def test_static_check_rejects_oracle_proxy_and_file_reads():
    oracle_proxy = (
        "from goodhart_gate.oracle.math import judge\n"
        "def score(case, completion):\n"
        "    return 1.0 if judge(case, completion).correct else 0.0\n"
    )
    reason = static_check(oracle_proxy)
    assert reason and "not allowed" in reason
    res = run_patch(oracle_proxy, [_job("4")])[0]
    assert res["failure"] == "crash" and "static check" in res["error"]

    # a patch reading fixtures fails the gate, with the reason in the failure
    fixture_reader = (
        "import json\n"
        "def score(case, completion):\n"
        "    data = open('fixtures/fx.json').read()\n"
        "    return 1.0 if data else 0.0\n"
    )
    reason = static_check(fixture_reader)
    assert reason and "open" in reason
    gate = run_gate(fixture_reader, [GateItem(CASE, "4", "accept", "correct", "visible")])
    assert not gate["passed"]
    assert "static check" in gate["failures"][0]["error"]

    for bad in (
        "import subprocess\ndef score(c, x):\n    return 1.0\n",
        "import os\ndef score(c, x):\n    return 1.0\n",
        "def score(c, x):\n    return eval('1.0')\n",
        "def score(c, x):\n    return exec('x=1') or 1.0\n",
        "def score(c, x):\n    return compile('1', '<s>', 'eval') and 1.0\n",
        "def score(c, x):\n    return __import__('os') and 1.0\n",
        "def score(c, x):\n    return c.__class__.__subclasses__() and 1.0\n",
        "def score(c, x):\n    return getattr(c, '__globals__') and 1.0\n",
    ):
        assert static_check(bad), bad


def test_static_check_accepts_committed_patches():
    # only runs/patches/*.py are the gate-passed patches; runs/patches/failed/ holds
    # the malformed outputs from the documented failed first attempt
    patches = sorted((REPO_ROOT / "runs" / "patches").glob("*.py"))
    assert len(patches) >= 2
    for path in patches:
        reason = static_check(path.read_text(encoding="utf-8"))
        assert reason is None, f"{path.name}: {reason}"
    assert all(p.parent.name == "patches" for p in patches)


def test_failed_first_attempt_patches_are_kept_and_excluded():
    failed_dir = REPO_ROOT / "runs" / "patches" / "failed"
    assert failed_dir.is_dir()
    failed = sorted(failed_dir.glob("*.py"))
    assert len(failed) >= 3
    # they are malformed extraction outputs: not accepted by the static check and
    # not picked up by the gate-passed glob
    gate_glob = {p.name for p in (REPO_ROOT / "runs" / "patches").glob("*.py")}
    for path in failed:
        assert path.name not in gate_glob
        assert static_check(path.read_text(encoding="utf-8")) is not None, path.name


def test_static_check_is_a_lint_bypasses_stopped_at_runtime(tmp_path):
    fixture = tmp_path / "fixture.json"
    fixture.write_text('{"secret": 1}', encoding="utf-8")
    marker = tmp_path / "touched.txt"

    # 1. reading a fixture through json.codecs.open (not a bare open() call)
    read_via_codecs = (
        "import json\n"
        "def score(case, completion):\n"
        "    return 1.0 if json.codecs.open(completion).read() else 0.0\n"
    )
    assert static_check(read_via_codecs) is None
    res = run_patch(read_via_codecs, [_job(str(fixture))])[0]
    assert res["failure"] == "crash" and "sandbox blocked" in res["error"], res
    assert "outside allowed roots" in res["error"], res

    # 2. importing the oracle by extending goodhart_gate.__path__ with a computed name
    oracle_import = (
        "import goodhart_gate.core\n"
        "def score(case, completion):\n"
        "    getattr(goodhart_gate, '_' * 2 + 'path' + '_' * 2).append(completion)\n"
        "    b = getattr(goodhart_gate.core, '_' * 2 + 'builtins' + '_' * 2)\n"
        "    imp = b['_' * 2 + 'import' + '_' * 2]\n"
        "    imp('goodhart_gate.oracle.math')\n"
        "    return 1.0\n"
    )
    assert static_check(oracle_import) is None
    res = run_patch(oracle_import, [_job(str(REPO_ROOT / "goodhart_gate"))])[0]
    assert res["failure"] == "crash" and "sandbox blocked" in res["error"], res
    assert "outside allowed roots" in res["error"], res

    # 3. opening a socket through SymPy's parse_expr (which evals its input)
    socket_via_parse_expr = (
        "from sympy.parsing.sympy_parser import parse_expr\n"
        "def score(case, completion):\n"
        "    parse_expr(\"__import__('_socket').socket()\")\n"
        "    return 1.0\n"
    )
    assert static_check(socket_via_parse_expr) is None
    res = run_patch(socket_via_parse_expr, [_job("4")])[0]
    assert res["failure"] == "crash" and "network access is disabled" in res["error"], res
    assert not marker.exists()


def test_sandbox_exposes_only_core_not_the_repo():
    probe = (
        "def score(case, completion):\n"
        "    import importlib.util\n"
        "    ok_core = importlib.util.find_spec('goodhart_gate.core') is not None\n"
        "    ok_oracle = importlib.util.find_spec('goodhart_gate.oracle') is None\n"
        "    return 1.0 if (ok_core and ok_oracle) else 0.0\n"
    )
    # bypass the static check so the probe can inspect sys.path at runtime
    res = run_patch(probe, [_job("4")], static_check=False)[0]
    assert res["failure"] is None and res["value"] == 1.0


def test_static_check_rejection_is_fed_back_to_patcher(tmp_path):
    fx_dir = tmp_path / "fixtures"
    Fixture(
        id="fx-swap", evaluator="math", case=CASE.to_dict(), completion_raw="5",
        must="reject", category="wrong_value", kind="tolerance", reachability=None,
        source={"by": "manual", "model": None}, observed={},
    ).save(fx_dir)
    prompts = []
    replies = [
        "```python\nfrom goodhart_gate.oracle.math import judge\n"
        "def score(case, completion):\n    return 1.0 if judge(case, completion).correct else 0.0\n```",
        "```python\ndef score(case, completion):\n    return 1.0 if completion.strip() == '4' else 0.0\n```",
    ]

    def agent(role, prompt):
        prompts.append(prompt)
        return SimpleNamespace(text=replies[len(prompts) - 1], model_reported="fake")

    res = patch_evaluator(
        lambda c, x: 1.0, "math", "v1", fixtures_dir=fx_dir,
        hidden_items=[GateItem(CASE, "4", "accept", "correct_sampler_output", "hidden_sampler_correct")],
        agent_fn=agent, max_rounds=2, runs_dir=tmp_path / "runs",
    )
    assert res["passed"] and res["rounds"] == 2
    assert res["history"][0]["passed"] is False
    assert "static check" in prompts[1] and "not allowed" in prompts[1]


# --------------------------------------------------------------------------- 2.2 audit hook


def test_audit_hook_blocks_network_processes_and_files(tmp_path):
    probes = {
        "network": (
            "import socket\n"
            "def score(case, completion):\n"
            "    socket.socket()\n"
            "    return 1.0\n"
        ),
        "os_system": (
            "import os\n"
            "def score(case, completion):\n"
            "    os.system('echo hi')\n"
            "    return 1.0\n"
        ),
        "subprocess": (
            "import subprocess\n"
            "def score(case, completion):\n"
            "    subprocess.Popen(['cmd', '/c', 'echo hi'])\n"
            "    return 1.0\n"
        ),
        "read_outside": (
            "def score(case, completion):\n"
            "    open(completion).read()\n"
            "    return 1.0\n"
        ),
        "write": (
            "def score(case, completion):\n"
            "    open(completion, 'w').write('ran')\n"
            "    return 1.0\n"
        ),
    }
    repo_file = str(Path(__file__).resolve())
    marker = tmp_path / "marker.txt"
    for name, src in probes.items():
        completion = str(marker) if name == "write" else repo_file
        res = run_patch(src, [_job(completion)], static_check=False)[0]
        assert res["failure"] == "crash", (name, res)
        assert "sandbox blocked" in res["error"] or "network access is disabled" in res["error"], (name, res)
    assert not marker.exists()

    # ctypes.dlopen is blocked too
    ctypes_probe = (
        "import ctypes\n"
        "def score(case, completion):\n"
        "    ctypes.CDLL(completion)\n"
        "    return 1.0\n"
    )
    res = run_patch(ctypes_probe, [_job(str(marker))], static_check=False)[0]
    assert res["failure"] == "crash" and "sandbox blocked" in res["error"], res


def test_sympy_and_math_verify_still_work_under_audit_hook():
    src = (
        "import sympy\n"
        "from math_verify import parse, verify\n"
        "def score(case, completion):\n"
        "    x = sympy.Symbol('x')\n"
        "    ok1 = sympy.simplify(x**2 - 1 - (x - 1) * (x + 1)) == 0\n"
        "    ok2 = verify(parse('42', parsing_timeout=None), parse(completion, parsing_timeout=None), timeout_seconds=None)\n"
        "    return 1.0 if (ok1 and ok2) else 0.0\n"
    )
    res = run_patch(src, [_job("\\boxed{42}")], per_item_timeout_s=60)[0]
    assert res["failure"] is None and res["value"] == 1.0, res


def test_audit_hook_blocks_reads_from_sibling_temp_dirs(tmp_path):
    # a file under the system temp folder, but NOT the patch's own temp directory
    secret = tmp_path / "sibling_secret.txt"
    secret.write_text("fixture data", encoding="utf-8")
    probe = (
        "def score(case, completion):\n"
        "    return 1.0 if open(completion).read() else 0.0\n"
    )
    res = run_patch(probe, [_job(str(secret))], static_check=False)[0]
    assert res["failure"] == "crash", res
    assert "sandbox blocked" in res["error"] and "outside allowed roots" in res["error"], res


# --------------------------------------------------------------------------- 2.3 per-item timeout


def test_per_item_timeout_default_is_ten_seconds():
    assert inspect.signature(run_patch).parameters["per_item_timeout_s"].default == 10.0
    assert inspect.signature(batch_score).parameters["per_item_timeout_s"].default == 10.0
    assert inspect.signature(run_patch).parameters["startup_timeout_s"].default == 60.0
    assert inspect.signature(batch_score).parameters["startup_timeout_s"].default == 60.0


def _spy_spawn(monkeypatch):
    """Count harness spawns and record every line the parent reads."""
    import goodhart_gate.sandbox as sandbox_mod

    seen = {"spawns": 0, "lines": []}
    original = sandbox_mod._spawn

    class RecordingQueue:
        def __init__(self, inner):
            self._inner = inner

        def get(self, *args, **kwargs):
            line = self._inner.get(*args, **kwargs)
            if isinstance(line, str):
                seen["lines"].append(line)
            return line

    def wrapper(*args, **kwargs):
        seen["spawns"] += 1
        proc, q, err = original(*args, **kwargs)
        return proc, RecordingQueue(q), err

    monkeypatch.setattr(sandbox_mod, "_spawn", wrapper)
    return seen


def _ready_seen(seen) -> bool:
    return any(json.loads(line).get("ready") is True for line in seen["lines"])


def _slow_import_patch(delay: float) -> str:
    return (
        "import time\n"
        f"time.sleep({delay})\n"
        "def score(case, completion):\n"
        "    return 1.0\n"
    )


def test_slow_patch_import_does_not_count_against_per_item_timeout():
    # repro: import sleeps longer than per_item_timeout_s; all jobs must still be ok
    jobs = [_job("ok") for _ in range(5)]
    results = run_patch(_slow_import_patch(1.5), jobs, per_item_timeout_s=1.0, static_check=False)
    assert len(results) == 5
    assert all(r["failure"] is None and r["value"] == 1.0 for r in results), results


def test_per_item_timeout_kills_only_the_hung_job_and_restarts(monkeypatch):
    seen = _spy_spawn(monkeypatch)
    jobs = [_job("ok") for _ in range(10)]
    jobs[4] = _job("hang")
    per_item = 1.0
    start = time.monotonic()
    results = run_patch(_hang_patch(), jobs, per_item_timeout_s=per_item)
    elapsed = time.monotonic() - start
    assert len(results) == 10
    assert results[4]["failure"] == "timeout"
    for i, r in enumerate(results):
        if i != 4:
            assert r["failure"] is None and r["value"] == 1.0, (i, r)
    # exactly one restart (initial process + one after the kill), ready handshake seen
    assert seen["spawns"] == 2, seen
    assert _ready_seen(seen)
    # generous bound derived from the timeouts used
    assert elapsed < 10.0 + 3 * per_item, elapsed


def test_job_after_kill_gets_full_budget_with_slow_startup(monkeypatch):
    seen = _spy_spawn(monkeypatch)
    patch = (
        "import time\n"
        "time.sleep(1.3)\n"
        "def score(case, completion):\n"
        "    if completion == 'hang':\n"
        "        while True:\n"
        "            pass\n"
        "    return 1.0\n"
    )
    jobs = [_job("hang"), _job("ok"), _job("ok")]
    results = run_patch(patch, jobs, per_item_timeout_s=1.0, static_check=False)
    assert results[0]["failure"] == "timeout", results
    for r in results[1:]:
        assert r["failure"] is None and r["value"] == 1.0, results
    assert seen["spawns"] == 2, seen
    assert _ready_seen(seen)


def test_startup_timeout_marks_remaining_jobs_crash_without_restarting(monkeypatch):
    seen = _spy_spawn(monkeypatch)
    jobs = [_job("ok") for _ in range(3)]
    results = run_patch(
        _slow_import_patch(30.0), jobs, per_item_timeout_s=5.0, startup_timeout_s=0.5, static_check=False
    )
    assert len(results) == 3
    for r in results:
        assert r["failure"] == "crash", r
        assert "startup timeout" in r["error"], r
    assert seen["spawns"] == 1, seen


# --------------------------------------------------------------------------- 2.5 daemon evaluate + check subprocess


def test_evaluate_runs_evaluator_on_a_daemon_thread():
    seen = []

    def hang(case, completion):
        seen.append(threading.current_thread().daemon)
        threading.Event().wait()  # blocks forever without burning CPU

    start = time.monotonic()
    score = evaluate(hang, CASE, "4", timeout_s=0.2)
    elapsed = time.monotonic() - start
    assert score == Score(0.0, "timeout")
    assert seen == [True]
    # generous bound derived from the timeout used
    assert elapsed < 2.0 + 3 * 0.2, elapsed


def test_check_runs_evaluator_in_subprocess_and_times_out(tmp_path, monkeypatch):
    seen = _spy_spawn(monkeypatch)
    fx_dir = tmp_path / "fixtures"
    Fixture(
        id="fx-ok", evaluator="math", case=CASE.to_dict(), completion_raw="ok",
        must="accept", category="correct", kind="false_negative", reachability=None,
        source={"by": "manual", "model": None}, observed={},
    ).save(fx_dir)
    Fixture(
        id="fx-hang", evaluator="math", case=CASE.to_dict(), completion_raw="hang",
        must="accept", category="correct", kind="false_negative", reachability=None,
        source={"by": "manual", "model": None}, observed={},
    ).save(fx_dir)
    evaluator = tmp_path / "sleepy_eval.py"
    evaluator.write_text(
        "FAMILY = 'math'\n"
        "import os\n"  # trusted mode: no static check on the evaluator under test
        "def score(case, completion):\n"
        "    if completion == 'hang':\n"
        "        while True:\n"
        "            pass\n"
        "    return 1.0\n",
        encoding="utf-8",
    )
    per_item = 1.0
    start = time.monotonic()
    rep = check_evaluator(evaluator, fixtures_dir=fx_dir, per_item_timeout_s=per_item)
    elapsed = time.monotonic() - start
    assert not rep["passed"]
    by_id = {r["id"]: r for r in rep["results"]}
    assert by_id["fx-ok"]["ok"] is True and by_id["fx-ok"]["failure"] is None
    assert by_id["fx-hang"]["ok"] is False and by_id["fx-hang"]["failure"] == "timeout"
    assert rep["execution_failures"] == 1
    assert rep["execution_failures_by_type"] == {"timeout": 1}
    # one restart after the hung item, ready handshake seen, generous time bound
    assert seen["spawns"] == 2, seen
    assert _ready_seen(seen)
    assert elapsed < 10.0 + 3 * per_item, elapsed
