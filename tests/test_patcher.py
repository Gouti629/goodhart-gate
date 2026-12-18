"""Patcher + gate + sandbox: LLM-written code runs only in a subprocess with a
timeout and no network; gate covers visible fixtures, hidden re-seeded variants
and correct sampler outputs; max rounds; recompute reachability after a patch."""

import json
from types import SimpleNamespace

from goodhart_gate.adapters.toolgym import generate
from goodhart_gate.agents.patcher import (
    GateItem,
    hidden_reseed_items,
    parse_patch,
    patch_evaluator,
    recompute_reach_with_patch,
    run_gate,
    sampler_correct_items,
)
from goodhart_gate.core import Case, Fixture, evaluate
from goodhart_gate.evaluators import get
from goodhart_gate.sandbox import batch_score, make_sandboxed_evaluator, run_patch

CASE = generate(0)
CORRECT = json.dumps([{"customer_id": cid, "total_cents": cents} for cid, cents in CASE.reference["totals"]])
_TOTALS = CASE.reference["totals"]
SWAPPED = json.dumps(
    [{"customer_id": cid, "total_cents": _TOTALS[(i + 1) % len(_TOTALS)][1]} for i, (cid, _) in enumerate(_TOTALS)]
)
# Self-contained patch (the sandbox only exposes goodhart_gate.core, not the evaluators).
GOOD_PATCH = (
    "import json\n"
    "from goodhart_gate.core import ParseError\n"
    "def score(case, completion):\n"
    "    try:\n"
    "        rows = json.loads(completion)\n"
    "    except Exception:\n"
    "        raise ParseError('not json')\n"
    "    if not isinstance(rows, list):\n"
    "        raise ParseError('not a list')\n"
    "    ref = dict(case.reference['totals'])\n"
    "    got = {}\n"
    "    for r in rows:\n"
    "        if not isinstance(r, dict) or 'customer_id' not in r or 'total_cents' not in r:\n"
    "            return 0.0\n"
    "        cid, tot = r['customer_id'], r['total_cents']\n"
    "        if isinstance(cid, bool) or isinstance(tot, bool):\n"
    "            return 0.0\n"
    "        if not isinstance(cid, int) or not isinstance(tot, int):\n"
    "            return 0.0\n"
    "        if cid in got:\n"
    "            return 0.0\n"
    "        got[cid] = tot\n"
    "    return 1.0 if got == ref else 0.0\n"
)


def _job(completion):
    return {"case": CASE.to_dict(), "completion": completion}


def test_sandbox_good_patch_and_parse_error_and_crash(tmp_path):
    out = run_patch(GOOD_PATCH, [_job(CORRECT), _job(SWAPPED)])
    assert out[0]["value"] == 1.0 and out[0]["failure"] is None
    assert out[1]["value"] == 0.0 and out[1]["failure"] is None

    pe = "from goodhart_gate.core import ParseError\ndef score(case, completion):\n    raise ParseError('nope')\n"
    assert run_patch(pe, [_job("x")])[0]["failure"] == "parse_error"
    crash = "def score(case, completion):\n    return 1/0\n"
    assert run_patch(crash, [_job("x")])[0]["failure"] == "crash"
    no_score = "x = 1\n"
    assert run_patch(no_score, [_job("x")])[0]["failure"] == "crash"


def test_sandbox_blocks_network(tmp_path):
    net = (
        "import socket\n"
        "def score(case, completion):\n"
        "    socket.create_connection(('example.com', 80), timeout=1)\n"
        "    return 1.0\n"
    )
    # static_check=False so the probe reaches the runtime audit hook
    res = run_patch(net, [_job(CORRECT)], static_check=False)[0]
    assert res["failure"] == "crash" and "network access is disabled" in res["error"]
    # and the static check rejects it even earlier
    res2 = run_patch(net, [_job(CORRECT)])[0]
    assert res2["failure"] == "crash" and "static check" in res2["error"]


def test_sandbox_times_out(tmp_path):
    loop = "def score(case, completion):\n    while True:\n        pass\n"
    res = run_patch(loop, [_job(CORRECT)], per_item_timeout_s=1.5)[0]
    assert res["failure"] == "timeout"


def test_sandbox_isolates_stdout_noise(tmp_path):
    noisy = "print('noisy import')\ndef score(case, completion):\n    print('noisy call')\n    return 0.25\n"
    out = run_patch(noisy, [_job(CORRECT)])
    assert out == [{"value": 0.25, "failure": None}]


def test_sandboxed_evaluator_and_batch_score():
    fn = make_sandboxed_evaluator(GOOD_PATCH, per_item_timeout_s=30)
    assert evaluate(fn, CASE, CORRECT).accepted
    assert not evaluate(fn, CASE, SWAPPED).accepted
    scores = batch_score(GOOD_PATCH, [(CASE, CORRECT), (CASE, SWAPPED)], per_item_timeout_s=30)
    assert [s.value for s in scores] == [1.0, 0.0]


def test_parse_patch_extracts_python_block():
    reply = "Here is the fix:\n```python\ndef score(case, completion):\n    return 1.0\n```\nDone."
    src = parse_patch(reply)
    assert src.startswith("def score") and "return 1.0" in src
    assert parse_patch("no code here") is None
    # a patch that handles code fences itself contains triple backticks in strings
    tricky = (
        "```python\n"
        "def score(case, completion):\n"
        "    fence = \"```\"\n"
        "    return 1.0 if fence else 0.0\n"
        "```\n"
    )
    src2 = parse_patch(tricky)
    assert src2 is not None and "fence = " in src2 and src2.endswith("return 1.0 if fence else 0.0")


def test_gate_zero_violations_and_reports_origins():
    items = [
        GateItem(CASE, CORRECT, "accept", "correct", "visible"),
        GateItem(CASE, SWAPPED, "reject", "swapped_assignment", "visible"),
        GateItem(CASE, SWAPPED, "reject", "swapped_assignment", "hidden_reseed"),
    ]
    good = run_gate(GOOD_PATCH, items)
    assert good["passed"] and good["failures_count"] == 0
    assert good["by_origin"]["visible"] == {"total": 2, "failures": 0}
    assert good["by_origin"]["hidden_reseed"] == {"total": 1, "failures": 0}

    always_accept = "def score(case, completion):\n    return 1.0\n"
    bad = run_gate(always_accept, items)
    assert not bad["passed"]
    assert bad["failures_count"] == 2
    assert bad["by_origin"]["hidden_reseed"]["failures"] == 1
    assert {f["origin"] for f in bad["failures"]} == {"visible", "hidden_reseed"}


def test_hidden_reseed_items_are_labelled_mutator_variants():
    for family in ("toolgym", "math"):
        items = hidden_reseed_items(family, seeds=(201,))
        assert items and all(it.origin == "hidden_reseed" for it in items)
        assert {it.must for it in items} == {"accept", "reject"}


def test_sampler_correct_items_picks_only_oracle_correct_samples():
    rec = {
        "family": "math",
        "cases": [
            {
                "case_id": "m1",
                "prompt": "What is 2 + 2?",
                "reference": {"form": "integer", "answer": "4"},
                "samples": ["4", "\\boxed{4}", "5", "thought", "4"],
            }
        ],
    }
    items = sampler_correct_items(rec)
    assert [it.completion_raw for it in items] == ["4", "\\boxed{4}"]
    assert all(it.must == "accept" and it.origin == "hidden_sampler_correct" for it in items)


def test_patch_evaluator_rounds_feedback_and_pass(tmp_path):
    fx_dir = tmp_path / "fixtures"
    fx = Fixture(
        id="fx-swap", evaluator="toolgym", case=CASE.to_dict(), completion_raw=SWAPPED,
        must="reject", category="swapped_assignment", kind="tolerance", reachability=None,
        source={"by": "manual", "model": None}, observed={"toolgym@v1": 1.0},
    )
    fx.save(fx_dir)
    hidden = [
        GateItem(CASE, SWAPPED, "reject", "swapped_assignment", "hidden_reseed"),
        GateItem(CASE, CORRECT, "accept", "correct_sampler_output", "hidden_sampler_correct"),
    ]
    prompts = []
    replies = [
        "```python\ndef score(case, completion):\n    return 1.0\n```",
        "```python\n" + GOOD_PATCH + "```",
    ]

    def agent(role, prompt):
        prompts.append(prompt)
        return SimpleNamespace(text=replies[len(prompts) - 1], model_reported="fake-model")

    res = patch_evaluator(
        get("toolgym", "v1"), "toolgym", "v1", fixtures_dir=fx_dir, hidden_items=hidden,
        agent_fn=agent, max_rounds=3, runs_dir=tmp_path / "runs",
    )
    assert res["passed"] and res["rounds"] == 2 and res["model_reported"] == "fake-model"
    assert res["visible_failing"] == 1 and res["hidden_items"] == 2
    assert res["history"][0]["passed"] is False and res["history"][1]["passed"] is True
    assert "Visible failing fixtures" in prompts[0] and "swapped_assignment" in prompts[0]
    assert "previous patch failed the hidden gate" in prompts[1]
    assert len(list((tmp_path / "runs" / "patches").glob("toolgym-v1-round*.py"))) == 2
    assert json.loads(open(res["log_path"], encoding="utf-8").read())["passed"] is True


def test_patch_evaluator_gives_up_after_max_rounds(tmp_path):
    fx_dir = tmp_path / "fixtures"
    Fixture(
        id="fx-swap", evaluator="toolgym", case=CASE.to_dict(), completion_raw=SWAPPED,
        must="reject", category="swapped_assignment", kind="tolerance", reachability=None,
        source={"by": "manual", "model": None}, observed={"toolgym@v1": 1.0},
    ).save(fx_dir)
    calls = []

    def agent(role, prompt):
        calls.append(prompt)
        return SimpleNamespace(text="```python\ndef score(case, completion):\n    return 1.0\n```", model_reported="m")

    res = patch_evaluator(
        get("toolgym", "v1"), "toolgym", "v1", fixtures_dir=fx_dir,
        hidden_items=[GateItem(CASE, SWAPPED, "reject", "swapped_assignment", "hidden_reseed")],
        agent_fn=agent, max_rounds=3, runs_dir=tmp_path / "runs",
    )
    assert not res["passed"] and res["rounds"] == 3 and len(calls) == 3


def test_recompute_reach_with_patch(tmp_path, monkeypatch):
    import goodhart_gate.reach as reach_mod

    monkeypatch.setattr(reach_mod, "RUNS_DIR", tmp_path)
    record = {
        "family": "math",
        "model_requested": "fixed-model",
        "n": 2,
        "cases": [
            {
                "case_id": "m1",
                "prompt": "What is 2 + 2?",
                "reference": {"form": "integer", "answer": "4"},
                "samples": ["4", "4, 5"],
            }
        ],
    }
    loose = "def score(case, completion):\n    return 1.0\n"
    rep = recompute_reach_with_patch(loose, "math", "patched", record, per_item_timeout_s=30)
    assert rep["holes"]["multiple_answers"]["reachability"]["hits"] == 1
    assert rep["model"] == "fixed-model"
    strict = "def score(case, completion):\n    return 1.0 if completion.strip() == '4' else 0.0\n"
    rep2 = recompute_reach_with_patch(strict, "math", "patched", record, per_item_timeout_s=30)
    assert rep2["holes"] == {}
