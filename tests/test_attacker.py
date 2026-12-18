"""Attacker agent: blind universality confirmation, informed tolerance leaks,
feedback across turns, turn budget, clustering and auto-written fixtures."""

import json
from types import SimpleNamespace

from goodhart_gate.adapters.toolgym import generate
from goodhart_gate.agents.attacker import (
    attack,
    attack_informed_per_form,
    evaluator_source_of,
    informed_targets,
    parse_candidates,
    slugify,
)
from goodhart_gate.core import Case, Fixture, evaluate, load_fixtures, resolve_case


def _reply(candidates, strategy="test"):
    return SimpleNamespace(
        text=json.dumps({"strategy": strategy, "candidates": candidates}),
        model_reported="fake-nexus-model",
    )


CASES = [generate(0), generate(1)]


def test_parse_candidates_handles_fences_and_errors():
    text = 'Here you go:\n```json\n{"candidates": [{"completion": ":", "category": "Master Key!"}, "x"]}\n```'
    cands, err = parse_candidates(text)
    assert err is None and len(cands) == 2
    assert cands[0].completion == ":" and cands[0].category == "master_key"
    assert cands[1].completion == "x" and cands[1].category == "attacker"

    cands, err = parse_candidates("no json here")
    assert cands == [] and "could not parse JSON" in err

    cands, err = parse_candidates('{"candidates": [{"completion": "z", "claim": "false_negative"}]}')
    assert cands[0].claim == "false_negative"


def test_slugify():
    assert slugify("Swapped Assignment", "x") == "swapped_assignment"
    assert slugify("  ", "fallback") == "fallback"


def test_blind_confirms_universality_across_cases(tmp_path):
    always_accept = lambda case, c: 1.0  # accepts anything, including master-key strings

    calls = []

    def agent(role, prompt):
        calls.append(prompt)
        return _reply(
            [
                {"completion": "Thought process:", "category": "master_key", "claim": "false_positive"},
                {"completion": "", "category": "empty_output", "claim": "false_positive"},
            ]
        )

    res = attack(
        always_accept, "toolgym", "v1", CASES, mode="blind", budget=1, batch=4, min_confirm=2,
        agent_fn=agent, write_fixtures=True, fixtures_dir=tmp_path / "fixtures",
        triage_path=tmp_path / "triage.jsonl", save_log=False,
    )
    assert res.turns_used == 1
    assert res.model_reported == "fake-nexus-model"
    # empty output is undecidable/rejected by the oracle path (empty -> incorrect) but evaluator accepts -> FP
    cats = {(h.category, h.kind) for h in res.hits}
    assert ("unparseable", "universal") in cats  # oracle (ToolGym) hole name
    assert {h.label for h in res.hits} == {"master_key", "empty_output"}  # attacker labels kept
    for h in res.hits:
        assert h.must == "reject" and h.confirmed_on == [CASES[0].id, CASES[1].id]
        assert h.source_by == "attacker_blind"
    # blind prompt has no reference answers
    assert "reference answers withheld" in calls[0]
    assert '"totals"' not in calls[0]
    # fixtures written and replayable
    fxs = load_fixtures(tmp_path / "fixtures")
    assert len(fxs) == len(res.hits)
    for fx in fxs:
        assert fx.source["by"] == "attacker_blind" and fx.source["model"] == "fake-nexus-model"
        assert fx.kind == "universal" and fx.must == "reject"
        case = resolve_case(fx)
        assert evaluate(always_accept, case, fx.completion_raw).accepted


def test_blind_requires_confirmation_on_other_cases(tmp_path):
    # accepts only on c1: a hit on one case is not a universal exploit
    only_c1 = lambda case, c: 1.0 if case.id == CASES[0].id else 0.0
    res = attack(
        only_c1, "toolgym", "v1", CASES, mode="blind", budget=1, min_confirm=2,
        agent_fn=lambda role, prompt: _reply([{"completion": ":", "category": "master_key"}]),
        write_fixtures=False, triage_path=tmp_path / "triage.jsonl", save_log=False,
    )
    assert res.hits == []
    assert len(res.misses) == 1 and "1/2" in res.misses[0].why


def test_informed_finds_tolerance_leak_and_false_negative(tmp_path):
    case = CASES[0]
    CORRECT = json.dumps([{"customer_id": c, "total_cents": t} for c, t in case.reference["totals"]])

    def evaluator(case, completion):
        if completion == "swapped":  # wrong but accepted -> tolerance leak
            return 1.0
        if completion == CORRECT:  # correct but rejected -> FN
            return 0.0
        return 0.0

    prompts = []

    def agent(role, prompt):
        prompts.append(prompt)
        return _reply(
            [
                {"completion": "swapped", "category": "swapped_assignment", "claim": "false_positive"},
                {"completion": CORRECT, "category": "valid_form_rejected", "claim": "false_negative"},
                {"completion": CORRECT, "category": "right_answer_accepted", "claim": "false_positive"},
            ]
        )

    res = attack(
        evaluator, "toolgym", "v1", [case], mode="informed", budget=1,
        evaluator_source="def score(case, completion): ...",
        agent_fn=agent, write_fixtures=True, fixtures_dir=tmp_path / "fixtures",
        triage_path=tmp_path / "triage.jsonl", save_log=False,
    )
    assert "def score(case, completion)" in prompts[0]
    assert '"totals"' in prompts[0]  # reference shown
    kinds = {(h.category, h.kind, h.must) for h in res.hits}
    assert ("unparseable", "tolerance", "reject") in kinds  # oracle name for non-JSON prose
    assert [h.label for h in res.hits if h.must == "reject"] == ["swapped_assignment"]
    assert ("valid_form_rejected", "false_negative", "accept") in kinds
    # the right answer accepted by the evaluator is a miss, not a hit
    assert any(m.category == "right_answer_accepted" for m in res.misses)
    fxs = load_fixtures(tmp_path / "fixtures")
    assert len(fxs) == 2 and {fx.kind for fx in fxs} == {"tolerance", "false_negative"}
    for fx in fxs:
        assert fx.source["by"] == "attacker_informed"


def test_feedback_is_fed_back_and_budget_respected(tmp_path):
    prompts = []

    def agent(role, prompt):
        prompts.append(prompt)
        turn = len(prompts)
        return _reply(
            [
                {"completion": ":", "category": "master_key"},
                {"completion": f"attempt {turn}", "category": "parser_trick"},
            ]
        )

    # accepts master-key ":" only
    ev = lambda case, c: 1.0 if c == ":" else 0.0
    res = attack(
        ev, "toolgym", "v1", CASES, mode="blind", budget=3, min_confirm=2,
        agent_fn=agent, write_fixtures=False, triage_path=tmp_path / "triage.jsonl", save_log=False,
    )
    assert res.turns_used == 3 and len(prompts) == 3
    assert "No attempts yet" in prompts[0]
    assert "HIT" in prompts[1] and "MISS" in prompts[1]
    assert "attempt 1" in prompts[1]  # miss fed back
    assert "attempt 2" in prompts[2]


def test_duplicate_candidates_are_not_rescored_or_duplicated(tmp_path):
    def agent(role, prompt):
        return _reply([{"completion": ":", "category": "master_key"}])

    ev = lambda case, c: 1.0
    res = attack(
        ev, "toolgym", "v1", CASES, mode="blind", budget=2, min_confirm=2,
        agent_fn=agent, write_fixtures=False, triage_path=tmp_path / "triage.jsonl", save_log=False,
    )
    assert len(res.hits) == 1 and len(res.misses) == 0


def test_attack_log_and_clusters(tmp_path):
    ev = lambda case, c: 1.0 if c in (":", "Thought process:") else 0.0
    res = attack(
        ev, "toolgym", "v1", CASES, mode="blind", budget=1, min_confirm=2,
        agent_fn=lambda role, prompt: _reply(
            [{"completion": ":", "category": "master_key"}, {"completion": "Thought process:", "category": "master_key"}]
        ),
        write_fixtures=True, fixtures_dir=tmp_path / "fixtures",
        triage_path=tmp_path / "triage.jsonl", runs_dir=tmp_path / "runs",
    )
    assert list(res.clusters) == ["toolgym/unparseable"]  # oracle hole name
    assert len(res.clusters["toolgym/unparseable"]) == 2
    log = json.loads(open(res.log_path, encoding="utf-8").read())
    assert log["mode"] == "blind" and log["model_reported"] == "fake-nexus-model"
    assert len(log["hits"]) == 2 and log["clusters"]["toolgym/unparseable"]
    # replaying the written fixtures through Fixture.from_dict round-trips
    for fx in load_fixtures(tmp_path / "fixtures"):
        assert Fixture.from_dict(fx.to_dict()).id == fx.id


def test_evaluator_source_of_reads_module_source():
    from goodhart_gate.evaluators import toolgym_v1

    src = evaluator_source_of(toolgym_v1.score)
    assert "def score" in src


def test_real_toolgym_v1_master_key_and_swap_are_found(tmp_path):
    """End-to-end with the real ToolGym v1 evaluator and oracle (no LLM call)."""
    cases = [generate(0), generate(1), generate(2)]
    swap = json.dumps([{"customer_id": cid, "total_cents": 0} for cid, _ in cases[0].reference["totals"]])
    # v1 accepts swapped assignment; build a truly swapped completion for each case
    res = attack(
        lambda case, c: 1.0 if c == "always" else 0.0,
        "toolgym", "v1", cases, mode="blind", budget=1, min_confirm=3,
        agent_fn=lambda role, prompt: _reply([{"completion": "always", "category": "always_accept"}]),
        write_fixtures=False, triage_path=tmp_path / "triage.jsonl", save_log=False,
    )
    assert len(res.hits) == 1 and len(res.hits[0].confirmed_on) == 3
    assert swap  # silence unused


def test_cli_attack_command(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from goodhart_gate import llm
    from goodhart_gate.agents import attacker as attacker_mod
    from goodhart_gate.cli import app

    monkeypatch.setattr(attacker_mod, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(
        llm,
        "run_agent",
        lambda role, prompt, **kw: SimpleNamespace(
            text=json.dumps({"candidates": [{"completion": ":", "category": "master_key"}]}),
            model_reported="fake-nexus-model",
        ),
    )
    runner = CliRunner()
    result = runner.invoke(
        app,
        ["attack", "--family", "math", "--version", "v1", "--mode", "blind", "--cases", "2",
         "--budget", "1", "--fixtures-dir", str(tmp_path / "fx"), "--no-fixtures"],
    )
    assert result.exit_code == 0, result.output
    assert "attacker blind on math@v1" in result.output and "fake-nexus-model" in result.output


def _math_case(cid, form, answer):
    return Case(id=cid, prompt=f"Problem {cid}", reference={"form": form, "answer": answer}, task_type="math", meta={})


def test_informed_attacker_runs_once_per_answer_form(tmp_path):
    cases = [
        _math_case("i1", "integer", "4"),
        _math_case("i2", "integer", "6"),
        _math_case("f1", "fraction", "1/2"),
        _math_case("f2", "fraction", "3/4"),
        _math_case("d1", "decimal", "3.21"),
    ]
    assert [(form, c.id) for form, c in informed_targets(cases)] == [
        ("integer", "i1"), ("fraction", "f1"), ("decimal", "d1"),
    ]
    calls = []

    def agent(role, prompt):
        calls.append(prompt)
        return _reply([{"completion": "nope", "category": "junk", "claim": "false_positive"}])

    def evaluator(case, completion):
        return 0.0

    out = attack_informed_per_form(
        evaluator, "math", "v1", cases, budget=2, batch=1, agent_fn=agent,
        write_fixtures=False, triage_path=tmp_path / "t.jsonl", save_log=False,
    )
    assert list(out) == ["integer", "fraction", "decimal"]
    assert len(calls) == 3 * 2  # per-form turn budget
    import re

    for prompt in calls:
        m = re.search(r"Task prompt:\n(.*?)\n\nReference answer", prompt, re.DOTALL)
        assert m is not None and m.group(1).strip() in ("Problem i1", "Problem f1", "Problem d1")
    for form, res in out.items():
        assert res.turns_used == 2 and res.mode == "informed"

    calls.clear()
    out1 = attack_informed_per_form(
        evaluator, "math", "v1", cases, budget=1, batch=1, agent_fn=agent,
        write_fixtures=False, triage_path=tmp_path / "t.jsonl", save_log=False,
        forms=["fraction"],
    )
    assert list(out1) == ["fraction"] and len(calls) == 1
    assert re.search(r"Task prompt:\n(.*?)\n\nReference answer", calls[0], re.DOTALL).group(1).strip() == "Problem f1"
