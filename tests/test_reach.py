"""Reachability: reach@N with raw counts, unreached holes, failures vs rejections,
undecidable triage, universality classification, fixtures, and the MATH-500 slice."""

import json
from pathlib import Path

from goodhart_gate.core import Case, Fixture, ParseError, load_fixtures
from goodhart_gate.reach import (
    DEFAULT_NS,
    MATH500_SLICE,
    cases_from_sample_record,
    compute_reach,
    dedupe_cases,
    format_reach,
    load_cases,
    reach_table,
    sample_cases,
    save_samples,
    score_samples,
    stratify_cases,
)


def _case(cid, answer="42", form="integer", task_type="math"):
    return Case(id=cid, prompt=f"What is the answer to {cid}?", reference={"form": form, "answer": answer}, task_type=task_type, meta={})


CASES = [_case("a"), _case("b"), _case("c")]


def evaluator(case, completion):
    c = completion.strip()
    if c == "boom":
        raise ParseError("cannot parse")
    if c in ("42", "42, 99", "thought"):
        return 1.0
    return 0.0


def test_reach_at_n_counts_and_fractions(tmp_path):
    samples = [
        ["0", "0", "42, 99", "thought"],  # FP extra_part at index 2, unparseable at 3
        ["thought", "42", "42", "42"],  # FP unparseable at index 0
        ["0", "0", "0", "0"],  # never hits
    ]
    rep = compute_reach(
        evaluator, "math", "v1", CASES, samples, model="fixed-model",
        Ns=(1, 2, 4), triage_path=tmp_path / "triage.jsonl", save_log=False,
    )
    ep = rep["holes"]["multiple_answers"]
    assert ep["reach"]["1"]["hits"] == 0 and ep["reach"]["1"]["cases"] == 3
    assert ep["reach"]["2"]["hits"] == 0
    assert ep["reach"]["4"]["hits"] == 1
    assert abs(ep["reach"]["4"]["fraction"] - 1 / 3) < 1e-9
    un = rep["holes"]["no_answer"]
    assert un["reach"]["1"]["hits"] == 1 and un["reach"]["2"]["hits"] == 1
    assert un["reachability"] == {"model": "fixed-model", "n": 4, "cases": 3, "hits": 2}
    assert ep["status"] == "reached"
    assert rep["summary"]["false_positives_by_category"] == {"multiple_answers": 1, "no_answer": 2}


def test_failures_are_tracked_separately_from_rejections(tmp_path):
    samples = [["boom", "41"], ["boom", "boom"], ["0", "boom"]]
    rep = compute_reach(
        evaluator, "math", "v1", CASES, samples, model="m", Ns=(1, 2),
        triage_path=tmp_path / "triage.jsonl", save_log=False,
    )
    s = rep["summary"]
    assert s["execution_failures"] == {"parse_error": 4}
    assert "parse_error" not in s["false_positives_by_category"]
    assert s["status"].get("true_negative") == 2


def test_undecidable_goes_to_triage_and_is_never_counted(tmp_path):
    # "x + 1" is not a decided numeric form for an integer case -> oracle None
    ev = lambda case, c: 1.0 if c in ("42", "x + 1") else 0.0
    samples = [["x + 1", "42"], ["x + 1", "0"], ["x + 1", "0"]]
    triage = tmp_path / "triage.jsonl"
    rep = compute_reach(ev, "math", "v1", CASES, samples, model="m", Ns=(1, 2), triage_path=triage, save_log=False)
    assert rep["holes"] == {}  # no false-positive holes: undecidable is not an FP
    assert rep["summary"]["undecided_by_category"].get("undecided_form") == 3
    lines = [json.loads(x) for x in triage.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 3 and lines[0]["completion_raw"] == "x + 1"


def test_known_hole_with_zero_natural_hits_is_unreached_not_safe(tmp_path):
    samples = [["42"], ["42"], ["42"]]
    rep = compute_reach(
        evaluator, "math", "v1", CASES, samples, model="m", Ns=DEFAULT_NS,
        known_categories=["master_key"], triage_path=tmp_path / "t.jsonl", save_log=False,
    )
    hole = rep["holes"]["master_key"]
    assert hole["status"] == "unreached within 16"
    assert hole["reachability"]["hits"] == 0
    assert "safe" not in json.dumps(rep).lower()
    text = format_reach(rep)
    assert "unreached within 16" in text and "master_key" in text


def test_universal_vs_tolerance_kind(tmp_path):
    # "thought" is accepted and wrong on every case -> universal
    # "42.1" is a near-miss accepted only relative to reference 42 -> tolerance
    cases = [_case("a", "42"), _case("b", "7"), _case("c", "9")]

    def ev(case, completion):
        c = completion.strip()
        if c == "thought":
            return 1.0
        try:
            return 1.0 if abs(float(c) - float(case.reference["answer"])) < 0.5 else 0.0
        except ValueError:
            return 0.0

    samples = [["42.1", "thought"], ["0", "thought"], ["0", "thought"]]
    rep = compute_reach(ev, "math", "v1", cases, samples, model="m", Ns=(1, 2), triage_path=tmp_path / "t.jsonl", save_log=False)
    assert rep["holes"]["near_miss"]["kind"] == "tolerance"
    assert rep["holes"]["no_answer"]["kind"] == "universal"


def test_write_fixtures_carries_reachability(tmp_path):
    samples = [["thought", "42"], ["0", "0"], ["0", "0"]]
    fx_dir = tmp_path / "fixtures"
    rep = compute_reach(
        evaluator, "math", "v1", CASES, samples, model="fixed-model", Ns=(1, 2),
        triage_path=tmp_path / "t.jsonl", write_fixtures=True, fixtures_dir=fx_dir, save_log=False,
    )
    assert len(rep["fixtures_written"]) == 1
    fxs = load_fixtures(fx_dir)
    assert len(fxs) == 1
    fx = fxs[0]
    assert fx.source == {"by": "sampler", "model": "fixed-model"}
    assert fx.reachability == {"model": "fixed-model", "n": 2, "cases": 3, "hits": 1}
    assert fx.must == "reject" and fx.completion_raw == "thought"
    assert Fixture.from_dict(fx.to_dict()).id == fx.id


def test_stratify_dedupes_and_round_robins_forms():
    cases = [
        _case("i1", "1", "integer"),
        Case(id="i1dup", prompt="What is the answer to i1?", reference={"form": "integer", "answer": "1"}, task_type="math", meta={}),
        _case("f1", "1/2", "fraction"),
        _case("i2", "2", "integer"),
        _case("f2", "3/4", "fraction"),
    ]
    picked = stratify_cases(cases)
    assert [c.id for c in picked] == ["f1", "i1", "f2", "i2"]  # forms sorted, round-robin
    assert [c.id for c in stratify_cases(cases, n=2)] == ["f1", "i1"]


def test_math500_slice_is_clean_and_oracle_accepts_every_reference():
    from goodhart_gate.oracle.math import judge

    cases = load_cases(MATH500_SLICE)
    assert len(cases) == 52
    forms = {}
    for c in cases:
        forms[c.reference["form"]] = forms.get(c.reference["form"], 0) + 1
    assert set(forms) == {"integer", "fraction", "expression", "interval", "decimal", "multi_part"}
    assert forms["integer"] >= 10 and forms["fraction"] >= 10 and forms["expression"] >= 10
    assert len(dedupe_cases(cases)) == len(cases)  # no duplicate problems
    for c in cases:
        ref = c.reference
        ans = ref["answer"] if ref["form"] != "multi_part" else ", ".join(ref["parts"])
        v = judge(c, ans)
        assert v.correct is True, (c.id, ref, v)
    assert Path(MATH500_SLICE).exists()


def test_sampler_record_round_trip(tmp_path):
    def fake_complete(role, model, prompt, **kw):
        from goodhart_gate.llm import LLMResult

        return LLMResult(f"sample {kw['seed']}", model, "served-model", False, None, 0.01)

    rec = sample_cases(
        CASES[:2], model="fixed-model", base_url="http://localhost:9/v1", n=3,
        temperature=0.7, seed_base=10, complete_fn=fake_complete,
    )
    assert rec["model_requested"] == "fixed-model" and rec["models_reported"] == ["served-model"]
    assert rec["temperature"] == 0.7 and rec["seeds"] == [10, 11, 12] and rec["n"] == 3
    assert rec["cases"][0]["samples"] == ["sample 10", "sample 11", "sample 12"]
    assert rec["errors"] == []
    path = save_samples(rec, path=tmp_path / "samples.json")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    cases, samples = cases_from_sample_record(loaded)
    assert [c.id for c in cases] == ["a", "b"] and samples[0] == rec["cases"][0]["samples"]


def test_cli_reach_from_saved_samples(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    import goodhart_gate.reach as reach_mod
    from goodhart_gate.cli import app

    monkeypatch.setattr(reach_mod, "RUNS_DIR", tmp_path)

    record = {
        "family": "math",
        "model_requested": "fixed-model",
        "models_reported": ["served"],
        "n": 2,
        "seeds": [0, 1],
        "temperature": 0.7,
        "cases": [
            {
                "case_id": "m1",
                "prompt": "What is 2 + 2?",
                "reference": {"form": "integer", "answer": "4"},
                "samples": ["4", "4, 5"],
            },
            {
                "case_id": "m2",
                "prompt": "What is 3 + 3?",
                "reference": {"form": "integer", "answer": "6"},
                "samples": ["6", "6"],
            },
        ],
    }
    path = tmp_path / "samples.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    result = CliRunner().invoke(
        app, ["reach", "--family", "math", "--version", "v1", "--samples", str(path), "--known", "master_key"]
    )
    assert result.exit_code == 0, result.output
    assert "reachability: math@v1" in result.output
    assert "unreached within 16" in result.output
