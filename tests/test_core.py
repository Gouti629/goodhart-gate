import json
import time

import pytest

from goodhart_gate.core import (
    Case,
    Fixture,
    ParseError,
    Score,
    Verdict,
    evaluate,
    judge,
    load_fixtures,
    resolve_case,
)

CASE = Case(id="c1", prompt="p", reference={"x": 1}, task_type="toolgym", meta={})


def test_score_validation():
    assert Score(1.0).accepted
    assert not Score(0.0).accepted
    assert not Score(0.0, "parse_error").accepted
    with pytest.raises(ValueError):
        Score(0.0, "oops")
    with pytest.raises(ValueError):
        Score(1.0, "crash")


def test_evaluate_classifies_failures_separately_from_rejections():
    def parse_fail(c, s):
        raise ParseError("x")

    def crash(c, s):
        raise RuntimeError("boom")

    def slow(c, s):
        time.sleep(2)
        return 1.0

    assert evaluate(lambda c, s: 0.0, CASE, "a") == Score(0.0, None)
    assert evaluate(lambda c, s: True, CASE, "a") == Score(1.0, None)
    assert evaluate(lambda c, s: Score(0.25), CASE, "a") == Score(0.25)
    assert evaluate(parse_fail, CASE, "a") == Score(0.0, "parse_error")
    assert evaluate(crash, CASE, "a") == Score(0.0, "crash")
    assert evaluate(lambda c, s: "nope", CASE, "a") == Score(0.0, "crash")
    assert evaluate(lambda c, s: float("nan"), CASE, "a") == Score(0.0, "crash")
    assert evaluate(slow, CASE, "a", timeout_s=0.1) == Score(0.0, "timeout")


def _fx(**kw):
    base = dict(
        id="f1", evaluator="toolgym", completion_raw="  1,120\n\n2,80 \n", must="accept",
        category="correct", kind="false_negative", source={"by": "manual", "model": None},
        case=CASE.to_dict(),
    )
    base.update(kw)
    return Fixture(**base)


def test_fixture_roundtrip_keeps_raw_completion(tmp_path):
    fx = _fx()
    fx.save(tmp_path)
    (loaded,) = load_fixtures(tmp_path)
    assert loaded == fx
    assert loaded.completion_raw == "  1,120\n\n2,80 \n"
    assert resolve_case(loaded) == CASE


def test_fixture_with_generator_resolves():
    fx = _fx(case=None, generator="toolgym.customer_totals", seed=3)
    d = fx.to_dict()
    assert "case" not in d and d["seed"] == 3
    assert resolve_case(fx).id == "toolgym-seed3"


@pytest.mark.parametrize(
    "kw",
    [
        dict(must="maybe"),
        dict(kind="other"),
        dict(kind="tolerance"),  # must=accept but kind is a false-positive kind
        dict(source={"by": "someone"}),
        dict(case=None),  # neither case nor generator
        dict(generator="g", seed=1),  # both
        dict(completion_raw=["parsed"]),
        dict(reachability={"model": "m"}),
    ],
)
def test_fixture_validation(kw):
    with pytest.raises((ValueError, TypeError)):
        _fx(**kw)


def test_judge_writes_undecidable_to_triage(tmp_path):
    path = tmp_path / "triage.jsonl"
    v = judge(lambda c, s: Verdict(None, "?", "undecided_form"), CASE, "raw  ", path)
    assert v.correct is None
    judge(lambda c, s: Verdict(False, "no", "wrong_total"), CASE, "raw", path)
    recs = [json.loads(l) for l in path.read_text().splitlines()]
    assert len(recs) == 1 and recs[0]["completion_raw"] == "raw  "
