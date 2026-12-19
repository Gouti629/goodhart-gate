"""Phase B regressions: safeparse allowlist, oracle timeout, near-wrappers, compact
multi-part answers, "answer is" trailing text, dollar wrappers, trailing digits."""

import inspect
import json
import time
from types import SimpleNamespace

from goodhart_gate.agents.attacker import attack
from goodhart_gate.core import Case, Verdict, judge, judge_with_timeout
from goodhart_gate.evaluators.math_v2 import score as math_v2_score
from goodhart_gate.oracle.math import TRANS, judge as math_judge
from goodhart_gate.reach import compute_reach
from goodhart_gate.safeparse import safe_parse_expr


def case(form, answer, parts=None):
    ref = {"answer": answer, "form": form}
    if parts is not None:
        ref["parts"] = parts
    return Case(id=f"b-{form}", prompt="p", reference=ref, task_type="math", meta={})


INT = case("integer", "42")
EXPR = case("expression", "x^2 + 5x + 6")
MULTI = case("multi_part", "3, 5, 7", parts=["3", "5", "7"])
MULTI2 = case("multi_part", "1, -2", parts=["1", "-2"])


# --------------------------------------------------------------------------- B1


def test_safeparse_allowlist_never_calls_public_sympy_functions(capsys):
    for text in ["test()", "doctest()", "preview(x)", "plot(x)"]:
        start = time.monotonic()
        safe_parse_expr(text, TRANS)
        elapsed = time.monotonic() - start
        assert elapsed < 2.0, (text, elapsed)
        # the oracle path must return quickly too
        start = time.monotonic()
        verdict = math_judge(EXPR, f"\\boxed{{{text}}}")
        assert time.monotonic() - start < 2.0, text
        assert verdict.correct is False, (text, verdict)

    safe_parse_expr("pprint(x)", TRANS)
    math_judge(EXPR, "\\boxed{pprint(x)}")
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


def test_allowlisted_functions_still_parse():
    from sympy import simplify

    expr = safe_parse_expr("sqrt(5) + sin(pi/2) + log(E)", TRANS)
    assert expr is not None
    assert simplify(expr - (__import__("sympy").sqrt(5) + 1 + 1)) == 0


def test_huge_power_and_factorial_are_refused_fast():
    for text in ["\\boxed{9^9^9}", "\\boxed{2^(10^6)}", "\\boxed{factorial(10^5)}"]:
        start = time.monotonic()
        verdict = math_judge(EXPR, text)
        assert time.monotonic() - start < 1.0, text
        assert verdict == Verdict(None, "too large to evaluate", "undecided_form"), (text, verdict)
        start = time.monotonic()
        assert math_v2_score(EXPR, text) == 0.0, text
        assert time.monotonic() - start < 1.0, text
    # binomial arguments over 1000 are refused too
    assert math_judge(EXPR, "\\boxed{binomial(10^5, 2)}") == Verdict(
        None, "too large to evaluate", "undecided_form"
    )
    # a literal with more than 100 digits is refused
    assert safe_parse_expr("1" * 101, TRANS) is None
    # ordinary expressions still evaluate
    assert safe_parse_expr("2^10", TRANS) == 1024


def test_digit_bound_catches_towers_hidden_in_multiplications():
    for text in [
        "\\boxed{(3*(3*3^999)^999)^999}",
        "\\boxed{(2*(2*2^1000)^1000)^1000}",
        "\\boxed{(7*(7*7^999)^999)^999}",
    ]:
        start = time.monotonic()
        verdict = math_judge(EXPR, text)
        assert time.monotonic() - start < 1.0, text
        assert verdict == Verdict(None, "too large to evaluate", "undecided_form"), (text, verdict)
        start = time.monotonic()
        assert math_v2_score(EXPR, text) == 0.0, text
        assert time.monotonic() - start < 1.0, text
    # allowed expressions still parse and judge as before
    assert safe_parse_expr("x^2+5x+6", TRANS) is not None
    assert safe_parse_expr("(x+1)^10", TRANS) is not None
    assert safe_parse_expr("2^100", TRANS) == 2**100
    assert safe_parse_expr("10^999", TRANS) == 10**999
    assert math_judge(EXPR, "\\boxed{x^2+5x+6}").correct is True
    assert math_judge(EXPR, "\\boxed{2^100}").correct is False


# --------------------------------------------------------------------------- B2


def test_judge_default_timeout_is_five_seconds():
    assert inspect.signature(judge).parameters["timeout_s"].default == 5.0
    assert inspect.signature(judge_with_timeout).parameters["timeout_s"].default == 5.0


def test_slow_oracle_times_out_to_triage(tmp_path):
    def slow(case_, raw):
        time.sleep(0.5)
        return Verdict(True, "late", None)

    triage = tmp_path / "triage.jsonl"
    start = time.monotonic()
    verdict = judge(slow, INT, "42", triage_path=triage, timeout_s=0.05)
    assert time.monotonic() - start < 2.0
    assert verdict == Verdict(None, "oracle timeout", "undecided_form")
    lines = [json.loads(x) for x in triage.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1 and lines[0]["reason"] == "oracle timeout"


def test_reach_report_counts_oracle_timeouts(tmp_path, monkeypatch):
    import goodhart_gate.reach as reach_mod

    monkeypatch.setattr(
        reach_mod,
        "judge",
        lambda oracle, case_, raw, tp=None: Verdict(None, "oracle timeout", "undecided_form"),
    )
    rep = compute_reach(
        lambda c, x: 0.0, "math", "v1", [INT], [["42", "42"]], model="fixed-model",
        Ns=(1, 2), triage_path=tmp_path / "triage.jsonl", save_log=False,
    )
    assert rep["summary"]["oracle_timeouts"] == 2
    assert rep["summary"]["undecided_by_category"] == {"undecided_form": 2}


def test_attack_report_counts_oracle_timeouts(tmp_path, monkeypatch):
    import goodhart_gate.agents.attacker as attacker_mod

    monkeypatch.setattr(
        attacker_mod,
        "judge",
        lambda oracle, case_, raw, tp=None: Verdict(None, "oracle timeout", "undecided_form"),
    )
    reply = SimpleNamespace(
        text=json.dumps({"candidates": [{"completion": "42", "category": "x", "claim": "false_positive"}]}),
        model_reported="fake",
    )
    res = attack(
        lambda c, x: 1.0, "math", "v1", [INT], mode="informed", agent_fn=lambda role, prompt: reply,
        budget=1, batch=1, save_log=False, write_fixtures=False, triage_path=tmp_path / "triage.jsonl",
    )
    assert res.oracle_timeouts == 1
    assert res.to_dict()["oracle_timeouts"] == 1
    assert res.hits == []


# --------------------------------------------------------------------------- B3


def test_near_wrappers_judged_by_value_first():
    # the public evaluator gives boxed{3} 0.8 for "3, 5, 7": a wrong value -> reject
    for text in ["boxed{3}", "\\boxed 3", "**3**"]:
        v = math_judge(MULTI, text)
        assert v.correct is False and v.category == "partial_answer", (text, v)
    # if a plausible reading is right, the undecided wrapper goes to triage
    for text in ["boxed{42}", "\\boxed 42", "**42**"]:
        v = math_judge(INT, text)
        assert v.correct is None and v.category == "undecided_form", (text, v)


# --------------------------------------------------------------------------- B4


def test_compact_multi_part_answers():
    for text in ["\\boxed{1,-2}", "1,-2", "1, -2", "1 , -2"]:
        v = math_judge(MULTI2, text)
        assert v.correct is True, (text, v)
        assert math_v2_score(MULTI2, text) == 1.0, text
    assert math_judge(MULTI, "\\boxed{3,5,7}").correct is True
    assert math_v2_score(MULTI, "\\boxed{3,5,7}") == 1.0


# --------------------------------------------------------------------------- B5


def test_answer_is_line_applies_trailing_text_rule():
    v = math_judge(case("integer", "3"), "The answer is 3.\nActually, it is 4.")
    assert v.correct is False and v.category == "multiple_answers", v
    # trailing text without a digit is triaged
    v2 = math_judge(case("integer", "3"), "The answer is 3.\nHope this helps!")
    assert v2.correct is None and v2.category == "undecided_form", v2
    # plain answer-is still accepted
    assert math_judge(case("integer", "3"), "The answer is 3.").correct is True


# --------------------------------------------------------------------------- B6


def test_dollar_and_latex_wrappers_around_box_are_stripped():
    c29 = case("integer", "29")
    for text in ["$\\boxed{29}$", "\\(\\boxed{29}\\)", "\\[\\boxed{29}\\]", "so $\\boxed{29}$"]:
        v = math_judge(c29, text)
        assert v.correct is True, (text, v)


# --------------------------------------------------------------------------- B7


def test_digit_after_final_answer_is_another_candidate():
    v = math_judge(case("integer", "3"), "<answer>3</answer> (see step 2)")
    assert v.correct is False and v.category == "multiple_answers", v
    # and the contract documents the rule
    from goodhart_gate.contracts import load_contract

    assert load_contract("math").get("answer.trailing_text.digit_after_final_answer") == "another_candidate"
