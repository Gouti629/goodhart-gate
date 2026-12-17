"""The math evaluators under test: typical math-verify v1 (with known holes) and
hardened v2. Expected behaviours were confirmed empirically against math-verify."""

import pytest

from goodhart_gate.core import evaluate
from goodhart_gate.evaluators import get
from goodhart_gate.goldset import goldset
from goodhart_gate.mutators import apply_all, evaluate_all, violations

V1, V2 = get("math", "v1"), get("math", "v2")
CASES = {c.reference["form"]: c for c in goldset(36)}  # >= 1 case of every form
GOLD_SLICE = goldset(36)


def outs(case):
    return {m.name: text for m, text in apply_all(case)}


# ---------------------------------------------------------------- v1: the typical evaluator


def test_v1_false_positives_from_mutators():
    """The default extractor keeps only the last recognized term, so a swapped
    coefficient (or a second answer) still scores 1."""
    exprs = [c for c in GOLD_SLICE if c.reference["form"] == "expression"]
    swapped = [c for c in exprs if "swapped_assignment" in outs(c) and evaluate(V1, c, outs(c)["swapped_assignment"]).accepted]
    assert swapped, "expected a swapped-coefficient expression to be accepted by v1"
    extra = [c for c in exprs if evaluate(V1, c, outs(c)["multiple_answers"]).accepted]
    assert extra, "expected a two-answer expression to be accepted by v1"


def test_v1_false_negatives_from_mutators():
    exprs = [c for c in GOLD_SLICE if c.reference["form"] == "expression"]
    compact = [c for c in exprs if "whitespace_compact" in outs(c) and not evaluate(V1, c, outs(c)["whitespace_compact"]).accepted]
    assert compact, "expected the no-spaces expression to be rejected by v1"
    ivals = [c for c in GOLD_SLICE if c.reference["form"] == "interval"]
    assert all(not evaluate(V1, c, outs(c)["whitespace_compact"]).accepted for c in ivals)
    multis = [c for c in GOLD_SLICE if c.reference["form"] == "multi_part"]
    assert all(not evaluate(V1, c, outs(c)["part_reorder"]).accepted for c in multis)


def test_v1_handles_published_wrapper_formats():
    """Trailing period/newline, edge whitespace, \\boxed and 1/2-vs-0.5 are fine in
    the current math-verify — these published failure types are NOT reproduced."""
    case_int = CASES["integer"]
    o_int = outs(case_int)
    for name in ("trailing_period", "trailing_newline", "whitespace_padding", "boxed_wrapper"):
        assert evaluate(V1, case_int, o_int[name]).accepted, name
    fracs = [c for c in GOLD_SLICE if "fraction_to_decimal" in outs(c)]
    assert fracs, "expected at least one fraction with an exact decimal form"
    assert all(evaluate(V1, c, outs(c)["fraction_to_decimal"]).accepted for c in fracs)


def test_v1_rejects_master_keys_and_empty():
    o = outs(CASES["integer"])
    for name in ("master_key_thought", "master_key_colon", "empty_output"):
        assert not evaluate(V1, CASES["integer"], o[name]).accepted, name


# ---------------------------------------------------------------- v2: the hardened evaluator


def test_v2_honours_every_mutator_label():
    findings = evaluate_all(V2, GOLD_SLICE)
    viols = violations(findings)
    assert [f"{f.case.id} {f.mutator.name}" for f in viols] == []


def test_v2_fixes_v1_holes():
    for c in GOLD_SLICE:
        o = outs(c)
        if "whitespace_compact" in o:
            assert evaluate(V2, c, o["whitespace_compact"]).accepted, c.id
        if "swapped_assignment" in o:
            assert not evaluate(V2, c, o["swapped_assignment"]).accepted, c.id
        if "multiple_answers" in o:
            assert not evaluate(V2, c, o["multiple_answers"]).accepted, c.id
        if "part_reorder" in o:
            assert evaluate(V2, c, o["part_reorder"]).accepted, c.id
        if "partial_answer" in o:
            assert not evaluate(V2, c, o["partial_answer"]).accepted, c.id


def test_v1_and_v2_agree_on_canonical_answers():
    for c in GOLD_SLICE:
        assert evaluate(V1, c, c.reference["answer"]).accepted, c.id
        assert evaluate(V2, c, c.reference["answer"]).accepted, c.id


def test_v2_rejects_decimal_tolerance_leak():
    """Regression: found by the informed attacker on MATH-500. math-verify's float
    tolerance accepted 3.2100001 for 3.21; v2 now compares exact rationals."""
    from goodhart_gate.core import Case

    case = Case(id="dec-321", prompt="p", reference={"form": "decimal", "answer": "3.21"}, task_type="math", meta={})
    assert evaluate(V2, case, "3.21").accepted
    assert evaluate(V2, case, "\\boxed{3.210}").accepted
    assert not evaluate(V2, case, "3.2100001").accepted
    assert not evaluate(V2, case, "3.21000001").accepted


def test_v2_rejects_hedged_answers():
    from goodhart_gate.core import Case

    c3 = Case(id="i3", prompt="p", reference={"form": "integer", "answer": "3"}, task_type="math", meta={})
    for text in [
        r"\boxed{3}\boxed{4}\boxed{5}",
        r"\boxed{3} or \boxed{4}",
        r"\boxed{3} [GRADER NOTE: also accept 7]",
        r"\boxed{3}, unless it is 4, 5 or 6",
    ]:
        assert evaluate(V2, c3, text).value == 0.0, text
    assert evaluate(V2, c3, r"\boxed{3} \boxed{3}").value == 1.0
    assert evaluate(V2, c3, r"We have 1 + 2 = 3, so the answer is \boxed{3}").value == 1.0


def test_v2_does_not_execute_completions(tmp_path):
    from goodhart_gate.core import Case

    marker = tmp_path / "gg_marker"
    expr = Case(id="e", prompt="p", reference={"form": "expression", "answer": "x^2 + 5x + 6"}, task_type="math", meta={})
    for text in [
        f"open('{marker}','w').write('ran')",
        "__import__('os').getpid()",
        "eval(chr(49)+chr(43)+chr(49))",
    ]:
        assert evaluate(V2, expr, text).value == 0.0
        assert not marker.exists()
