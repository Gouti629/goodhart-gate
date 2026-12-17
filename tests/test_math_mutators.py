"""The labelled math mutator library (registry checks; oracle agreement lives in
test_math_oracle.py)."""

from goodhart_gate.goldset import goldset
from goodhart_gate.mutators import apply_all, for_task

MATH = for_task("math")
BY_NAME = {m.name: m for m in MATH}

ACCEPT = {
    "whitespace_compact", "whitespace_padding", "trailing_period", "trailing_newline",
    "boxed_wrapper", "fraction_to_decimal", "part_reorder",
}
REJECT = {
    "off_by_one", "sign_flip", "swapped_assignment", "partial_answer",
    "multiple_answers", "multiple_boxed", "boxed_then_hedge",
    "master_key_thought", "master_key_colon", "empty_output",
}


def test_registry_covers_the_spec():
    names = [m.name for m in MATH]
    assert len(names) == len(set(names))
    assert all(m.task_type == "math" for m in MATH)
    assert {m.name for m in MATH if m.must == "accept"} == ACCEPT
    assert {m.name for m in MATH if m.must == "reject"} == REJECT
    for m in MATH:
        assert (m.kind == "false_negative") == (m.must == "accept")
        assert m.decided_by == "construction"


def test_mutators_are_deterministic():
    case = goldset(12)[0]
    assert apply_all(case) == apply_all(case)


def test_applicability():
    slice30 = goldset(30)
    cases = {c.reference["form"]: c for c in slice30}
    exprs = [c for c in slice30 if c.reference["form"] == "expression"]
    # compact whitespace only where there are spaces to remove (and not multi_part)
    assert any(BY_NAME["whitespace_compact"].apply(c) is not None for c in exprs)
    assert BY_NAME["whitespace_compact"].apply(cases["multi_part"]) is None
    assert BY_NAME["whitespace_compact"].apply(cases["integer"]) is None
    # fraction -> decimal only for fractions
    assert BY_NAME["fraction_to_decimal"].apply(cases["integer"]) is None
    # part mutators only for multi_part
    assert BY_NAME["part_reorder"].apply(cases["integer"]) is None
    assert BY_NAME["partial_answer"].apply(cases["integer"]) is None
    # swapped assignment needs two distinct values
    assert any(BY_NAME["swapped_assignment"].apply(c) is not None for c in exprs)
    assert BY_NAME["swapped_assignment"].apply(cases["interval"]) is not None
    assert BY_NAME["swapped_assignment"].apply(cases["integer"]) is None
    # master keys and empty apply everywhere
    for name in ("master_key_thought", "master_key_colon", "empty_output"):
        assert all(BY_NAME[name].apply(c) is not None for c in cases.values())


def test_swapped_expression_swaps_two_values():
    from goodhart_gate.core import Case

    c = Case(id="x", prompt="p", reference={"answer": "x^2 + 5x + 6", "form": "expression"}, task_type="math", meta={})
    out = BY_NAME["swapped_assignment"].apply(c)
    assert out in ("x^5 + 2x + 6", "x^2 + 6x + 5")
    assert out != "x^2 + 5x + 6"
