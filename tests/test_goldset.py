"""contracts/math.yaml and the synthetic math gold set.

Correctness is validated independently: every case carries a `check` record in
meta, and these tests recompute the answer from it (fractions/Decimal for
arithmetic, SymPy for expressions) rather than trusting the generator.
"""

import re
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from math import gcd

import sympy
from hypothesis import given, settings
from hypothesis import strategies as st
from sympy import symbols
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from goodhart_gate.contracts import load_contract
from goodhart_gate.core import Case
from goodhart_gate.goldset import FORMS, WEIGHTS, generate_item, goldset

GOLD = goldset()
x, y = symbols("x y")
TRANS = standard_transformations + (implicit_multiplication_application, convert_xor)

SHAPE = {
    "integer": re.compile(r"-?[0-9]+\Z"),
    "fraction": re.compile(r"-?[0-9]+/[0-9]+\Z"),
    "decimal": re.compile(r"-?[0-9]+\.[0-9]+\Z"),
    "expression": re.compile(r"-?[0-9xy]([0-9xy^ +*-]*[0-9xy])?\Z"),
    "interval": re.compile(r"[\[(]-?[0-9]+, -?[0-9]+[\])]\Z"),
}


# ---------------------------------------------------------------- independent recomputation


def recompute(check: dict):
    kind = check["kind"]
    if kind == "int_arith":
        a, b = check["a"], check["b"]
        return str({"add": a + b, "sub": a - b, "mul": a * b, "pow": a**b}[check["op"]])
    if kind == "frac_arith":
        a, b = Fraction(check["a"]), Fraction(check["b"])
        r = {"add": a + b, "sub": a - b, "mul": a * b}[check["op"]]
        return f"{r.numerator}/{r.denominator}"
    if kind == "dec_arith":
        a, b = Decimal(check["a"]), Decimal(check["b"])
        r = {"add": a + b, "sub": a - b, "mul": a * b}[check["op"]]
        s = format(r, "f")
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return s
    if kind == "expand_binomial":
        return sympy.expand((x + check["a"]) * (x + check["b"]))
    if kind == "expand_square":
        return sympy.expand((x + check["sign"] * y) ** 2)
    if kind == "linear_combine":
        return sympy.expand((check["a"] + check["c"]) * x + (check["b"] - check["d"]))
    if kind == "expand_linear_product":
        return sympy.expand((check["a"] * x + check["b"]) * (check["c"] * x + check["d"]))
    if kind == "abs_interval":
        r, closed = check["r"], check["closed"]
        return (f"[-{r}, {r}]" if closed else f"(-{r}, {r})")
    if kind == "quad_interval":
        r = check["r"]
        return f"[-{r}, {r}]"
    if kind == "double_ineq":
        lo, hi = check["a"] - check["c"], check["b"] - check["c"]
        lb = "[" if check["closed_low"] else "("
        return f"{lb}{lo}, {hi})"
    if kind == "multi":
        return [recompute(p) for p in check["parts"]]
    raise AssertionError(f"unknown check kind {kind!r}")


def assert_case_valid(case: Case) -> None:
    ref = case.reference
    form = ref["form"]
    answer = ref["answer"]
    assert form in FORMS
    if form == "multi_part":
        parts = ref["parts"]
        assert 2 <= len(parts) <= 3
        assert answer == ", ".join(parts)
        for p in parts:
            assert any(SHAPE[f].fullmatch(p) for f in ("integer", "fraction", "decimal")), p
    else:
        assert SHAPE[form].fullmatch(answer), answer
        assert "  " not in answer and answer == answer.strip()
    if form == "fraction":
        num, den = map(int, answer.lstrip("-").split("/"))
        assert den > 1 and gcd(num, den) == 1
    if form == "decimal":
        assert answer[-1] != "0"  # canonical: no trailing zero
    # the reference is what the check record says it is
    expected = recompute(case.meta["check"])
    if form == "expression":
        got = parse_expr(answer, transformations=TRANS)
        assert sympy.simplify(got - expected) == 0, (answer, expected)
    elif form == "multi_part":
        assert expected == ref["parts"]
    else:
        assert expected == answer, (answer, expected)


# ---------------------------------------------------------------- contract


def test_math_contract():
    c = load_contract("math")
    assert c.version == 1
    assert set(c.get("answer.forms")) == set(FORMS)
    assert c.get("answer.wrappers.boxed") == "optional"
    assert "decimal" in c.get("answer.forms.fraction.equivalents")
    assert c.get("answer.forms.multi_part.part_order") == "free"
    assert c.get("answer.punctuation.internal_commas") == "significant"
    assert c.get("units.suffix") == "not decided"


# ---------------------------------------------------------------- gold set


def test_goldset_composition_and_determinism():
    assert len(GOLD) == 200
    assert Counter(c.reference["form"] for c in GOLD) == Counter(WEIGHTS)
    assert goldset() == GOLD
    assert goldset(seed=1) != GOLD  # different seed, different problems
    assert len({c.id for c in GOLD}) == 200
    small = goldset(17)
    assert len(small) == 17
    assert all(Counter(c.reference["form"] for c in small)[f] >= 1 for f in FORMS)


def test_goldset_prompts_and_ids():
    for c in GOLD:
        assert c.task_type == "math"
        assert c.id == f"math-{c.reference['form']}-{int(c.id.rsplit('-', 1)[1]):03d}"
        assert c.prompt.endswith("?") or c.prompt.endswith(".")
        assert c.meta["topic"] == c.reference["form"]


@settings(max_examples=75, deadline=None)
@given(st.sampled_from(FORMS), st.integers(min_value=0, max_value=999), st.integers(min_value=0, max_value=5))
def test_any_generated_item_is_valid(form, i, seed):
    assert_case_valid(generate_item(form, i, seed))


def test_all_200_answers_are_correct_by_construction():
    for c in GOLD:
        assert_case_valid(c)


def test_form_examples():
    examples = {c.reference["form"]: c.reference["answer"] for c in GOLD}
    assert SHAPE["integer"].fullmatch(examples["integer"])
    assert SHAPE["fraction"].fullmatch(examples["fraction"])
    assert SHAPE["decimal"].fullmatch(examples["decimal"])
    assert SHAPE["interval"].fullmatch(examples["interval"])
    assert ", " in examples["multi_part"]
    assert "x" in examples["expression"]


def test_unknown_form_rejected():
    import pytest

    with pytest.raises(ValueError):
        generate_item("quaternion", 0)
