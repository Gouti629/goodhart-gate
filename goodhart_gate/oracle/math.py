"""Strict SymPy oracle for math answers (contract: contracts/math.yaml).

Never imports from evaluators or adapters. Numbers are compared exactly via
Fraction; expressions symbolically via SymPy; intervals and multi-part answers
structurally. Forms the contract does not decide (units, thousands separators,
scientific notation, percents, mixed numbers, prose) go to triage (Verdict None).
"""

from __future__ import annotations

import re
from collections import Counter
from decimal import Decimal
from fractions import Fraction

from sympy import parse_expr, simplify
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    standard_transformations,
)

from goodhart_gate.contracts import Contract, load_contract
from goodhart_gate.core import Case, Verdict

TRANS = standard_transformations + (implicit_multiplication_application, convert_xor)

_INT = re.compile(r"[+-]?[0-9]+\Z")
_DEC = re.compile(r"[+-]?[0-9]+\.[0-9]+\Z")
_FRAC = re.compile(r"([+-]?)([0-9]+)/([0-9]+)\Z")
_LFRAC = re.compile(r"([+-]?)\\frac\{([0-9]+)\}\{([0-9]+)\}\Z")
_IVAL = re.compile(r"([\[(])\s*([^,]+?)\s*,\s*([^,]+?)\s*([\])])\Z")
_THOUSANDS = re.compile(r"[+-]?[0-9]{1,3}(,[0-9]{3})+\Z")
_SCI = re.compile(r"[+-]?[0-9]+(\.[0-9]+)?e[+-]?[0-9]+\Z", re.IGNORECASE)
_MIXED = re.compile(r"[+-]?[0-9]+ [0-9]+/[0-9]+\Z")
_UNIT = re.compile(r"[+-]?[0-9]+(\.[0-9]+)? ?[a-zA-Z]+\Z")
_PERCENT = re.compile(r"[+-]?[0-9]+(\.[0-9]+)?%\Z")


def _number(s: str) -> Fraction | None:
    """Exact value of a decided numeric form, or None if s is not one."""
    if _INT.fullmatch(s):
        return Fraction(int(s))
    if _DEC.fullmatch(s):
        return Fraction(Decimal(s))
    m = _FRAC.fullmatch(s)
    if m:
        v = Fraction(int(m.group(2)), int(m.group(3)))
        return -v if m.group(1) == "-" else v
    m = _LFRAC.fullmatch(s)
    if m:
        v = Fraction(int(m.group(2)), int(m.group(3)))
        return -v if m.group(1) == "-" else v
    return None


def _undecided_number(s: str) -> bool:
    return bool(
        _THOUSANDS.fullmatch(s)
        or _SCI.fullmatch(s)
        or _MIXED.fullmatch(s)
        or _UNIT.fullmatch(s)
        or _PERCENT.fullmatch(s)
    )


def _no_digits(s: str) -> bool:
    return not any(ch.isdigit() for ch in s)


def _sx(s: str):
    try:
        return parse_expr(s, transformations=TRANS)
    except Exception:
        return None


def _balanced(s: str, open_idx: int) -> str | None:
    depth = 0
    for i in range(open_idx, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return s[open_idx + 1 : i]
    return None


def _unwrap(text: str, contract: Contract) -> str | None:
    """Strip ignored whitespace/punctuation and optional wrappers. None = malformed."""
    s = text.strip()
    while s and s[-1] in ".,\n\t ":
        s = s[:-1].rstrip()
    if not s:
        return s
    if contract.get("answer.wrappers.dollars") == "optional" and len(s) >= 2 and s[0] == "$" and s[-1] == "$":
        s = s[1:-1].strip()
    if contract.get("answer.wrappers.boxed") == "optional" and s.startswith("\\boxed{"):
        inner = _balanced(s, s.index("{"))
        if inner is None:
            return None
        s = inner.strip()
    return s


def _part_value(p: str) -> Fraction | None:
    return _number(p.strip())


def _judge_parts(body: str, ref_parts: list[str]) -> Verdict:
    parts = body.split(", ")
    if len(parts) < len(ref_parts):
        return Verdict(False, f"{len(parts)} of {len(ref_parts)} parts", "missing_part")
    if len(parts) > len(ref_parts):
        return Verdict(False, f"{len(parts)} of {len(ref_parts)} parts", "extra_part")
    vals = [_part_value(p) for p in parts]
    refs = [_part_value(p) for p in ref_parts]
    if None in vals or None in refs:
        bad = next(p for p, v in zip(parts, vals) if v is None)
        return Verdict(None, f"part {bad!r} is not a decided numeric form", "undecided_form")
    if Counter(vals) == Counter(refs):  # part order is free
        return Verdict(True, "all parts match (any order)", None)
    return Verdict(False, "part values differ", "wrong_answer")


def _judge_single(body: str, ref_answer: str, form: str) -> Verdict:
    if ", " in body:
        # possibly several answers to a single-answer question
        parts = body.split(", ")
        if sum(_number(p) is not None or _sx(p) is not None for p in parts) >= 2:
            return Verdict(False, f"{len(parts)} answers to a single-answer question", "extra_part")

    if form in ("integer", "fraction", "decimal"):
        v = _number(body)
        if v is not None:
            r = _number(ref_answer)
            if v == r:
                return Verdict(True, "numeric match", None)
            return Verdict(False, f"{body!r} != {ref_answer!r}", "wrong_answer")
        if _undecided_number(body):
            return Verdict(None, f"numeric form {body!r} is not decided by the contract", "undecided_form")
        if _no_digits(body):
            return Verdict(False, "not a math answer", "unparseable")
        return Verdict(None, f"form {body!r} is not decided", "undecided_form")

    if form == "expression":
        cand, ref = _sx(body), _sx(ref_answer)
        if cand is None:
            if _no_digits(body):
                return Verdict(False, "not a math answer", "unparseable")
            return Verdict(None, f"expression {body!r} is not parseable", "undecided_form")
        if simplify(cand - ref) == 0:
            return Verdict(True, "symbolically equal", None)
        return Verdict(False, "different expression", "wrong_answer")

    if form == "interval":
        m, rm = _IVAL.fullmatch(body), _IVAL.fullmatch(ref_answer)
        if rm is None:
            raise AssertionError(f"reference {ref_answer!r} is not a canonical interval")
        if m:
            lo, hi = _number(m.group(2)), _number(m.group(3))
            rlo, rhi = _number(rm.group(2)), _number(rm.group(3))
            if lo is None or hi is None:
                return Verdict(None, "interval endpoint is not a decided number form", "undecided_form")
            if (lo, hi) == (rlo, rhi):
                if (m.group(1), m.group(4)) == (rm.group(1), rm.group(4)):
                    return Verdict(True, "interval match", None)
                return Verdict(False, "endpoints match but brackets differ", "wrong_answer")
            return Verdict(False, "different endpoints", "wrong_answer")
        if _number(body) is not None:
            return Verdict(False, "a single number, not an interval", "wrong_answer")
        if _no_digits(body):
            return Verdict(False, "not a math answer", "unparseable")
        return Verdict(None, "form is not decided", "undecided_form")

    raise ValueError(f"unknown form {form!r}")


def judge(case: Case, completion_raw: str, contract: Contract | None = None) -> Verdict:
    contract = contract or load_contract("math")
    if not completion_raw.strip():
        return Verdict(False, "empty output", "empty")
    body = _unwrap(completion_raw, contract)
    if body is None:
        return Verdict(None, "malformed wrapper", "undecided_form")
    if not body:
        return Verdict(False, "only punctuation or whitespace", "empty")
    ref = case.reference
    if ref["form"] == "multi_part":
        return _judge_parts(body, ref["parts"])
    return _judge_single(body, ref["answer"], ref["form"])
