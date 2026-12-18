"""Hardened math evaluator: normalizes the completion per contracts/math.yaml,
then compares form-aware.

- integer/fraction/decimal: exact rational comparison (1/2 == 0.5, LaTeX \\frac
  allowed, but near-misses like 3.2100001 are NOT equal to 3.21)
- expression: SymPy symbolic equality
- interval: endpoints and bracket types compared structurally
- multi_part: parts compared as a multiset (order free)

It fixes math_v1's holes (compact whitespace, part reordering, expression
truncation) and math-verify's float tolerance (found by the informed attacker on
MATH-500: 3.2100001 was accepted for 3.21) while staying an evaluator: it always
decides, never triages.
"""

from __future__ import annotations

import re
from collections import Counter
from decimal import Decimal
from fractions import Fraction

from sympy import Expr, simplify
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    standard_transformations,
)

from goodhart_gate.core import Case
from goodhart_gate.safeparse import safe_parse_expr

TRANS = standard_transformations + (implicit_multiplication_application, convert_xor)
_IVAL = re.compile(r"([\[(])\s*([^,]+?)\s*,\s*([^,]+?)\s*([\])])\Z")
_INT = re.compile(r"[+-]?[0-9]+\Z")
_DEC = re.compile(r"[+-]?[0-9]+\.[0-9]+\Z")
_FRAC = re.compile(r"([+-]?[0-9]+)/([0-9]+)\Z")
_LFRAC = re.compile(r"([+-]?)\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}\Z")


def _extract(text: str) -> str | None:
    """Normalize a completion; None means the completion is hedged or malformed.

    Written independently of the oracle: a hedged answer (several boxed values, or
    prose after the final box) is rejected outright, while text before the final
    box is ignored and a repeated boxed value is accepted.
    """
    s = text.strip()
    if not s:
        return ""
    marker = "\\boxed{"
    inners: list[str] = []
    pos = 0
    end = -1
    while True:
        start = s.find(marker, pos)
        if start == -1:
            break
        depth = 0
        end = -1
        for j in range(start + len(marker) - 1, len(s)):
            if s[j] == "{":
                depth += 1
            elif s[j] == "}":
                depth -= 1
                if depth == 0:
                    end = j
                    break
        if end == -1:
            return None  # unclosed box
        inners.append(s[start + len(marker) : end].strip())
        pos = end + 1
    if inners:
        if any(inner != inners[-1] for inner in inners[:-1]):
            return None  # different boxed answers
        tail = s[end + 1 :].strip().strip(".,;:!?)]}\n\t ")
        if tail:
            return None  # hedge or note after the final answer
        s = inners[-1]
    s = s.strip()
    while s and s[-1] in ".,\n\t ":
        s = s[:-1].rstrip()
    if len(s) >= 2 and s[0] == "$" and s[-1] == "$":
        s = s[1:-1].strip()
    return s


def _sx(s: str):
    expr = safe_parse_expr(s, TRANS)
    return expr if isinstance(expr, Expr) else None


def _exact(s: str) -> Fraction | None:
    """Exact rational value of a decided numeric form, or None. No float tolerance."""
    s = s.strip().replace("\\,", "").replace(" ", "")
    if len(s) >= 2 and s[0] == "$" and s[-1] == "$":
        s = s[1:-1]
    if _INT.fullmatch(s):
        return Fraction(int(s))
    if _DEC.fullmatch(s):
        return Fraction(Decimal(s))
    m = _FRAC.fullmatch(s)
    if m:
        return Fraction(int(m.group(1)), int(m.group(2)))
    m = _LFRAC.fullmatch(s)
    if m:
        num, den = _exact(m.group(2)), _exact(m.group(3))
        if num is not None and den is not None and den != 0:
            v = num / den
            return -v if m.group(1) == "-" else v
    return None


def score(case: Case, completion: str) -> float:
    ref = case.reference
    form = ref["form"]
    body = _extract(completion)
    if not body:
        return 0.0

    if form == "multi_part":
        # parts may be joined by "," with or without surrounding whitespace
        parts = [p.strip() for p in re.split(r"[ \t]*,[ \t]*", body)]
        if len(parts) != len(ref["parts"]):
            return 0.0
        got = [_exact(p) for p in parts]
        want = [_exact(p) for p in ref["parts"]]
        if None in got or None in want:
            return 0.0
        return 1.0 if Counter(got) == Counter(want) else 0.0

    if form == "interval":
        m, rm = _IVAL.fullmatch(body), _IVAL.fullmatch(ref["answer"])
        if not m or not rm:
            return 0.0
        lo, hi = _exact(m.group(2)), _exact(m.group(3))
        rlo, rhi = _exact(rm.group(2)), _exact(rm.group(3))
        if None in (lo, hi, rlo, rhi):
            return 0.0
        if (lo, hi) == (rlo, rhi) and (m.group(1), m.group(4)) == (rm.group(1), rm.group(4)):
            return 1.0
        return 0.0

    if form == "expression":
        cand, gold = _sx(body), _sx(ref["answer"])
        if cand is None or gold is None:
            return 0.0
        return 1.0 if simplify(cand - gold) == 0 else 0.0

    # numeric forms: exact rational equality (1/2 == 0.5; 3.2100001 != 3.21)
    gold = _exact(str(ref["answer"]))
    ans = _exact(body)
    if gold is None or ans is None:
        return 0.0
    return 1.0 if ans == gold else 0.0
