"""Answer-form classifier: convert a raw math answer string (often LaTeX) into the
canonical reference form of contracts/math.yaml, or None when the contract does not
decide it (thousands separators, base notation, non-numeric endpoints, text, ...).

Used by the MATH-500 slice builder and by the sampler for user-supplied --cases.
"""

from __future__ import annotations

import re
from fractions import Fraction

from sympy import Expr, parse_expr
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    standard_transformations,
)

TRANS = standard_transformations + (implicit_multiplication_application, convert_xor)

FORMS = ("integer", "fraction", "decimal", "expression", "interval", "multi_part")

_INT = re.compile(r"[+-]?[0-9]+\Z")
_DEC = re.compile(r"[+-]?[0-9]+\.[0-9]+\Z")
_FRAC = re.compile(r"([+-]?)([0-9]+)/([0-9]+)\Z")
_LFRAC = re.compile(r"([+-]?)\\d?frac\{([0-9]+)\}\{([0-9]+)\}\Z")
_IVAL = re.compile(r"(?:\\left)?([\[(])(.*?),(.*?)(?:\\right)?([\])])\Z")


def _strip_wrappers(s: str) -> str:
    s = s.strip()
    if s.startswith("$") and s.endswith("$"):
        s = s[1:-1].strip()
    m = re.fullmatch(r"\\boxed\{(.*)\}", s, re.DOTALL)
    if m:
        s = m.group(1).strip()
    while s and s[-1] in ".,":
        s = s[:-1].rstrip()
    return s


def _canonical_number(s: str) -> tuple[str, str] | None:
    """Return (form, canonical) for a numeric answer, or None."""
    s = _strip_wrappers(s).replace("\\,", "").replace(" ", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    if _INT.fullmatch(s):
        return "integer", str(int(s))
    if _DEC.fullmatch(s):
        v = s.lstrip("+")
        whole, frac = v.split(".")
        frac = frac.rstrip("0") or "0"
        return "decimal", f"{whole}.{frac}"
    m = _FRAC.fullmatch(s)
    if m:
        f = Fraction(int(m.group(2)), int(m.group(3)))
        if m.group(1) == "-":
            f = -f
        if f.denominator == 1:
            return "integer", str(f.numerator)
        return "fraction", f"{f.numerator}/{f.denominator}"
    m = _LFRAC.fullmatch(s)
    if m:
        f = Fraction(int(m.group(2)), int(m.group(3)))
        if m.group(1) == "-":
            f = -f
        if f.denominator == 1:
            return "integer", str(f.numerator)
        return "fraction", f"{f.numerator}/{f.denominator}"
    return None


def _latex_to_plain(s: str) -> str:
    """Small LaTeX -> sympy-plain normalizer (fractions, roots, pi, powers, products)."""
    s = _strip_wrappers(s)
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", " ").replace("\\;", " ").replace("\\!", "").replace("\\ ", " ")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\pi", "pi")
    # \sqrt[n]{x} and \sqrt{x} (innermost first)
    for _ in range(8):
        m = re.search(r"\\sqrt\[([^{}]+)\]\{([^{}]*)\}", s)
        if m:
            s = s[: m.start()] + f"(({m.group(2)})**(1/({m.group(1)})))" + s[m.end() :]
            continue
        m = re.search(r"\\sqrt\{([^{}]*)\}", s)
        if m:
            s = s[: m.start()] + f"sqrt({m.group(1)})" + s[m.end() :]
            continue
        break
    # \frac{a}{b} (innermost first)
    for _ in range(12):
        m = re.search(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", s)
        if not m:
            break
        s = s[: m.start()] + f"(({m.group(1)})/({m.group(2)}))" + s[m.end() :]
    if "\\" in s or "{" in s or "}" in s:
        return ""
    s = re.sub(r"\^\{([^{}]*)\}", r"**(\1)", s)
    s = s.replace("^", "**")
    return s.strip()


def _parse_ok(s: str) -> bool:
    if not s or any(ch in s for ch in "=<>_") or "," in s:
        return False
    try:
        expr = parse_expr(s, transformations=TRANS)
    except Exception:
        return False
    return isinstance(expr, Expr)


def classify(answer: str) -> dict | None:
    """Convert a MATH-500 answer to a contract reference dict, or None if not decided."""
    raw = _strip_wrappers(answer)
    if not raw:
        return None

    # interval: [a, b], (a, b), \left( a, b \right) ...
    compact = raw.replace(" ", "").replace("\\,", "")
    if raw.lstrip("\\left").lstrip().startswith(("(", "[")) and "," in raw:
        m = _IVAL.fullmatch(compact)
        if not m:
            return None  # bracketed pair whose endpoints are not decided numbers
        lo, hi = _canonical_number(m.group(2)), _canonical_number(m.group(3))
        if not (lo and hi):
            return None
        return {"form": "interval", "answer": f"{m.group(1)}{lo[1]}, {hi[1]}{m.group(4)}"}

    # thousands separators are undecided by the contract, not a multi-part answer
    if re.fullmatch(r"[+-]?[0-9]{1,3}(,[0-9]{3})+", raw):
        return None

    # multi-part: two or more comma-separated numbers
    parts_raw = [p for p in re.split(r",\s*", raw.replace("\\,", ",")) if p.strip()]
    if len(parts_raw) >= 2:
        parts = [_canonical_number(p) for p in parts_raw]
        if all(parts):
            vals = [p[1] for p in parts]
            return {"form": "multi_part", "answer": ", ".join(vals), "parts": vals}

    num = _canonical_number(raw)
    if num:
        return {"form": num[0], "answer": num[1]}

    plain = _latex_to_plain(raw)
    if _parse_ok(plain):
        return {"form": "expression", "answer": plain}
    return None
