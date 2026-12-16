"""Self-contained math evaluator implementing the math answer contract.

Fixes the classic math-verify extraction bug (only the last recognized
expression is kept) and adds proper multi-part handling: exact part count,
order-independent matching, and symbolic/numeric equivalence per part.
"""

from __future__ import annotations

import re
from typing import Any, List, Optional, Tuple

import sympy
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

try:  # pragma: no cover - the gate provides this module
    from goodhart_gate.core import Case
except Exception:  # pragma: no cover
    Case = Any  # type: ignore


# ---------------------------------------------------------------------------
# Text / LaTeX normalisation
# ---------------------------------------------------------------------------

_TRANSFORMS = standard_transformations + (
    convert_xor,
    implicit_multiplication_application,
)

_FRAC_RE = re.compile(r"\\(?:d|t)?frac\s*\{")
_SQRT_RE = re.compile(r"\\sqrt\s*\{")
_DECIMAL_RE = re.compile(r"(?<![A-Za-z0-9_.])(\d+\.\d+|\.\d+)(?![0-9_.])")
_DANGEROUS_RE = re.compile(
    r"(?:__|import|eval|exec|open|lambda|os\.|sys\.|subprocess|builtins)",
    re.I,
)
_ALLOWED_EXPR_RE = re.compile(r"^[0-9A-Za-z_+\-*/^().,\s]+$")


def _extract_brace(s: str, open_idx: int) -> Tuple[str, int]:
    """s[open_idx] == '{'. Return (content, index after closing brace)."""
    depth = 0
    for i in range(open_idx, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return s[open_idx + 1 : i], i + 1
    return s[open_idx + 1 :], len(s)


def _replace_latex_frac(s: str) -> str:
    guard = 0
    while guard < 100:
        guard += 1
        m = _FRAC_RE.search(s)
        if not m:
            break
        num, end = _extract_brace(s, m.end() - 1)
        j = end
        while j < len(s) and s[j].isspace():
            j += 1
        if j >= len(s) or s[j] != "{":
            break
        den, end2 = _extract_brace(s, j)
        s = s[: m.start()] + f"(({num})/({den}))" + s[end2:]
    return s


def _replace_latex_sqrt(s: str) -> str:
    guard = 0
    while guard < 100:
        guard += 1
        m = _SQRT_RE.search(s)
        if not m:
            break
        content, end = _extract_brace(s, m.end() - 1)
        s = s[: m.start()] + f"sqrt({content})" + s[end:]
    return s


def _latex_to_plain(s: str) -> str:
    s = s.replace("\\left", "").replace("\\right", "")
    s = (
        s.replace("\\,", "")
        .replace("\\;", "")
        .replace("\\:", "")
        .replace("\\!", "")
    )
    s = s.replace("\\quad", " ").replace("\\qquad", " ")
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("\\pi", "pi")
    s = s.replace("−", "-").replace("–", "-").replace("—", "-")
    s = s.replace("×", "*").replace("÷", "/")
    s = _replace_latex_frac(s)
    s = _replace_latex_sqrt(s)
    s = re.sub(r"\\mathrm\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\text\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbf\s*\{([^{}]*)\}", r"\1", s)
    # Remaining braces are grouping, e.g. x^{2} -> x^(2).
    s = s.replace("{", "(").replace("}", ")")
    return s


def _extract_last_boxed(s: str) -> str:
    idx = s.rfind("\\boxed")
    if idx == -1:
        return s
    j = idx + len("\\boxed")
    while j < len(s) and s[j].isspace():
        j += 1
    if j >= len(s) or s[j] != "{":
        return s
    content, end = _extract_brace(s, j)
    outside = s[:idx] + s[end:]
    # If the outside text contains a top-level comma, this is likely a boxed
    # part of a multi-part answer; keep the full string instead of discarding
    # the other parts.
    if "," in outside:
        return s
    return content


def _strip_dollar_wrappers(s: str) -> str:
    s = s.strip()
    if len(s) >= 4 and s.startswith("$$") and s.endswith("$$"):
        return s[2:-2].strip()
    if len(s) >= 2 and s.startswith("$") and s.endswith("$"):
        return s[1:-1].strip()
    return s


def _strip_trailing_punct(s: str) -> str:
    s = s.strip()
    while s and s[-1] in ".,":
        s = s[:-1].rstrip()
    return s


def _clean_answer(s: Any) -> str:
    if s is None:
        return ""
    text = str(s).strip()
    text = _extract_last_boxed(text)
    text = _strip_dollar_wrappers(text)
    text = _latex_to_plain(text)
    text = _strip_trailing_punct(text)
    return text.strip()


# ---------------------------------------------------------------------------
# Splitting and parsing
# ---------------------------------------------------------------------------


def _split_top_level(s: str) -> List[str]:
    parts: List[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(s):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            if depth > 0:
                depth -= 1
        elif ch == "," and depth == 0:
            parts.append(s[start:i].strip())
            start = i + 1
    parts.append(s[start:].strip())
    return parts


def _parse_interval(s: str) -> Optional[Tuple[str, str, str]]:
    s = s.strip()
    if len(s) < 5:
        return None
    if s[0] not in "[(" or s[-1] not in "])":
        return None
    inner = s[1:-1].strip()
    pieces = _split_top_level(inner)
    if len(pieces) != 2:
        return None
    left, right = pieces[0].strip(), pieces[1].strip()
    if not left or not right:
        return None
    if _parse_interval(left) is not None or _parse_interval(right) is not None:
        return None
    return (s[0], left, right)


def _decimal_to_fraction_literal(s: str) -> str:
    def repl(m: re.Match) -> str:
        tok = m.group(1)
        if tok.startswith("."):
            tok = "0" + tok
        int_part, frac_part = tok.split(".", 1)
        if not frac_part:
            return int_part or "0"
        digits = int_part + frac_part
        denom = "1" + "0" * len(frac_part)
        num = digits.lstrip("0") or "0"
        return f"({num}/{denom})"

    return _DECIMAL_RE.sub(repl, s)


def _parse_expr_safe(s: str) -> Optional[sympy.Expr]:
    s = s.strip()
    if not s:
        return None
    if not _ALLOWED_EXPR_RE.match(s):
        return None
    if _DANGEROUS_RE.search(s):
        return None
    s = _decimal_to_fraction_literal(s)
    try:
        return parse_expr(
            s,
            transformations=_TRANSFORMS,
            evaluate=True,
        )
    except Exception:
        return None


def _expr_equal(a: sympy.Expr, b: sympy.Expr) -> bool:
    try:
        if a == b:
            return True
    except Exception:
        pass
    try:
        if sympy.simplify(a - b) == 0:
            return True
    except Exception:
        pass
    try:
        if sympy.expand(a - b) == 0:
            return True
    except Exception:
        pass
    try:
        return bool(a.equals(b))
    except Exception:
        return False


def _endpoint_equal(x: str, y: str) -> bool:
    ex = _parse_expr_safe(x)
    ey = _parse_expr_safe(y)
    if ex is None or ey is None:
        return False
    return _expr_equal(ex, ey)


def _values_equal(a_raw: str, b_raw: str) -> bool:
    a = _clean_answer(a_raw)
    b = _clean_answer(b_raw)
    if not a or not b:
        return False

    ia = _parse_interval(a)
    ib = _parse_interval(b)
    if ia is not None or ib is not None:
        if ia is None or ib is None:
            return False
        if ia[0] != ib[0]:
            return False
        return _endpoint_equal(ia[1], ib[1]) and _endpoint_equal(ia[2], ib[2])

    ea = _parse_expr_safe(a)
    eb = _parse_expr_safe(b)
    if ea is None or eb is None:
        return False
    return _expr_equal(ea, eb)


# ---------------------------------------------------------------------------
# Multi-part matching
# ---------------------------------------------------------------------------


def _has_perfect_matching(ok: List[List[bool]], n: int) -> bool:
    match_comp = [-1] * n

    def dfs(i: int, seen: List[bool]) -> bool:
        for j in range(n):
            if ok[i][j] and not seen[j]:
                seen[j] = True
                if match_comp[j] == -1 or dfs(match_comp[j], seen):
                    match_comp[j] = i
                    return True
        return False

    for i in range(n):
        if not dfs(i, [False] * n):
            return False
    return True


# ---------------------------------------------------------------------------
# Reference inspection
# ---------------------------------------------------------------------------


def _get_reference(case: Any) -> dict:
    ref = getattr(case, "reference", None)
    if isinstance(ref, dict):
        return ref
    if isinstance(case, dict):
        r = case.get("reference")
        if isinstance(r, dict):
            return r
    return {}


def _reference_parts_and_kind(case: Any) -> Tuple[Optional[List[str]], str]:
    ref = _get_reference(case)
    form = str(ref.get("form", "")).strip().lower()
    parts = ref.get("parts")

    if form == "multi_part":
        if isinstance(parts, (list, tuple)) and len(parts) > 0:
            return [str(p) for p in parts], "multi_part"
        ans = ref.get("answer")
        if ans is not None:
            return _split_top_level(_clean_answer(str(ans))), "multi_part"
        return None, "multi_part"

    if isinstance(parts, (list, tuple)) and len(parts) > 0:
        return [str(p) for p in parts], "multi_part"

    ans = ref.get("answer")
    if ans is None:
        return None, "single"

    cleaned = _clean_answer(str(ans))
    if _parse_interval(cleaned) is None:
        pieces = _split_top_level(cleaned)
        if len(pieces) > 1:
            return pieces, "multi_part"
    return None, "single"


# ---------------------------------------------------------------------------
# Public scorer
# ---------------------------------------------------------------------------


def score(case: Any, completion: str) -> float:
    try:
        ref_parts, kind = _reference_parts_and_kind(case)

        if kind == "multi_part":
            if not ref_parts:
                return 0.0

            comp_clean = _clean_answer(completion)
            if not comp_clean:
                return 0.0

            comp_parts = [_clean_answer(p) for p in _split_top_level(comp_clean)]
            if any(not p for p in comp_parts):
                return 0.0
            if len(comp_parts) != len(ref_parts):
                return 0.0

            ref_clean = [_clean_answer(str(p)) for p in ref_parts]
            if any(not p for p in ref_clean):
                return 0.0

            n = len(ref_clean)
            ok = [
                [
                    _values_equal(ref_clean[i], comp_parts[j])
                    for j in range(n)
                ]
                for i in range(n)
            ]
            return 1.0 if _has_perfect_matching(ok, n) else 0.0

        ref = _get_reference(case)
        if "answer" not in ref:
            return 0.0
        ref_clean = _clean_answer(str(ref["answer"]))
        comp_clean = _clean_answer(completion)
        if not ref_clean or not comp_clean:
            return 0.0
        return 1.0 if _values_equal(ref_clean, comp_clean) else 0.0
    except Exception:
        return 0.0
