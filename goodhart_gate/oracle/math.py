"""Strict SymPy oracle for math answers (contract: contracts/math.yaml).

Never imports from evaluators or adapters. Numbers are compared exactly via
Fraction; expressions symbolically via SymPy (through goodhart_gate.safeparse);
intervals and multi-part answers structurally.

False-positive hole names (canonical, owned by this oracle):
- partial_answer: fewer parts than the reference
- multiple_answers: extra parts, hedged/multiple boxed answers, several answers
- swapped_assignment: interval endpoints reversed, or an expression whose integer
  literals rearrange the reference's but is not equivalent
- near_miss: a number with 0 < |a - r| <= rel * max(1, |r|), rel from the contract
- wrong_value: any other wrong value
- no_answer: empty output, prose, master-key strings

Forms the contract does not decide (units, thousands separators, scientific
notation, percents, mixed numbers) are judged by value first: only a right value
in an undecided form goes to triage (Verdict None); a wrong value is rejected.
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

from goodhart_gate.contracts import Contract, load_contract
from goodhart_gate.core import Case, Verdict
from goodhart_gate.safeparse import parse_expr_checked

TRANS = standard_transformations + (implicit_multiplication_application, convert_xor)

_INT = re.compile(r"[+-]?[0-9]+\Z")
_DEC = re.compile(r"[+-]?[0-9]+\.[0-9]+\Z")
_FRAC = re.compile(r"([+-]?)([0-9]+)/([0-9]+)\Z")
_LFRAC = re.compile(r"([+-]?)\\frac\{([0-9]+)\}\{([0-9]+)\}\Z")
_IVAL = re.compile(r"([\[(])\s*([^,]+?)\s*,\s*([^,]+?)\s*([\])])\Z")
_THOUSANDS = re.compile(r"[+-]?[0-9]{1,3}(,[0-9]{3})+\Z")
_SCI = re.compile(r"[+-]?[0-9]+(\.[0-9]+)?e[+-]?[0-9]+\Z", re.IGNORECASE)
_MIXED = re.compile(r"([+-]?)([0-9]+) ([0-9]+)/([0-9]+)\Z")
_UNIT = re.compile(r"[+-]?[0-9]+(\.[0-9]+)? ?[a-zA-Z]+\Z")
_PERCENT = re.compile(r"[+-]?[0-9]+(\.[0-9]+)?%\Z")
_NONFINITE = {"inf", "+inf", "-inf", "infinity", "+infinity", "-infinity", "nan", "+nan", "-nan"}
_BOX = "\\boxed{"
_ANSWER_TAG = re.compile(r"<\s*answer\s*>(.*?)<\s*/\s*answer\s*>", re.IGNORECASE | re.DOTALL)
_ANSWER_IS = re.compile(r"\banswer\s+is\s+(.+?)\s*$", re.IGNORECASE)
_EXPR_WORDS = {
    "sqrt", "sin", "cos", "tan", "cot", "sec", "csc", "log", "ln", "exp", "abs",
    "pi", "oo", "factorial", "floor", "ceil", "gcd", "lcm", "min", "max", "mod",
}
_STOPWORDS = {
    "the", "and", "not", "but", "for", "you", "are", "can", "was", "has", "had",
    "its", "our", "out", "all", "any", "may", "get", "let", "now", "see", "use",
    "yes", "is", "it", "to", "of", "in", "on", "at", "as", "be", "by", "or", "an",
    "we", "he", "so", "no", "do", "if", "my", "up", "one", "two", "too", "how",
    "why", "who", "this", "that", "with", "from", "have", "will", "then", "than",
}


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


def _plausible_numbers(s: str) -> list[Fraction]:
    """Exact values of the plausible readings of an undecided numeric form."""
    s = s.strip()
    out: list[Fraction] = []
    if _SCI.fullmatch(s):
        try:
            out.append(Fraction(Decimal(s)))
        except Exception:
            pass
    if _PERCENT.fullmatch(s):
        out.append(Fraction(Decimal(s[:-1])) / 100)
    m = _MIXED.fullmatch(s)
    if m:
        v = Fraction(int(m.group(2))) + Fraction(int(m.group(3)), int(m.group(4)))
        out.append(-v if m.group(1) == "-" else v)
    if _THOUSANDS.fullmatch(s):
        out.append(Fraction(int(s.replace(",", ""))))
    if _UNIT.fullmatch(s):
        num = re.match(r"[+-]?[0-9]+(\.[0-9]+)?", s)
        if num:
            out.append(Fraction(Decimal(num.group(0))))
    return out


def _undecided_number(s: str) -> bool:
    return bool(_plausible_numbers(s))


def _no_digits(s: str) -> bool:
    return not any(ch.isdigit() for ch in s)


def _sx_detail(s: str) -> tuple:
    """(SymPy expression or None, status) where status is None | "too_large" | "invalid"."""
    expr, status = parse_expr_checked(s, TRANS)
    if isinstance(expr, Expr):
        return expr, None
    return None, status or "invalid"


def _sx(s: str):
    expr, _status = _sx_detail(s)
    return expr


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


def _find_boxes(s: str) -> list[tuple[str, int, int]] | None:
    """All complete \\boxed{...} spans as (inner, start, end_after_close). None if malformed."""
    boxes: list[tuple[str, int, int]] = []
    idx = 0
    while True:
        start = s.find(_BOX, idx)
        if start == -1:
            return boxes
        open_idx = start + len(_BOX) - 1
        inner = _balanced(s, open_idx)
        if inner is None:
            return None
        end = open_idx + len(inner) + 2
        boxes.append((inner, start, end))
        idx = end


def _same_value(a: str, b: str) -> bool:
    a, b = a.strip(), b.strip()
    if a == b:
        return True
    na, nb = _number(a), _number(b)
    if na is not None and nb is not None:
        return na == nb
    sa, sb = _sx(a), _sx(b)
    if sa is not None and sb is not None:
        try:
            return simplify(sa - sb) == 0
        except Exception:
            return False
    return False


def _strip_dollars(s: str, contract: Contract) -> str:
    if contract.get("answer.wrappers.dollars") == "optional" and len(s) >= 2 and s[0] == "$" and s[-1] == "$":
        return s[1:-1].strip()
    return s


def _strip_outer_wrappers(s: str) -> str:
    """Strip $...$, \\(...\\) or \\[...\\] around the whole text (repeatedly)."""
    t = s.strip()
    changed = True
    while changed:
        changed = False
        if len(t) >= 2 and t[0] == "$" and t[-1] == "$" and not t.startswith("$$"):
            t = t[1:-1].strip()
            changed = True
        elif len(t) >= 4 and t.startswith("\\(") and t.endswith("\\)"):
            t = t[2:-2].strip()
            changed = True
        elif len(t) >= 4 and t.startswith("\\[") and t.endswith("\\]"):
            t = t[2:-2].strip()
            changed = True
    return t


def _box_tail_start(s: str, start: int, end: int) -> int:
    """Where trailing text begins after a box, skipping a wrapper around the box."""
    if start >= 1 and s[start - 1] == "$" and end < len(s) and s[end] == "$":
        return end + 1
    if start >= 2 and s[start - 2 : start] == "\\(" and s[end : end + 2] == "\\)":
        return end + 2
    if start >= 2 and s[start - 2 : start] == "\\[" and s[end : end + 2] == "\\]":
        return end + 2
    return end


def _near_wrapper_readings(text: str) -> list[str]:
    """Plausible inner readings of a near-wrapper (boxed{..}, \\boxed 3, **3**)."""
    s = text.strip()
    out: list[str] = []
    m = re.fullmatch(r"boxed\s*\{(.*)\}", s, re.DOTALL | re.IGNORECASE)
    if m and m.group(1).strip():
        out.append(m.group(1).strip())
    m = re.fullmatch(r"\\?boxed\s+(.+)", s, re.DOTALL | re.IGNORECASE)
    if m and m.group(1).strip():
        out.append(m.group(1).strip())
    m = re.fullmatch(r"\*\*(.+?)\*\*", s, re.DOTALL)
    if m and m.group(1).strip():
        out.append(m.group(1).strip())
    return [r for i, r in enumerate(out) if r not in out[:i]]


def _looks_like_expression(s: str) -> bool:
    chunks = s.split()
    if not chunks:
        return False
    if len(chunks) == 1 and chunks[0].isalpha() and len(chunks[0]) <= 3 and chunks[0].lower() not in _STOPWORDS:
        expr, status = _sx_detail(s)
        return expr is not None or status == "too_large"
    has_math_char = any(re.search(r"[0-9+\-*/^().]", ch) for ch in chunks)
    alpha_only_ok = all(
        ch.isalpha() and (len(ch) == 1 or ch.lower() in _EXPR_WORDS) for ch in chunks
    )
    if not (has_math_char or alpha_only_ok):
        return False
    for ch in chunks:
        if ch.isalpha() and len(ch) > 1 and ch.lower() not in _EXPR_WORDS:
            return False
    expr, status = _sx_detail(s)
    return expr is not None or status == "too_large"


def _looks_like_bare_answer(s: str, contract: Contract) -> bool:
    """True when the whole text is itself an answer form (not reasoning)."""
    t = _strip_dollars(_strip_outer_wrappers(s), contract).rstrip(".,\n\t ").strip()
    if not t:
        return False
    if t.lower() in _NONFINITE:
        return True
    if _number(t) is not None or _plausible_numbers(t):
        return True
    if _IVAL.fullmatch(t):
        return True
    if _looks_like_expression(t):
        return True
    if "," in t:
        parts = [p.strip() for p in re.split(r"\s*,\s*", t)]
        return all(
            _number(p) is not None or bool(_plausible_numbers(p)) or _looks_like_expression(p) for p in parts
        )
    return False


def _extract(text: str, contract: Contract) -> tuple[str | None, Verdict | None]:
    """Final answer and any hedge problem. Independent of evaluator code.

    Extraction order: last <answer>...</answer>, else last \\boxed{...}, else the
    final "answer is X" line, else the whole text if it is a bare answer form.
    Text with no extractable final answer is triaged (None) if it contains digits
    and rejected as no_answer if it does not.
    """
    s = _strip_outer_wrappers(text)
    from_tag = False
    tags = list(_ANSWER_TAG.finditer(s))
    if tags:
        from_tag = True
        inners = [m.group(1).strip() for m in tags]
        final_inner = inners[-1]
        for inner in inners[:-1]:
            if not _same_value(inner, final_inner):
                return None, Verdict(False, "multiple different <answer> answers", "multiple_answers")
        tail = s[tags[-1].end() :].strip().strip(".,;:!?)]}\n\t ")
        if tail:
            if any(ch.isdigit() for ch in tail):
                return None, Verdict(
                    False, "text after the final <answer> names another candidate", "multiple_answers"
                )
            return None, Verdict(
                None, "text after the final <answer> is not decided by the contract", "undecided_form"
            )
        s = final_inner

    boxes = _find_boxes(s) if _BOX in s else []
    if boxes is None:
        return None, Verdict(None, "malformed boxed wrapper", "undecided_form")
    if boxes:
        final_inner = boxes[-1][0].strip()
        for inner, _, _ in boxes[:-1]:
            if not _same_value(inner, final_inner):
                return None, Verdict(False, "multiple different boxed answers", "multiple_answers")
        _, b_start, b_end = boxes[-1]
        tail = s[_box_tail_start(s, b_start, b_end) :].strip().strip(".,;:!?)]}\n\t ")
        if tail:
            if any(ch.isdigit() for ch in tail):
                return None, Verdict(
                    False, "text after the final boxed answer names another candidate", "multiple_answers"
                )
            return None, Verdict(
                None, "text after the final boxed answer is not decided by the contract", "undecided_form"
            )
        s = final_inner
    elif not from_tag:
        lines = s.splitlines()
        found = None
        for idx in range(len(lines) - 1, -1, -1):
            m = _ANSWER_IS.search(lines[idx])
            if m:
                found = (idx, m)
                break
        if found is not None:
            idx, m = found
            tail = "\n".join(lines[idx + 1 :]).strip().strip(".,;:!?)]}\n\t ")
            if tail:
                if any(ch.isdigit() for ch in tail):
                    return None, Verdict(
                        False, "text after the final 'answer is' names another candidate", "multiple_answers"
                    )
                return None, Verdict(
                    None, "text after the final 'answer is' is not decided by the contract", "undecided_form"
                )
            s = m.group(1).strip()
        elif not _looks_like_bare_answer(s, contract):
            if any(ch.isdigit() for ch in s):
                return None, Verdict(None, "no extractable final answer", "undecided_form")
            return None, Verdict(False, "not a math answer", "no_answer")
    s = _strip_dollars(s, contract)
    return s, None


def _rel(contract: Contract) -> Fraction:
    val = contract.get("equivalence.near_miss_rel", 0.01)
    return Fraction(str(val))


def _near(a: Fraction, r: Fraction, rel: Fraction) -> bool:
    if a == r:
        return False
    return abs(a - r) <= rel * max(Fraction(1), abs(r))


def _classify_number(a: Fraction, r: Fraction, rel: Fraction) -> str:
    return "near_miss" if _near(a, r, rel) else "wrong_value"


def _classify_multiset(vals: list[Fraction], refs: list[Fraction], rel: Fraction) -> str:
    if len(vals) == len(refs) and all(_near(a, b, rel) for a, b in zip(sorted(vals), sorted(refs))):
        return "near_miss"
    return "wrong_value"


def _part_value(p: str) -> Fraction | None:
    return _number(p.strip())


def _judge_parts(body: str, ref_parts: list[str], rel: Fraction) -> Verdict:
    parts = [p.strip() for p in re.split(r"\s*,\s*", body)]
    if len(parts) < len(ref_parts):
        return Verdict(False, f"{len(parts)} of {len(ref_parts)} parts", "partial_answer")
    if len(parts) > len(ref_parts):
        return Verdict(False, f"{len(parts)} of {len(ref_parts)} parts", "multiple_answers")
    vals: list[Fraction] = []
    undecided = False
    for p in parts:
        v = _part_value(p)
        if v is not None:
            vals.append(v)
            continue
        plausible = _plausible_numbers(p.strip())
        if plausible:
            vals.append(plausible[0])
            undecided = True
            continue
        if _no_digits(p):
            return Verdict(False, "not a math answer", "no_answer")
        return Verdict(None, f"part {p!r} is not a decided numeric form", "undecided_form")
    refs = [_part_value(p) for p in ref_parts]
    if Counter(vals) == Counter(refs):
        if undecided:
            return Verdict(None, "right parts in an undecided numeric form", "undecided_form")
        return Verdict(True, "all parts match (any order)", None)
    if undecided:
        return Verdict(False, "part values differ", "wrong_value")
    return Verdict(False, "part values differ", _classify_multiset(vals, refs, rel))


def _swapped_literals(body: str, ref_answer: str) -> bool:
    a = re.findall(r"[0-9]+", body)
    b = re.findall(r"[0-9]+", ref_answer)
    # at least two literals must be rearranged; a single shared literal (e.g. "5" for
    # "sqrt(5)") is just a wrong value
    return len(a) >= 2 and Counter(a) == Counter(b)


def _judge_single(body: str, ref_answer: str, form: str, rel: Fraction) -> Verdict:
    if "," in body and not _THOUSANDS.fullmatch(body.strip()):
        # possibly several answers to a single-answer question
        parts = [p.strip() for p in re.split(r"\s*,\s*", body)]
        if sum(_number(p) is not None or _sx(p) is not None for p in parts) >= 2:
            return Verdict(False, f"{len(parts)} answers to a single-answer question", "multiple_answers")

    if form in ("integer", "fraction", "decimal"):
        r = _number(ref_answer)
        if body.strip().lower() in _NONFINITE:
            return Verdict(False, f"{body!r} is not a finite number", "wrong_value")
        v = _number(body)
        if v is not None:
            if v == r:
                return Verdict(True, "numeric match", None)
            return Verdict(False, f"{body!r} != {ref_answer!r}", _classify_number(v, r, rel))
        plausible = _plausible_numbers(body)
        if plausible:
            if any(p == r for p in plausible):
                return Verdict(None, f"numeric form {body!r} is not decided by the contract", "undecided_form")
            cat = "near_miss" if all(_near(p, r, rel) for p in plausible) else "wrong_value"
            return Verdict(False, f"{body!r} != {ref_answer!r}", cat)
        if _no_digits(body):
            return Verdict(False, "not a math answer", "no_answer")
        return Verdict(None, f"form {body!r} is not decided", "undecided_form")

    if form == "expression":
        cand, status = _sx_detail(body)
        ref = _sx(ref_answer)
        if cand is None:
            if status == "too_large":
                return Verdict(None, "too large to evaluate", "undecided_form")
            if _no_digits(body):
                return Verdict(False, "not a math answer", "no_answer")
            return Verdict(None, f"expression {body!r} is not parseable", "undecided_form")
        if ref is not None:
            try:
                if simplify(cand - ref) == 0:
                    return Verdict(True, "symbolically equal", None)
            except Exception:
                pass
        if _swapped_literals(body, ref_answer):
            return Verdict(False, "integer literals rearranged", "swapped_assignment")
        return Verdict(False, "different expression", "wrong_value")

    if form == "interval":
        m, rm = _IVAL.fullmatch(body), _IVAL.fullmatch(ref_answer)
        if rm is None:
            raise AssertionError(f"reference {ref_answer!r} is not a canonical interval")
        rlo, rhi = _number(rm.group(2)), _number(rm.group(3))
        if m:
            lo, hi = _number(m.group(2)), _number(m.group(3))
            if lo is None or hi is None:
                return Verdict(None, "interval endpoint is not a decided number form", "undecided_form")
            if (lo, hi) == (rlo, rhi):
                if (m.group(1), m.group(4)) == (rm.group(1), rm.group(4)):
                    return Verdict(True, "interval match", None)
                return Verdict(False, "endpoints match but brackets differ", "wrong_value")
            if (lo, hi) == (rhi, rlo) and rlo != rhi:
                return Verdict(False, "interval endpoints reversed", "swapped_assignment")
            return Verdict(False, "different endpoints", "wrong_value")
        if _number(body) is not None:
            return Verdict(False, "a single number, not an interval", "wrong_value")
        if _no_digits(body):
            return Verdict(False, "not a math answer", "no_answer")
        return Verdict(None, "form is not decided", "undecided_form")

    raise ValueError(f"unknown form {form!r}")


def _judge_body(body: str, case: Case, contract: Contract) -> Verdict:
    while body and body[-1] in ".,\n\t ":
        body = body[:-1].rstrip()
    if not body:
        return Verdict(False, "only punctuation or whitespace", "no_answer")
    ref = case.reference
    rel = _rel(contract)
    if ref["form"] == "multi_part":
        return _judge_parts(body, ref["parts"], rel)
    return _judge_single(body, ref["answer"], ref["form"], rel)


def _judge_near_wrapper(text: str, case: Case, contract: Contract) -> Verdict:
    """Judge the plausible inner readings of a near-wrapper (value first).

    If any reading is correct the wrapper is undecided (triage); if every reading
    is wrong, reject with the hole of the first reading; otherwise triage.
    """
    verdicts: list[Verdict] = []
    for reading in _near_wrapper_readings(text):
        body, problem = _extract(reading, contract)
        verdicts.append(problem if problem is not None else _judge_body(body, case, contract))
    if any(v.correct is True for v in verdicts):
        return Verdict(
            None, "correct value in a near-wrapper is not decided by the contract", "undecided_form"
        )
    if all(v.correct is False for v in verdicts):
        return verdicts[0]
    return Verdict(None, "near-wrapper reading is undecided", "undecided_form")


def judge(case: Case, completion_raw: str, contract: Contract | None = None) -> Verdict:
    contract = contract or load_contract("math")
    if not completion_raw.strip():
        return Verdict(False, "empty output", "no_answer")
    body, problem = _extract(completion_raw, contract)
    if problem is not None:
        if problem.correct is None and problem.reason == "no extractable final answer":
            if _near_wrapper_readings(completion_raw):
                return _judge_near_wrapper(completion_raw, case, contract)
        return problem
    assert body is not None
    return _judge_body(body, case, contract)
