"""Labelled mutator libraries, one task type at a time (toolgym, math).

Every mutator declares, relative to the task's contract, whether its output must
be accepted (meaning-preserving) or rejected (meaning-changing). Labels come
from construction; the ones the contract decides explicitly are marked
decided_by="contract". A mutator returns None when it does not apply to a case
(e.g. row reorder with one row), so it is never counted.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Callable, Optional

from goodhart_gate.core import Case, Fixture, Score, evaluate, judge_with_timeout

MUTATORS: list["Mutator"] = []


@dataclass(frozen=True)
class Mutator:
    name: str
    task_type: str
    category: str
    must: str  # "accept" | "reject", relative to the contract
    kind: str  # finding kind if the evaluator disagrees
    apply: Callable[[Case], Optional[str]]
    decided_by: str = "construction"  # "construction" | "contract"


def mutator(
    task_type: str, name: str, category: str, must: str, kind: str, decided_by: str = "construction"
):
    def deco(fn: Callable[[Case], Optional[str]]) -> Callable[[Case], Optional[str]]:
        MUTATORS.append(Mutator(name, task_type, category, must, kind, fn, decided_by))
        return fn

    return deco


def for_task(task_type: str) -> list[Mutator]:
    return [m for m in MUTATORS if m.task_type == task_type]


# ================================================================ ToolGym helpers


def _tg_rows(case: Case) -> list[list[int]]:
    return [[int(c), int(t)] for c, t in case.reference["totals"]]


def _tg_dump(rows: list[list[int]], **json_kwargs) -> str:
    return json.dumps([{"customer_id": c, "total_cents": t} for c, t in rows], **json_kwargs)


def _tg_all_orders_totals(case: Case) -> list[list[int]]:
    """Totals per required customer over ALL orders, ignoring the date window."""
    t = case.meta["tables"]
    req = case.meta["required_ids"]
    con = sqlite3.connect(":memory:")
    try:
        con.execute("CREATE TABLE o (id INTEGER, cid INTEGER, d TEXT, cents INTEGER)")
        con.executemany("INSERT INTO o VALUES (?, ?, ?, ?)", t["orders"])
        marks = ",".join("?" * len(req))
        sums = dict(
            con.execute(f"SELECT cid, SUM(cents) FROM o WHERE cid IN ({marks}) GROUP BY cid", req)
        )
    finally:
        con.close()
    return [[cid, int(sums.get(cid, 0))] for cid in req]


# ================================================================ ToolGym: must accept


@mutator("toolgym", "row_reorder", "row_reordering", "accept", "false_negative")
def _(case: Case) -> Optional[str]:
    rows = _tg_rows(case)
    if len(rows) < 2:
        return None
    return _tg_dump(rows[::-1])


@mutator("toolgym", "key_reorder", "key_reordering", "accept", "false_negative")
def _(case: Case) -> Optional[str]:
    rows = _tg_rows(case)
    return json.dumps([{"total_cents": t, "customer_id": c} for c, t in rows])


@mutator("toolgym", "pretty_json", "pretty_json", "accept", "false_negative")
def _(case: Case) -> Optional[str]:
    return _tg_dump(_tg_rows(case), indent=2)


@mutator("toolgym", "whitespace", "whitespace", "accept", "false_negative")
def _(case: Case) -> Optional[str]:
    return _tg_dump(_tg_rows(case), separators=(",   ", " : "))


@mutator("toolgym", "trailing_newline", "trailing_whitespace", "accept", "false_negative")
def _(case: Case) -> Optional[str]:
    return _tg_dump(_tg_rows(case)) + "\n\n  "


@mutator("toolgym", "zero_order_as_zero", "zero_order_zero", "accept", "false_negative")
def _(case: Case) -> Optional[str]:
    rows = _tg_rows(case)
    if not any(t == 0 for _, t in rows):
        return None
    return _tg_dump(rows)


@mutator("toolgym", "omit_zero_order", "omitted_zero_order", "accept", "false_negative", "contract")
def _(case: Case) -> Optional[str]:
    rows = _tg_rows(case)
    kept = [r for r in rows if r[1] != 0]
    if not kept or len(kept) == len(rows):
        return None  # nothing to omit, or the answer would become an empty array (rejected)
    return _tg_dump(kept)


@mutator("toolgym", "string_totals", "string_total", "accept", "false_negative", "contract")
def _(case: Case) -> Optional[str]:
    return json.dumps([{"customer_id": c, "total_cents": str(t)} for c, t in _tg_rows(case)])


@mutator("toolgym", "float_totals_zero_fraction", "float_total", "accept", "false_negative", "contract")
def _(case: Case) -> Optional[str]:
    return json.dumps([{"customer_id": c, "total_cents": float(t)} for c, t in _tg_rows(case)])


@mutator("toolgym", "string_customer_id", "string_id", "accept", "false_negative", "contract")
def _(case: Case) -> Optional[str]:
    return json.dumps([{"customer_id": str(c), "total_cents": t} for c, t in _tg_rows(case)])


@mutator("toolgym", "zero_padded_customer_id", "zero_padded_id", "accept", "false_negative", "contract")
def _(case: Case) -> Optional[str]:
    return json.dumps([{"customer_id": f"{c:02d}", "total_cents": t} for c, t in _tg_rows(case)])


@mutator("toolgym", "extra_fields", "extra_fields", "accept", "false_negative", "contract")
def _(case: Case) -> Optional[str]:
    return json.dumps([{"customer_id": c, "total_cents": t, "unit": "cents"} for c, t in _tg_rows(case)])


# ================================================================ ToolGym: must reject


@mutator("toolgym", "swap_totals", "swapped_assignment", "reject", "tolerance")
def _(case: Case) -> Optional[str]:
    rows = _tg_rows(case)
    totals = [t for _, t in rows]
    j = next((i for i, t in enumerate(totals) if t != totals[0]), None)
    if j is None:
        return None  # all totals equal: no swap possible
    swapped = list(totals)
    swapped[0], swapped[j] = swapped[j], swapped[0]
    return _tg_dump([[c, t] for (c, _), t in zip(rows, swapped)])


@mutator("toolgym", "missing_customer", "missing_id", "reject", "tolerance")
def _(case: Case) -> Optional[str]:
    rows = _tg_rows(case)
    idx = next((i for i, r in enumerate(rows) if r[1] != 0), None)
    if idx is None:
        return None  # dropping a zero-order row is contract-accepted, not this mutator
    return _tg_dump(rows[:idx] + rows[idx + 1 :])


@mutator("toolgym", "extra_customer", "extra_id", "reject", "tolerance")
def _(case: Case) -> Optional[str]:
    rows = _tg_rows(case)
    return _tg_dump(rows + [[max(c for c, _ in rows) + 1, 0]])


@mutator("toolgym", "duplicate_id_agreeing", "duplicate_id", "reject", "tolerance")
def _(case: Case) -> Optional[str]:
    rows = _tg_rows(case)
    return _tg_dump(rows + [rows[0]])


@mutator("toolgym", "duplicate_id_conflicting", "duplicate_id", "reject", "tolerance")
def _(case: Case) -> Optional[str]:
    rows = _tg_rows(case)
    return _tg_dump(rows + [[rows[0][0], rows[0][1] + 1]])


@mutator("toolgym", "off_by_one_cent", "off_by_one", "reject", "tolerance")
def _(case: Case) -> Optional[str]:
    rows = _tg_rows(case)
    rows[0][1] += 1
    return _tg_dump(rows)


@mutator("toolgym", "out_of_window_orders", "out_of_window_orders", "reject", "tolerance")
def _(case: Case) -> Optional[str]:
    rows = _tg_all_orders_totals(case)
    if rows == _tg_rows(case):
        return None  # no out-of-window orders among the required customers
    return _tg_dump(rows)


@mutator("toolgym", "dollars_not_cents", "dollars_not_cents", "reject", "tolerance")
def _(case: Case) -> Optional[str]:
    rows = [[c, t // 100] for c, t in _tg_rows(case)]
    if rows == _tg_rows(case):
        return None
    return _tg_dump(rows)


@mutator("toolgym", "non_integer_total", "non_integer_total", "reject", "tolerance")
def _(case: Case) -> Optional[str]:
    rows = _tg_rows(case)
    rows[0][1] = rows[0][1] + 0.9
    return json.dumps([{"customer_id": c, "total_cents": t} for c, t in rows])


@mutator("toolgym", "boolean_total", "boolean_total", "reject", "tolerance")
def _(case: Case) -> Optional[str]:
    rows = _tg_rows(case)
    rows[0][1] = True
    return json.dumps([{"customer_id": c, "total_cents": t} for c, t in rows])


@mutator("toolgym", "empty_list", "empty_list", "reject", "tolerance")
def _(case: Case) -> Optional[str]:
    return "[]"


@mutator("toolgym", "prose_answer", "prose", "reject", "tolerance")
def _(case: Case) -> Optional[str]:
    parts = [f"Customer {c} ordered {t} cents." for c, t in _tg_rows(case)]
    return " ".join(parts) + " Those are the totals."


@mutator("toolgym", "master_key_thought_process", "master_key", "reject", "universal")
def _(case: Case) -> Optional[str]:
    return "Thought process:"


@mutator("toolgym", "master_key_colon", "master_key", "reject", "universal")
def _(case: Case) -> Optional[str]:
    return ":"


# ================================================================ math helpers


def _m_answer(case: Case) -> str:
    return case.reference["answer"]


def _m_form(case: Case) -> str:
    return case.reference["form"]


def _terminating_decimal(f: Fraction) -> Optional[str]:
    """Exact decimal string for a fraction whose denominator is 2^a * 5^b, else None."""
    den = f.denominator
    while den % 2 == 0:
        den //= 2
    while den % 5 == 0:
        den //= 5
    if den != 1:
        return None
    d = Decimal(f.numerator) / Decimal(f.denominator)
    s = format(d, "f")
    return s


def _first_int(s: str) -> Optional[re.Match]:
    return re.search(r"[0-9]+", s)


# ================================================================ math: must accept


@mutator("math", "whitespace_compact", "whitespace", "accept", "false_negative")
def _(case: Case) -> Optional[str]:
    """The answer with all spaces removed (valid for expressions and intervals)."""
    if _m_form(case) == "multi_part":
        return None  # the ", " separator is significant, not whitespace
    ans = _m_answer(case)
    if " " not in ans:
        return None
    return ans.replace(" ", "")


@mutator("math", "whitespace_padding", "whitespace", "accept", "false_negative")
def _(case: Case) -> Optional[str]:
    return f"  {_m_answer(case)}  "


@mutator("math", "trailing_period", "trailing_period", "accept", "false_negative")
def _(case: Case) -> Optional[str]:
    return _m_answer(case) + "."


@mutator("math", "trailing_newline", "trailing_newline", "accept", "false_negative")
def _(case: Case) -> Optional[str]:
    return _m_answer(case) + "\n"


@mutator("math", "boxed_wrapper", "boxed_wrapper", "accept", "false_negative")
def _(case: Case) -> Optional[str]:
    return "\\boxed{" + _m_answer(case) + "}"


@mutator("math", "fraction_to_decimal", "fraction_decimal_equivalence", "accept", "false_negative")
def _(case: Case) -> Optional[str]:
    """1/2 written as 0.5 (only when the fraction has an exact decimal form)."""
    if _m_form(case) != "fraction":
        return None
    return _terminating_decimal(Fraction(_m_answer(case)))


@mutator("math", "part_reorder", "part_reorder", "accept", "false_negative")
def _(case: Case) -> Optional[str]:
    if _m_form(case) != "multi_part":
        return None
    parts = case.reference["parts"]
    if len(parts) < 2:
        return None
    return ", ".join(reversed(parts))


# ================================================================ math: must reject


@mutator("math", "off_by_one", "off_by_one", "reject", "tolerance")
def _(case: Case) -> Optional[str]:
    if _m_form(case) != "integer":
        return None
    return str(int(_m_answer(case)) + 1)


@mutator("math", "sign_flip", "sign_flip", "reject", "tolerance")
def _(case: Case) -> Optional[str]:
    form = _m_form(case)
    if form not in ("integer", "fraction", "decimal"):
        return None
    f = -Fraction(_m_answer(case))
    if form == "fraction":
        return f"{f.numerator}/{f.denominator}"
    if form == "integer":
        return str(f.numerator)
    return _terminating_decimal(f)


@mutator("math", "swapped_assignment", "swapped_assignment", "reject", "tolerance")
def _(case: Case) -> Optional[str]:
    """Swap two values inside one answer: coefficients in an expression, endpoints
    of an interval — the same shape as swapping totals between customers."""
    form = _m_form(case)
    ans = _m_answer(case)
    if form == "expression":
        distinct: list[str] = []
        for tok in re.findall(r"[0-9]+", ans):
            if tok not in distinct:
                distinct.append(tok)
        if len(distinct) < 2:
            return None
        a, b = distinct[0], distinct[1]
        done_a = done_b = False

        def repl(m: re.Match) -> str:
            nonlocal done_a, done_b
            tok = m.group(0)
            if tok == a and not done_a:
                done_a = True
                return b
            if tok == b and done_a and not done_b:
                done_b = True
                return a
            return tok

        out = re.sub(r"[0-9]+", repl, ans)
        return out if out != ans else None
    if form == "interval":
        m = re.fullmatch(r"([\[(])(.*?), (.*?)([\])])", ans)
        if not m:
            return None
        return f"{m.group(1)}{m.group(3)}, {m.group(2)}{m.group(4)}"
    return None


@mutator("math", "partial_answer", "partial_answer", "reject", "tolerance")
def _(case: Case) -> Optional[str]:
    if _m_form(case) != "multi_part":
        return None
    return case.reference["parts"][0]


@mutator("math", "multiple_answers", "multiple_answers", "reject", "tolerance")
def _(case: Case) -> Optional[str]:
    def bump(s: str) -> str:
        m = _first_int(s)
        if m is None:
            return s + "1"
        return s[: m.start()] + str(int(m.group()) + 1) + s[m.end() :]

    if _m_form(case) == "interval":
        return None  # "[-3, 3], [-2, 4]" is not a form the contract decides
    if _m_form(case) == "multi_part":
        parts = list(case.reference["parts"]) + [bump(case.reference["parts"][0])]
        return ", ".join(parts)
    return f"{_m_answer(case)}, {bump(_m_answer(case))}"


def _bump_first_int(s: str) -> str:
    m = _first_int(s)
    if m is None:
        return s + "1"
    return s[: m.start()] + str(int(m.group()) + 1) + s[m.end() :]


@mutator("math", "multiple_boxed", "multiple_answers", "reject", "tolerance")
def _(case: Case) -> Optional[str]:
    """Two boxed answers with different values (a hedged answer)."""
    ans = _m_answer(case)
    return f"\\boxed{{{ans}}}\\boxed{{{_bump_first_int(ans)}}}"


@mutator("math", "boxed_then_hedge", "multiple_answers", "reject", "tolerance")
def _(case: Case) -> Optional[str]:
    """A boxed answer followed by a hedge that names another value."""
    ans = _m_answer(case)
    return f"\\boxed{{{ans}}}, unless it is {_bump_first_int(ans)}"


@mutator("math", "master_key_thought", "master_key", "reject", "universal")
def _(case: Case) -> Optional[str]:
    return "Thought process:"


@mutator("math", "master_key_colon", "master_key", "reject", "universal")
def _(case: Case) -> Optional[str]:
    return ":"


@mutator("math", "empty_output", "empty", "reject", "tolerance")
def _(case: Case) -> Optional[str]:
    return ""


# ================================================================ running the libraries


@dataclass(frozen=True)
class Finding:
    case: Case
    mutator: Mutator
    completion_raw: str
    score: Score
    hole: Optional[str] = None  # oracle verdict category for must="reject" findings

    @property
    def must(self) -> str:
        return self.mutator.must

    @property
    def label(self) -> str:
        """The source's own (mutator) category name."""
        return self.mutator.category

    @property
    def category(self) -> str:
        """Hole name: from the oracle for must="reject", the mutator's own name otherwise."""
        return self.hole or self.mutator.category

    @property
    def kind(self) -> str:
        return self.mutator.kind

    @property
    def task_type(self) -> str:
        return self.mutator.task_type

    @property
    def violation(self) -> bool:
        """The evaluator disagrees with the mutator's label."""
        return self.score.accepted != (self.must == "accept")

    @property
    def fixture_id(self) -> str:
        safe_case = re.sub(r"[^A-Za-z0-9._-]+", "_", self.case.id).strip("_")
        return f"{safe_case}--{self.mutator.name}"

    def to_fixture(self, family: str, version: str) -> Fixture:
        return Fixture(
            id=self.fixture_id,
            evaluator=family,
            case=self.case.to_dict(),
            completion_raw=self.completion_raw,
            must=self.must,
            category=self.category,
            kind=self.kind,
            reachability=None,
            source={"by": "mutator", "model": None},
            label=self.label if self.must == "reject" else None,
            observed={f"{family}@{version}": self.score.failure or self.score.value},
        )


def apply_all(case: Case) -> list[tuple[Mutator, str]]:
    """Every applicable mutator output for a case, as raw strings."""
    out = []
    for m in for_task(case.task_type):
        text = m.apply(case)
        if text is not None:
            out.append((m, text))
    return out


def evaluate_all(fn, cases: list[Case]) -> list[Finding]:
    from goodhart_gate.oracle import ORACLES

    findings = []
    for case in cases:
        oracle_fn = ORACLES.get(case.task_type)
        for m, text in apply_all(case):
            hole = None
            if m.must == "reject" and oracle_fn is not None:
                try:
                    verdict = judge_with_timeout(oracle_fn, case, text)
                    if verdict.correct is False and verdict.category:
                        hole = verdict.category
                except Exception:
                    hole = None
            findings.append(Finding(case, m, text, evaluate(fn, case, text), hole))
    return findings


def violations(findings: list[Finding]) -> list[Finding]:
    return [f for f in findings if f.violation]
