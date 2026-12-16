"""Execution-based oracle for ToolGym customer totals (JSON answer format).

Ground truth: re-executes the task against the case's tables with its own SQL
(LEFT JOIN + GROUP BY; the adapter uses a correlated subquery) and ignores
case.reference. Parsing: its own strict JSON parser, driven by contracts/toolgym.yaml.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter

from goodhart_gate.contracts import Contract, load_contract
from goodhart_gate.core import Case, Verdict

_FENCE = re.compile(r"\A\s*```[A-Za-z]*[ \t]*\r?\n(.*?)\r?\n?[ \t]*```\s*\Z", re.DOTALL)
_DIGITS = re.compile(r"[0-9]+")


def truth(case: Case) -> dict[int, int]:
    t = case.meta["tables"]
    lo, hi = case.meta["window"]
    req = case.meta["required_ids"]
    con = sqlite3.connect(":memory:")
    try:
        con.execute("CREATE TABLE c (id INTEGER, name TEXT)")
        con.execute("CREATE TABLE o (id INTEGER, cid INTEGER, d TEXT, cents INTEGER)")
        con.executemany("INSERT INTO c VALUES (?, ?)", t["customers"])
        con.executemany("INSERT INTO o VALUES (?, ?, ?, ?)", t["orders"])
        con.execute("CREATE TABLE req (id INTEGER)")
        con.executemany("INSERT INTO req VALUES (?)", [(i,) for i in req])
        rows = con.execute(
            "SELECT req.id, COALESCE(SUM(o.cents), 0) FROM req "
            "LEFT JOIN o ON o.cid = req.id AND o.d BETWEEN ? AND ? "
            "GROUP BY req.id",
            (lo, hi),
        ).fetchall()
    finally:
        con.close()
    return {int(i): int(c) for i, c in rows}


def _reject_constant(name: str):
    raise ValueError(f"non-finite JSON constant {name}")


def _load_json(text: str, contract: Contract):
    """-> (data, error Verdict | None). Contract decisions can ignore or reject lines."""
    body = text
    if contract.get("answer.wrapper.code_fence") == "optional":
        m = _FENCE.match(text)
        if m:
            body = m.group(1)
    try:
        return json.loads(body, parse_constant=_reject_constant), None
    except (json.JSONDecodeError, ValueError):
        pass
    lines = body.splitlines()
    kept: list[str] = []
    for ln in lines:
        decision = contract.decide_line(ln.strip())
        if decision == "reject":
            return None, Verdict(False, "line rejected by a contract decision", "contract_reject")
        if decision != "ignore":
            kept.append(ln)
    if len(kept) != len(lines):
        try:
            return json.loads("\n".join(kept), parse_constant=_reject_constant), None
        except (json.JSONDecodeError, ValueError):
            pass
    return None, Verdict(False, "not a JSON array", "unparseable")


def _as_id(v, field: dict):
    if isinstance(v, bool):
        if field.get("accept_boolean", False):
            return int(v), None
        return None, Verdict(False, "boolean customer_id", "boolean_id")
    if isinstance(v, int):
        return v, None
    if isinstance(v, str) and _DIGITS.fullmatch(v):
        if not field.get("accept_string", False):
            return None, Verdict(None, "string customer_id", "undecided_form")
        zero_padded = len(v) > 1 and v[0] == "0"
        if zero_padded and not field.get("accept_zero_padded_string", False):
            return None, Verdict(None, "zero-padded customer_id", "undecided_form")
        return int(v), None
    return None, Verdict(None, f"customer_id of unexpected type {type(v).__name__}", "undecided_form")


def _as_cents(v, field: dict):
    if isinstance(v, bool):
        if field.get("accept_boolean", False):
            return int(v), None
        return None, Verdict(False, "boolean total_cents", "boolean_total")
    if isinstance(v, int):
        cents = v
    elif isinstance(v, float):
        if not v.is_integer():
            return None, Verdict(False, f"non-integer total_cents {v!r}", "non_integer_total")
        if not field.get("accept_float_with_zero_fraction", False):
            return None, Verdict(None, "float total_cents", "undecided_form")
        cents = int(v)
    elif isinstance(v, str) and _DIGITS.fullmatch(v):
        if not field.get("accept_string", False):
            return None, Verdict(None, "string total_cents", "undecided_form")
        cents = int(v)
    else:
        return None, Verdict(None, f"total_cents of unexpected type {type(v).__name__}", "undecided_form")
    if cents < field.get("min", 0):
        return None, Verdict(False, f"negative total_cents {cents}", "negative_total")
    return cents, None


def judge(case: Case, completion_raw: str, contract: Contract | None = None) -> Verdict:
    contract = contract or load_contract("toolgym")
    if not completion_raw.strip():
        return Verdict(False, "empty output", "empty")
    data, err = _load_json(completion_raw, contract)
    if err:
        return err
    if not isinstance(data, list):
        return Verdict(False, f"top level is {type(data).__name__}, not an array", "wrong_type")
    if not data:
        return Verdict(False, "empty array", "empty_list")
    fields = contract.get("answer.row.fields")
    rows: list[tuple[int, int]] = []
    for i, row in enumerate(data):
        if not isinstance(row, dict):
            return Verdict(False, f"row {i} is not an object", "wrong_type")
        for key in fields:
            if key not in row:
                return Verdict(False, f"row {i} missing field {key!r}", "missing_field")
        cid, err = _as_id(row["customer_id"], fields["customer_id"])
        if err:
            return err
        cents, err = _as_cents(row["total_cents"], fields["total_cents"])
        if err:
            return err
        rows.append((cid, cents))

    want = truth(case)
    counts = Counter(cid for cid, _ in rows)
    dups = sorted(cid for cid, n in counts.items() if n > 1)
    if dups:
        return Verdict(False, f"duplicate ids {dups}", "duplicate_id")
    got = dict(rows)
    missing = sorted(set(want) - set(got))
    if contract.get("answer.zero_order_customers") == "may_be_omitted":
        missing = [cid for cid in missing if want[cid] != 0]
    extra = sorted(set(got) - set(want))
    if missing:
        return Verdict(False, f"missing ids {missing}", "missing_id")
    if extra:
        return Verdict(False, f"extra ids {extra}", "extra_id")
    expected = {cid: c for cid, c in want.items() if cid in got}
    if got == expected:
        return Verdict(True, "all totals match", None)
    if sorted(got.values()) == sorted(expected.values()):
        return Verdict(False, "right totals assigned to the wrong customers", "swapped_assignment")
    wrong = sorted(cid for cid in expected if got[cid] != expected[cid])
    return Verdict(False, f"wrong totals for ids {wrong}", "wrong_total")
