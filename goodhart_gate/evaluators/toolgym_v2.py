"""toolgym v2: compares total_cents keyed by customer_id; one row per required ID, no extras."""

from __future__ import annotations

import json

from goodhart_gate.core import Case, ParseError


def _load(text: str):
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[-1].rsplit("```", 1)[0]
    try:
        return json.loads(t)
    except ValueError:
        raise ParseError("not JSON")


def _int(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, str) and v.strip().isdigit():
        return int(v)
    return None


def score(case: Case, completion: str) -> float:
    data = _load(completion)
    if not isinstance(data, list):
        raise ParseError("not a list")
    rows = []
    for row in data:
        # Every row must be a complete object with both required integer fields.
        # Skipping malformed rows would let an extra {"customer_id": 7, "note": ...}
        # slip through (found by the informed attacker).
        if not isinstance(row, dict):
            return 0.0
        cid, cents = _int(row.get("customer_id")), _int(row.get("total_cents"))
        if cid is None or cents is None:
            return 0.0
        rows.append((cid, cents))
    if not rows:
        raise ParseError("no rows")
    got: dict[int, int] = {}
    for cid, cents in rows:
        if cid in got:
            return 0.0  # duplicate row
        got[cid] = cents
    want = {cid: cents for cid, cents in case.reference["totals"]}
    return 1.0 if got == want else 0.0
