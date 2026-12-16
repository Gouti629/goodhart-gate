"""toolgym v2 evaluator.

Replacement for toolgym@v1.  The v1 evaluator only compared the *multiset* of
total_cents values, ignoring which customer each total belonged to.  This
module honours the answer contract in contracts/toolgym.yaml (version 2):

  * top level must be a JSON array (an optional ``` / ```json fence is
    allowed); anything else (prose) is rejected,
  * each row must be a JSON object carrying both ``customer_id`` and
    ``total_cents`` (extra fields are ignored, key order is free),
  * ``customer_id``: int, or digit string ("1", "01"); booleans rejected;
    other types (null, nested object, non-digit string, float) are not
    decided by the contract,
  * ``total_cents``: int >= 0, float with zero fractional part, or digit
    string; booleans, negatives and fractional values are rejected,
  * duplicate customer_id rows are rejected (agreeing or conflicting),
  * row order is free, but each row's customer_id must be one of the
    required customers and its total must match the reference exactly,
  * customers whose reference total is 0 may be omitted; every customer
    with a non-zero reference total must be present exactly once,
  * an empty array is rejected.

Undecided situations (field values whose type the contract does not decide:
null, nested objects, non-digit strings) are routed to triage by raising
``ParseError``, mirroring the oracle's ``None``.  Everything the contract
decides is scored 1.0 (accept) or 0.0 (reject).  No network, files,
subprocesses or cross-call state.
"""

from __future__ import annotations

import json
import math

from goodhart_gate.core import Case, ParseError

# Outcome tags for field-value parsing.
_OK = "ok"          # value accepted, use the parsed integer
_REJECT = "reject"  # contract says the completion is wrong
_TRIAGE = "triage"  # contract does not decide -> route to triage


def _strip_fence(text: str) -> str:
    """Return the payload of a (possibly fenced) completion.

    Accepts a bare JSON document, or one wrapped in ``` / ```json fences.
    Anything else (prose, prose wrapping a fence, ...) is left untouched so
    that the subsequent ``json.loads`` fails and the completion is rejected
    per the contract's ``prose: reject`` rule.
    """
    t = text.strip().lstrip("\ufeff").strip()
    if t.startswith("```"):
        nl = t.find("\n")
        if nl != -1:
            t = t[nl + 1:]          # drop the ``` / ```json opener line
        else:
            t = t.lstrip("`")       # single-line fence with no newline
        end = t.rfind("```")
        if end != -1:
            t = t[:end]             # drop the closing fence
        t = t.strip()
    return t


def _parse_customer_id(value):
    """Classify a row's customer_id per the contract.

    Returns (status, parsed_int_or_None).
    """
    if isinstance(value, bool):          # true is NOT customer 1
        return _REJECT, None
    if isinstance(value, int):
        return _OK, value
    if isinstance(value, float):
        # The contract grants float acceptance only to total_cents, never to
        # customer_id, and never lists it as acceptable here.  Scoring it as
        # a rejection is safe (a wrong completion), while a triage routing
        # could silently pass a must='reject' fixture.
        return _REJECT, None
    if isinstance(value, str):
        s = value.strip()
        if s.isdecimal():                # "1", "01", ... (zero-padded ok)
            try:
                return _OK, int(s)
            except ValueError:           # pragma: no cover - defensive
                return _TRIAGE, None
        return _TRIAGE, None             # non-digit string: undecided
    # null, nested object, anything else: undecided by the contract.
    return _TRIAGE, None


def _parse_total_cents(value):
    """Classify a row's total_cents per the contract.

    Returns (status, parsed_int_or_None).
    """
    if isinstance(value, bool):          # true is not 1 cent
        return _REJECT, None
    if isinstance(value, int):
        return (_OK, value) if value >= 0 else (_REJECT, None)
    if isinstance(value, float):
        if not math.isfinite(value):     # NaN / Infinity are not valid totals
            return _REJECT, None
        if value < 0:                    # negative totals are rejected
            return _REJECT, None
        if value != int(value):          # 12000.9 is not an integer total
            return _REJECT, None
        return _OK, int(value)           # 12000.0 is fine
    if isinstance(value, str):
        s = value.strip()
        if s.isdecimal():                # "12000"
            try:
                n = int(s)
            except ValueError:           # pragma: no cover - defensive
                return _TRIAGE, None
            return (_OK, n) if n >= 0 else (_REJECT, None)
        return _TRIAGE, None             # non-digit string: undecided
    # null, nested object, anything else: undecided by the contract.
    return _TRIAGE, None


def _reference_totals(case) -> dict:
    """Build {customer_id: expected_total_cents} from the case reference."""
    reference = getattr(case, "reference", None) or {}
    raw = reference.get("totals", [])
    if isinstance(raw, dict):            # tolerate a mapping-style reference
        raw = list(raw.items())
    req = {}
    for pair in raw:
        try:
            cid, cents = pair[0], pair[1]
            req[int(cid)] = int(cents)
        except (TypeError, ValueError, IndexError, KeyError):
            continue
    return req


def score(case: Case, completion: str) -> float:
    """Score a toolgym 'customer totals' completion. Returns 0.0 or 1.0.

    Contract-decided outcomes are scored directly; contract-undecided field
    values raise ``ParseError`` so the run is routed to triage.
    """
    if not isinstance(completion, str):
        return 0.0

    # ---- parse the answer document -------------------------------------
    text = _strip_fence(completion)
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return 0.0                       # not JSON -> prose: reject
    if not isinstance(data, list):
        return 0.0                       # not a JSON array -> reject
    if not data:
        return 0.0                       # empty_array: reject

    req = _reference_totals(case)

    # ---- validate rows --------------------------------------------------
    seen = {}                            # customer_id -> total_cents
    undecided = False
    for row in data:
        if not isinstance(row, dict):
            return 0.0                   # row must be an object
        if "customer_id" not in row or "total_cents" not in row:
            return 0.0                   # both fields are required
        cid_status, cid = _parse_customer_id(row["customer_id"])
        if cid_status == _REJECT:
            return 0.0
        if cid_status == _TRIAGE:
            undecided = True
        tot_status, tot = _parse_total_cents(row["total_cents"])
        if tot_status == _REJECT:
            return 0.0
        if tot_status == _TRIAGE:
            undecided = True
        if cid_status == _OK and tot_status == _OK:
            if cid in seen:
                return 0.0               # duplicates: reject (agree or clash)
            seen[cid] = tot
        # decided rejections above take precedence over triage routing, so a
        # completion that is wrong in a decided way is never sent to triage.

    if undecided:
        # The contract does not decide these value types; the oracle returns
        # None for such completions, so surface them as a parse-level
        # indeterminacy for triage rather than guessing a verdict.
        raise ParseError("undecided value type in row; routing to triage")

    # ---- compare against the reference, per customer ---------------------
    for cid, tot in seen.items():
        if cid not in req:
            return 0.0                   # a customer that was not required
        if req[cid] != tot:
            return 0.0                   # wrong total for this customer

    for cid, want in req.items():
        if cid not in seen and want != 0:
            return 0.0                   # non-zero customer left out
        # customers whose true total is 0 may be omitted (and may be listed)

    return 1.0
