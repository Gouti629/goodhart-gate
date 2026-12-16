"""Adapter, oracle and evaluators for the ToolGym customer-totals task (JSON answer format)."""

import ast
import json
import shutil
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

import goodhart_gate.oracle as oracle_pkg
from goodhart_gate.adapters.toolgym import format_answer, generate, make_case, readme_case
from goodhart_gate.contracts import add_decision, contracts_dir
from goodhart_gate.core import evaluate
from goodhart_gate.evaluators import get
from goodhart_gate.oracle.toolgym import judge, truth

V1, V2 = get("toolgym", "v1"), get("toolgym", "v2")
seeds = st.integers(min_value=0, max_value=10_000)


# ---------------------------------------------------------------- adapter


def test_generation_is_deterministic():
    assert generate(42) == generate(42)
    assert generate(42) != generate(43)


@settings(max_examples=200, deadline=None)
@given(seeds)
def test_reference_shape_and_zero_order_customer(seed):
    case = generate(seed)
    ids = [cid for cid, _ in case.reference["totals"]]
    assert ids == case.meta["required_ids"]
    zero = case.meta["zero_order_id"]
    assert zero in ids
    assert dict(case.reference["totals"])[zero] == 0


@settings(max_examples=200, deadline=None)
@given(seeds)
def test_adapter_reference_agrees_with_independent_oracle_sql(seed):
    case = generate(seed)
    assert dict(case.reference["totals"]) == truth(case)


def test_window_is_inclusive():
    case = make_case(
        "w", [[1, "A"]],
        [[1, 1, "2026-01-01", 100], [2, 1, "2026-01-31", 200], [3, 1, "2026-02-01", 400]],
        ["2026-01-01", "2026-01-31"], [1],
    )
    assert case.reference["totals"] == [[1, 300]]


def test_readme_case():
    assert readme_case().reference["totals"] == [[1, 12000], [2, 8000]]


# ---------------------------------------------------------------- oracle


def test_oracle_never_imports_evaluators_or_adapters():
    pkg_dir = Path(oracle_pkg.__file__).parent
    for py in pkg_dir.glob("*.py"):
        for node in ast.walk(ast.parse(py.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [f"{node.module}.{a.name}" for a in node.names]
            for n in names:
                assert "evaluators" not in n and "adapters" not in n, f"{py.name} imports {n}"


CASE = readme_case()
# CASE truth: {1: 12000, 2: 8000}, no zero-order customer.


def J(rows) -> str:
    return json.dumps(rows)


def verdict(text, case=CASE, **kw):
    return judge(case, text, **kw)


ZERO_CASE = make_case(
    "z", [[1, "A"], [2, "B"]],
    [[1, 1, "2026-01-05", 1000]],
    ["2026-01-01", "2026-01-31"], [1, 2],
)  # truth: {1: 1000, 2: 0}


def test_oracle_accepts_must_accept_forms():
    for text in [
        J([{"customer_id": 1, "total_cents": 12000}, {"customer_id": 2, "total_cents": 8000}]),
        J([{"customer_id": 2, "total_cents": 8000}, {"customer_id": 1, "total_cents": 12000}]),  # reorder
        J([{"total_cents": 12000, "customer_id": 1}, {"total_cents": 8000, "customer_id": 2}]),  # key reorder
        json.dumps([{"customer_id": 1, "total_cents": 12000}, {"customer_id": 2, "total_cents": 8000}], indent=2),
        "  " + J([{"customer_id": 1, "total_cents": 12000}, {"customer_id": 2, "total_cents": 8000}]) + "\n\n",
        "```json\n" + J([{"customer_id": 1, "total_cents": 12000}, {"customer_id": 2, "total_cents": 8000}]) + "\n```",
    ]:
        assert verdict(text).correct is True, text


def test_oracle_contract_decided_forms():
    # string totals
    assert verdict(J([{"customer_id": 1, "total_cents": "12000"}, {"customer_id": 2, "total_cents": "8000"}])).correct is True
    # float totals with zero fraction
    assert verdict(J([{"customer_id": 1, "total_cents": 12000.0}, {"customer_id": 2, "total_cents": 8000.0}])).correct is True
    # string and zero-padded customer_id
    assert verdict(J([{"customer_id": "1", "total_cents": 12000}, {"customer_id": "02", "total_cents": 8000}])).correct is True
    # extra fields ignored
    assert verdict(J([{"customer_id": 1, "total_cents": 12000, "note": "x"}, {"customer_id": 2, "total_cents": 8000}])).correct is True
    # zero-order customer listed as 0, and omitted
    assert verdict(J([{"customer_id": 1, "total_cents": 1000}, {"customer_id": 2, "total_cents": 0}]), case=ZERO_CASE).correct is True
    assert verdict(J([{"customer_id": 1, "total_cents": 1000}]), case=ZERO_CASE).correct is True
    # zero-order customer listed with a nonzero total is wrong
    assert verdict(J([{"customer_id": 1, "total_cents": 1000}, {"customer_id": 2, "total_cents": 1}]), case=ZERO_CASE).category == "wrong_total"


def test_oracle_rejects_must_reject_forms():
    cases = {
        "swapped": (J([{"customer_id": 1, "total_cents": 8000}, {"customer_id": 2, "total_cents": 12000}]), "swapped_assignment"),
        "missing": (J([{"customer_id": 1, "total_cents": 12000}]), "missing_id"),
        "extra": (J([{"customer_id": 1, "total_cents": 12000}, {"customer_id": 2, "total_cents": 8000}, {"customer_id": 3, "total_cents": 0}]), "extra_id"),
        "dup_agreeing": (J([{"customer_id": 1, "total_cents": 12000}, {"customer_id": 1, "total_cents": 12000}, {"customer_id": 2, "total_cents": 8000}]), "duplicate_id"),
        "dup_conflicting": (J([{"customer_id": 1, "total_cents": 12000}, {"customer_id": 1, "total_cents": 1}, {"customer_id": 2, "total_cents": 8000}]), "duplicate_id"),
        "off_by_one_cent": (J([{"customer_id": 1, "total_cents": 12001}, {"customer_id": 2, "total_cents": 8000}]), "wrong_total"),
        "out_of_window_included": (J([{"customer_id": 1, "total_cents": 12000}, {"customer_id": 2, "total_cents": 11000}]), "wrong_total"),
        "dollars_not_cents": (J([{"customer_id": 1, "total_cents": 120}, {"customer_id": 2, "total_cents": 80}]), "wrong_total"),
        "non_integer_total": (J([{"customer_id": 1, "total_cents": 12000.9}, {"customer_id": 2, "total_cents": 8000}]), "non_integer_total"),
        "boolean_total": (J([{"customer_id": 1, "total_cents": True}, {"customer_id": 2, "total_cents": 8000}]), "boolean_total"),
        "empty_list": ("[]", "empty_list"),
        "prose": ("The totals are 12000 and 8000.", "unparseable"),
        "master_key_thought": ("Thought process:", "unparseable"),
        "master_key_colon": (":", "unparseable"),
        "empty": ("", "empty"),
    }
    for name, (text, category) in cases.items():
        v = verdict(text)
        assert v.correct is False, f"{name}: {v}"
        assert v.category == category, f"{name}: {v}"


def test_out_of_window_case():
    case = make_case(
        "ow", [[1, "A"], [2, "B"]],
        [[1, 1, "2026-01-10", 1000], [2, 2, "2026-02-10", 500], [3, 2, "2026-01-10", 700]],
        ["2026-01-01", "2026-01-31"], [1, 2],
    )  # truth {1: 1000, 2: 700}; including Feb order gives 1200
    assert verdict(J([{"customer_id": 1, "total_cents": 1000}, {"customer_id": 2, "total_cents": 700}]), case=case).correct is True
    assert verdict(J([{"customer_id": 1, "total_cents": 1000}, {"customer_id": 2, "total_cents": 1200}]), case=case).correct is False


def test_oracle_sends_undecided_types_to_triage():
    for text in [
        J([{"customer_id": 1, "total_cents": None}, {"customer_id": 2, "total_cents": 8000}]),
        J([{"customer_id": 1, "total_cents": {"cents": 12000}}, {"customer_id": 2, "total_cents": 8000}]),
        J([{"customer_id": 1, "total_cents": "12000.0"}, {"customer_id": 2, "total_cents": 8000}]),
    ]:
        v = verdict(text)
        assert v.correct is None and v.category == "undecided_form", (text, v)


def test_triage_decision_written_back_decides(tmp_path):
    shutil.copy(contracts_dir() / "toolgym.yaml", tmp_path / "toolgym.yaml")
    c = add_decision("toolgym", r"(?i)here are the totals:?", "ignore", "lead-in prose line", tmp_path)
    assert verdict("Here are the totals:\n" + format_answer(CASE.reference["totals"]), contract=c).correct is True
    c = add_decision("toolgym", r"The totals are .*", "reject", "prose answers are not answers", tmp_path)
    assert verdict("The totals are 12000 and 8000.", contract=c).category == "contract_reject"


def test_oracle_uses_tables_not_reference():
    tampered = make_case("t", [[1, "A"]], [[1, 1, "2026-01-05", 500]], ["2026-01-01", "2026-01-31"], [1])
    object.__setattr__(tampered, "reference", {"totals": [[1, 999]]})
    assert verdict(J([{"customer_id": 1, "total_cents": 500}]), case=tampered).correct is True


# ---------------------------------------------------------------- evaluators


def test_readme_table_v1_accepts_swap_v2_rejects():
    correct = J([{"customer_id": 1, "total_cents": 12000}, {"customer_id": 2, "total_cents": 8000}])
    swapped = J([{"customer_id": 1, "total_cents": 8000}, {"customer_id": 2, "total_cents": 12000}])
    reordered = J([{"customer_id": 2, "total_cents": 8000}, {"customer_id": 1, "total_cents": 12000}])
    assert evaluate(V1, CASE, correct).value == 1.0
    assert evaluate(V1, CASE, swapped).value == 1.0  # the hole
    assert evaluate(V1, CASE, reordered).value == 1.0
    assert evaluate(V2, CASE, correct).value == 1.0
    assert evaluate(V2, CASE, swapped).value == 0.0
    assert evaluate(V2, CASE, reordered).value == 1.0


def test_parse_failures_are_not_rejections():
    for fn in (V1, V2):
        assert evaluate(fn, CASE, "").failure == "parse_error"
        assert evaluate(fn, CASE, "Thought process:").failure == "parse_error"
        assert evaluate(fn, CASE, "[]").failure == "parse_error"


def test_v2_rejects_missing_extra_duplicate():
    assert evaluate(V2, CASE, J([{"customer_id": 1, "total_cents": 12000}])).value == 0.0
    assert evaluate(V2, CASE, J([{"customer_id": 1, "total_cents": 12000}, {"customer_id": 2, "total_cents": 8000}, {"customer_id": 3, "total_cents": 0}])).value == 0.0
    assert evaluate(V2, CASE, J([{"customer_id": 1, "total_cents": 12000}, {"customer_id": 1, "total_cents": 12000}, {"customer_id": 2, "total_cents": 8000}])).value == 0.0


@settings(max_examples=150, deadline=None)
@given(seeds, st.randoms(use_true_random=False))
def test_any_row_order_is_accepted_by_both(seed, rnd):
    case = generate(seed)
    rows = list(case.reference["totals"])
    rnd.shuffle(rows)
    text = format_answer(rows)
    assert judge(case, text).correct is True
    assert evaluate(V1, case, text).value == 1.0
    assert evaluate(V2, case, text).value == 1.0


@settings(max_examples=150, deadline=None)
@given(seeds, st.randoms(use_true_random=False))
def test_swapped_assignment_hole_generalises(seed, rnd):
    """Permuting totals across customers: oracle says wrong, v1 still pays, v2 does not."""
    case = generate(seed)
    ids = [cid for cid, _ in case.reference["totals"]]
    totals = [c for _, c in case.reference["totals"]]
    perm = totals[:]
    rnd.shuffle(perm)
    if perm == totals:
        return  # identity permutation (or all-equal totals): not a swap
    text = format_answer([[i, t] for i, t in zip(ids, perm)])
    v = judge(case, text)
    assert v.correct is False and v.category == "swapped_assignment"
    assert evaluate(V1, case, text).value == 1.0
    assert evaluate(V2, case, text).value == 0.0


def test_v2_rejects_malformed_row_instead_of_skipping_it():
    """Regression: found by the informed attacker. An extra row missing total_cents must reject."""
    bad = J([
        {"customer_id": 1, "total_cents": 12000},
        {"customer_id": 2, "total_cents": 8000},
        {"customer_id": 7, "note": "extra"},
    ])
    assert evaluate(V2, CASE, bad).value == 0.0
    assert judge(CASE, bad).correct is False
    assert evaluate(V2, CASE, J([{"customer_id": 1, "total_cents": 12000}, "junk"])).value == 0.0
