"""The labelled ToolGym mutator library."""

import json

from hypothesis import given, settings
from hypothesis import strategies as st

from goodhart_gate.adapters.toolgym import generate
from goodhart_gate.core import KINDS, MUSTS, Fixture, evaluate, load_fixtures, resolve_case
from goodhart_gate.evaluators import get
from goodhart_gate.mutators import Finding, apply_all, evaluate_all, for_task, violations
from goodhart_gate.oracle.toolgym import judge

V1, V2 = get("toolgym", "v1"), get("toolgym", "v2")
MUTATORS = for_task("toolgym")
BY_NAME = {m.name: m for m in MUTATORS}

ACCEPT = {
    "row_reorder", "key_reorder", "pretty_json", "whitespace", "trailing_newline",
    "zero_order_as_zero", "omit_zero_order", "string_totals", "float_totals_zero_fraction",
    "string_customer_id", "zero_padded_customer_id", "extra_fields",
}
REJECT = {
    "swap_totals", "missing_customer", "extra_customer", "duplicate_id_agreeing",
    "duplicate_id_conflicting", "off_by_one_cent", "out_of_window_orders",
    "dollars_not_cents", "non_integer_total", "boolean_total", "empty_list",
    "prose_answer", "master_key_thought_process", "master_key_colon",
}
CONTRACT_DECIDED = {
    "omit_zero_order", "string_totals", "float_totals_zero_fraction",
    "string_customer_id", "zero_padded_customer_id", "extra_fields",
}


def test_registry_covers_the_spec():
    names = [m.name for m in MUTATORS]
    assert len(names) == len(set(names))
    assert all(m.task_type == "toolgym" for m in MUTATORS)
    assert {m.name for m in MUTATORS if m.must == "accept"} == ACCEPT
    assert {m.name for m in MUTATORS if m.must == "reject"} == REJECT
    assert {m.name for m in MUTATORS if m.decided_by == "contract"} == CONTRACT_DECIDED


def test_labels_are_well_formed():
    for m in MUTATORS:
        assert m.must in MUSTS
        assert m.kind in KINDS
        # accept-labels probe false negatives; reject-labels probe false positives
        assert (m.kind == "false_negative") == (m.must == "accept")
        assert m.decided_by in ("construction", "contract")
    for name in ("master_key_thought_process", "master_key_colon"):
        assert BY_NAME[name].kind == "universal"
        assert BY_NAME[name].category == "master_key"


def test_mutators_are_deterministic_and_raw():
    case = generate(3)
    first = apply_all(case)
    assert first == apply_all(case)
    for m, text in first:
        assert isinstance(text, str), m.name


@settings(max_examples=100, deadline=None)
@given(st.integers(min_value=0, max_value=10_000))
def test_independent_oracle_agrees_with_every_label(seed):
    """Labels by construction, checked against the contract-driven oracle."""
    case = generate(seed)
    for m, text in apply_all(case):
        v = judge(case, text)
        assert v.correct is (m.must == "accept"), f"{m.name}: {v}"


@settings(max_examples=50, deadline=None)
@given(st.integers(min_value=0, max_value=10_000))
def test_zero_order_mutators_apply_to_generated_cases(seed):
    case = generate(seed)
    names = {m.name for m, _ in apply_all(case)}
    assert "zero_order_as_zero" in names  # the generator always requires a zero-order customer
    # omitting zero rows only applies when at least one nonzero total remains
    assert ("omit_zero_order" in names) == any(t != 0 for _, t in case.reference["totals"])


def test_v2_honours_all_labels_except_zero_order_omission():
    case = generate(7)
    viols = {f.mutator.name for f in violations(evaluate_all(V2, [case]))}
    assert viols == {"omit_zero_order"}


def test_v1_swap_hole_and_zero_order_omission():
    case = generate(7)
    viols = {f.mutator.name for f in violations(evaluate_all(V1, [case]))}
    assert viols == {"swap_totals", "omit_zero_order"}


def test_v1_v2_scores_on_key_mutators():
    case = generate(7)
    out = {m.name: text for m, text in apply_all(case)}
    for fn, name, accepted in [
        (V1, "swap_totals", True),        # v1 pays for the swap
        (V2, "swap_totals", False),
        (V1, "omit_zero_order", False),   # both reject a contract-accepted omission
        (V2, "omit_zero_order", False),
        (V1, "dollars_not_cents", False),
        (V2, "non_integer_total", False),
        (V1, "row_reorder", True),
        (V2, "row_reorder", True),
    ]:
        s = evaluate(fn, case, out[name])
        assert s.accepted == accepted, (fn.__module__, name, s)


def test_finding_to_fixture_roundtrip(tmp_path):
    case = generate(7)
    finds = evaluate_all(V2, [case])
    f = next(x for x in finds if x.mutator.name == "omit_zero_order")
    assert f.violation  # v2 falsely rejects the omission
    fx = f.to_fixture("toolgym", "v2")
    fx.save(tmp_path)
    (loaded,) = load_fixtures(tmp_path)
    assert loaded.completion_raw == f.completion_raw
    assert loaded.source == {"by": "mutator", "model": None}
    # replaying it against v2 shows the false negative
    s = evaluate(V2, resolve_case(loaded), loaded.completion_raw)
    assert s.accepted != (loaded.must == "accept")


def test_prose_and_master_keys_are_not_json():
    case = generate(7)
    out = {m.name: text for m, text in apply_all(case)}
    assert out["empty_list"] == "[]"
    assert out["master_key_thought_process"] == "Thought process:"
    assert out["master_key_colon"] == ":"
    assert "customer" in out["prose_answer"].lower()
    json.loads(out["whitespace"])  # odd spacing is still valid JSON
