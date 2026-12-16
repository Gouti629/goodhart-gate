import shutil

import pytest

from goodhart_gate.contracts import ContractError, add_decision, contracts_dir, load_contract


def test_load_toolgym_contract():
    c = load_contract("toolgym")
    assert c.task_type == "toolgym"
    assert c.get("answer.format") == "json"
    assert c.get("answer.row.fields.total_cents.accept_float_with_zero_fraction") is True
    assert c.get("answer.row.fields.customer_id.accept_zero_padded_string") is True
    assert c.get("answer.row.extra_fields") == "ignore"
    assert c.get("answer.zero_order_customers") == "may_be_omitted"
    assert c.get("no.such.key", "d") == "d"


def test_missing_contract():
    with pytest.raises(ContractError):
        load_contract("nope")


def test_mismatched_task_type(tmp_path):
    (tmp_path / "x.yaml").write_text("task_type: y\nversion: 1\nanswer: {}\n")
    with pytest.raises(ContractError):
        load_contract("x", tmp_path)


def test_add_decision_writes_back(tmp_path):
    shutil.copy(contracts_dir() / "toolgym.yaml", tmp_path / "toolgym.yaml")
    before = load_contract("toolgym", tmp_path)
    after = add_decision("toolgym", r"(?i)here are the totals:?", "ignore", "lead-in prose line", tmp_path)
    assert after.version == before.version + 1
    assert after.decide_line("Here are the totals:") == "ignore"
    assert after.decide_line("something else") is None
    with pytest.raises(ContractError):
        add_decision("toolgym", "x", "accept-ish", "bad", tmp_path)
