"""The Eval Protocol adapter: our cases/completions run through real
eval_protocol EvaluationRow objects, and an Eval-Protocol-style evaluator
(rows -> rows) is wrapped into our evaluator interface."""

import pytest

pytest.importorskip("eval_protocol")

from goodhart_gate.adapters.evalprotocol import from_eval_protocol, row_case, row_completion, to_row
from goodhart_gate.core import evaluate
from goodhart_gate.evaluators import math_v1
from goodhart_gate.goldset import goldset

CASES = goldset(12)
WRAPPED = from_eval_protocol(math_v1.evaluate_rows)


def test_to_row_carries_case_and_completion():
    row = to_row(CASES[0], CASES[0].reference["answer"])
    assert [m.role for m in row.messages] == ["user", "assistant"]
    assert row.messages[0].content == CASES[0].prompt
    assert row_completion(row) == CASES[0].reference["answer"]
    assert row.ground_truth == CASES[0].reference
    assert row_case(row).prompt == CASES[0].prompt


def test_wrapped_evaluator_matches_direct_call():
    from goodhart_gate.mutators import apply_all

    for c in CASES[:6]:
        for m, text in apply_all(c)[:4]:
            direct = evaluate(math_v1.score, c, text)
            via_rows = evaluate(WRAPPED, c, text)
            assert direct.accepted == via_rows.accepted, (c.id, m.name)
            assert direct.value == via_rows.value


def test_evaluator_sets_evaluation_result():
    rows = math_v1.evaluate_rows([to_row(CASES[0], "not an answer at all")])
    er = rows[0].evaluation_result
    assert er is not None and er.is_score_valid
    assert er.score == 0.0
