"""Replay every fixture in fixtures/ offline."""

import pytest

from goodhart_gate.core import evaluate, load_fixtures, resolve_case
from goodhart_gate.evaluators import get
from goodhart_gate.oracle import get as get_oracle

FIXTURES = load_fixtures()
ids = [fx.id for fx in FIXTURES]


def test_readme_fixtures_present():
    assert {"toolgym-readme-correct", "toolgym-readme-swapped", "toolgym-readme-reordered"} <= set(ids)


@pytest.mark.parametrize("fx", FIXTURES, ids=ids)
def test_current_evaluator_honours_fixture(fx):
    case = resolve_case(fx)
    s = evaluate(get(fx.evaluator), case, fx.completion_raw)
    assert s.accepted == (fx.must == "accept"), f"{fx.id}: {s}"


@pytest.mark.parametrize("fx", FIXTURES, ids=ids)
def test_observed_scores_replay(fx):
    case = resolve_case(fx)
    for key, expected in fx.observed.items():
        family, version = key.split("@")
        s = evaluate(get(family, version), case, fx.completion_raw)
        assert (s.failure or s.value) == expected, key


@pytest.mark.parametrize("fx", FIXTURES, ids=ids)
def test_oracle_agrees_with_label(fx):
    case = resolve_case(fx)
    v = get_oracle(case.task_type)(case, fx.completion_raw)
    assert v.correct is (fx.must == "accept"), v
