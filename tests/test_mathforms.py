"""Answer-form classifier used to build the MATH-500 slice and load user cases."""

from goodhart_gate.mathforms import classify


def test_numeric_forms():
    assert classify("4") == {"form": "integer", "answer": "4"}
    assert classify("+7") == {"form": "integer", "answer": "7"}
    assert classify("\\frac{14}{3}") == {"form": "fraction", "answer": "14/3"}
    assert classify("-\\dfrac{4}{2}") == {"form": "integer", "answer": "-2"}
    assert classify("2.50") == {"form": "decimal", "answer": "2.5"}
    assert classify("\\boxed{3.21}.") == {"form": "decimal", "answer": "3.21"}


def test_interval_and_multi_part():
    assert classify("\\left( \\frac{3}{2}, -13 \\right)") == {"form": "interval", "answer": "(3/2, -13)"}
    assert classify("[2, 4)") == {"form": "interval", "answer": "[2, 4)"}
    assert classify("(-\\sqrt{3}, \\sqrt{3})") is None  # endpoints not decided number forms
    assert classify("-2,1") == {"form": "multi_part", "answer": "-2, 1", "parts": ["-2", "1"]}
    assert classify("58,500") is None  # thousands separator: undecided, not multi-part


def test_expression_normalization_and_undecided_forms():
    assert classify("\\frac{20000}{\\pi}") == {"form": "expression", "answer": "((20000)/(pi))"}
    assert classify("12\\pi") == {"form": "expression", "answer": "12pi"}
    assert classify("204_5") is None  # base notation: undecided
    assert classify("\\text{Evelyn}") is None
    assert classify("") is None
