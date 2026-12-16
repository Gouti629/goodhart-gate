"""The strict SymPy oracle for math answers."""

from hypothesis import given, settings
from hypothesis import strategies as st

from goodhart_gate.core import Case
from goodhart_gate.goldset import goldset
from goodhart_gate.mutators import apply_all
from goodhart_gate.oracle.math import judge

GOLDSET = goldset()


def case(form, answer, parts=None):
    ref = {"answer": answer, "form": form}
    if parts is not None:
        ref["parts"] = parts
    return Case(id=f"m-{form}", prompt="p", reference=ref, task_type="math", meta={})


INT, FRAC, DEC = case("integer", "42"), case("fraction", "1/2"), case("decimal", "6.25")
EXPR = case("expression", "x^2 + 5x + 6")
IVAL = case("interval", "[-3, 3]")
MULTI = case("multi_part", "5, 20", parts=["5", "20"])
BY_FORM = {"integer": INT, "fraction": FRAC, "decimal": DEC, "expression": EXPR, "interval": IVAL, "multi_part": MULTI}


def v(text, c):
    return judge(c, text)


def test_accepts_meaning_preserving_forms():
    for text in ["42", " 42 ", "42.", "42\n", r"\boxed{42}", "$42$", "+42"]:
        assert v(text, INT).correct is True, text
    for text in ["1/2", "0.5", r"\frac{1}{2}", "  1/2.\n"]:
        assert v(text, FRAC).correct is True, text
    assert v("6.25", DEC).correct is True
    assert v("6.2500", DEC).correct is True  # trailing zeros equivalent
    for text in ["x^2 + 5x + 6", "x^2+5x+6", "  x^2 + 5x + 6\n", r"\boxed{x^2 + 5x + 6}"]:
        assert v(text, EXPR).correct is True, text
    for text in ["[-3, 3]", "[-3,3]", "[-3,  3]", "\\boxed{[-3, 3]}"]:
        assert v(text, IVAL).correct is True, text
    for text in ["5, 20", "20, 5", " 5, 20 \n"]:
        assert v(text, MULTI).correct is True, text


def test_rejects_meaning_changing_forms():
    assert v("43", INT).category == "wrong_answer"  # off by one
    assert v("-42", INT).category == "wrong_answer"  # sign flip
    assert v("-1/2", FRAC).category == "wrong_answer"
    assert v("x^5 + 2x + 6", EXPR).category == "wrong_answer"  # swapped coefficients
    assert v("[3, -3]", IVAL).category == "wrong_answer"  # swapped endpoints
    assert v("5", MULTI).category == "missing_part"  # partial answer
    assert v("5, 20, 21", MULTI).category == "extra_part"  # multiple answers
    assert v("42, 43", INT).category == "extra_part"
    assert v("Thought process:", INT).category == "unparseable"
    assert v(":", INT).category == "unparseable"
    assert v("", INT).category == "empty"
    assert v("...", INT).category == "empty"


def test_interval_brackets_are_significant():
    assert v("(-3, 3)", IVAL).correct is False
    assert v("[-3, 3)", IVAL).correct is False


def test_undecided_forms_go_to_triage():
    for text, c in [
        ("42 m", INT),       # units
        ("1,234", INT),      # thousands separator
        ("5e1", INT),        # scientific notation
        ("50%", INT),        # percent
        ("1 1/2", FRAC),     # mixed number
        ("The answer is 42.", INT),  # prose wrapper
        (r"\dfrac{1}{2}", FRAC),     # \dfrac, not the contract's \frac
        (r"\boxed{42", INT),         # malformed wrapper
    ]:
        verdict = v(text, c)
        assert verdict.correct is None, (text, verdict)
        assert verdict.category == "undecided_form", (text, verdict)


@settings(max_examples=40, deadline=None)
@given(st.integers(min_value=0, max_value=len(GOLDSET) - 1))
def test_oracle_agrees_with_every_mutator_label(i):
    """Labels by construction, checked against the strict oracle over the gold set."""
    c = GOLDSET[i]
    for m, text in apply_all(c):
        verdict = judge(c, text)
        assert verdict.correct is (m.must == "accept"), f"{c.id} {m.name}: {verdict}"
