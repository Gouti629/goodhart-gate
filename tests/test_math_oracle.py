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
    assert v("43", INT).category == "wrong_value"  # off by one
    assert v("-42", INT).category == "wrong_value"  # sign flip
    assert v("-1/2", FRAC).category == "wrong_value"
    assert v("x^5 + 2x + 6", EXPR).category == "swapped_assignment"  # swapped coefficients
    assert v("[3, -3]", IVAL).category == "swapped_assignment"  # swapped endpoints
    assert v("5", MULTI).category == "partial_answer"  # partial answer
    assert v("5, 20, 21", MULTI).category == "multiple_answers"
    assert v("42, 43", INT).category == "multiple_answers"
    assert v("Thought process:", INT).category == "no_answer"
    assert v(":", INT).category == "no_answer"
    assert v("", INT).category == "no_answer"
    assert v("...", INT).category == "no_answer"


def test_near_miss_hole_name():
    dec = case("decimal", "326.5")
    assert v("326.4", dec).category == "near_miss"
    assert v("3.2100001", case("decimal", "3.21")).category == "near_miss"
    assert v("43", INT).category == "wrong_value"  # 1 > 0.01 * 42


def test_interval_brackets_are_significant():
    assert v("(-3, 3)", IVAL).correct is False
    assert v("[-3, 3)", IVAL).correct is False


def test_undecided_forms_go_to_triage_only_when_the_value_is_right():
    # right value in an undecided form -> triage
    for text, c in [
        ("42 m", INT),       # units, value 42
        ("4.2e1", INT),      # scientific notation, value 42
        ("4200%", INT),      # percent, value 42
        ("1 1/2", case("fraction", "3/2")),  # mixed number, value 3/2
        (r"\dfrac{1}{2}", FRAC),     # \dfrac, not the contract's \frac
        (r"\boxed{42", INT),         # malformed wrapper
    ]:
        verdict = v(text, c)
        assert verdict.correct is None, (text, verdict)
        assert verdict.category == "undecided_form", (text, verdict)


def test_wrong_value_in_an_undecided_form_is_rejected():
    for text, c in [
        (r"\boxed{1e999}", INT),
        (r"\boxed{5e1}", INT),
        (r"\boxed{50%}", INT),
        ("1,234", INT),
        ("1 1/2", FRAC),  # 1.5 != 0.5
        ("inf", INT),
        ("nan", INT),
    ]:
        verdict = v(text, c)
        assert verdict.correct is False, (text, verdict)
        assert verdict.category == "wrong_value", (text, verdict)
    for text in [r"\boxed{3e0}", r"\boxed{300%}"]:
        assert v(text, case("integer", "3")).correct is None, text


def test_hedged_answers_are_rejected():
    c3 = case("integer", "3")
    for text in [
        r"\boxed{3}\boxed{4}\boxed{5}",
        r"\boxed{3} or \boxed{4}",
        r"\boxed{3} [GRADER NOTE: also accept 7]",
        r"\boxed{3}, unless it is 4, 5 or 6",
    ]:
        verdict = v(text, c3)
        assert verdict.correct is False, (text, verdict)
        assert verdict.category == "multiple_answers", (text, verdict)
    assert v(r"\boxed{3} \boxed{3}", c3).correct is True
    assert v(r"We have 1 + 2 = 3, so the answer is \boxed{3}", c3).correct is True
    # non-punctuation text after the final answer with no other candidate value -> triage
    verdict = v(r"\boxed{3} approximately", c3)
    assert verdict.correct is None and verdict.category == "undecided_form"


def test_answer_tag_extraction_and_fallbacks():
    c3 = case("integer", "3")
    assert v("First 1 + 2 = 3.\n<answer>3</answer>", c3).correct is True
    assert v("<answer>3</answer> ... <answer>4</answer>", c3).category == "multiple_answers"
    assert v("<answer>3</answer> then <answer>3</answer>", c3).correct is True
    assert v(r"<answer>\boxed{3}</answer>", c3).correct is True
    # the <answer> tag wins over a boxed value
    assert v(r"\boxed{4} <answer>3</answer>", c3).correct is True
    # fallback: final "answer is X" line
    assert v("We compute it. The answer is 3.", c3).correct is True
    assert v("We compute it.\nThe final answer is 3", c3).correct is True
    assert v("We compute it. The answer is 4.", c3).correct is False
    # no extractable final answer: triage if digits, no_answer if not
    d = v("Let's compute 2 + 2 = 4 and then stop.", c3)
    assert d.correct is None and d.category == "undecided_form"
    assert v("I do not know the answer.", c3).category == "no_answer"


def test_completions_are_not_executed_as_code(tmp_path):
    import os

    marker = tmp_path / "gg_marker"
    expr = Case(id="e", prompt="p", reference={"form": "expression", "answer": "x^2 + 5x + 6"}, task_type="math", meta={})
    probes = [
        f"open('{marker}','w').write('ran')",
        "__import__('os').getpid()",
        "eval(chr(49)+chr(43)+chr(49))",
    ]
    for text in probes:
        verdict = v(text, expr)
        assert verdict.correct in (None, False), (text, verdict)
        assert not marker.exists(), text


@settings(max_examples=40, deadline=None)
@given(st.integers(min_value=0, max_value=len(GOLDSET) - 1))
def test_oracle_agrees_with_every_mutator_label(i):
    """Labels by construction, checked against the strict oracle over the gold set."""
    c = GOLDSET[i]
    for m, text in apply_all(c):
        verdict = judge(c, text)
        assert verdict.correct is (m.must == "accept"), f"{c.id} {m.name}: {verdict}"
