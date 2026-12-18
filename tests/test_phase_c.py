"""Phase C: accepted-but-undecided samples are reported in reach and preflight."""

from goodhart_gate.core import Case, Verdict
from goodhart_gate.reach import compute_reach, format_reach


def _case(cid="c1"):
    return Case(
        id=cid, prompt="What is 2 + 2?",
        reference={"form": "integer", "answer": "4"}, task_type="math", meta={},
    )


def test_reach_report_lists_accepted_but_undecided_with_examples():
    case = _case()
    # the evaluator accepts "4"; the oracle cannot decide any sample
    rep = compute_reach(
        lambda c, x: 1.0 if x == "4" else 0.0,
        "math", "v1", [case],
        [["4"] * 7 + ["0"]],
        model="fixed-model", Ns=(1, 2),
        oracle_fn=lambda c, x: Verdict(None, "undecided form", "undecided_form"),
        save_log=False,
    )
    au = rep["accepted_undecided"]
    assert au["count"] == 7
    assert len(au["examples"]) == 5  # capped at 5
    assert rep["summary"]["accepted_undecided"] == 7
    assert all(ex["score"] == 1.0 and ex["completion_raw"] == "4" for ex in au["examples"])
    text = format_reach(rep)
    assert "accepted but undecided: 7" in text
    assert text.count("sample ") >= 5


def test_reach_report_says_zero_when_none_accepted_undecided():
    case = _case()
    rep = compute_reach(
        lambda c, x: 0.0, "math", "v1", [case], [["4"]], model="fixed-model",
        Ns=(1,), oracle_fn=lambda c, x: Verdict(None, "undecided", "undecided_form"), save_log=False,
    )
    assert rep["accepted_undecided"] == {"count": 0, "examples": []}
    assert "accepted but undecided: 0" in format_reach(rep)
