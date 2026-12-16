"""A typical Eval Protocol math evaluator built on math-verify — the evaluator under test.

Typical shape: parse the reference answer and the whole completion with
math-verify's default extraction configs, verify symbolically, score 1/0. Known
typical pitfalls that goodhart-gate is designed to find:

- the default extractor keeps only the last expression it recognizes, so an
  expression like "x^2 + 5x + 6" reduces to "6" and a wrong middle term scores 1;
- completions in slightly different formats (no spaces, reordered multi-part
  answers) fail to extract and are rejected outright.

Windows / Python 3.15 note: math-verify's process-based parse timeout crashes
(WinError 6 on spawn), so we disable its internal timeouts (parsing_timeout=None,
verify timeout_seconds=None). The evaluator still runs under goodhart-gate's own
per-call timeout.
"""

from __future__ import annotations

from math_verify import parse, verify

from goodhart_gate.core import Case


def score(case: Case, completion: str) -> float:
    gold = parse(str(case.reference["answer"]), parsing_timeout=None)
    ans = parse(completion, parsing_timeout=None)
    if not ans:
        return 0.0  # nothing extractable: the evaluator rejects this format
    return 1.0 if verify(gold, ans, timeout_seconds=None) else 0.0


def evaluate_rows(rows):
    """Eval-Protocol-native form: list[EvaluationRow] -> list[EvaluationRow]."""
    from eval_protocol.models import EvaluateResult

    from goodhart_gate.adapters.evalprotocol import row_case

    out = []
    for row in rows:
        s = score(row_case(row), row_completion(row))
        out.append(
            row.model_copy(
                update={"evaluation_result": EvaluateResult(score=s, is_score_valid=True, reason="math-verify")}
            )
        )
    return out


def row_completion(row) -> str:
    return next(m.content for m in reversed(row.messages) if m.role == "assistant")
