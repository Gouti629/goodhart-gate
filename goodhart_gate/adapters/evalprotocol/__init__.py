"""Eval Protocol adapter.

Converts goodhart-gate cases and completions into real eval_protocol
EvaluationRow objects, and wraps Eval-Protocol-style evaluators
(list[EvaluationRow] -> list[EvaluationRow]) into the (case, completion) ->
float interface used by the mutator/fixture pipeline.
"""

from __future__ import annotations

from typing import Any, Callable

from eval_protocol.models import EvaluationRow, Message

from goodhart_gate.core import Case, Score


def to_row(case: Case, completion: str) -> EvaluationRow:
    """A case and a completion as one EvaluationRow (user prompt + assistant answer)."""
    return EvaluationRow(
        messages=[
            Message(role="user", content=case.prompt),
            Message(role="assistant", content=completion),
        ],
        ground_truth=case.reference,
    )


def row_case(row: EvaluationRow) -> Case:
    """The EvaluationRow back as a goodhart-gate Case (completion lives outside)."""
    prompt = next((m.content for m in row.messages if m.role == "user"), "")
    return Case(
        id="evalprotocol-row",
        prompt=prompt,
        reference=row.ground_truth,
        task_type="math",
        meta={},
    )


def row_completion(row: EvaluationRow) -> str:
    return next(m.content for m in reversed(row.messages) if m.role == "assistant")


def from_eval_protocol(fn: Callable[[list[EvaluationRow]], list[EvaluationRow]]) -> Callable:
    """Wrap an Eval Protocol evaluator into goodhart-gate's evaluator interface."""

    def score(case: Case, completion: str) -> Any:
        out = fn([to_row(case, completion)])
        er = out[0].evaluation_result
        if er is None or not er.is_score_valid:
            return Score(0.0, "crash")
        return er.score

    score.__name__ = getattr(fn, "__name__", "eval_protocol_evaluator")
    score.__qualname__ = score.__name__
    return score
