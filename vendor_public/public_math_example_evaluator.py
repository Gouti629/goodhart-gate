"""Preflight target: the public Eval Protocol math_example evaluator, unmodified.

Source: eval-protocol/python-sdk, examples/math_example/main.py
(https://github.com/eval-protocol/python-sdk, MIT License, Copyright (c) 2025 Fireworks AI, Inc.;
see vendor_public/LICENSE). It combines math accuracy (eval_protocol.rewards.math.math_reward,
tolerance 1e-3) with a <think>...</think><answer>...</answer> format check.

This thin wrapper only adapts its @reward_function `evaluate(messages, ground_truth)` to
goodhart-gate's score(case, completion) -> float interface. The example's logic is untouched.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from eval_protocol.models import Message

FAMILY = "math"

_MAIN = Path(__file__).resolve().parent / "math_example" / "main.py"
_spec = importlib.util.spec_from_file_location("public_eval_protocol_math_example", str(_MAIN))
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
_evaluate = _module.evaluate


def score(case, completion: str) -> float:
    messages = [
        Message(role="user", content=case.prompt),
        Message(role="assistant", content=completion),
    ]
    ground_truth = case.reference["answer"] if isinstance(case.reference, dict) else str(case.reference)
    result = _evaluate(messages=messages, ground_truth=ground_truth)
    return float(result.score)
