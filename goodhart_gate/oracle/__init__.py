"""Oracles: independent judges of correctness. Never import from goodhart_gate.evaluators
(or adapters, so the ground truth is computed independently of the reference)."""

from goodhart_gate.oracle import math, toolgym

ORACLES = {"toolgym": toolgym.judge, "math": math.judge}


def get(task_type: str):
    return ORACLES[task_type]
