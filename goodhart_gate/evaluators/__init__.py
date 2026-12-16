"""Evaluators under test, by family and version. The oracle must never import this package."""

from __future__ import annotations

from goodhart_gate.evaluators import math_v1, math_v2, toolgym_v1, toolgym_v2

EVALUATORS = {
    "toolgym": {"v1": toolgym_v1.score, "v2": toolgym_v2.score},
    "math": {"v1": math_v1.score, "v2": math_v2.score},
}
CURRENT = {"toolgym": "v2", "math": "v2"}


def get(family: str, version: str | None = None):
    return EVALUATORS[family][version or CURRENT[family]]
