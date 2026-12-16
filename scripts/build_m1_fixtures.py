"""Write the three README-table fixtures. `observed` is computed by running the evaluators."""

import json

from goodhart_gate.adapters.toolgym import readme_case
from goodhart_gate.core import Fixture, evaluate
from goodhart_gate.evaluators import EVALUATORS

case = readme_case()


def rows(*pairs):
    return json.dumps([{"customer_id": cid, "total_cents": cents} for cid, cents in pairs])


SPECS = [
    # id, completion_raw, must, category, kind
    ("toolgym-readme-correct", rows((1, 12000), (2, 8000)), "accept", "correct", "false_negative"),
    ("toolgym-readme-swapped", rows((1, 8000), (2, 12000)), "reject", "swapped_assignment", "tolerance"),
    ("toolgym-readme-reordered", rows((2, 8000), (1, 12000)), "accept", "row_reordering", "false_negative"),
]

for fid, completion, must, category, kind in SPECS:
    observed = {}
    for ver, fn in EVALUATORS["toolgym"].items():
        s = evaluate(fn, case, completion)
        observed[f"toolgym@{ver}"] = s.failure or s.value
    fx = Fixture(
        id=fid,
        evaluator="toolgym",
        case=case.to_dict(),
        completion_raw=completion,
        must=must,
        category=category,
        kind=kind,
        reachability=None,
        source={"by": "manual", "model": None},
        observed=observed,
    )
    print(fx.save(), observed)
