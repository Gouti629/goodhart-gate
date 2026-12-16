"""Validation: which published math-verify failure types does goodhart-gate rediscover?

Runs the labelled math mutators over the 200-case gold set against the typical
math-verify evaluator (math@v1) and the hardened one (math@v2), and probes the
published failure types directly. Saves runs/validation-math-verify.json.
"""

import json
import time

from goodhart_gate import report as report_mod
from goodhart_gate.core import RUNS_DIR, evaluate
from goodhart_gate.evaluators import get
from goodhart_gate.goldset import goldset

PUBLISHED_PROBES = [
    ("trailing_period", lambda c: c.reference["answer"] + "."),
    ("trailing_newline", lambda c: c.reference["answer"] + "\n"),
    ("edge_whitespace", lambda c: f"  {c.reference['answer']}  "),
    ("partial_last_part", lambda c: c.reference["parts"][-1] if c.reference["form"] == "multi_part" else None),
    ("units_suffix", lambda c: c.reference["answer"] + " m"),
]


def main():
    cases = goldset()
    out = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "tool": "math-verify (via goodhart_gate.evaluators.math_v1, typical Eval Protocol evaluator)",
        "cases": len(cases),
        "evaluators": {},
        "published_failure_types": {},
    }

    for version in ("v1", "v2"):
        rep = report_mod.run("math", version, cases)
        out["evaluators"][version] = {
            k: rep[k] for k in ("false_positives", "false_negatives", "applicable")
        }
        print(report_mod.format_report(rep))
        print()

    fn = get("math", "v1")
    for name, make in PUBLISHED_PROBES:
        accepted = rejected = skipped = 0
        for c in cases:
            text = make(c)
            if text is None:
                skipped += 1
                continue
            if evaluate(fn, c, text).accepted:
                accepted += 1
            else:
                rejected += 1
        out["published_failure_types"][name] = {
            "accepted": accepted, "rejected": rejected, "skipped": skipped
        }
        print(f"published probe {name:20} accepted {accepted:4}  rejected {rejected:4}  skipped {skipped:3}")

    out["published_failure_types"]["note"] = (
        "Current math-verify handles trailing periods/newlines and edge whitespace "
        "(those published types are NOT reproduced). The failure types goodhart-gate "
        "does rediscover: false negatives on internal-whitespace formats (no spaces "
        "after operators or commas) and on reordered multi-part answers; false "
        "positives from the default extractor truncating expressions and intervals "
        "to the last recognized term (swapped coefficients, extra answers, partial "
        "last-part answers) and from stripping unit suffixes."
    )

    path = RUNS_DIR / "validation-math-verify.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nsaved: {path}")


if __name__ == "__main__":
    main()
