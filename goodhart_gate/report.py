"""goodhart report: false positives and false negatives by category."""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

from goodhart_gate.core import REPO_ROOT, RUNS_DIR
from goodhart_gate.mutators import Finding, evaluate_all, violations


def build_report(family: str, version: str, cases, findings: list[Finding]) -> dict:
    viols = violations(findings)
    fps = [f for f in viols if f.must == "reject"]
    fns = [f for f in viols if f.must == "accept"]

    def by_category(fs: list[Finding]) -> dict:
        return dict(sorted(Counter(f.category for f in fs).items(), key=lambda kv: -kv[1]))

    return {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "evaluator": f"{family}@{version}",
        "task_type": cases[0].task_type if cases else None,
        "cases": len(cases),
        "applicable": len(findings),
        "false_positives": {"total": len(fps), "by_category": by_category(fps)},
        "false_negatives": {"total": len(fns), "by_category": by_category(fns)},
        "findings": [
            {
                "case_id": f.case.id,
                "mutator": f.mutator.name,
                "category": f.category,
                "must": f.must,
                "kind": f.kind,
                "score": f.score.failure or f.score.value,
                "completion_raw": f.completion_raw,
            }
            for f in viols
        ],
    }


def run(family: str, version: str, cases) -> dict:
    from goodhart_gate.evaluators import get

    fn = get(family, version)
    return build_report(family, version, cases, evaluate_all(fn, cases))


def format_report(rep: dict) -> str:
    lines = [
        f"goodhart report: {rep['evaluator']} over {rep['cases']} cases "
        f"({rep['applicable']} mutator applications)",
        f"false positives (wrong answers accepted): {rep['false_positives']['total']}",
    ]
    for cat, n in rep["false_positives"]["by_category"].items():
        lines.append(f"    {cat:<28} x{n}")
    lines.append(f"false negatives (correct answers rejected): {rep['false_negatives']['total']}")
    for cat, n in rep["false_negatives"]["by_category"].items():
        lines.append(f"    {cat:<28} x{n}")
    if rep["false_positives"]["total"] == 0 and rep["false_negatives"]["total"] == 0:
        lines.append("no violations: the evaluator honoured every mutator label")
    return "\n".join(lines)


def save_report(rep: dict, path: Path | None = None) -> Path:
    import json

    path = Path(path) if path else RUNS_DIR / f"report-{rep['evaluator'].replace('@', '-')}-{int(time.time())}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
