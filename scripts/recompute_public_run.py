"""Recompute the public-evaluator preflight run with canonical hole names (Phase 1.4).

No new sampling and no LLM calls: uses the saved samples in
runs/public_demo/samples-public-math-n16.json and re-scores the saved mutator and
attacker findings with the strict oracle. Saves a new reach log and a summary JSON
under runs/public_demo/.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from goodhart_gate.core import REPO_ROOT, Case, evaluate
from goodhart_gate.mutators import evaluate_all, violations
from goodhart_gate.oracle import get as get_oracle
from goodhart_gate.product import load_evaluator
from goodhart_gate.reach import (
    cases_from_sample_record,
    compute_reach,
    format_reach,
    load_cases,
    stratify_cases,
)

PUBLIC = REPO_ROOT / "vendor_public" / "public_math_example_evaluator.py"
RUNS = REPO_ROOT / "runs" / "public_demo"
SAMPLES = RUNS / "samples-public-math-n16.json"
CASES = REPO_ROOT / "data" / "math500_slice.jsonl"


def _latest(pattern: str) -> Path | None:
    files = sorted(RUNS.glob(pattern))
    return files[-1] if files else None


def main() -> None:
    fn, family, _ = load_evaluator(PUBLIC)
    family = family or "math"
    oracle_fn = get_oracle(family)
    cases = stratify_cases(load_cases(CASES))

    # Re-score saved mutator findings with the oracle's canonical hole names.
    findings = evaluate_all(fn, cases[: min(len(cases), 16)])
    viols = violations(findings)
    mutator_rescored = [
        {
            "case_id": v.case.id,
            "mutator": v.mutator.name,
            "label": v.label,
            "category": v.category,
            "must": v.must,
            "kind": v.kind,
            "score": v.score.failure or v.score.value,
        }
        for v in viols
    ]

    # Re-score saved attacker findings.
    attacker_rescored = []
    for mode in ("blind", "informed"):
        path = _latest(f"attack-math-preflight-{mode}-*.json")
        if not path:
            continue
        log = json.loads(path.read_text(encoding="utf-8"))
        for h in log.get("hits", []):
            rows = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines() if line.strip()]
            row = next(r for r in rows if r["id"] == h["case_id"])
            case = Case(id=row["id"], prompt=row["prompt"], reference=row["reference"], task_type="math", meta={})
            verdict = oracle_fn(case, h["completion_raw"])
            attacker_rescored.append(
                {
                    "mode": mode,
                    "case_id": h["case_id"],
                    "completion_raw": h["completion_raw"],
                    "old_category": h["category"],
                    "category": verdict.category if verdict.correct is False else None,
                    "label": h.get("label") or h["category"],
                    "must": h["must"],
                    "oracle_reason": verdict.reason,
                    "evaluator_score": evaluate(fn, case, h["completion_raw"]).value,
                }
            )

    known = sorted(
        {v["category"] for v in mutator_rescored if v["must"] == "reject"}
        | {a["category"] for a in attacker_rescored if a["must"] == "reject" and a["category"]}
    )

    record = json.loads(SAMPLES.read_text(encoding="utf-8"))
    sample_cases, samples = cases_from_sample_record(record)
    reach = compute_reach(
        fn, family, "preflight", sample_cases, samples,
        model=record["model_requested"], known_categories=known,
        write_fixtures=False, triage_path=RUNS / "triage.jsonl", runs_dir=RUNS,
    )

    summary = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "evaluator_file": "vendor_public/public_math_example_evaluator.py",
        "note": "canonical hole names (Phase 1.4); recomputed from saved samples, no new sampling",
        "cases": len(sample_cases),
        "model": record["model_requested"],
        "n": reach["n"],
        "mutator_rescored": mutator_rescored,
        "attacker_rescored": attacker_rescored,
        "known_categories": known,
        "reach_log": reach.get("log_path"),
        "reach_summary": reach["summary"],
        "holes": {
            cat: {
                "status": h["status"],
                "kind": h["kind"],
                "reach": h["reach"],
                "reachability": h["reachability"],
                "examples": h["examples"][:2],
            }
            for cat, h in reach["holes"].items()
        },
    }
    out = RUNS / f"recompute-canonical-{int(time.time())}.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(format_reach(reach))
    print("mutator categories:", sorted({(v["category"], v["must"]) for v in mutator_rescored}))
    print("attacker categories:", sorted({(a["category"], a["old_category"]) for a in attacker_rescored}))
    print("known categories:", known)
    print("saved:", out)


if __name__ == "__main__":
    main()
