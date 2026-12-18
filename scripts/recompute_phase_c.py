"""Phase C recompute with the Phase B oracle, from saved samples only.

No LLM or sampler calls. Recomputes, and saves new runs under runs/:
- the public demo (runs/public_demo/samples-public-math-n16.json, public evaluator)
- math@v1 (runs/samples-llama3.2-1b-n16.json, goodhart_gate/evaluators/math_v1.py)
- the math patch (runs/samples-llama3.2-1b-n16.json, saved patch in the sandbox)
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"


def recompute_math_v1() -> dict:
    from goodhart_gate.product import load_evaluator
    from goodhart_gate.reach import cases_from_sample_record, compute_reach, format_reach

    fn, _family, _ = load_evaluator(ROOT / "goodhart_gate" / "evaluators" / "math_v1.py")
    record = json.loads((RUNS / "samples-llama3.2-1b-n16.json").read_text(encoding="utf-8"))
    cases, samples = cases_from_sample_record(record)
    rep = compute_reach(
        fn, "math", "v1", cases, samples,
        model=record["model_requested"],
        triage_path=RUNS / "triage.jsonl",
        runs_dir=RUNS,
    )
    print(format_reach(rep))
    print("saved:", rep.get("log_path"))
    return rep


def main() -> None:
    print("== public demo")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "recompute_public_run.py")], check=True)
    print("== math@v1")
    recompute_math_v1()
    print("== math patch")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "recompute_math_patch.py")], check=True)


if __name__ == "__main__":
    main()
