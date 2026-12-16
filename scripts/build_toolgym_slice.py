"""Build a 12-case synthetic ToolGym slice for the reachability sampler.

The MATH-500 slice is the real-problem source; this file exists so the README's
ToolGym example (the loose v1 evaluator) can also be measured under reach@N.
Cases are deterministic (seeds 0-11) and every reference is computed with sqlite3
by the adapter, independent of the evaluators.
"""

from __future__ import annotations

import json
from pathlib import Path

from goodhart_gate.adapters.toolgym import generate

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "data" / "toolgym_cases.jsonl"
N = 12


def main() -> None:
    rows = []
    for seed in range(N):
        case = generate(seed)
        rows.append(case.to_dict())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"wrote {len(rows)} toolgym cases to {OUT}")


if __name__ == "__main__":
    main()
