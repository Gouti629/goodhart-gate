"""Re-score the saved math samples with the saved math patch in the sandbox.

No LLM or sampler calls: uses runs/patches/math-v1-round1-*.py and
runs/samples-llama3.2-1b-n16.json. Per-item timeout 10s; a timeout on an
oracle-correct sample is now a false negative (fn_timeout) and is still counted
in execution_failures.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from goodhart_gate.agents.patcher import recompute_reach_with_patch

ROOT = Path(__file__).resolve().parents[1]
PATCH = sorted((ROOT / "runs" / "patches").glob("math-v1-round1-*.py"))[-1]
SAMPLES = ROOT / "runs" / "samples-llama3.2-1b-n16.json"
OUT = ROOT / "runs" / f"recompute-math-patch-{int(time.time())}.json"


def main() -> None:
    patch_source = PATCH.read_text(encoding="utf-8")
    record = json.loads(SAMPLES.read_text(encoding="utf-8"))
    t0 = time.monotonic()
    rep = recompute_reach_with_patch(
        patch_source, "math", "v1+patched", record, per_item_timeout_s=10.0
    )
    elapsed = time.monotonic() - t0
    summary = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "patch": PATCH.relative_to(ROOT).as_posix(),
        "samples": SAMPLES.relative_to(ROOT).as_posix(),
        "per_item_timeout_s": 10.0,
        "elapsed_s": round(elapsed, 1),
        "holes": {k: v["reachability"] for k, v in rep["holes"].items()},
        "summary": rep["summary"],
        "accepted_undecided": rep.get("accepted_undecided"),
        "reach_log": rep.get("log_path"),
    }
    OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"saved: {OUT}")


if __name__ == "__main__":
    main()
