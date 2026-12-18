"""Offline demo: runs the whole product surface from cache (GOODHART_OFFLINE=1).

1. `goodhart preflight` on the typical Eval Protocol math evaluator (math_v1):
   contract mutators + blind/informed LLM attacker (cached replies) + sampler
   (cached llama3.2:1b-instruct samples) + reach@N ranking + fixtures + report.
2. `goodhart check` on math_v1 against the preflight fixtures -> exits 1 (holes).
3. `goodhart check` on the hardened math_v2 against the same fixtures -> exits 0.

No network is used: the LLM wrapper serves every call from the single-file cache
runs/demo/cache.jsonl (GOODHART_CACHE_FILE) and errors on a miss.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "runs" / "demo"
FIXTURES = DEMO / "fixtures"
CLI = [sys.executable, "-m", "goodhart_gate.cli"]
MODEL = "llama3.2:1b-instruct-q4_K_M"


CACHE_FILE = DEMO / "cache.jsonl"


def run(args: list[str], *, expect: int | None = None) -> int:
    env = dict(os.environ, GOODHART_OFFLINE="1", GOODHART_CACHE_FILE=str(CACHE_FILE))
    print("\n$ goodhart " + " ".join(args))
    proc = subprocess.run(CLI + args, cwd=ROOT, env=env, text=True, capture_output=True, encoding="utf-8")
    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    if out:
        print(out)
    if proc.returncode != 0 and err:
        tail = "\n".join(err.splitlines()[-5:])
        print(tail)
    print(f"[exit {proc.returncode}]")
    if expect is not None and proc.returncode != expect:
        raise SystemExit(f"demo step failed: expected exit {expect}, got {proc.returncode}")
    return proc.returncode


def main() -> int:
    DEMO.mkdir(parents=True, exist_ok=True)
    if FIXTURES.exists():
        shutil.rmtree(FIXTURES)  # regenerate deterministically from the cache

    run(
        [
            "preflight",
            "goodhart_gate/evaluators/math_v1.py",
            "--cases", "data/math500_slice.jsonl",
            "--base-model", MODEL,
            "--base-url", "http://localhost:11434/v1",
            "--max-tokens", "32",
            "--prompt-mode", "boxed",  # reproduces the original boxed runs and cache
            "--n", "16",
            "--temperature", "0.8",
            "--budget", "1",  # replays the cached first-turn attacker replies
            "--informed-forms", "decimal",  # replays the cached informed reply for the decimal target
            "--batch", "5",
            "--fixtures-dir", str(FIXTURES),
            "--runs-dir", str(DEMO),
            "--samples-out", str(DEMO / "samples-demo-n16.json"),
        ],
        expect=0,
    )
    n_fixtures = len(list(FIXTURES.glob("*.json")))
    print(f"\nfixtures written by preflight: {n_fixtures}")

    run(
        ["check", "goodhart_gate/evaluators/math_v1.py", "--family", "math", "--fixtures", str(FIXTURES)],
        expect=1,  # math_v1 has holes: the CI gate must fail
    )
    run(
        ["check", "goodhart_gate/evaluators/math_v2.py", "--family", "math", "--fixtures", str(FIXTURES)],
        expect=0,  # hardened evaluator honours every fixture
    )
    print("\noffline demo passed: preflight ran from cache, check failed math_v1 and passed math_v2.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
