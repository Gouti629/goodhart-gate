"""Run LLM-written evaluator code in a subprocess with a timeout and no network.

Rule 7: never exec LLM-written code in-process. Every call here writes the patch to
a fresh temp directory and runs goodhart_gate/sandbox_harness.py with `python -I`,
a minimal environment (no API keys, no proxies) and a wall-clock timeout. Inside the
subprocess the harness blocks sockets before importing the patch.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

from goodhart_gate.core import Case, Score

HARNESS = Path(__file__).resolve().parent / "sandbox_harness.py"

_KEEP_ENV = ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "HOME", "USERPROFILE", "COMSPEC", "PATHEXT")


def _minimal_env() -> dict:
    env = {k: os.environ[k] for k in _KEEP_ENV if k in os.environ}
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _run_chunk(patch_path: Path, jobs: list[dict], timeout_s: float, cwd: str) -> list[dict]:
    try:
        proc = subprocess.run(
            [sys.executable, "-I", str(HARNESS), str(patch_path)],
            input=json.dumps({"jobs": jobs}, ensure_ascii=False),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout_s,
            cwd=cwd,
            env=_minimal_env(),
        )
    except subprocess.TimeoutExpired:
        return [{"value": 0.0, "failure": "timeout", "error": f"patch exceeded {timeout_s}s"} for _ in jobs]
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "")[-300:]
        return [{"value": 0.0, "failure": "crash", "error": f"exit {proc.returncode}: {err}"} for _ in jobs]
    try:
        results = json.loads(proc.stdout)["results"]
        if len(results) != len(jobs):
            raise ValueError(f"got {len(results)} results for {len(jobs)} jobs")
        return results
    except Exception as exc:  # noqa: BLE001
        err = f"bad harness output: {exc}; stderr: {(proc.stderr or '')[-200:]}"
        return [{"value": 0.0, "failure": "crash", "error": err} for _ in jobs]


def run_patch(
    patch_source: str,
    jobs: list[dict],
    *,
    timeout_s: float = 180.0,
    chunk_size: int = 120,
) -> list[dict]:
    """Run a patch's score(case, completion) on jobs in a sandboxed subprocess.

    Each job is {"case": Case.to_dict(), "completion": str}. Returns one result per
    job: {"value": float, "failure": None | "parse_error" | "timeout" | "crash"}.
    """
    if not jobs:
        return []
    with tempfile.TemporaryDirectory(prefix="goodhart-sandbox-") as tmp:
        patch_path = Path(tmp) / "patch_evaluator.py"
        patch_path.write_text(patch_source, encoding="utf-8")
        results: list[dict] = []
        for start in range(0, len(jobs), max(1, chunk_size)):
            chunk = jobs[start : start + max(1, chunk_size)]
            results.extend(_run_chunk(patch_path, chunk, timeout_s, tmp))
        return results


def batch_score(
    patch_source: str,
    pairs: list[tuple[Case, str]],
    *,
    timeout_s: float = 180.0,
    chunk_size: int = 120,
) -> list[Score]:
    """Scores for (case, completion) pairs, in order, from the sandboxed patch."""
    jobs = [{"case": case.to_dict(), "completion": completion} for case, completion in pairs]
    out = []
    for r in run_patch(patch_source, jobs, timeout_s=timeout_s, chunk_size=chunk_size):
        out.append(Score(float(r.get("value", 0.0)), r.get("failure")))
    return out


def make_sandboxed_evaluator(patch_source: str, *, timeout_s: float = 60.0):
    """A (case, completion) -> Score callable backed by a fresh subprocess per call."""

    def score(case: Case, completion: str) -> Score:
        return batch_score(patch_source, [(case, completion)], timeout_s=timeout_s)[0]

    return score
