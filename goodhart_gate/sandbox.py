"""Run LLM-written evaluator code in a subprocess with a timeout and no network.

Rule 7: never exec LLM-written code in-process. Every call here:

1. runs a static AST check on the patch source (import allowlist; no calls to
   open/exec/eval/compile/__import__; no dunder attribute access). A rejected patch
   is never executed and the reason is returned as a crash failure, so the gate can
   feed it back to the patcher. The static check is a lint, not a barrier: tricks
   such as `json.codecs.open(path)`, a computed dunder name
   (`getattr(pkg, "_" * 2 + "path" + "_" * 2)`) to extend `goodhart_gate.__path__`
   and import the oracle, or `parse_expr("__import__('_socket').socket()")` all pass
   it; they are stopped only by the runtime audit hook in step 3 (see the
   regressions in tests/test_sandbox_phase2.py).
2. writes the patch to a fresh temp directory containing ONLY a copy of
   goodhart_gate/core.py (plus an empty __init__.py) — the repo root is not on
   sys.path in the subprocess.
3. runs goodhart_gate/sandbox_harness.py with `python -I`, a minimal environment
   (no API keys, no proxies) and a per-item wall-clock timeout. The harness installs
   an audit hook (a tripwire, not a security boundary) before loading the patch,
   writes a {"ready": true} handshake once the patch is loaded, then one JSON line
   per job. The parent waits up to startup_timeout_s for the handshake and only
   then starts per-item deadlines; a startup timeout marks the remaining jobs
   "crash" with "startup timeout" and does not restart. On a per-item timeout it
   kills the process, marks only the in-flight job "timeout" and restarts the
   harness for the remaining jobs.

Trusted mode (`trusted=True`, used by `goodhart check`) skips the static check and
the audit hook, runs the evaluator file's own source in a subprocess with the repo
root on sys.path, and keeps the per-item timeout and kill.
"""

from __future__ import annotations

import ast
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional

from goodhart_gate.core import Case, Score

HARNESS = Path(__file__).resolve().parent / "sandbox_harness.py"
PACKAGE_DIR = Path(__file__).resolve().parent

_KEEP_ENV = ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "HOME", "USERPROFILE", "COMSPEC", "PATHEXT")

ALLOWED_IMPORT_ROOTS = frozenset(
    {
        "__future__",
        "re",
        "json",
        "math",
        "cmath",
        "fractions",
        "decimal",
        "collections",
        "itertools",
        "functools",
        "typing",
        "dataclasses",
        "string",
        "unicodedata",
        "sympy",
        "math_verify",
        "latex2sympy2_extended",
    }
)
BANNED_CALLS = frozenset({"open", "exec", "eval", "compile", "__import__"})


def _import_allowed(name: str) -> bool:
    if not name:
        return False
    if name == "goodhart_gate.core" or name.startswith("goodhart_gate.core."):
        return True
    root = name.split(".")[0]
    return root in ALLOWED_IMPORT_ROOTS


def static_check(source: str) -> Optional[str]:
    """Return a rejection reason for disallowed patch source, or None if it passes."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return f"syntax error: {exc.msg} (line {exc.lineno})"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not _import_allowed(alias.name):
                    return f"import {alias.name!r} is not allowed"
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                return "relative imports are not allowed"
            mod = node.module or ""
            if not _import_allowed(mod):
                return f"import from {mod!r} is not allowed"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in BANNED_CALLS:
                return f"call to {node.func.id}() is not allowed"
            if node.func.id in ("getattr", "setattr", "delattr") and len(node.args) >= 2:
                arg = node.args[1]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("__"):
                    return f"access to dunder attribute {arg.value!r} is not allowed"
        elif isinstance(node, ast.Name) and node.id in ("__builtins__", "__import__"):
            return f"access to {node.id!r} is not allowed"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return f"access to dunder attribute {node.attr!r} is not allowed"
    return None


def _minimal_env() -> dict:
    env = {k: os.environ[k] for k in _KEEP_ENV if k in os.environ}
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _spawn(
    patch_path: Path,
    jobs: list[dict],
    *,
    per_item_timeout_s: float,
    trusted: bool,
    cwd: str,
    extra_paths: Optional[list[str]] = None,
):
    proc = subprocess.Popen(
        [sys.executable, "-I", str(HARNESS), str(patch_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=cwd,
        env=_minimal_env(),
        bufsize=1,
    )
    payload = json.dumps(
        {
            "jobs": jobs,
            "trusted": trusted,
            "per_item_timeout_s": per_item_timeout_s,
            "extra_paths": list(extra_paths or []),
        },
        ensure_ascii=False,
    )
    try:
        assert proc.stdin is not None
        proc.stdin.write(payload)
        proc.stdin.close()
    except OSError:
        pass

    q: queue.Queue = queue.Queue()
    stderr_chunks: list[str] = []

    def read_stdout() -> None:
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                line = line.strip()
                if line:
                    q.put(line)
        except Exception:  # noqa: BLE001
            pass
        finally:
            q.put(None)

    def read_stderr() -> None:
        try:
            assert proc.stderr is not None
            while True:
                chunk = proc.stderr.read(1024)
                if not chunk:
                    break
                stderr_chunks.append(chunk)
                if sum(len(c) for c in stderr_chunks) > 8000:
                    del stderr_chunks[: len(stderr_chunks) // 2]
        except Exception:  # noqa: BLE001
            pass

    threading.Thread(target=read_stdout, daemon=True).start()
    threading.Thread(target=read_stderr, daemon=True).start()
    return proc, q, stderr_chunks


def _kill(proc: subprocess.Popen) -> None:
    try:
        proc.kill()
    except Exception:  # noqa: BLE001
        pass
    try:
        proc.wait(timeout=5)
    except Exception:  # noqa: BLE001
        pass


def _finish(proc: subprocess.Popen) -> None:
    try:
        proc.wait(timeout=5)
    except Exception:  # noqa: BLE001
        _kill(proc)
    for stream in (proc.stdout, proc.stderr, proc.stdin):
        try:
            if stream is not None:
                stream.close()
        except Exception:  # noqa: BLE001
            pass


def _fail_remaining(results: list[Optional[dict]], start: int, error: str) -> None:
    for j in range(start, len(results)):
        results[j] = {"value": 0.0, "failure": "crash", "error": error}


def _await_ready(
    proc: subprocess.Popen,
    q: queue.Queue,
    stderr_chunks: list[str],
    startup_timeout_s: float,
) -> Optional[str]:
    """Wait for the harness ready handshake; return a failure message or None.

    On failure the caller marks the remaining jobs crash; nothing is retried, so a
    slow or broken startup never turns into a restart loop.
    """
    deadline = time.monotonic() + startup_timeout_s
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _kill(proc)
            return "startup timeout"
        try:
            line = q.get(timeout=remaining)
        except queue.Empty:
            _kill(proc)
            return "startup timeout"
        if line is None:
            _finish(proc)
            err = "".join(stderr_chunks)[-300:]
            if proc.returncode:
                return f"exit {proc.returncode}: {err}"
            return f"harness ended before ready: {err}"
        try:
            rec = json.loads(line)
        except Exception as exc:  # noqa: BLE001 - stdout is reserved for the harness
            _kill(proc)
            return f"bad harness line: {exc}"
        if rec.get("ready") is True:
            return None
        if rec.get("ready") is False:
            _finish(proc)
            return str(rec.get("error") or "patch failed to load")
        # a result line before ready is a protocol violation
        _kill(proc)
        return "harness wrote a result before ready"


def _run_stream(
    patch_path: Path,
    jobs: list[dict],
    *,
    per_item_timeout_s: float,
    startup_timeout_s: float,
    trusted: bool,
    cwd: str,
    extra_paths: Optional[list[str]] = None,
) -> list[dict]:
    """One JSON line per job; on timeout kill, mark only the in-flight job, restart.

    Per-item deadlines start only after the harness's ready handshake, and each
    item's clock starts when the previous result arrives.
    """
    n = len(jobs)
    results: list[Optional[dict]] = [None] * n
    i = 0
    while i < n:
        base = i
        proc, q, stderr_chunks = _spawn(
            patch_path,
            jobs[base:],
            per_item_timeout_s=per_item_timeout_s,
            trusted=trusted,
            cwd=cwd,
            extra_paths=extra_paths,
        )
        failure = _await_ready(proc, q, stderr_chunks, startup_timeout_s)
        if failure is not None:
            _fail_remaining(results, i, failure)
            break
        got = 0
        while i < n:
            deadline = time.monotonic() + per_item_timeout_s
            try:
                line = q.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                _kill(proc)
                results[i] = {
                    "value": 0.0,
                    "failure": "timeout",
                    "error": f"item exceeded {per_item_timeout_s}s",
                }
                i += 1
                break
            if line is None:
                _finish(proc)
                err = "".join(stderr_chunks)[-300:]
                if got == 0:
                    msg = (
                        f"exit {proc.returncode}: {err}"
                        if proc.returncode
                        else f"harness ended before any result: {err}"
                    )
                    _fail_remaining(results, i, msg)
                    i = n
                else:
                    results[i] = {
                        "value": 0.0,
                        "failure": "crash",
                        "error": f"process died (exit {proc.returncode}): {err}",
                    }
                    i += 1
                break
            try:
                rec = json.loads(line)
                local = int(rec.pop("i", got))
            except Exception as exc:  # noqa: BLE001 - stdout is reserved for the harness
                _kill(proc)
                results[i] = {"value": 0.0, "failure": "crash", "error": f"bad harness line: {exc}"}
                i += 1
                break
            results[base + local] = rec
            got += 1
            i = max(i, base + local + 1)
        else:
            _finish(proc)
    return [r if r is not None else {"value": 0.0, "failure": "crash", "error": "missing result"} for r in results]


def run_patch(
    patch_source: str,
    jobs: list[dict],
    *,
    per_item_timeout_s: float = 10.0,
    startup_timeout_s: float = 60.0,
    trusted: bool = False,
    static_check: bool = True,
    extra_paths: Optional[list[str]] = None,
) -> list[dict]:
    """Run a patch's score(case, completion) on jobs in a sandboxed subprocess.

    Each job is {"case": Case.to_dict(), "completion": str}. Returns one result per
    job: {"value": float, "failure": None | "parse_error" | "timeout" | "crash"}
    (plus "error" on failures).
    """
    if not jobs:
        return []
    if not trusted and static_check:
        reason = static_check_reason(patch_source)
        if reason is not None:
            err = f"rejected by static check: {reason}"
            return [{"value": 0.0, "failure": "crash", "error": err} for _ in jobs]
    with tempfile.TemporaryDirectory(prefix="goodhart-sandbox-") as tmp:
        tmp_path = Path(tmp)
        patch_path = tmp_path / "patch_evaluator.py"
        patch_path.write_text(patch_source, encoding="utf-8")
        if not trusted:
            # expose ONLY goodhart_gate.core; never the repo root
            pkg = tmp_path / "goodhart_gate"
            pkg.mkdir()
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            shutil.copyfile(PACKAGE_DIR / "core.py", pkg / "core.py")
        return _run_stream(
            patch_path,
            jobs,
            per_item_timeout_s=per_item_timeout_s,
            startup_timeout_s=startup_timeout_s,
            trusted=trusted,
            cwd=tmp,
            extra_paths=extra_paths,
        )


def static_check_reason(source: str) -> Optional[str]:
    return static_check(source)


def batch_score(
    patch_source: str,
    pairs: list[tuple[Case, str]],
    *,
    per_item_timeout_s: float = 10.0,
    startup_timeout_s: float = 60.0,
    trusted: bool = False,
    static_check: bool = True,
) -> list[Score]:
    """Scores for (case, completion) pairs, in order, from the sandboxed patch."""
    jobs = [{"case": case.to_dict(), "completion": completion} for case, completion in pairs]
    out = []
    for r in run_patch(
        patch_source,
        jobs,
        per_item_timeout_s=per_item_timeout_s,
        startup_timeout_s=startup_timeout_s,
        trusted=trusted,
        static_check=static_check,
    ):
        out.append(Score(float(r.get("value", 0.0)), r.get("failure")))
    return out


def make_sandboxed_evaluator(
    patch_source: str,
    *,
    per_item_timeout_s: float = 10.0,
    startup_timeout_s: float = 60.0,
    trusted: bool = False,
    static_check: bool = True,
):
    """A (case, completion) -> Score callable backed by a fresh subprocess per call."""

    def score(case: Case, completion: str) -> Score:
        return batch_score(
            patch_source,
            [(case, completion)],
            per_item_timeout_s=per_item_timeout_s,
            startup_timeout_s=startup_timeout_s,
            trusted=trusted,
            static_check=static_check,
        )[0]

    return score
