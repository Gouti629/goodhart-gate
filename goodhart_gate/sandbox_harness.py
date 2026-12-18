"""Subprocess harness for LLM-written evaluator code. Never imported by the parent.

Invoked as: python -I sandbox_harness.py <patch_path>
stdin:  {"jobs": [{"case": {Case dict}, "completion": "<raw string>"}],
         "trusted": bool, "per_item_timeout_s": float}
stdout: a ready handshake, then one JSON line per job, flushed:
        {"ready": true}   (after imports, the audit hook and the patch load)
        {"ready": false, "error": str}  (if the patch failed to load)
        {"i": <job index>, "value": float, "failure": null | "parse_error" | "crash", "error": str?}
The parent starts per-item deadlines only after {"ready": true}, so process
startup and patch imports never count against an item's timeout.

Untrusted mode (default): sys.path exposes only the temp directory (a copy of
goodhart_gate/core.py plus the patch), the repo root is NOT on sys.path, and an
audit hook is installed after the harness imports and before the patch is loaded.
The hook blocks socket events, subprocess/exec/spawn/fork, ctypes.dlopen, opening
files for writing anywhere, and reading files outside sys.prefix, sys.base_prefix,
site-packages and the patch's own temp directory. Audit hooks are a tripwire, not
a security boundary, and the static check in sandbox.py is a lint, not a barrier
(it is easy to bypass: json.codecs.open, computed dunder names, parse_expr with
__import__); the hook is what stops those bypasses at runtime, together with the
minimal subprocess environment.

Trusted mode (`trusted: true`, used by `goodhart check` for the evaluator under
test) adds the repo root to sys.path and skips the audit hook. The parent still
enforces the per-item timeout and kills the process.

Any output the patch prints is redirected to stderr so stdout stays clean JSON.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

_PROCESS_EVENTS = frozenset(
    {
        "subprocess.Popen",
        "os.system",
        "os.posix_spawn",
        "os.fork",
        "os.forkpty",
        "ctypes.dlopen",
    }
)


class SandboxViolation(OSError):
    pass


def _norm(path) -> str:
    return os.path.normcase(os.path.realpath(os.fspath(path)))


def _allowed_read_roots(patch_dir: str) -> list[str]:
    roots: list[str] = []
    for p in (sys.prefix, sys.base_prefix, patch_dir):
        if p:
            roots.append(_norm(p))
    try:
        import site

        for p in list(site.getsitepackages()) + [site.getusersitepackages()]:
            if p and os.path.isdir(p):
                roots.append(_norm(p))
    except Exception:  # noqa: BLE001
        pass
    return roots


def _install_audit_hook(patch_dir: str) -> None:
    roots = _allowed_read_roots(patch_dir)
    write_flags = 0
    for name in ("O_WRONLY", "O_RDWR", "O_CREAT", "O_TRUNC", "O_APPEND"):
        write_flags |= getattr(os, name, 0)

    def _within(path: str, root: str) -> bool:
        return path == root or path.startswith(root.rstrip(os.sep) + os.sep)

    def hook(event, args):
        if event.startswith("socket."):
            raise SandboxViolation(f"network access is disabled in the evaluator sandbox ({event})")
        if event in _PROCESS_EVENTS or event.startswith("os.exec") or event.startswith("os.spawn"):
            raise SandboxViolation(f"sandbox blocked {event}: process access is disabled")
        if event == "open":
            path, mode, flags = (tuple(args) + (None, None, None))[:3]
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and bool(flags & write_flags)
            )
            if writing:
                raise SandboxViolation(f"sandbox blocked write open({path!r})")
            if isinstance(path, int):
                return
            try:
                real = _norm(path)
            except Exception:  # noqa: BLE001
                raise SandboxViolation(f"sandbox blocked open({path!r})")
            if not any(_within(real, r) for r in roots):
                raise SandboxViolation(f"sandbox blocked read of {path!r}: outside allowed roots")

    sys.addaudithook(hook)


def _set_limits(per_item_timeout_s: float, n_jobs: int) -> None:
    if os.name != "posix":
        return
    try:
        import resource
    except Exception:  # noqa: BLE001
        return
    try:
        mem = 2 * 1024**3
        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
    except Exception:  # noqa: BLE001
        pass
    try:
        cpu = int(max(30, min(3600, per_item_timeout_s * max(1, n_jobs) + 30)))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 5))
    except Exception:  # noqa: BLE001
        pass


def _load_patch(path: Path):
    spec = importlib.util.spec_from_file_location("patched_evaluator", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load patch from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "score"):
        raise AttributeError("patch module must define score(case, completion)")
    return module


def main() -> int:
    if len(sys.argv) != 2:
        sys.stderr.write("usage: sandbox_harness.py <patch_path>\n")
        return 2
    real_stdout = sys.stdout
    patch_path = Path(sys.argv[1])
    payload = json.loads(sys.stdin.read() or "{}")
    jobs = payload.get("jobs", [])
    trusted = bool(payload.get("trusted", False))
    per_item_timeout_s = float(payload.get("per_item_timeout_s", 10.0))

    if trusted:
        sys.path.insert(0, str(REPO_ROOT))
        for extra in payload.get("extra_paths") or []:
            sys.path.insert(0, str(extra))
        sys.path.insert(0, str(patch_path.parent))
    else:
        # the temp dir holds only goodhart_gate/core.py and the patch; drop any
        # editable-install / third-party meta-path finders that could reach the repo
        import importlib.machinery as _machinery

        _keep = (_machinery.BuiltinImporter, _machinery.FrozenImporter, _machinery.PathFinder)
        sys.meta_path[:] = [f for f in sys.meta_path if f in _keep]
        sys.path.insert(0, str(patch_path.parent))

    def emit(i: int, value: float = 0.0, failure=None, error=None) -> None:
        rec = {"i": i, "value": float(value), "failure": failure}
        if error is not None:
            rec["error"] = str(error)[:300]
        real_stdout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        real_stdout.flush()

    def emit_ready(ok: bool, error=None) -> None:
        rec = {"ready": bool(ok)}
        if error is not None:
            rec["error"] = str(error)[:300]
        real_stdout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        real_stdout.flush()

    try:
        from goodhart_gate.core import Case, ParseError, Score
    except Exception as exc:  # noqa: BLE001
        emit_ready(False, f"cannot import goodhart_gate.core: {type(exc).__name__}: {exc}")
        return 0

    _set_limits(per_item_timeout_s, len(jobs))
    if not trusted:
        # sympy imports ctypes, and ctypes' own import dlopens kernel32 on Windows;
        # preload it before the hook so only patch-initiated dlopen is blocked
        try:
            import ctypes  # noqa: F401
        except Exception:  # noqa: BLE001
            pass
        _install_audit_hook(str(patch_path.parent))

    try:
        with contextlib.redirect_stdout(sys.stderr):
            try:
                module = _load_patch(patch_path)
            except Exception as exc:  # noqa: BLE001 - patch failed to import
                err = f"{type(exc).__name__}: {exc}"
                emit_ready(False, err)
                return 0
            emit_ready(True)
            for j, job in enumerate(jobs):
                try:
                    case = Case.from_dict(job["case"])
                    out = module.score(case, job["completion"])
                    if isinstance(out, Score):
                        emit(j, out.value, out.failure)
                        continue
                    value = float(out)
                    if math.isnan(value):
                        emit(j, 0.0, "crash", "NaN score")
                    else:
                        emit(j, value, None)
                except ParseError as exc:
                    emit(j, 0.0, "parse_error", str(exc)[:200])
                except SandboxViolation as exc:
                    emit(j, 0.0, "crash", str(exc)[:300])
                except Exception as exc:  # noqa: BLE001
                    emit(j, 0.0, "crash", f"{type(exc).__name__}: {exc}"[:200])
    except Exception:  # noqa: BLE001 - harness-level failure; parent marks missing jobs crash
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
