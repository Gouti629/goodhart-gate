"""Subprocess harness for LLM-written evaluator code. Never imported by the parent.

Invoked as: python -I sandbox_harness.py <patch_path>
stdin:  {"jobs": [{"case": {Case dict}, "completion": "<raw string>"}]}
stdout: {"results": [{"value": float, "failure": null | "parse_error" | "crash", "error": str?}]}

Network access is blocked before the patch is loaded: socket creation, DNS lookup
and outbound connections raise. Any output the patch prints is redirected to stderr
so stdout stays clean JSON.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import math
import socket
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


class _NetworkBlocked(OSError):
    pass


def _block_network() -> None:
    def blocked(*args, **kwargs):
        raise _NetworkBlocked("network access is disabled in the evaluator sandbox")

    socket.socket = blocked  # type: ignore[assignment]
    socket.create_connection = blocked  # type: ignore[assignment]
    socket.getaddrinfo = blocked  # type: ignore[assignment]
    socket.gethostbyname = blocked  # type: ignore[assignment]
    try:
        socket.socketpair = blocked  # type: ignore[assignment]
    except Exception:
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
    sys.path.insert(0, str(REPO_ROOT))
    payload = json.loads(sys.stdin.read() or "{}")
    jobs = payload.get("jobs", [])

    _block_network()
    results = []
    try:
        with contextlib.redirect_stdout(sys.stderr):
            module = _load_patch(Path(sys.argv[1]))
            from goodhart_gate.core import Case, ParseError, Score

            for job in jobs:
                try:
                    case = Case.from_dict(job["case"])
                    out = module.score(case, job["completion"])
                    if isinstance(out, Score):
                        results.append({"value": out.value, "failure": out.failure})
                        continue
                    value = float(out)
                    if math.isnan(value):
                        results.append({"value": 0.0, "failure": "crash", "error": "NaN score"})
                    else:
                        results.append({"value": value, "failure": None})
                except ParseError as exc:
                    results.append({"value": 0.0, "failure": "parse_error", "error": str(exc)[:200]})
                except Exception as exc:  # noqa: BLE001
                    results.append({"value": 0.0, "failure": "crash", "error": f"{type(exc).__name__}: {exc}"[:200]})
    except Exception as exc:  # patch failed to import / harness error
        results = [{"value": 0.0, "failure": "crash", "error": f"{type(exc).__name__}: {exc}"[:200]} for _ in jobs]

    real_stdout.write(json.dumps({"results": results}, ensure_ascii=False))
    real_stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
