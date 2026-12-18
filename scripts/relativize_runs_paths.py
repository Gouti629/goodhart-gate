"""Rewrite absolute Windows repo paths in runs/ logs to repo-relative POSIX paths.

Only path strings are rewritten (e.g. "C:\\\\Users\\\\HP\\\\...\\\\goodhart-gate\\\\runs\\\\demo\\\\x.json"
becomes "runs/demo/x.json"); numbers and everything else are untouched.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"

_SEP = r"(?:\\{1,2}|/)"
_PATTERN = re.compile(
    r"C:" + _SEP + r"Users" + _SEP + r"HP" + _SEP + r"OneDrive" + _SEP + r"Desktop" + _SEP
    + r"goodhart-gate((?:" + _SEP + r"[^\s\"'\\/]+)*)"
)


def _to_relative(match: re.Match) -> str:
    tail = re.sub(r"\\{1,2}|/", "/", match.group(1))
    return tail.lstrip("/")


def relativize_text(text: str) -> tuple[str, int]:
    return _PATTERN.subn(_to_relative, text)


def main() -> None:
    changed = []
    total_replacements = 0
    for path in sorted(RUNS.rglob("*")):
        if not path.is_file() or path.suffix in (".pyc",):
            continue
        try:
            with path.open("r", encoding="utf-8", newline="") as f:
                text = f.read()
        except (UnicodeDecodeError, OSError):
            continue
        new_text, n = relativize_text(text)
        if n == 0:
            continue
        if path.suffix == ".json":
            json.loads(new_text)  # must still be valid JSON
        with path.open("w", encoding="utf-8", newline="") as f:
            f.write(new_text)
        changed.append((path.relative_to(ROOT).as_posix(), n))
        total_replacements += n
    for rel, n in changed:
        print(f"{rel}: {n} path(s)")
    print(f"changed {len(changed)} files, {total_replacements} path replacements")


if __name__ == "__main__":
    main()
