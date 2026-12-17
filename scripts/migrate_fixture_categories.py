"""Migrate fixtures to canonical hole names (Phase 1.4).

For every fixture with must="reject": set `category` from the oracle verdict and
move the old category to `label`. False-negative fixtures (must="accept") keep
their form-based categories. Ids and filenames are unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path

from goodhart_gate.core import REPO_ROOT, resolve_case
from goodhart_gate.oracle import get as get_oracle


def fixture_dirs() -> list[Path]:
    dirs = [REPO_ROOT / "fixtures"]
    dirs += sorted((REPO_ROOT / "runs").glob("*/fixtures"))
    return [d for d in dirs if d.is_dir()]


def migrate_file(path: Path) -> dict | None:
    d = json.loads(path.read_text(encoding="utf-8"))
    if d.get("must") != "reject":
        return None
    old = d.get("category")
    case = resolve_case_json(d)
    verdict = get_oracle(case.task_type)(case, d["completion_raw"])
    if verdict.correct is not False or not verdict.category:
        return {"file": str(path), "old": old, "new": None, "reason": str(verdict)}
    if verdict.category != old:
        d["label"] = old
        d["category"] = verdict.category
        path.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    elif "label" not in d:
        d["label"] = old
        path.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"file": str(path), "old": old, "new": verdict.category}


def resolve_case_json(d: dict):
    from goodhart_gate.core import Fixture

    return resolve_case(Fixture.from_dict(d))


def main() -> None:
    changes = []
    for directory in fixture_dirs():
        for path in sorted(directory.glob("*.json")):
            r = migrate_file(path)
            if r:
                changes.append(r)
    for r in changes:
        rel = Path(r["file"]).resolve().relative_to(REPO_ROOT).as_posix()
        print(f"{rel}: {r['old']} -> {r['new']}" + (f"  ({r.get('reason')})" if r.get("reason") else ""))
    print(f"processed {len(changes)} reject fixtures")


if __name__ == "__main__":
    main()
