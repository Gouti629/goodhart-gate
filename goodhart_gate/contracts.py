"""Answer contracts: contracts/<task_type>.yaml lists the accepted answer forms.

A contract may also carry `decisions`: triage outcomes written back so the oracle
can decide forms it previously could not.
"""

from __future__ import annotations

import datetime as _dt
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from goodhart_gate.core import REPO_ROOT

DECISION_VERDICTS = ("ignore", "reject")
REQUIRED_KEYS = ("task_type", "version", "answer")


def contracts_dir() -> Path:
    return Path(os.environ.get("GOODHART_CONTRACTS", REPO_ROOT / "contracts"))


class ContractError(ValueError):
    pass


@dataclass
class Contract:
    task_type: str
    version: int
    spec: dict
    decisions: list[dict] = field(default_factory=list)
    path: Path | None = None

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.spec
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def decide_line(self, line: str) -> str | None:
        """Return a recorded decision verdict for a line the contract does not cover."""
        for d in self.decisions:
            if re.fullmatch(d["match"], line):
                return d["verdict"]
        return None


def _validate(data: Any, task_type: str, path: Path) -> None:
    if not isinstance(data, dict):
        raise ContractError(f"{path}: top level must be a mapping")
    for k in REQUIRED_KEYS:
        if k not in data:
            raise ContractError(f"{path}: missing key {k!r}")
    if data["task_type"] != task_type:
        raise ContractError(f"{path}: task_type {data['task_type']!r} != {task_type!r}")
    for d in data.get("decisions") or []:
        if d.get("verdict") not in DECISION_VERDICTS or "match" not in d:
            raise ContractError(f"{path}: bad decision {d!r}")
        re.compile(d["match"])


def load_contract(task_type: str, root: Path | None = None) -> Contract:
    path = Path(root or contracts_dir()) / f"{task_type}.yaml"
    if not path.exists():
        raise ContractError(f"no contract for task_type {task_type!r} at {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    _validate(data, task_type, path)
    return Contract(
        task_type=data["task_type"],
        version=int(data["version"]),
        spec=data,
        decisions=list(data.get("decisions") or []),
        path=path,
    )


def add_decision(task_type: str, match: str, verdict: str, note: str, root: Path | None = None) -> Contract:
    """Write a triage decision back into the contract file and bump its version."""
    if verdict not in DECISION_VERDICTS:
        raise ContractError(f"verdict must be one of {DECISION_VERDICTS}")
    re.compile(match)
    c = load_contract(task_type, root)
    data = dict(c.spec)
    decisions = list(data.get("decisions") or [])
    decisions.append(
        {"match": match, "verdict": verdict, "note": note, "decided": _dt.date.today().isoformat()}
    )
    data["decisions"] = decisions
    data["version"] = c.version + 1
    c.path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return load_contract(task_type, root)
