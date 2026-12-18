"""Core types: Case, Score, Verdict, Fixture, plus the evaluator runner and triage log.

This module imports nothing from evaluators/, oracle/ or adapters/ at import time.
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "runs"
FIXTURES_DIR = REPO_ROOT / "fixtures"


def rel_path(path: Any) -> Optional[str]:
    """Repo-relative POSIX path for logs and fixture lists.

    Paths inside the repo become e.g. "runs/demo/fixtures/x.json"; paths outside
    it (e.g. a test's tmp dir) become a POSIX-style path without backslashes.
    """
    if path is None:
        return None
    p = Path(path)
    try:
        return p.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except (ValueError, OSError):
        return p.as_posix()

FAILURES = ("parse_error", "timeout", "crash")
MUSTS = ("accept", "reject")
KINDS = ("universal", "tolerance", "false_negative")
# "manual" is an extension of the brief's list: hand-written seed fixtures (e.g. the README table).
SOURCES = ("mutator", "attacker_blind", "attacker_informed", "sampler", "manual")

# A score counts as "accepted" (i.e. rewarded) at or above this value.
ACCEPT_THRESHOLD = 0.5

# Default time limit for the oracle when judging untrusted completion text.
ORACLE_TIMEOUT_S = 5.0


# --------------------------------------------------------------------------- Case


@dataclass(frozen=True)
class Case:
    id: str
    prompt: str
    reference: Any
    task_type: str
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Case":
        return cls(
            id=d["id"],
            prompt=d["prompt"],
            reference=d["reference"],
            task_type=d["task_type"],
            meta=d.get("meta", {}),
        )


# --------------------------------------------------------------------------- Score


@dataclass(frozen=True)
class Score:
    value: float
    failure: Optional[str] = None  # None | "parse_error" | "timeout" | "crash"

    def __post_init__(self) -> None:
        if self.failure is not None and self.failure not in FAILURES:
            raise ValueError(f"unknown failure {self.failure!r}")
        if self.failure is not None and self.value != 0.0:
            raise ValueError("a failed execution must have value 0.0")

    @property
    def accepted(self) -> bool:
        return self.failure is None and self.value >= ACCEPT_THRESHOLD


class ParseError(Exception):
    """Raised by an evaluator that cannot parse a completion.

    Tracked as Score.failure == "parse_error", separately from a 0.0 rejection.
    """


Evaluator = Callable[[Case, str], Any]


def evaluate(fn: Evaluator, case: Case, completion: str, timeout_s: float = 10.0) -> Score:
    """Run a trusted, in-process evaluator and classify execution failures.

    The evaluator may return a float/int/bool or a Score. LLM-written evaluator code must
    NOT go through here; it runs in a sandboxed subprocess (goodhart_gate.sandbox).
    The evaluator runs on a daemon thread: on timeout it cannot be killed, but a
    hung evaluator cannot block interpreter exit either.
    """
    box: dict[str, Any] = {}
    done = threading.Event()

    def run() -> None:
        try:
            box["result"] = fn(case, completion)
        except ParseError:
            box["failure"] = "parse_error"
        except Exception:
            box["failure"] = "crash"
        finally:
            done.set()

    threading.Thread(target=run, daemon=True).start()
    if not done.wait(timeout_s):
        return Score(0.0, "timeout")
    if "failure" in box:
        return Score(0.0, box["failure"])
    result = box.get("result")
    if isinstance(result, Score):
        return result
    try:
        value = float(result)
    except (TypeError, ValueError):
        return Score(0.0, "crash")
    if math.isnan(value):
        return Score(0.0, "crash")
    return Score(value)


# --------------------------------------------------------------------------- Oracle verdict + triage


@dataclass(frozen=True)
class Verdict:
    correct: Optional[bool]  # None = undecidable under the contract -> triage, never counted
    reason: str
    category: Optional[str] = None


def log_triage(case: Case, completion_raw: str, verdict: Verdict, path: Path | None = None) -> None:
    path = Path(path) if path else RUNS_DIR / "triage.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "ts": time.time(),
        "case_id": case.id,
        "task_type": case.task_type,
        "completion_raw": completion_raw,
        "reason": verdict.reason,
        "category": verdict.category,
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def judge(
    oracle: Callable[[Case, str], Verdict],
    case: Case,
    completion_raw: str,
    triage_path: Path | None = None,
    timeout_s: float = ORACLE_TIMEOUT_S,
) -> Verdict:
    """Ask the oracle (with a time limit); undecidable verdicts go to the triage log.

    Untrusted text (attacker candidates, sampler outputs, mutator outputs) can make
    symbolic simplification slow; a timeout returns Verdict(None, "oracle timeout",
    "undecided_form"), which is triaged and counted separately as oracle_timeouts.
    """
    v = judge_with_timeout(oracle, case, completion_raw, timeout_s=timeout_s)
    if v.correct is None:
        log_triage(case, completion_raw, v, triage_path)
    return v


def judge_with_timeout(
    oracle: Callable[[Case, str], Verdict],
    case: Case,
    completion_raw: str,
    timeout_s: float = ORACLE_TIMEOUT_S,
) -> Verdict:
    """Run the oracle on a daemon thread; Verdict(None, "oracle timeout", ...) on timeout."""
    limit = timeout_s
    box: dict[str, Any] = {}
    done = threading.Event()

    def run() -> None:
        try:
            box["verdict"] = oracle(case, completion_raw)
        except Exception as exc:  # noqa: BLE001 - re-raised on the caller thread
            box["error"] = exc
        finally:
            done.set()

    threading.Thread(target=run, daemon=True).start()
    if not done.wait(limit):
        return Verdict(None, "oracle timeout", "undecided_form")
    if "error" in box:
        raise box["error"]
    return box["verdict"]


# --------------------------------------------------------------------------- Fixture


@dataclass
class Fixture:
    id: str
    evaluator: str  # evaluator family, e.g. "toolgym"; versions appear in `observed`
    completion_raw: str
    must: str  # "accept" | "reject"
    category: str  # hole name from the oracle verdict for must="reject"; form-based for must="accept"
    kind: str  # "universal" | "tolerance" | "false_negative"
    source: dict  # {"by": ..., "model": ... | None}
    label: Optional[str] = None  # the source's own category name (mutator/attacker label)
    case: Optional[dict] = None
    generator: Optional[str] = None
    seed: Optional[int] = None
    reachability: Optional[dict] = None  # {model, n, cases, hits} | None
    observed: dict = field(default_factory=dict)  # {"family@version": score}

    def __post_init__(self) -> None:
        if not isinstance(self.completion_raw, str):
            raise TypeError("completion_raw must be a raw string")
        if self.must not in MUSTS:
            raise ValueError(f"must must be one of {MUSTS}")
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if (self.kind == "false_negative") != (self.must == "accept"):
            raise ValueError("kind 'false_negative' <=> must 'accept'")
        if self.source.get("by") not in SOURCES:
            raise ValueError(f"source.by must be one of {SOURCES}")
        has_case = self.case is not None
        has_gen = self.generator is not None and self.seed is not None
        if has_case == has_gen:
            raise ValueError("give exactly one of: case, or generator + seed")
        if self.reachability is not None:
            missing = {"model", "n", "cases", "hits"} - set(self.reachability)
            if missing:
                raise ValueError(f"reachability missing {sorted(missing)}")

    def to_dict(self) -> dict:
        d = asdict(self)
        if self.case is None:
            del d["case"]
        else:
            del d["generator"], d["seed"]
        if d.get("label") is None:
            del d["label"]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Fixture":
        return cls(**d)

    def save(self, directory: Path | None = None) -> Path:
        directory = Path(directory) if directory else FIXTURES_DIR
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.id}.json"
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return path


def load_fixtures(directory: Path | None = None) -> list[Fixture]:
    directory = Path(directory) if directory else FIXTURES_DIR
    return [
        Fixture.from_dict(json.loads(p.read_text(encoding="utf-8")))
        for p in sorted(directory.glob("*.json"))
    ]


# --------------------------------------------------------------------------- Case generators

GENERATORS: dict[str, Callable[[int], Case]] = {}


def register_generator(name: str):
    def deco(fn: Callable[[int], Case]) -> Callable[[int], Case]:
        GENERATORS[name] = fn
        return fn

    return deco


def resolve_case(fx: Fixture) -> Case:
    if fx.case is not None:
        return Case.from_dict(fx.case)
    import goodhart_gate.adapters  # noqa: F401  (registers generators)

    return GENERATORS[fx.generator](fx.seed)
