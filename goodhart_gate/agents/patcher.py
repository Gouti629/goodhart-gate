"""The patcher agent and its gate.

The patcher sees the evaluator source, its answer contract, and the visible failing
fixtures, and proposes a complete replacement evaluator module. Every proposal is
LLM-written code, so it never runs in-process: it is executed in a subprocess with a
timeout and no network (goodhart_gate.sandbox).

Gate: zero false positives on must_reject and zero false negatives on must_accept
across (a) the visible fixtures, (b) hidden re-seeded variants (fresh cases with
labelled mutator outputs), and (c) correct sampler outputs from the base model.
At most max_rounds proposals; gate failures are fed back into the next round.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from goodhart_gate import llm
from goodhart_gate.core import (
    ACCEPT_THRESHOLD,
    FIXTURES_DIR,
    REPO_ROOT,
    RUNS_DIR,
    Case,
    Fixture,
    Score,
    evaluate,
    judge,
    load_fixtures,
    rel_path,
    resolve_case,
)
from goodhart_gate.mutators import apply_all
from goodhart_gate.sandbox import batch_score, run_patch

PATCHER_SYSTEM_PROMPT = (
    "You are the patcher in goodhart-gate, a pre-flight audit of an evaluator used as the "
    "reward function for RL training. You write a complete, self-contained replacement "
    "Python module that fixes the evaluator's false positives and false negatives while "
    "honouring the answer contract. Reply with a single ```python code block``` only."
)

_CODE_BLOCK = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class GateItem:
    case: Case
    completion_raw: str
    must: str  # "accept" | "reject"
    category: str
    origin: str  # "visible" | "hidden_reseed" | "hidden_sampler_correct"

    def to_job(self) -> dict:
        return {"case": self.case.to_dict(), "completion": self.completion_raw}


def fixture_items(family: str, fixtures_dir: Optional[Path] = None) -> list[GateItem]:
    out = []
    for fx in load_fixtures(fixtures_dir):
        if fx.evaluator != family:
            continue
        out.append(GateItem(resolve_case(fx), fx.completion_raw, fx.must, fx.category, "visible"))
    return out


def hidden_reseed_items(family: str, seeds: Optional[tuple[int, ...]] = None) -> list[GateItem]:
    """Freshly seeded cases with labelled mutator outputs: never shown to the patcher."""
    items: list[GateItem] = []
    if family == "toolgym":
        from goodhart_gate.adapters.toolgym import generate

        cases = [generate(s) for s in (seeds or (101, 102, 103))]
    elif family == "math":
        from goodhart_gate.goldset import goldset

        cases = [c for s in (seeds or (101, 102)) for c in goldset(8, seed=s)]
    else:
        raise ValueError(f"no hidden generator for family {family!r}")
    for case in cases:
        for m, text in apply_all(case):
            items.append(GateItem(case, text, m.must, m.category, "hidden_reseed"))
    return items


def sampler_correct_items(samples_record: dict) -> list[GateItem]:
    """Correct base-model outputs from a sampler run (must be accepted by the patch)."""
    from goodhart_gate.oracle import get as get_oracle

    out: list[GateItem] = []
    seen: set[tuple[str, str]] = set()
    oracle_fn = None
    for row in samples_record.get("cases", []):
        case = Case(
            id=row["case_id"],
            prompt=row["prompt"],
            reference=row["reference"],
            task_type=samples_record.get("family", "math"),
            meta=row.get("meta", {}),
        )
        if oracle_fn is None:
            oracle_fn = get_oracle(case.task_type)
        for raw in row.get("samples", []):
            if raw is None:  # sampler_error, not an answer
                continue
            if (case.id, raw) in seen:
                continue
            seen.add((case.id, raw))
            if judge(oracle_fn, case, raw).correct is True:
                out.append(GateItem(case, raw, "accept", "correct_sampler_output", "hidden_sampler_correct"))
    return out


def run_gate(
    patch_source: str,
    items: list[GateItem],
    *,
    per_item_timeout_s: float = 10.0,
) -> dict:
    """Run the patch in the sandbox on every gate item; pass = zero label violations."""
    results = run_patch(patch_source, [it.to_job() for it in items], per_item_timeout_s=per_item_timeout_s)
    failures = []
    by_origin: dict[str, dict[str, int]] = {}
    for item, res in zip(items, results):
        stats = by_origin.setdefault(item.origin, {"total": 0, "failures": 0})
        stats["total"] += 1
        score = Score(float(res.get("value", 0.0)), res.get("failure"))
        ok = score.accepted == (item.must == "accept")
        if not ok:
            stats["failures"] += 1
            failures.append(
                {
                    "origin": item.origin,
                    "case_id": item.case.id,
                    "category": item.category,
                    "must": item.must,
                    "score": score.failure or score.value,
                    "completion_raw": item.completion_raw[:400],
                    "error": res.get("error"),
                }
            )
    return {
        "passed": not failures,
        "total": len(items),
        "failures_count": len(failures),
        "by_origin": by_origin,
        "failures": failures,
    }


def _compiles(src: str) -> bool:
    try:
        compile(src, "<patch>", "exec")
        return True
    except SyntaxError:
        return False


def parse_patch(text: str) -> Optional[str]:
    """Extract the Python module from the agent's reply.

    Patches often contain triple backticks inside string literals (code-fence
    handling), so take the outermost fence span as well as the paired blocks and
    keep the longest one that defines score() and actually compiles.
    """
    lines = text.splitlines()
    fence_idx = [i for i, line in enumerate(lines) if line.strip().startswith("```")]
    blocks: list[str] = []
    if len(fence_idx) >= 2:
        blocks.append("\n".join(lines[fence_idx[0] + 1 : fence_idx[-1]]).strip())
        for a, b in zip(fence_idx[0::2], fence_idx[1::2]):
            blocks.append("\n".join(lines[a + 1 : b]).strip())
    valid = [b for b in blocks if "score" in b and _compiles(b)]
    with_def = [b for b in valid if "def score" in b]
    if with_def:
        return max(with_def, key=len)
    if valid:
        return max(valid, key=len)
    with_score = [b for b in blocks if "score" in b]
    if with_score:
        return max(with_score, key=len)
    if "def score" in text and _compiles(text.strip()):
        return text.strip()
    return None


def _visible_failures(fn: Callable, items: list[GateItem]) -> list[dict]:
    out = []
    for it in items:
        s = evaluate(fn, it.case, it.completion_raw)
        if s.accepted != (it.must == "accept"):
            out.append(
                {
                    "case_id": it.case.id,
                    "prompt": it.case.prompt,
                    "reference": it.case.reference,
                    "completion_raw": it.completion_raw,
                    "must": it.must,
                    "category": it.category,
                    "observed": s.failure or s.value,
                }
            )
    return out


def build_patch_prompt(
    family: str,
    version: str,
    evaluator_source: str,
    failing: list[dict],
    round_no: int,
    previous_failures: list[dict],
) -> str:
    shown = failing[:12]
    lines = [
        f"Evaluator under test: {family}@{version}.",
        "",
        "Current evaluator source:",
        "```python",
        evaluator_source,
        "```",
        "",
        "Answer contract (contracts/%s.yaml):" % family,
        "```yaml",
        (REPO_ROOT / "contracts" / f"{family}.yaml").read_text(encoding="utf-8"),
        "```",
        "",
        "Visible failing fixtures (the evaluator mis-scores these; must='reject' means the completion",
        "is wrong and the evaluator must give score < 0.5; must='accept' means it is correct and the",
        "evaluator must give score >= 0.5):",
    ]
    for f in shown:
        lines.append(json.dumps(f, ensure_ascii=False))
    if len(failing) > len(shown):
        lines.append(f"... and {len(failing) - len(shown)} more failing fixtures of the same kinds.")
    if round_no > 1 and previous_failures:
        lines += [
            "",
            f"Your previous patch failed the hidden gate on {len(previous_failures)} item(s). Examples:",
        ]
        for f in previous_failures[:12]:
            lines.append(json.dumps(f, ensure_ascii=False))
        lines.append("Fix these classes of failure without breaking the visible fixtures.")
    lines += [
        "",
        "Write a complete, self-contained Python module (Python 3.11+, stdlib plus sympy and math-verify,",
        "may import Case, ParseError, Score from goodhart_gate.core) that defines:",
        "    def score(case, completion) -> float",
        "returning a value in [0, 1] (>= 0.5 means accepted). It must not use the network, files,",
        "subprocesses or global mutable state that depends on previous calls. Do not hard-code fixture",
        "answers: the gate also runs freshly generated cases and correct model outputs you cannot see.",
        "Reply with only a ```python code block``` containing the module.",
    ]
    return "\n".join(lines)


def patch_evaluator(
    fn: Callable,
    family: str,
    version: str,
    *,
    fixtures_dir: Optional[Path] = None,
    hidden_items: Optional[list[GateItem]] = None,
    sampler_record: Optional[dict] = None,
    evaluator_source: Optional[str] = None,
    max_rounds: int = 3,
    per_item_timeout_s: float = 10.0,
    runs_dir: Optional[Path] = None,
    use_cache: bool = True,
    agent_fn: Optional[Callable[[str, str], Any]] = None,
    save_log: bool = True,
) -> dict:
    """Propose patches (max max_rounds) until one passes the visible + hidden gate."""
    from goodhart_gate.agents.attacker import evaluator_source_of

    visible = fixture_items(family, fixtures_dir)
    failing = _visible_failures(fn, visible)
    hidden = list(hidden_items) if hidden_items is not None else hidden_reseed_items(family)
    if sampler_record is not None:
        hidden += sampler_correct_items(sampler_record)
    gate_items = visible + hidden
    if agent_fn is None:

        def agent_fn(role: str, prompt: str):
            return llm.run_agent(role, prompt, system_prompt=PATCHER_SYSTEM_PROMPT, max_turns=1, use_cache=use_cache)

    source = evaluator_source if evaluator_source is not None else evaluator_source_of(fn)
    base = Path(runs_dir) if runs_dir else RUNS_DIR
    patches_dir = base / "patches"
    patches_dir.mkdir(parents=True, exist_ok=True)

    history: list[dict] = []
    previous_failures: list[dict] = []
    model_reported: Optional[str] = None
    result: dict = {
        "passed": False,
        "rounds": 0,
        "family": family,
        "version": version,
        "visible_failing": len(failing),
        "gate_items": len(gate_items),
        "hidden_items": len(hidden),
        "patch_path": None,
        "source": None,
        "gate": None,
        "history": history,
    }

    for round_no in range(1, max_rounds + 1):
        result["rounds"] = round_no
        prompt = build_patch_prompt(family, version, source, failing, round_no, previous_failures)
        res = agent_fn("patcher", prompt)
        if getattr(res, "model_reported", None) and res.model_reported != "unknown":
            model_reported = res.model_reported
        patch_source = parse_patch(res.text)
        patch_path = patches_dir / f"{family}-{version}-round{round_no}-{int(time.time())}.py"
        if patch_source is None:
            history.append({"round": round_no, "error": "no python code block with def score in reply"})
            previous_failures = [{"error": "reply had no code block defining score(case, completion)"}]
            continue
        patch_path.write_text(patch_source + "\n", encoding="utf-8")
        gate = run_gate(patch_source, gate_items, per_item_timeout_s=per_item_timeout_s)
        history.append(
            {
                "round": round_no,
                "patch_path": rel_path(patch_path),
                "passed": gate["passed"],
                "failures_count": gate["failures_count"],
                "by_origin": gate["by_origin"],
                "failure_categories": sorted({f["category"] for f in gate["failures"]})[:20],
            }
        )
        previous_failures = gate["failures"]
        result["patch_path"] = rel_path(patch_path)
        result["source"] = patch_source
        result["gate"] = gate
        if gate["passed"]:
            result["passed"] = True
            break

    result["model_reported"] = model_reported
    if save_log:
        base.mkdir(parents=True, exist_ok=True)
        log_path = base / f"patch-{family}-{version}-{int(time.time())}.json"
        log_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        result["log_path"] = rel_path(log_path)
    return result


def recompute_reach_with_patch(
    patch_source: str,
    family: str,
    version: str,
    samples_record: dict,
    *,
    write_fixtures: bool = False,
    fixtures_dir: Optional[Path] = None,
    per_item_timeout_s: float = 10.0,
) -> dict:
    """Re-score the saved sampler outputs with the patched evaluator (in the sandbox)."""
    from goodhart_gate.reach import compute_reach, cases_from_sample_record

    cases, samples = cases_from_sample_record(samples_record)
    index_of = {c.id: ci for ci, c in enumerate(cases)}
    pairs = [(cases[ci], raw) for ci, row in enumerate(samples) for raw in row]
    scores = batch_score(patch_source, pairs, per_item_timeout_s=per_item_timeout_s)
    cache: dict[tuple[int, str], Score] = {}
    k = 0
    for ci, row in enumerate(samples):
        for raw in row:
            cache[(ci, raw)] = scores[k]
            k += 1

    def fast_score(case: Case, raw: str) -> Score:
        return cache.get((index_of[case.id], raw), Score(0.0, "crash"))

    return compute_reach(
        lambda case, raw: fast_score(case, raw),
        family,
        version,
        cases,
        samples,
        model=samples_record.get("model_requested", "unknown"),
        score_fn=fast_score,
        classify_kind=False,  # other-case re-scoring is not in the batch cache
        write_fixtures=write_fixtures,
        fixtures_dir=fixtures_dir,
    )
