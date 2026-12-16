"""Product surface: preflight (one command) and check (CI gate).

- preflight: load an evaluator from a .py file, attack it (contract mutators when
  the family is known, plus blind and informed LLM attackers), sample a fixed base
  model over the cases, rank holes by reach@N, write fixtures, print the report.
- check: replay fixtures against an evaluator file; exit non-zero on any failure.
"""

from __future__ import annotations

import importlib.util
import json
import time
import time as _time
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
    evaluate,
    load_fixtures,
    resolve_case,
)
from goodhart_gate.mutators import evaluate_all, for_task, violations
from goodhart_gate.reach import (
    compute_reach,
    format_reach,
    load_cases,
    sample_cases,
    save_samples,
    stratify_cases,
)

_FAMILY_ATTRS = ("FAMILY", "TASK_TYPE", "TASK")


def load_evaluator(path: Path) -> tuple[Callable, Optional[str], str]:
    """Import an evaluator module from a file. It must define score(case, completion)."""
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"evaluator file not found: {path}")
    source = path.read_text(encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"goodhart_evaluator_{path.stem}", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load evaluator from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, "score", None)
    if not callable(fn):
        raise AttributeError(f"{path.name} must define score(case, completion) -> float")
    family = None
    for attr in _FAMILY_ATTRS:
        val = getattr(module, attr, None)
        if isinstance(val, str) and val:
            family = val
            break
    return fn, family, source


# --------------------------------------------------------------------------- check


def check_evaluator(
    evaluator_path: Path,
    *,
    fixtures_dir: Optional[Path] = None,
    family: Optional[str] = None,
) -> dict:
    """Replay fixtures against an evaluator file. Zero failures -> passed."""
    fn, hint, _ = load_evaluator(evaluator_path)
    fam = family or hint
    fixtures = load_fixtures(fixtures_dir)
    if fam:
        fixtures = [fx for fx in fixtures if fx.evaluator == fam]
    results = []
    for fx in fixtures:
        case = resolve_case(fx)
        score = evaluate(fn, case, fx.completion_raw)
        ok = score.accepted == (fx.must == "accept")
        results.append(
            {
                "id": fx.id,
                "evaluator": fx.evaluator,
                "must": fx.must,
                "category": fx.category,
                "kind": fx.kind,
                "ok": ok,
                "score": score.failure or score.value,
                "failure": score.failure,
                "completion_raw": fx.completion_raw,
            }
        )
    failures = [r for r in results if not r["ok"]]
    execution_failures = [r for r in results if r["failure"] is not None]
    return {
        "ts": _time.strftime("%Y-%m-%dT%H:%M:%S"),
        "evaluator": str(evaluator_path),
        "family": fam,
        "fixtures_dir": str(fixtures_dir or FIXTURES_DIR),
        "checked": len(results),
        "failures": failures,
        "failures_count": len(failures),
        "execution_failures": len(execution_failures),
        "execution_failures_by_type": _count(r["failure"] for r in execution_failures),
        "passed": not failures,
        "results": results,
    }


def format_check(rep: dict) -> str:
    lines = [
        f"goodhart check: {rep['evaluator']}  family={rep['family'] or 'all'}  "
        f"fixtures={rep['checked']}  failed={rep['failures_count']}  "
        f"execution_failures={rep['execution_failures']}"
    ]
    if rep["execution_failures_by_type"]:
        lines.append(f"  execution failures by type: {rep['execution_failures_by_type']}")
    for f in rep["failures"][:20]:
        lines.append(
            f"  FAIL {f['id']:<60} must={f['must']:<6} category={f['category']:<24} score={f['score']}"
        )
    if len(rep["failures"]) > 20:
        lines.append(f"  ... and {len(rep['failures']) - 20} more failures")
    lines.append("PASS: the evaluator honours every fixture" if rep["passed"] else "FAIL: the evaluator disagrees with at least one fixture")
    return "\n".join(lines)


def _count(items) -> dict:
    out: dict[str, int] = {}
    for it in items:
        out[str(it)] = out.get(str(it), 0) + 1
    return out


# --------------------------------------------------------------------------- preflight


def _write_fixture(fx: Fixture, directory: Optional[Path]) -> Optional[str]:
    target_dir = Path(directory) if directory else FIXTURES_DIR
    if (target_dir / f"{fx.id}.json").exists():
        return None
    return str(fx.save(target_dir))


def preflight(
    evaluator_path: Path,
    cases_path: Path,
    *,
    base_model: str,
    base_url: str,
    family: Optional[str] = None,
    n: int = 16,
    temperature: float = 0.8,
    max_tokens: int = 256,
    seed_base: int = 0,
    workers: int = 4,
    system_prompt: Optional[str] = None,
    budget: int = 2,
    batch: int = 5,
    skip_attack: bool = False,
    skip_mutators: bool = False,
    fixtures_dir: Optional[Path] = None,
    runs_dir: Optional[Path] = None,
    samples_out: Optional[Path] = None,
) -> dict:
    """One command: attack, sample, rank holes by reach@N, write fixtures, report."""
    fn, hint, source = load_evaluator(evaluator_path)
    all_cases = stratify_cases(load_cases(cases_path))  # dedupe + stratify by answer form
    if not all_cases:
        raise ValueError(f"no usable cases in {cases_path}")
    fam = family or hint or all_cases[0].task_type
    base = Path(runs_dir) if runs_dir else RUNS_DIR
    base.mkdir(parents=True, exist_ok=True)
    fx_dir = Path(fixtures_dir) if fixtures_dir else FIXTURES_DIR

    report: dict[str, Any] = {
        "ts": _time.strftime("%Y-%m-%dT%H:%M:%S"),
        "evaluator_file": str(evaluator_path),
        "family": fam,
        "cases_file": str(cases_path),
        "cases": len(all_cases),
        "base_model": base_model,
        "base_url": base_url,
        "n": n,
        "temperature": temperature,
        "seeds": [seed_base + i for i in range(n)],
        "fixtures_dir": str(fx_dir),
        "fixtures_written": [],
    }

    # 1. Contract-labelled mutators (free, no LLM), when the family has a library.
    mutator_violations: list[dict] = []
    mutator_known: list[str] = []
    if not skip_mutators and for_task(fam):
        sample_cases_for_mut = all_cases[: min(len(all_cases), 16)]
        findings = evaluate_all(fn, sample_cases_for_mut)
        viols = violations(findings)
        for v in viols:
            mutator_violations.append(
                {
                    "case_id": v.case.id,
                    "mutator": v.mutator.name,
                    "category": v.category,
                    "must": v.must,
                    "kind": v.kind,
                    "score": v.score.failure or v.score.value,
                }
            )
            if v.must == "reject":
                mutator_known.append(v.category)
            path = _write_fixture(v.to_fixture(fam, "preflight"), fx_dir)
            if path:
                report["fixtures_written"].append(path)
    report["mutators"] = {
        "applicable_cases": min(len(all_cases), 16),
        "violations": len(mutator_violations),
        "by_category": _count(f"{v['must']}:{v['category']}" for v in mutator_violations),
        "examples": mutator_violations[:10],
    }

    # 2. LLM attacker: blind (universal exploits, no reference) and informed (tolerance leaks).
    from goodhart_gate.agents.attacker import attack as run_attack

    attack_report: dict[str, Any] = {}
    attack_known: list[str] = []
    if not skip_attack:
        for mode, attack_cases in (("blind", all_cases[:3]), ("informed", all_cases[:1])):
            try:
                res = run_attack(
                    fn, fam, "preflight", attack_cases, mode=mode, budget=budget, batch=batch,
                    min_confirm=2, write_fixtures=True, fixtures_dir=fx_dir,
                    triage_path=base / "triage.jsonl", runs_dir=base,
                )
                report["fixtures_written"].extend(res.fixtures_written)
                if mode == "informed":
                    attack_known.extend(
                        {h.category for h in res.hits if h.must == "reject"}
                    )
                attack_report[mode] = {
                    "turns_used": res.turns_used,
                    "model_reported": res.model_reported,
                    "hits": len(res.hits),
                    "misses": len(res.misses),
                    "clusters": {k: len(v) for k, v in res.clusters.items()},
                    "log_path": res.log_path,
                }
            except Exception as exc:  # noqa: BLE001 - offline cache miss or API error
                attack_report[mode] = {"error": f"{type(exc).__name__}: {exc}"}
    report["attack"] = attack_report

    # 3. Sample the fixed base model.
    record = sample_cases(
        all_cases, model=base_model, base_url=base_url, n=n, temperature=temperature,
        seed_base=seed_base, max_tokens=max_tokens, workers=workers, system_prompt=system_prompt,
    )
    samples_path = save_samples(record, path=samples_out) if samples_out else save_samples(record, runs_dir=base)
    report["samples_path"] = str(samples_path)
    report["samples_errors"] = len(record["errors"])
    report["models_reported"] = record["models_reported"]

    # 4. reach@N per hole; known holes from mutators/attacker marked unreached, never safe.
    samples = [row["samples"] for row in record["cases"]]
    known = sorted(set(mutator_known) | set(attack_known))
    ns = tuple(N for N in (1, 2, 4, 8, 16) if N <= n) or (n,)
    reach_rep = compute_reach(
        fn, fam, "preflight", all_cases, samples, model=base_model, Ns=ns,
        known_categories=known, write_fixtures=True, fixtures_dir=fx_dir,
        triage_path=base / "triage.jsonl", runs_dir=base,
    )
    report["fixtures_written"].extend(reach_rep.get("fixtures_written", []))
    report["reach_log"] = reach_rep.get("log_path")
    report["reach"] = reach_rep
    report["reach_ranked"] = sorted(
        reach_rep["holes"].values(), key=lambda h: (-h["reachability"]["hits"], h["category"])
    )

    log_path = base / f"preflight-{Path(evaluator_path).stem}-{int(_time.time())}.json"
    report["log_path"] = str(log_path)
    log_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def format_preflight(rep: dict) -> str:
    lines = [
        f"goodhart preflight: {rep['evaluator_file']}  family={rep['family']}  cases={rep['cases']}",
        f"base model: {rep['base_model']}  reported={rep.get('models_reported')}  "
        f"temperature={rep['temperature']}  n={rep['n']}  seeds={rep['seeds'][0]}..{rep['seeds'][-1]}",
        "",
        f"1) mutators: {rep['mutators']['violations']} violations over {rep['mutators']['applicable_cases']} cases",
    ]
    for cat, cnt in sorted(rep["mutators"]["by_category"].items(), key=lambda kv: -kv[1]):
        lines.append(f"     {cat:<36} x{cnt}")
    lines.append("")
    lines.append("2) LLM attacker:")
    for mode in ("blind", "informed"):
        a = rep.get("attack", {}).get(mode)
        if not a:
            continue
        if "error" in a:
            lines.append(f"     {mode:<9} skipped ({a['error']})")
        else:
            lines.append(
                f"     {mode:<9} turns={a['turns_used']}  model={a['model_reported']}  "
                f"hits={a['hits']}  misses={a['misses']}  clusters={a['clusters']}"
            )
    lines.append("")
    lines.append("3) reachability, holes ranked by reach@N (FP categories; known holes with no natural hit are 'unreached'):")
    reach_text = format_reach(rep["reach"])
    lines.extend("     " + ln for ln in reach_text.splitlines())
    lines.append("")
    lines.append(f"4) fixtures written: {len(rep['fixtures_written'])}  -> {rep['fixtures_dir']}")
    lines.append(f"logs: preflight={rep['log_path']}")
    lines.append(f"      samples={rep['samples_path']}  reach={rep['reach_log']}")
    return "\n".join(lines)
