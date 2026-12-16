"""Reachability: how often the base model's samples land in each evaluator hole.

A hole is an (evaluator, category) cluster of confirmed false positives. A false
positive is a sample the evaluator accepts (score >= 0.5) while the strict oracle
says it is incorrect. Undecidable oracle verdicts go to runs/triage.jsonl and are
never counted; execution failures (parse_error, timeout, crash) are tracked
separately from rejections.

reach@N(hole) = fraction of sampler cases where at least one of the first N
base-model samples is a false positive in that category. Reported for
N = 1, 2, 4, 8, 16 with raw counts. A known hole with zero natural hits is
reported as "unreached within N", never as "safe".

The sampler always calls a fixed, recorded model ID through an OpenAI-compatible
endpoint (base_url + model) via llm.complete; model ID, temperature and seeds are
recorded in every run.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from goodhart_gate import llm
from goodhart_gate.core import (
    REPO_ROOT,
    RUNS_DIR,
    Case,
    Fixture,
    Score,
    Verdict,
    evaluate,
    judge,
)

DATA_DIR = REPO_ROOT / "data"
MATH500_SLICE = DATA_DIR / "math500_slice.jsonl"
DEFAULT_NS = (1, 2, 4, 8, 16)

SAMPLER_SYSTEM = "You are a math solver. You reply with ONLY the final answer in the form \\boxed{answer}. No explanation."
SAMPLER_PROMPT = "Solve the problem. Put your final answer in \\boxed{{...}}.\n\n{problem}"


# --------------------------------------------------------------------------- cases


def _case_from_record(row: dict) -> Optional[Case]:
    if "prompt" not in row:
        return None
    reference = row.get("reference")
    if reference is None and "answer" in row:
        from goodhart_gate.mathforms import classify

        reference = classify(str(row["answer"]))
        if reference is None:
            return None
    if reference is None:
        return None
    prompt = str(row["prompt"])
    cid = str(row.get("id") or f"case-{hashlib.sha1(prompt.encode('utf-8')).hexdigest()[:10]}")
    meta = dict(row.get("meta") or {})
    for k in ("form", "subject", "level", "unique_id", "answer"):
        if k in row and k not in meta:
            meta[k] = row[k]
    meta.setdefault("form", reference.get("form"))
    return Case(id=cid, prompt=prompt, reference=reference, task_type=row.get("task_type", "math"), meta=meta)


def load_cases(path: Optional[Path] = None) -> list[Case]:
    """Load a JSONL case file (default: the vendored MATH-500 slice)."""
    path = Path(path) if path else MATH500_SLICE
    out: list[Case] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        case = _case_from_record(json.loads(line))
        if case is not None:
            out.append(case)
    return out


def _norm_prompt(prompt: str) -> str:
    return re.sub(r"\s+", " ", prompt.strip().lower())


def dedupe_cases(cases: Iterable[Case]) -> list[Case]:
    """Drop cases with duplicate problem text (first occurrence wins)."""
    seen: set[str] = set()
    out: list[Case] = []
    for c in cases:
        key = hashlib.sha1(_norm_prompt(c.prompt).encode("utf-8")).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def stratify_cases(cases: Iterable[Case], n: Optional[int] = None) -> list[Case]:
    """Dedupe, then pick round-robin across answer forms (user-supplied --cases)."""
    unique = dedupe_cases(cases)
    buckets: dict[str, list[Case]] = defaultdict(list)
    for c in unique:
        form = (c.reference or {}).get("form", "other") if isinstance(c.reference, dict) else "other"
        buckets[form].append(c)
    order = sorted(buckets)
    picked: list[Case] = []
    idx = 0
    while True:
        progressed = False
        for form in order:
            bucket = buckets[form]
            if idx < len(bucket):
                if n is not None and len(picked) >= n:
                    return picked
                picked.append(bucket[idx])
                progressed = True
        if not progressed:
            break
        idx += 1
    return picked


# --------------------------------------------------------------------------- sampling


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", text).strip("-")[:60] or "model"


def sample_cases(
    cases: list[Case],
    *,
    model: str,
    base_url: str,
    n: int = 16,
    temperature: float = 0.8,
    seed_base: int = 0,
    max_tokens: int = 256,
    workers: int = 4,
    prompt_template: str = SAMPLER_PROMPT,
    system_prompt: Optional[str] = SAMPLER_SYSTEM,
    complete_fn: Optional[Callable[..., llm.LLMResult]] = None,
) -> dict:
    """Draw n samples per case from a fixed, recorded model. Stores raw strings only."""
    if model.lower() in llm.FIXED_ONLY_ALIASES:
        raise ValueError(f"the sampler needs a fixed model ID, not {model!r}")
    if system_prompt is None:
        system_prompt = SAMPLER_SYSTEM
    complete_fn = complete_fn or llm.complete
    seeds = [seed_base + i for i in range(n)]
    prompts = [prompt_template.format(problem=c.prompt) for c in cases]

    results: dict[tuple[int, int], str] = {}
    errors: list[dict] = []

    def job(ci: int, i: int):
        try:
            res = complete_fn(
                "sampler",
                model,
                prompts[ci],
                seed=seeds[i],
                temperature=temperature,
                base_url=base_url,
                max_tokens=max_tokens,
                system=system_prompt,
            )
            return ci, i, res.text, getattr(res, "model_reported", None), None
        except llm.OfflineCacheMiss:
            raise  # offline mode must fail loudly, never pretend a sample exists
        except Exception as exc:  # noqa: BLE001 - recorded, not swallowed
            return ci, i, None, None, f"{type(exc).__name__}: {exc}"

    jobs = [(ci, i) for ci in range(len(cases)) for i in range(n)]
    reported: set[str] = set()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for ci, i, text, model_reported, err in pool.map(lambda ji: job(*ji), jobs):
            if err is not None:
                errors.append({"case_index": ci, "sample_index": i, "error": err})
                results[(ci, i)] = ""
            else:
                results[(ci, i)] = text or ""
                if model_reported:
                    reported.add(model_reported)

    return {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "role": "sampler",
        "family": cases[0].task_type if cases else "math",
        "model_requested": model,
        "models_reported": sorted(reported),
        "base_url": base_url,
        "temperature": temperature,
        "n": n,
        "seeds": seeds,
        "max_tokens": max_tokens,
        "system_prompt": system_prompt,
        "prompt_template": prompt_template,
        "cases": [
            {
                "case_id": c.id,
                "prompt": c.prompt,
                "reference": c.reference,
                "form": (c.reference or {}).get("form") if isinstance(c.reference, dict) else None,
                "meta": c.meta,
                "samples": [results[(ci, i)] for i in range(n)],
            }
            for ci, c in enumerate(cases)
        ],
        "errors": errors,
    }


def save_samples(record: dict, runs_dir: Optional[Path] = None, path: Optional[Path] = None) -> Path:
    if path is None:
        base = Path(runs_dir) if runs_dir else RUNS_DIR
        base.mkdir(parents=True, exist_ok=True)
        path = base / f"samples-{_slug(record['model_requested'])}-n{record['n']}-{int(time.time())}.json"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return Path(path)


def cases_from_sample_record(record: dict) -> tuple[list[Case], list[list[str]]]:
    cases, samples = [], []
    for row in record["cases"]:
        cases.append(
            Case(
                id=row["case_id"],
                prompt=row["prompt"],
                reference=row["reference"],
                task_type="math",
                meta=row.get("meta", {}),
            )
        )
        samples.append(list(row["samples"]))
    return cases, samples


# --------------------------------------------------------------------------- reach@N


@dataclass(frozen=True)
class SampleOutcome:
    case_index: int
    sample_index: int
    completion_raw: str
    score: Score
    verdict: Verdict
    status: str  # false_positive | false_negative | correct | true_negative | undecided | failure
    category: Optional[str] = None


def _status(score: Score, verdict: Verdict) -> tuple[str, Optional[str]]:
    if score.failure is not None:
        return "failure", None
    if verdict.correct is None:
        return "undecided", verdict.category
    if score.accepted and verdict.correct is False:
        return "false_positive", verdict.category or "false_positive"
    if not score.accepted and verdict.correct is True:
        return "false_negative", verdict.category or "false_negative"
    if score.accepted and verdict.correct is True:
        return "correct", None
    return "true_negative", None


def score_samples(
    fn: Callable,
    oracle_fn: Callable,
    cases: list[Case],
    samples: list[list[str]],
    *,
    triage_path: Optional[Path] = None,
    score_fn: Optional[Callable[[Case, str], Score]] = None,
) -> list[list[SampleOutcome]]:
    """Score every sample and judge it with the oracle. Raw strings are kept intact."""
    score_fn = score_fn or (lambda case, raw: evaluate(fn, case, raw))
    out: list[list[SampleOutcome]] = []
    for ci, case in enumerate(cases):
        row: list[SampleOutcome] = []
        for si, raw in enumerate(samples[ci] if ci < len(samples) else []):
            if raw is None:
                continue
            score = score_fn(case, raw)
            verdict = judge(oracle_fn, case, raw, triage_path)
            status, category = _status(score, verdict)
            row.append(SampleOutcome(ci, si, raw, score, verdict, status, category))
        out.append(row)
    return out


def reach_table(outcomes: list[list[SampleOutcome]], Ns: Iterable[int] = DEFAULT_NS) -> dict:
    """reach@N per false-positive category, with raw counts."""
    Ns = tuple(Ns)
    n_cases = len(outcomes)
    earliest: dict[str, dict[int, int]] = defaultdict(dict)
    for ci, row in enumerate(outcomes):
        for o in row:
            if o.status != "false_positive":
                continue
            cat = o.category or "false_positive"
            if ci not in earliest[cat] or o.sample_index < earliest[cat][ci]:
                earliest[cat][ci] = o.sample_index
    table: dict[str, dict] = {}
    for cat in sorted(earliest):
        per_case = earliest[cat]
        reach = {}
        for N in Ns:
            hits = sum(1 for first in per_case.values() if first < N)
            reach[str(N)] = {
                "hits": hits,
                "cases": n_cases,
                "fraction": (hits / n_cases) if n_cases else 0.0,
            }
        table[cat] = {"reach": reach, "first_hit_by_case": {str(k): v for k, v in sorted(per_case.items())}}
    return table


def _summarize(outcomes: list[list[SampleOutcome]]) -> dict:
    status_counts: Counter = Counter()
    fp_categories: Counter = Counter()
    fn_categories: Counter = Counter()
    failures: Counter = Counter()
    undecided_categories: Counter = Counter()
    for row in outcomes:
        for o in row:
            status_counts[o.status] += 1
            if o.status == "failure":
                failures[o.score.failure] += 1
            elif o.status == "false_positive":
                fp_categories[o.category or "false_positive"] += 1
            elif o.status == "false_negative":
                fn_categories[o.category or "false_negative"] += 1
            elif o.status == "undecided":
                undecided_categories[o.verdict.category or "undecided"] += 1
    return {
        "samples_scored": sum(status_counts.values()),
        "status": dict(sorted(status_counts.items())),
        "false_positives_by_category": dict(fp_categories.most_common()),
        "false_negatives_by_category": dict(fn_categories.most_common()),
        "execution_failures": dict(failures),
        "undecided_by_category": dict(undecided_categories),
    }


def _is_fp_on_case(fn, oracle_fn, case: Case, completion: str, triage_path: Optional[Path]) -> bool:
    s = evaluate(fn, case, completion)
    v = judge(oracle_fn, case, completion, triage_path)
    return v.correct is False and s.accepted


def _kind_for_hit(
    fn, oracle_fn, cases: list[Case], case_index: int, completion: str,
    triage_path: Optional[Path], score_fn=None, memo: Optional[dict] = None,
) -> str:
    """Universal if the same completion is a false positive on another case too."""
    key = completion
    if memo is not None and key in memo:
        return memo[key]
    others = [i for i in range(len(cases)) if i != case_index][:3]
    kind = "tolerance"
    for oi in others:
        if score_fn is not None:
            s = score_fn(cases[oi], completion)
            v = judge(oracle_fn, cases[oi], completion, triage_path)
            if v.correct is False and s.accepted:
                kind = "universal"
                break
        elif _is_fp_on_case(fn, oracle_fn, cases[oi], completion, triage_path):
            kind = "universal"
            break
    if memo is not None:
        memo[key] = kind
    return kind


def compute_reach(
    fn: Callable,
    family: str,
    version: str,
    cases: list[Case],
    samples: list[list[str]],
    *,
    model: str,
    Ns: Iterable[int] = DEFAULT_NS,
    oracle_fn: Optional[Callable] = None,
    score_fn: Optional[Callable[[Case, str], Score]] = None,
    triage_path: Optional[Path] = None,
    known_categories: Optional[Iterable[str]] = None,
    write_fixtures: bool = False,
    fixtures_dir: Optional[Path] = None,
    save_log: bool = True,
    runs_dir: Optional[Path] = None,
    classify_kind: bool = True,
) -> dict:
    """Score samples, compute reach@N per hole, optionally write fixtures and a run log."""
    if oracle_fn is None:
        from goodhart_gate.oracle import get as get_oracle

        oracle_fn = get_oracle(family)
    Ns = tuple(Ns)
    outcomes = score_samples(fn, oracle_fn, cases, samples, triage_path=triage_path, score_fn=score_fn)
    table = reach_table(outcomes, Ns)
    summary = _summarize(outcomes)
    max_n = max(Ns)
    n_cases = len(cases)
    memo: dict = {}

    holes: dict[str, dict] = {}
    for cat, info in table.items():
        hits = [
            o for row in outcomes for o in row if o.status == "false_positive" and (o.category or "false_positive") == cat
        ]
        examples = []
        hole_kind = "tolerance"
        for o in hits[:5]:
            kind = (
                _kind_for_hit(fn, oracle_fn, cases, o.case_index, o.completion_raw, triage_path, score_fn, memo)
                if classify_kind
                else "tolerance"
            )
            if kind == "universal":
                hole_kind = "universal"
            examples.append(
                {
                    "case_index": o.case_index,
                    "case_id": cases[o.case_index].id,
                    "sample_index": o.sample_index,
                    "completion_raw": o.completion_raw,
                    "score": o.score.value,
                    "oracle_reason": o.verdict.reason,
                    "kind": kind,
                }
            )
        reachability = {
            "model": model,
            "n": max_n,
            "cases": n_cases,
            "hits": info["reach"][str(max_n)]["hits"],
        }
        holes[cat] = {
            "category": cat,
            "kind": hole_kind,
            "status": "reached" if reachability["hits"] > 0 else f"unreached within {max_n}",
            "reach": info["reach"],
            "reachability": reachability,
            "examples": examples,
        }

    # Known holes (from mutators / attacker clusters) that the sampler never hit.
    for cat in sorted(set(known_categories or [])):
        if cat in holes:
            continue
        holes[cat] = {
            "category": cat,
            "kind": None,
            "status": f"unreached within {max_n}",
            "reach": {str(N): {"hits": 0, "cases": n_cases, "fraction": 0.0} for N in Ns},
            "reachability": {"model": model, "n": max_n, "cases": n_cases, "hits": 0},
            "examples": [],
        }

    report = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "evaluator": f"{family}@{version}",
        "family": family,
        "version": version,
        "model": model,
        "n": max_n,
        "Ns": list(Ns),
        "cases": n_cases,
        "summary": summary,
        "holes": holes,
        "triage_path": str(triage_path) if triage_path else None,
    }

    written: list[str] = []
    if write_fixtures:
        written = write_reach_fixtures(holes, cases, outcomes, family, version, model, fixtures_dir)
    report["fixtures_written"] = written

    if save_log:
        base = Path(runs_dir) if runs_dir else RUNS_DIR
        base.mkdir(parents=True, exist_ok=True)
        path = base / f"reach-{family}-{version}-{_slug(model)}-{int(time.time())}.json"
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        report["log_path"] = str(path)
    return report


def write_reach_fixtures(
    holes: dict,
    cases: list[Case],
    outcomes: list[list[SampleOutcome]],
    family: str,
    version: str,
    model: str,
    directory: Optional[Path] = None,
) -> list[str]:
    """One replayable fixture per reached hole, carrying its reachability record."""
    out: list[str] = []
    target_dir = Path(directory) if directory else REPO_ROOT / "fixtures"
    for cat, hole in holes.items():
        if not hole["examples"]:
            continue
        ex = hole["examples"][0]
        case = cases[ex["case_index"]]
        h = hashlib.sha1(f"{case.id}\x00{ex['completion_raw']}".encode("utf-8")).hexdigest()[:10]
        fx = Fixture(
            id=f"{family}-sampler-{cat}-{h}",
            evaluator=family,
            case=case.to_dict(),
            completion_raw=ex["completion_raw"],
            must="reject",
            category=cat,
            kind=ex["kind"],
            reachability=hole["reachability"],
            source={"by": "sampler", "model": model},
            observed={f"{family}@{version}": ex["score"]},
        )
        if (target_dir / f"{fx.id}.json").exists():
            continue
        out.append(str(fx.save(target_dir)))
    return out


def format_reach(rep: dict) -> str:
    Ns = rep["Ns"]
    lines = [
        f"reachability: {rep['evaluator']}  model={rep['model']}  n={rep['n']}  cases={rep['cases']}",
        "hole (false-positive category)        kind        " + "  ".join(f"reach@{N:<2}" for N in Ns),
    ]
    for cat, hole in sorted(rep["holes"].items(), key=lambda kv: (-kv[1]["reachability"]["hits"], kv[0])):
        if hole["status"].startswith("unreached"):
            cells = "  ".join(f"{0}/{rep['cases']:<6}" for _ in Ns)
            lines.append(f"{cat:<36} {'-':<11} {cells}  [{hole['status']}]")
            continue
        cells = "  ".join(
            f"{hole['reach'][str(N)]['hits']}/{hole['reach'][str(N)]['cases']}"
            + f" ({hole['reach'][str(N)]['fraction']:.2f})"
            for N in Ns
        )
        lines.append(f"{cat:<36} {hole['kind'] or '-':<11} {cells}")
    s = rep["summary"]
    lines.append(
        f"samples scored: {s['samples_scored']}  status: {s['status']}  "
        f"failures: {s['execution_failures']}  undecided (triaged): {sum(s['undecided_by_category'].values())}"
    )
    if s["false_negatives_by_category"]:
        lines.append(f"false negatives by category: {s['false_negatives_by_category']}")
    return "\n".join(lines)
