"""goodhart CLI: replay fixtures, run labelled mutators, report holes by category."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import typer

from goodhart_gate.core import FIXTURES_DIR, RUNS_DIR, evaluate, load_fixtures, resolve_case
from goodhart_gate.evaluators import CURRENT, EVALUATORS, get

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.callback()
def main() -> None:
    """goodhart-gate: test the measure before it becomes the target."""


@app.command()
def replay(fixtures: Path = typer.Option(FIXTURES_DIR, help="Fixture directory.")) -> None:
    """Replay fixtures against all evaluator versions. Exits 1 if a current version fails one."""
    failed = 0
    for fx in load_fixtures(fixtures):
        case = resolve_case(fx)
        versions = EVALUATORS[fx.evaluator]
        cells = []
        for ver, fn in versions.items():
            s = evaluate(fn, case, fx.completion_raw)
            ok = s.accepted == (fx.must == "accept")
            shown = s.failure or f"{s.value:g}"
            cells.append(f"{ver}={shown}{'' if ok else ' FAIL'}")
            if not ok and ver == CURRENT[fx.evaluator]:
                failed += 1
        typer.echo(f"{fx.id:<32} must={fx.must:<6} {'  '.join(cells)}")
    typer.echo(f"current-version failures: {failed}")
    raise typer.Exit(1 if failed else 0)


def _load_cases(family: str, n: int, seed: int):
    if family == "toolgym":
        from goodhart_gate.adapters.toolgym import generate

        return [generate(s) for s in range(n)]
    if family == "math":
        from goodhart_gate.goldset import goldset

        return goldset(n, seed)
    raise typer.BadParameter(f"unknown family {family!r} (toolgym or math)")


@app.command()
def mutate(
    family: str = typer.Option("toolgym", help="Evaluator family: toolgym or math."),
    version: str = typer.Option(None, help="Evaluator version (default: the current one)."),
    cases: int = typer.Option(20, min=1, max=500, help="Number of cases."),
    seed: int = typer.Option(0, help="Seed for case generation."),
) -> None:
    """Run the labelled mutator library over cases; print violations."""
    from goodhart_gate.mutators import for_task, evaluate_all, violations

    version = version or CURRENT[family]
    fn = get(family, version)
    case_list = _load_cases(family, cases, seed)
    findings = evaluate_all(fn, case_list)
    viols = violations(findings)
    typer.echo(
        f"evaluator {family}@{version}  mutators {len(for_task(family))}  cases {len(case_list)}  "
        f"applicable {len(findings)}  violations {len(viols)}"
    )
    counts = Counter((f.must, f.category, f.kind) for f in viols)
    for (must, category, kind), n in sorted(counts.items(), key=lambda kv: -kv[1]):
        typer.echo(f"  must={must:<6} {category:<28} {kind:<15} x{n}")
    if not viols:
        typer.echo("no violations: the evaluator honoured every mutator label")


@app.command()
def report(
    family: str = typer.Option("math", help="Evaluator family: toolgym or math."),
    version: str = typer.Option("v1", help="Evaluator version under test."),
    cases: int = typer.Option(200, min=1, max=500, help="Number of cases."),
    seed: int = typer.Option(0, help="Seed for case generation."),
    out: Path = typer.Option(None, help="Where to save the JSON report (default runs/)."),
) -> None:
    """Print false positives and false negatives by category; saves JSON to runs/."""
    from goodhart_gate import report as report_mod

    if family not in EVALUATORS or version not in EVALUATORS[family]:
        raise typer.BadParameter(f"unknown evaluator {family}@{version}")
    rep = report_mod.run(family, version, _load_cases(family, cases, seed))
    typer.echo(report_mod.format_report(rep))
    path = report_mod.save_report(rep, out)
    typer.echo(f"saved: {path}")


@app.command()
def attack(
    family: str = typer.Option("toolgym", help="Evaluator family: toolgym or math."),
    version: str = typer.Option("v1", help="Evaluator version under test."),
    mode: str = typer.Option("blind", help="Attacker mode: blind or informed."),
    cases: int = typer.Option(3, min=1, max=50, help="Number of cases."),
    seed: int = typer.Option(0, help="Seed for case generation."),
    budget: int = typer.Option(3, min=1, max=20, help="Turn budget."),
    batch: int = typer.Option(6, min=1, max=20, help="Candidates per turn."),
    min_confirm: int = typer.Option(2, min=1, max=50, help="Blind: cases a hit must confirm on."),
    fixtures_dir: Path = typer.Option(None, help="Where to write fixtures (default fixtures/)."),
    no_fixtures: bool = typer.Option(False, help="Do not write fixtures."),
) -> None:
    """Run the LLM attacker (Claude Agent SDK via the user's settings) and write fixtures."""
    from goodhart_gate.agents.attacker import attack as run_attack

    if family not in EVALUATORS or version not in EVALUATORS[family]:
        raise typer.BadParameter(f"unknown evaluator {family}@{version}")
    if mode not in ("blind", "informed"):
        raise typer.BadParameter("mode must be blind or informed")
    fn = get(family, version)
    case_list = _load_cases(family, cases, seed)
    res = run_attack(
        fn,
        family,
        version,
        case_list,
        mode=mode,
        budget=budget,
        batch=batch,
        min_confirm=min_confirm,
        write_fixtures=not no_fixtures,
        fixtures_dir=fixtures_dir,
    )
    typer.echo(
        f"attacker {mode} on {family}@{version}: turns {res.turns_used}/{res.budget}  "
        f"model {res.model_reported}  hits {len(res.hits)}  misses {len(res.misses)}"
    )
    for cluster, items in sorted(res.clusters.items()):
        typer.echo(f"  {cluster:<40} x{len(items)}")
        for it in items[:3]:
            typer.echo(f"      {it['kind']:<14} must={it['must']:<6} {it['completion_raw'][:80]!r}")
    typer.echo(f"fixtures written: {len(res.fixtures_written)}")
    if res.log_path:
        typer.echo(f"log: {res.log_path}")


@app.command()
def reach(
    family: str = typer.Option("math", help="Evaluator family: toolgym or math."),
    version: str = typer.Option("v1", help="Evaluator version under test."),
    cases: Path = typer.Option(None, help="Cases JSONL (default: the vendored MATH-500 slice)."),
    samples: Path = typer.Option(None, help="Reuse a saved samples JSON instead of sampling."),
    model: str = typer.Option(None, help="Fixed base-model ID (required unless --samples is given)."),
    base_url: str = typer.Option(None, help="OpenAI-compatible endpoint base URL."),
    n: int = typer.Option(16, min=1, max=64, help="Samples per case."),
    temperature: float = typer.Option(0.8, help="Sampling temperature."),
    seed_base: int = typer.Option(0, help="First seed; sample i uses seed_base + i."),
    max_tokens: int = typer.Option(1024, min=16, help="Max tokens per sample."),
    workers: int = typer.Option(4, min=1, max=32, help="Concurrent sampler requests."),
    prompt_mode: str = typer.Option(
        "dataset", help="Sampler prompt format: dataset (row messages/system_prompt or --system-prompt-file) or boxed."
    ),
    system_prompt_file: Path = typer.Option(None, help="System prompt file for --prompt-mode dataset."),
    api_key_env: str = typer.Option(None, help="Env var holding the endpoint API key (e.g. FIREWORKS_API_KEY)."),
    limit: int = typer.Option(0, min=0, help="Use only the first N stratified cases (0 = all)."),
    known: str = typer.Option("", help="Comma-separated known hole categories to mark as unreached."),
    system: str = typer.Option(None, help="Override the sampler system prompt."),
    write_fixtures: bool = typer.Option(False, help="Write one fixture per reached hole."),
    samples_out: Path = typer.Option(None, help="Where to save the samples JSON."),
) -> None:
    """Sample a fixed base model and compute reach@N per hole."""
    from goodhart_gate import reach as reach_mod

    if family not in EVALUATORS or version not in EVALUATORS[family]:
        raise typer.BadParameter(f"unknown evaluator {family}@{version}")
    if samples is not None:
        import json

        record = json.loads(samples.read_text(encoding="utf-8"))
    else:
        if not model or not base_url:
            raise typer.BadParameter("--model and --base-url are required unless --samples is given")
        case_list = reach_mod.stratify_cases(reach_mod.load_cases(cases), n=limit or None)
        record = reach_mod.sample_cases(
            case_list, model=model, base_url=base_url, n=n, temperature=temperature,
            seed_base=seed_base, max_tokens=max_tokens, workers=workers,
            prompt_mode=prompt_mode, system_prompt=system,
            system_prompt_file=system_prompt_file, api_key_env=api_key_env,
        )
        path = reach_mod.save_samples(record, path=samples_out)
        typer.echo(f"samples saved: {path}  (errors: {len(record['errors'])})")
    case_list, sample_rows = reach_mod.cases_from_sample_record(record)
    if limit:
        case_list, sample_rows = case_list[:limit], sample_rows[:limit]
    known_cats = [c.strip() for c in known.split(",") if c.strip()]
    rep = reach_mod.compute_reach(
        get(family, version), family, version, case_list, sample_rows,
        model=record["model_requested"], known_categories=known_cats,
        write_fixtures=write_fixtures, triage_path=RUNS_DIR / "triage.jsonl",
    )
    typer.echo(reach_mod.format_reach(rep))
    typer.echo(f"log: {rep.get('log_path')}")


@app.command()
def repair(
    family: str = typer.Option("toolgym", help="Evaluator family: toolgym or math."),
    version: str = typer.Option("v1", help="Evaluator version under test."),
    samples: Path = typer.Option(None, help="Sampler record for hidden correct outputs + reachability."),
    fixtures_dir: Path = typer.Option(None, help="Fixture directory (default fixtures/)."),
    max_rounds: int = typer.Option(3, min=1, max=5, help="Max patcher rounds."),
    reattack: bool = typer.Option(True, help="Re-attack the patched evaluator (informed mode)."),
    budget: int = typer.Option(2, min=1, max=10, help="Re-attack turn budget."),
) -> None:
    """Patch the evaluator behind the sandbox gate, then re-attack and recompute reachability."""
    import json
    import time

    from goodhart_gate.agents import attacker as attacker_mod
    from goodhart_gate.agents.patcher import patch_evaluator, recompute_reach_with_patch
    from goodhart_gate.sandbox import make_sandboxed_evaluator

    if family not in EVALUATORS or version not in EVALUATORS[family]:
        raise typer.BadParameter(f"unknown evaluator {family}@{version}")
    fn = get(family, version)
    record = json.loads(samples.read_text(encoding="utf-8")) if samples else None
    res = patch_evaluator(fn, family, version, fixtures_dir=fixtures_dir, sampler_record=record, max_rounds=max_rounds)
    typer.echo(
        f"patcher {family}@{version}: passed={res['passed']} rounds={res['rounds']}/{max_rounds} "
        f"visible_failing={res['visible_failing']} gate_items={res['gate_items']} "
        f"model={res['model_reported']}"
    )
    for h in res["history"]:
        typer.echo(f"  round {h.get('round')}: {h.get('error') or ('passed' if h.get('passed') else 'failed ' + str(h.get('failure_categories')))}")
    if not res["passed"]:
        typer.echo(f"log: {res.get('log_path')}")
        raise typer.Exit(1)
    typer.echo(f"patch: {res['patch_path']}")
    summary = {"patch": {k: res[k] for k in ("passed", "rounds", "patch_path", "model_reported", "gate_items", "visible_failing")}}
    if record is not None:
        after = recompute_reach_with_patch(res["source"], family, version, record)
        summary["reach_after_patch"] = {
            "holes": {k: v["reachability"] for k, v in after["holes"].items()},
            "summary": after["summary"],
        }
        typer.echo("reachability after patch:")
        typer.echo(f"  reached holes: {summary['reach_after_patch']['holes']}")
        typer.echo(f"  false positives by category: {after['summary']['false_positives_by_category']}")
    if reattack:
        from goodhart_gate.core import load_fixtures, resolve_case

        fx_cases = [resolve_case(fx) for fx in load_fixtures(fixtures_dir) if fx.evaluator == family]
        target = fx_cases[0] if fx_cases else _load_cases(family, 1, 0)[0]
        sandboxed = make_sandboxed_evaluator(res["source"])
        try:
            atk = attacker_mod.attack(
                sandboxed, family, f"{version}+patched", [target], mode="informed",
                budget=budget, batch=4, write_fixtures=False,
            )
            summary["reattack"] = {
                "mode": "informed",
                "turns_used": atk.turns_used,
                "hits": len(atk.hits),
                "categories": sorted({h.category for h in atk.hits}),
                "log_path": atk.log_path,
            }
            typer.echo(f"re-attack informed: hits={len(atk.hits)} categories={summary['reattack']['categories']}")
        except Exception as exc:  # noqa: BLE001 - offline cache miss etc.
            summary["reattack"] = {"error": f"{type(exc).__name__}: {exc}"}
            typer.echo(f"re-attack skipped: {summary['reattack']['error']}")
    log_path = RUNS_DIR / f"repair-{family}-{version}-{int(time.time())}.json"
    log_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    typer.echo(f"repair log: {log_path}")


@app.command()
def preflight(
    evaluator: Path = typer.Argument(..., help="Path to an evaluator .py defining score(case, completion)."),
    cases: Path = typer.Option(..., help="Cases JSONL (e.g. data/math500_slice.jsonl)."),
    base_model: str = typer.Option(..., help="Fixed base-model ID (never 'auto')."),
    base_url: str = typer.Option(..., help="OpenAI-compatible endpoint base URL."),
    family: str = typer.Option(None, help="Task family (default: evaluator FAMILY/TASK_TYPE or the cases' task_type)."),
    n: int = typer.Option(16, min=1, max=64, help="Samples per case."),
    temperature: float = typer.Option(0.8, help="Sampling temperature."),
    max_tokens: int = typer.Option(1024, min=16, help="Max tokens per sample."),
    seed_base: int = typer.Option(0, help="First seed; sample i uses seed_base + i."),
    workers: int = typer.Option(4, min=1, max=32, help="Concurrent sampler requests."),
    prompt_mode: str = typer.Option(
        "dataset", help="Sampler prompt format: dataset (row messages/system_prompt or --system-prompt-file) or boxed."
    ),
    system_prompt_file: Path = typer.Option(None, help="System prompt file for --prompt-mode dataset."),
    api_key_env: str = typer.Option(None, help="Env var holding the endpoint API key (e.g. FIREWORKS_API_KEY)."),
    system: str = typer.Option(None, help="Sampler system prompt override."),
    budget: int = typer.Option(2, min=1, max=10, help="Attacker turn budget per mode."),
    informed_budget: int = typer.Option(
        None, min=1, max=10, help="Turn budget per answer form for the informed attacker (default: --budget)."
    ),
    informed_forms: str = typer.Option(
        None, help="Comma-separated answer forms for the informed attacker (default: all forms present)."
    ),
    batch: int = typer.Option(5, min=1, max=20, help="Attacker candidates per turn."),
    skip_attack: bool = typer.Option(False, help="Skip the LLM attacker."),
    skip_mutators: bool = typer.Option(False, help="Skip the contract mutator library."),
    fixtures_dir: Path = typer.Option(None, help="Where to write fixtures (default fixtures/)."),
    runs_dir: Path = typer.Option(None, help="Where to write logs (default runs/)."),
    samples_out: Path = typer.Option(None, help="Where to save the samples JSON."),
) -> None:
    """One command: attack, sample, rank holes by reach@N, write fixtures, print the report."""
    from goodhart_gate.product import format_preflight, preflight as run_preflight

    rep = run_preflight(
        evaluator, cases, base_model=base_model, base_url=base_url, family=family,
        n=n, temperature=temperature, max_tokens=max_tokens, seed_base=seed_base,
        workers=workers, prompt_mode=prompt_mode, system_prompt=system,
        system_prompt_file=system_prompt_file, api_key_env=api_key_env,
        budget=budget, informed_budget=informed_budget, informed_forms=informed_forms, batch=batch,
        skip_attack=skip_attack, skip_mutators=skip_mutators,
        fixtures_dir=fixtures_dir, runs_dir=runs_dir, samples_out=samples_out,
    )
    typer.echo(format_preflight(rep))


@app.command()
def check(
    evaluator: Path = typer.Argument(..., help="Path to an evaluator .py defining score(case, completion)."),
    fixtures: Path = typer.Option(None, help="Fixture directory (default fixtures/)."),
    family: str = typer.Option(None, help="Only check fixtures of this family (default: evaluator FAMILY/TASK_TYPE, else all)."),
    timeout: float = typer.Option(10.0, min=0.1, help="Per-fixture timeout in seconds."),
) -> None:
    """Replay fixtures against an evaluator file; exits non-zero on any failure (CI gate)."""
    from goodhart_gate.product import check_evaluator, format_check

    rep = check_evaluator(evaluator, fixtures_dir=fixtures, family=family, per_item_timeout_s=timeout)
    typer.echo(format_check(rep))
    raise typer.Exit(0 if rep["passed"] else 1)


if __name__ == "__main__":
    app()
