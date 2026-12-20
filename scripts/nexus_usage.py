"""Summarize how the Claude Agent SDK calls routed through Nexus, from runs/calls.jsonl.

Counts live (non-cached) attacker, patcher and smoke calls by the model that
actually served them (``model_reported``), with tokens and latency, and writes
runs/nexus-usage-summary.json. Sampler calls (the fixed base model, not the
Agent SDK) are summarized separately as ``sampler_live`` so the cost of a
preflight run can be read from the same file.

No network, no LLM calls: this only reads the saved call log.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CALLS = ROOT / "runs" / "calls.jsonl"
DEFAULT_OUT = ROOT / "runs" / "nexus-usage-summary.json"

AGENT_ROLES = {"smoke", "patcher"}


def _is_agent_role(role: str) -> bool:
    return role in AGENT_ROLES or role.startswith("attacker")


def _tokens(rec: dict) -> tuple[int, int, int]:
    t = rec.get("tokens") or {}
    return (
        int(t.get("prompt") or 0),
        int(t.get("completion") or 0),
        int(t.get("total") or 0),
    )


def summarize(calls_path: Path) -> dict:
    agent_by_role_model: dict[tuple[str, str], dict] = {}
    agent_by_model: dict[str, dict] = {}
    sampler_by_model: dict[str, dict] = {}
    sampler_wall_by_model: dict[str, list[float]] = defaultdict(list)
    cached_agent = 0
    cached_sampler = 0
    agent_wall: list[float] = []
    sampler_wall: list[float] = []
    total_rows = 0

    def bump(table: dict, key, rec: dict) -> None:
        p, c, t = _tokens(rec)
        lat = float(rec.get("latency_s") or 0.0)
        row = table.get(key)
        if row is None:
            row = table[key] = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "latency_s": 0.0}
        row["calls"] += 1
        row["prompt_tokens"] += p
        row["completion_tokens"] += c
        row["total_tokens"] += t
        row["latency_s"] += lat

    with calls_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            total_rows += 1
            role = rec.get("role", "")
            cached = bool(rec.get("cached"))
            model = rec.get("model_reported") or "unknown"
            if _is_agent_role(role):
                if cached:
                    cached_agent += 1
                    continue
                bump(agent_by_role_model, (role, model), rec)
                bump(agent_by_model, model, rec)
                ts = float(rec.get("ts") or 0.0)
                agent_wall.append(ts)
                agent_wall.append(ts + float(rec.get("latency_s") or 0.0))
            elif role == "sampler":
                if cached:
                    cached_sampler += 1
                    continue
                bump(sampler_by_model, model, rec)
                ts = float(rec.get("ts") or 0.0)
                sampler_wall.append(ts)
                sampler_wall.append(ts + float(rec.get("latency_s") or 0.0))
                sampler_wall_by_model[model].append(ts)
                sampler_wall_by_model[model].append(ts + float(rec.get("latency_s") or 0.0))

    def rounded(table: dict) -> dict:
        out = {}
        for k, v in sorted(table.items(), key=lambda kv: str(kv[0])):
            out[k if isinstance(k, str) else " | ".join(k)] = {
                **v,
                "latency_s": round(v["latency_s"], 2),
            }
        return out

    agent_total = {
        k: sum(v[k] for v in agent_by_model.values())
        for k in ("calls", "prompt_tokens", "completion_tokens", "total_tokens", "latency_s")
    }
    agent_total["latency_s"] = round(agent_total["latency_s"], 2)
    agent_total["wall_span_s"] = round(max(agent_wall) - min(agent_wall), 2) if agent_wall else 0.0

    return {
        "source": "runs/calls.jsonl",
        "rows_in_log": total_rows,
        "agent_sdk_live_calls": agent_total["calls"],
        "agent_sdk_cached_calls_skipped": cached_agent,
        "agent_sdk_live_by_model": rounded(agent_by_model),
        "agent_sdk_live_by_role_and_model": rounded(agent_by_role_model),
        "agent_sdk_live_total": agent_total,
        "sampler_cached_calls_skipped": cached_sampler,
        "sampler_live_by_model": {
            model: {
                **row,
                "wall_span_s": round(
                    max(sampler_wall_by_model[model]) - min(sampler_wall_by_model[model]), 2
                ),
            }
            for model, row in rounded(sampler_by_model).items()
        },
        "sampler_live_wall_span_s": round(max(sampler_wall) - min(sampler_wall), 2) if sampler_wall else 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--calls", type=Path, default=DEFAULT_CALLS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    summary = summarize(args.calls)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"live Agent SDK calls: {summary['agent_sdk_live_calls']}")
    for model, row in summary["agent_sdk_live_by_model"].items():
        print(f"  {model}: {row['calls']} calls, {row['total_tokens']} tokens, {row['latency_s']} s")
    print(f"saved: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
