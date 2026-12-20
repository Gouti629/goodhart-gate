"""Tests for scripts/nexus_usage.py (the Nexus usage summary quoted in the README)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("nexus_usage", ROOT / "scripts" / "nexus_usage.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _row(role, model, cached, total, latency, ts=0.0, prompt=0, completion=0):
    return {
        "ts": ts,
        "role": role,
        "model_reported": model,
        "tokens": {"prompt": prompt, "completion": completion, "total": total},
        "latency_s": latency,
        "cached": cached,
    }


def test_summarize_counts_live_agent_calls_by_model(tmp_path, monkeypatch):
    mod = _load()
    log = tmp_path / "calls.jsonl"
    rows = [
        _row("smoke", "deepseek-v4p1-flash-1214", False, 15837, 18.0, ts=10.0, prompt=15804, completion=33),
        _row("attacker_blind", "deepseek-v4p1-flash-1214-ultrafast", False, 4049, 11.0, ts=20.0),
        _row("attacker_informed", "deepseek-v4p1-flash-1214-ultrafast", False, 500, 5.0, ts=30.0),
        _row("attacker_informed", "claude-opus-5-5", False, 2000, 20.0, ts=40.0),
        _row("patcher", "glm-5p3", False, 1000, 30.0, ts=50.0),
        # cached agent rows are skipped
        _row("attacker_blind", "deepseek-v4p1-flash-1214-ultrafast", True, 9999, 0.0, ts=60.0),
        # sampler rows are summarized separately, never as Agent SDK calls
        _row("sampler", "llama3.2:1b-instruct-q4_K_M", False, 100, 2.0, ts=15.0, prompt=80, completion=20),
        _row("sampler", "llama3.2:1b-instruct-q4_K_M", True, 100, 0.0, ts=16.0),
    ]
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out = tmp_path / "summary.json"
    monkeypatch.setattr("sys.argv", ["nexus_usage.py", "--calls", str(log), "--out", str(out)])
    assert mod.main() == 0
    s = json.loads(out.read_text(encoding="utf-8"))

    assert s["agent_sdk_live_calls"] == 5
    assert s["agent_sdk_cached_calls_skipped"] == 1
    assert set(s["agent_sdk_live_by_model"]) == {
        "deepseek-v4p1-flash-1214",
        "deepseek-v4p1-flash-1214-ultrafast",
        "claude-opus-5-5",
        "glm-5p3",
    }
    ultra = s["agent_sdk_live_by_model"]["deepseek-v4p1-flash-1214-ultrafast"]
    assert ultra["calls"] == 2
    assert ultra["total_tokens"] == 4549
    assert ultra["latency_s"] == 16.0
    assert s["agent_sdk_live_total"]["calls"] == 5
    assert s["agent_sdk_live_total"]["total_tokens"] == 15837 + 4049 + 500 + 2000 + 1000
    assert s["agent_sdk_live_total"]["wall_span_s"] == 70.0  # ts 10 to ts 50 + 30 s latency
    assert s["sampler_live_by_model"]["llama3.2:1b-instruct-q4_K_M"]["calls"] == 1
    assert s["sampler_live_by_model"]["llama3.2:1b-instruct-q4_K_M"]["total_tokens"] == 100


def test_committed_summary_matches_calls_log():
    mod = _load()
    committed = json.loads((ROOT / "runs" / "nexus-usage-summary.json").read_text(encoding="utf-8"))
    assert committed == mod.summarize(ROOT / "runs" / "calls.jsonl")
    assert committed["agent_sdk_live_calls"] == 20
    by_model = {m: r["calls"] for m, r in committed["agent_sdk_live_by_model"].items()}
    assert by_model == {
        "deepseek-v4p1-flash-1214-ultrafast": 14,
        "glm-5p3": 3,
        "claude-opus-5-5": 2,
        "deepseek-v4p1-flash-1214": 1,
    }
