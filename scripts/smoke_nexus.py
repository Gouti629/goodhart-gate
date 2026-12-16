"""M3 smoke test: prove the Claude Agent SDK routes through the user's settings (Fireworks Nexus).

Loads ~/.claude/settings.json for the configured model / base URL (prints the
base URL and model alias only, never credentials), runs one SDK query with
setting_sources=["user"], and logs the model that actually served it to
runs/calls.jsonl and runs/nexus-smoke.json.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from goodhart_gate.core import RUNS_DIR
from goodhart_gate.llm import run_agent


def _user_settings_summary() -> dict:
    p = Path(os.path.expanduser("~/.claude/settings.json"))
    if not p.exists():
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    env = d.get("env", {}) or {}
    return {
        "model": d.get("model"),
        "base_url": env.get("ANTHROPIC_BASE_URL"),
    }


def main() -> int:
    settings = _user_settings_summary()
    print(f"user settings: model={settings.get('model')!r} base_url={settings.get('base_url')!r}")
    prompt = "Reply with exactly this token and nothing else: NEXUS_SMOKE_OK"
    res = run_agent("smoke", prompt, use_cache=False, max_turns=1)
    out = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "settings": settings,
        "prompt": prompt,
        "text": res.text.strip(),
        "model_requested": res.model_requested,
        "model_reported": res.model_reported,
        "tokens": res.tokens,
        "latency_s": round(res.latency_s, 3),
        "routed_through_nexus": bool(settings.get("base_url") and "fireworks.ai" in settings["base_url"]),
        "ok": "NEXUS_SMOKE_OK" in res.text,
    }
    path = RUNS_DIR / "nexus-smoke.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"saved: {path}")
    return 0 if out["ok"] and out["model_reported"] != "unknown" else 1


if __name__ == "__main__":
    raise SystemExit(main())
