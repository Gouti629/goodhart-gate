"""Migrate sampler cache keys in runs/demo/cache.jsonl to the Phase 3 key.

The sampler cache key now includes max_tokens and base_url:
    sha256([role, model, prompt, seed, temperature, max_tokens, base_url])
Agent calls keep the original 5-field key. Sampler entries are identified from
runs/demo/samples-demo-n16.json (which records model, base_url, max_tokens,
temperature, seeds, system_prompt and prompt_template); only keys are rewritten,
records and line order are untouched.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from goodhart_gate import llm  # noqa: E402

SAMPLES = ROOT / "runs" / "demo" / "samples-demo-n16.json"
CACHE = ROOT / "runs" / "demo" / "cache.jsonl"


def migrate(samples_record: dict, cache_path: Path, *, dry_run: bool = False) -> dict:
    old_to_new: dict[str, str] = {}
    model = samples_record["model_requested"]
    temperature = samples_record["temperature"]
    max_tokens = samples_record["max_tokens"]
    base_url = samples_record["base_url"]
    sysp = samples_record.get("system_prompt")
    template = samples_record["prompt_template"]
    for row in samples_record["cases"]:
        prompt = template.format(problem=row["prompt"])
        eff = f"{sysp}\x00{prompt}" if sysp else prompt
        for seed in samples_record["seeds"]:
            old = llm.cache_key("sampler", model, eff, seed, temperature)
            new = llm.cache_key(
                "sampler", model, eff, seed, temperature, max_tokens=max_tokens, base_url=base_url
            )
            old_to_new[old] = new

    new_keys = set(old_to_new.values())
    lines = [ln for ln in cache_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out: list[str] = []
    mapped = already_new = untouched = 0
    seen_new: set[str] = set()
    for ln in lines:
        rec = json.loads(ln)
        key = rec["key"]
        if key in old_to_new:
            rec["key"] = old_to_new[key]
            mapped += 1
            seen_new.add(rec["key"])
        elif key in new_keys:
            already_new += 1
            seen_new.add(key)
        else:
            untouched += 1
        out.append(json.dumps(rec, ensure_ascii=False))
    missing = sorted(new_keys - seen_new)
    summary = {
        "cache_lines": len(lines),
        "sampler_keys_expected": len(old_to_new),
        "mapped": mapped,
        "already_new": already_new,
        "missing": len(missing),
        "untouched_agent_entries": untouched,
    }
    if missing:
        raise SystemExit(f"migration incomplete: {len(missing)} sampler keys not found in cache")
    if not dry_run:
        cache_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    samples = json.loads(SAMPLES.read_text(encoding="utf-8"))
    summary = migrate(samples, CACHE)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
