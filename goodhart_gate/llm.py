"""The one wrapper every LLM call goes through.

Two backends:

- ``complete``: an OpenAI-compatible chat completion (the sampler). The model is
  always a fixed, recorded ID; "auto" is refused.
- ``run_agent``: one-shot Claude Agent SDK query (the attacker, the patcher, the
  Nexus smoke test). It loads the user's settings (``setting_sources=["user"]``)
  so it routes through whatever the user configured (Fireworks Nexus Auto).

Both share one cache. Sampler calls are keyed by
sha256(role, model, prompt, seed, temperature, max_tokens, base_url); agent calls
(which have no max_tokens/base_url) keep the original 5-field key. Both append a
record to runs/calls.jsonl (role, model reported, tokens, latency).
With GOODHART_OFFLINE=1 a cache miss raises OfflineCacheMiss instead of calling out.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from goodhart_gate.core import RUNS_DIR

CACHE_DIR = RUNS_DIR / "cache"
CALLS_LOG = RUNS_DIR / "calls.jsonl"
# Optional single-file cache (one JSONL line per call): set GOODHART_CACHE_FILE
# to ship a small offline demo cache without committing a directory of files.
CACHE_FILE_ENV = "GOODHART_CACHE_FILE"

# Model IDs that are aliases rather than a fixed model are refused for the sampler.
FIXED_ONLY_ALIASES = {"auto", "auto[1m]", "default"}

# Sampler workers call complete() concurrently: guard the cache and the calls log.
_IO_LOCK = threading.Lock()
_FILE_CACHE: dict[str, dict] = {}
_FILE_CACHE_PATH: Optional[Path] = None


class OfflineCacheMiss(RuntimeError):
    """GOODHART_OFFLINE=1 and the call is not in the cache."""


def is_offline() -> bool:
    return os.environ.get("GOODHART_OFFLINE") == "1"


def cache_key(
    role: str,
    model: str,
    prompt: str,
    seed: Any,
    temperature: Any,
    *,
    max_tokens: Any = None,
    base_url: Any = None,
) -> str:
    fields: list[Any] = [role, model, prompt, seed, temperature]
    if max_tokens is not None or base_url is not None:
        fields += [max_tokens, base_url]
    payload = json.dumps(fields, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cache_path(key: str) -> Path:
    return CACHE_DIR / f"{key}.json"


def _cache_file() -> Optional[Path]:
    val = os.environ.get(CACHE_FILE_ENV)
    return Path(val) if val else None


def _load_file_cache(path: Path) -> dict[str, dict]:
    """Load the single-file cache once (keyed by the same sha256 cache key)."""
    global _FILE_CACHE_PATH
    if _FILE_CACHE_PATH != path:
        data: dict[str, dict] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    data[rec["key"]] = rec["record"]
        _FILE_CACHE.clear()
        _FILE_CACHE.update(data)
        _FILE_CACHE_PATH = path
    return _FILE_CACHE


def _read_cache(key: str) -> Optional[dict]:
    path = _cache_file()
    if path is not None:
        with _IO_LOCK:
            return _load_file_cache(path).get(key)
    p = _cache_path(key)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _write_cache(key: str, record: dict) -> None:
    path = _cache_file()
    with _IO_LOCK:
        if path is not None:
            cache = _load_file_cache(path)
            if key in cache:
                return
            cache[key] = record
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "record": record}, ensure_ascii=False) + "\n")
            return
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = _cache_path(key).with_suffix(".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(_cache_path(key))


def log_call(record: dict, path: Optional[Path] = None) -> None:
    path = Path(path) if path else CALLS_LOG
    with _IO_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


@dataclass
class LLMResult:
    text: str
    model_requested: str
    model_reported: str
    cached: bool = False
    tokens: Optional[dict] = None
    latency_s: float = 0.0


# --------------------------------------------------------------------------- OpenAI-compatible sampler call


def complete(
    role: str,
    model: str,
    prompt: str,
    *,
    seed: Optional[int] = None,
    temperature: float = 0.0,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    max_tokens: int = 512,
    timeout_s: float = 120.0,
    calls_log: Optional[Path] = None,
    system: Optional[str] = None,
    messages: Optional[list[dict]] = None,
) -> LLMResult:
    """One chat completion from a fixed model via an OpenAI-compatible endpoint.

    A fixed ``system`` prompt (if given) is folded into the cached prompt field;
    a dataset row's own ``messages`` list is sent as-is and cached by its content.
    """
    if not model or model.lower() in FIXED_ONLY_ALIASES:
        raise ValueError(f"the sampler needs a fixed, recorded model ID, not {model!r}")
    if not base_url:
        raise ValueError("complete() needs a base_url for the OpenAI-compatible endpoint")

    if messages is not None:
        effective_prompt = json.dumps(messages, ensure_ascii=False, sort_keys=True)
    else:
        effective_prompt = f"{system}\x00{prompt}" if system else prompt
    key = cache_key(
        role, model, effective_prompt, seed, temperature, max_tokens=max_tokens, base_url=base_url
    )
    hit = _read_cache(key)
    if hit is not None:
        log_call(
            {
                "ts": time.time(),
                "role": role,
                "model_requested": model,
                "model_reported": hit.get("model_reported"),
                "tokens": hit.get("tokens"),
                "latency_s": 0.0,
                "cached": True,
                "seed": seed,
                "temperature": temperature,
                "prompt_sha256": key,
            },
            calls_log,
        )
        return LLMResult(
            text=hit["text"],
            model_requested=model,
            model_reported=hit.get("model_reported") or model,
            cached=True,
            tokens=hit.get("tokens"),
            latency_s=0.0,
        )

    if is_offline():
        raise OfflineCacheMiss(f"cache miss in offline mode: role={role} model={model} key={key}")

    from openai import OpenAI  # sampler client only

    client = OpenAI(
        base_url=base_url,
        api_key=api_key or os.environ.get("OPENAI_API_KEY") or "not-needed",
        timeout=timeout_s,
    )
    t0 = time.perf_counter()
    if messages is not None:
        chat_messages = list(messages)
    else:
        chat_messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": chat_messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if seed is not None:
        kwargs["seed"] = seed
    resp = client.chat.completions.create(**kwargs)
    latency = time.perf_counter() - t0
    text = resp.choices[0].message.content or ""
    reported = getattr(resp, "model", None) or model
    usage = getattr(resp, "usage", None)
    tokens = None
    if usage is not None:
        tokens = {
            "prompt": getattr(usage, "prompt_tokens", None),
            "completion": getattr(usage, "completion_tokens", None),
            "total": getattr(usage, "total_tokens", None),
        }
    _write_cache(key, {"text": text, "model_reported": reported, "tokens": tokens})
    log_call(
        {
            "ts": time.time(),
            "role": role,
            "model_requested": model,
            "model_reported": reported,
            "tokens": tokens,
            "latency_s": round(latency, 4),
            "cached": False,
            "seed": seed,
            "temperature": temperature,
            "prompt_sha256": key,
        },
        calls_log,
    )
    return LLMResult(text, model, reported, False, tokens, latency)


# --------------------------------------------------------------------------- Claude Agent SDK call


def _tokens_from_usage(usage: Optional[dict]) -> Optional[dict]:
    if not usage:
        return None
    prompt = usage.get("input_tokens", 0) or 0
    completion = usage.get("output_tokens", 0) or 0
    return {"prompt": prompt, "completion": completion, "total": prompt + completion}


async def _query_once(options, prompt: str) -> dict:
    from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock, query

    texts: list[str] = []
    models: list[str] = []
    result_msg = None
    async for msg in query(prompt=prompt, options=options):
        if isinstance(msg, AssistantMessage):
            if msg.model and msg.model not in models:
                models.append(msg.model)
            for block in msg.content:
                if isinstance(block, TextBlock):
                    texts.append(block.text)
        elif isinstance(msg, ResultMessage):
            result_msg = msg
    served = list(models)
    if result_msg is not None and result_msg.model_usage:
        for m in result_msg.model_usage:
            if m not in served:
                served.append(m)
    text = (result_msg.result if result_msg is not None and result_msg.result else "".join(texts)) or ""
    return {
        "text": text,
        "models": served,
        "is_error": bool(result_msg.is_error) if result_msg is not None else False,
        "num_turns": result_msg.num_turns if result_msg is not None else None,
        "usage": result_msg.usage if result_msg is not None else None,
        "errors": list(result_msg.errors or []) if result_msg is not None else [],
    }


def run_agent(
    role: str,
    prompt: str,
    *,
    model: Optional[str] = None,
    system_prompt: Optional[str] = None,
    setting_sources: Optional[list[str]] = None,
    max_turns: int = 1,
    tools: Optional[list[str]] = None,
    allowed_tools: Optional[list[str]] = None,
    cwd: Optional[str] = None,
    seed: int = 0,
    temperature: float = 0.0,
    use_cache: bool = True,
    timeout_s: float = 600.0,
    calls_log: Optional[Path] = None,
) -> LLMResult:
    """One-shot Claude Agent SDK query, loading the user's settings by default.

    The attacker and patcher go through here so they route through the user's
    configured provider (Fireworks Nexus Auto) and every call is logged with the
    model that actually served it.
    """
    sources = ["user"] if setting_sources is None else list(setting_sources)
    key = cache_key(role, model or "sdk:user-settings", prompt, seed, temperature)
    if use_cache:
        hit = _read_cache(key)
        if hit is not None:
            log_call(
                {
                    "ts": time.time(),
                    "role": role,
                    "backend": "claude_agent_sdk",
                    "model_requested": model or "user-settings",
                    "model_reported": hit.get("model_reported"),
                    "models_served": hit.get("models_served"),
                    "tokens": hit.get("tokens"),
                    "latency_s": 0.0,
                    "cached": True,
                    "seed": seed,
                    "temperature": temperature,
                    "prompt_sha256": key,
                },
                calls_log,
            )
            return LLMResult(
                text=hit["text"],
                model_requested=model or "user-settings",
                model_reported=hit.get("model_reported") or "unknown",
                cached=True,
                tokens=hit.get("tokens"),
                latency_s=0.0,
            )

    if is_offline():
        raise OfflineCacheMiss(f"cache miss in offline mode: role={role} key={key}")

    from claude_agent_sdk import ClaudeAgentOptions  # optional 'agents' extra

    opts_kwargs: dict[str, Any] = {
        "setting_sources": sources,
        "max_turns": max_turns,
        # no built-in tools by default: the agents only reply with text, and a tool
        # call would burn a turn (or touch the filesystem)
        "tools": list(tools) if tools is not None else [],
        "allowed_tools": list(allowed_tools or []),
    }
    if model:
        opts_kwargs["model"] = model
    if system_prompt:
        opts_kwargs["system_prompt"] = system_prompt
    if cwd:
        opts_kwargs["cwd"] = cwd
    options = ClaudeAgentOptions(**opts_kwargs)

    t0 = time.perf_counter()
    out = asyncio.run(asyncio.wait_for(_query_once(options, prompt), timeout=timeout_s))
    latency = time.perf_counter() - t0
    served = out["models"]
    reported = served[0] if served else "unknown"
    tokens = _tokens_from_usage(out["usage"])
    if use_cache and out["text"]:
        _write_cache(
            key,
            {"text": out["text"], "model_reported": reported, "models_served": served, "tokens": tokens},
        )
    log_call(
        {
            "ts": time.time(),
            "role": role,
            "backend": "claude_agent_sdk",
            "model_requested": model or "user-settings",
            "model_reported": reported,
            "models_served": served,
            "tokens": tokens,
            "latency_s": round(latency, 4),
            "cached": False,
            "is_error": out["is_error"],
            "num_turns": out["num_turns"],
            "seed": seed,
            "temperature": temperature,
            "prompt_sha256": key,
        },
        calls_log,
    )
    if out["is_error"]:
        raise RuntimeError(f"agent query failed: {out['errors'] or out['text'][:200]}")
    return LLMResult(out["text"], model or "user-settings", reported, False, tokens, latency)
