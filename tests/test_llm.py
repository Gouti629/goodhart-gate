"""llm.py: one wrapper, cache keyed by sha256(role, model, prompt, seed, temperature),
calls.jsonl logging, and offline mode serving cache only."""

import json
import sys
import types

import pytest

from goodhart_gate import llm


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(llm, "CALLS_LOG", tmp_path / "calls.jsonl")
    monkeypatch.delenv("GOODHART_OFFLINE", raising=False)
    return tmp_path


def test_cache_key_is_sha256_of_all_fields():
    k = llm.cache_key("sampler", "m", "p", 1, 0.7)
    assert len(k) == 64 and int(k, 16) >= 0
    assert k == llm.cache_key("sampler", "m", "p", 1, 0.7)
    for other in [
        llm.cache_key("sampler", "m", "p", 2, 0.7),
        llm.cache_key("sampler", "m2", "p", 1, 0.7),
        llm.cache_key("attacker", "m", "p", 1, 0.7),
        llm.cache_key("sampler", "m", "q", 1, 0.7),
        llm.cache_key("sampler", "m", "p", 1, 0.0),
    ]:
        assert other != k


def test_complete_refuses_auto_model():
    for bad in ("auto", "AUTO", "auto[1m]", ""):
        with pytest.raises(ValueError):
            llm.complete("sampler", bad, "hi", base_url="http://localhost:1")


def _fake_openai(monkeypatch, reply="hello"):
    calls = []

    class _Usage:
        prompt_tokens = 3
        completion_tokens = 2
        total_tokens = 5

    class _Msg:
        content = reply

    class _Choice:
        message = _Msg()

    class _Resp:
        model = "served-model-id"
        usage = _Usage()
        choices = [_Choice()]

    class _Completions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return _Resp()

    class _Chat:
        completions = _Completions()

    class _Client:
        def __init__(self, base_url=None, api_key=None, timeout=None):
            self.chat = _Chat()

    mod = types.ModuleType("openai")
    mod.OpenAI = _Client
    monkeypatch.setitem(sys.modules, "openai", mod)
    return calls


def test_complete_caches_and_logs(monkeypatch):
    calls = _fake_openai(monkeypatch, reply="the answer")
    r1 = llm.complete("sampler", "fixed-model", "prompt", seed=7, temperature=0.7, base_url="http://x")
    assert r1.text == "the answer" and r1.model_reported == "served-model-id" and not r1.cached
    assert calls[0]["seed"] == 7 and calls[0]["temperature"] == 0.7 and calls[0]["model"] == "fixed-model"

    r2 = llm.complete("sampler", "fixed-model", "prompt", seed=7, temperature=0.7, base_url="http://x")
    assert r2.cached and r2.text == "the answer"
    assert len(calls) == 1  # served from cache

    lines = [json.loads(x) for x in llm.CALLS_LOG.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert {l["cached"] for l in lines} == {True, False}
    for rec in lines:
        assert rec["role"] == "sampler" and rec["model_reported"] == "served-model-id"
        assert rec["tokens"]["total"] == 5 and "latency_s" in rec


def test_offline_serves_cache_and_errors_on_miss(monkeypatch):
    _fake_openai(monkeypatch, reply="cached text")
    llm.complete("sampler", "fixed-model", "p", seed=1, temperature=0.0, base_url="http://x")
    monkeypatch.setenv("GOODHART_OFFLINE", "1")

    r = llm.complete("sampler", "fixed-model", "p", seed=1, temperature=0.0, base_url="http://x")
    assert r.cached and r.text == "cached text"

    with pytest.raises(llm.OfflineCacheMiss):
        llm.complete("sampler", "fixed-model", "other prompt", seed=1, temperature=0.0, base_url="http://x")


def test_run_agent_offline_miss_and_cache_hit(monkeypatch):
    monkeypatch.setenv("GOODHART_OFFLINE", "1")
    with pytest.raises(llm.OfflineCacheMiss):
        llm.run_agent("attacker_blind", "prompt")

    key = llm.cache_key("attacker_blind", "sdk:user-settings", "prompt", 0, 0.0)
    llm._write_cache(key, {"text": "cached reply", "model_reported": "nexus-served", "tokens": {"total": 9}})
    r = llm.run_agent("attacker_blind", "prompt")
    assert r.cached and r.text == "cached reply" and r.model_reported == "nexus-served"
    rec = json.loads(llm.CALLS_LOG.read_text(encoding="utf-8").splitlines()[-1])
    assert rec["backend"] == "claude_agent_sdk" and rec["cached"] is True


def test_run_agent_sets_user_setting_sources_by_default(monkeypatch):
    """The options handed to the SDK load the user's settings (Fireworks Nexus Auto)."""
    claude_agent_sdk = pytest.importorskip("claude_agent_sdk")

    captured = {}

    class _FakeOptions:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    def _fake_query_factory():
        async def _fake_query(prompt, options):
            yield claude_agent_sdk.AssistantMessage(
                content=[claude_agent_sdk.TextBlock(text="OK")], model="nexus-routed-model"
            )
            yield claude_agent_sdk.ResultMessage(
                subtype="success", duration_ms=1, duration_api_ms=1, is_error=False, num_turns=1,
                session_id="s", result="OK", usage={"input_tokens": 1, "output_tokens": 2},
                model_usage={"nexus-routed-model": {}},
            )

        return _fake_query

    monkeypatch.setattr(claude_agent_sdk, "ClaudeAgentOptions", _FakeOptions)
    monkeypatch.setattr(claude_agent_sdk, "query", _fake_query_factory())

    r = llm.run_agent("smoke", "hi", use_cache=False)
    assert captured["setting_sources"] == ["user"]
    assert r.text == "OK" and r.model_reported == "nexus-routed-model"
    assert r.tokens == {"prompt": 1, "completion": 2, "total": 3}
    rec = json.loads(llm.CALLS_LOG.read_text(encoding="utf-8").splitlines()[-1])
    assert rec["model_reported"] == "nexus-routed-model" and rec["backend"] == "claude_agent_sdk"


def test_single_file_cache_round_trip_and_offline_hit(tmp_path, monkeypatch):
    cache_file = tmp_path / "cache.jsonl"
    monkeypatch.setenv("GOODHART_CACHE_FILE", str(cache_file))
    key = llm.cache_key("sampler", "m", "p", 1, 0.0, max_tokens=512, base_url="http://x")
    llm._write_cache(key, {"text": "from file cache", "model_reported": "served", "tokens": {"total": 2}})
    assert cache_file.exists() and len(cache_file.read_text(encoding="utf-8").splitlines()) == 1
    assert llm._read_cache(key)["text"] == "from file cache"
    monkeypatch.setenv("GOODHART_OFFLINE", "1")
    r = llm.complete("sampler", "m", "p", seed=1, temperature=0.0, base_url="http://x")
    assert r.cached and r.text == "from file cache"
    with pytest.raises(llm.OfflineCacheMiss):
        llm.complete("sampler", "m", "other", seed=1, temperature=0.0, base_url="http://x")


def test_sampler_cache_key_includes_max_tokens_and_base_url():
    k = llm.cache_key("sampler", "m", "p", 1, 0.7, max_tokens=32, base_url="http://x")
    assert k != llm.cache_key("sampler", "m", "p", 1, 0.7, max_tokens=64, base_url="http://x")
    assert k != llm.cache_key("sampler", "m", "p", 1, 0.7, max_tokens=32, base_url="http://y")
    assert k != llm.cache_key("sampler", "m", "p", 1, 0.7)  # old 5-field key
    # agent calls keep the original 5-field key
    assert llm.cache_key("attacker_blind", "sdk:user-settings", "p", 0, 0.0) == llm.cache_key(
        "attacker_blind", "sdk:user-settings", "p", 0, 0.0
    )


def test_complete_sends_row_messages_and_keys_on_them(monkeypatch):
    calls = _fake_openai(monkeypatch, reply="tagged")
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    r1 = llm.complete("sampler", "m", "", messages=msgs, seed=1, temperature=0.0, base_url="http://x", max_tokens=16)
    assert not r1.cached and calls[0]["messages"] == msgs and calls[0]["max_tokens"] == 16
    r2 = llm.complete("sampler", "m", "", messages=msgs, seed=1, temperature=0.0, base_url="http://x", max_tokens=16)
    assert r2.cached and len(calls) == 1
    other = [{"role": "user", "content": "different"}]
    llm.complete("sampler", "m", "", messages=other, seed=1, temperature=0.0, base_url="http://x", max_tokens=16)
    assert len(calls) == 2
