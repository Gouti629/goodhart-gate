"""Keep tests from writing into the committed runs/ (and default cache/log) paths."""

import pytest

from goodhart_gate import cli, core, llm, product, reach, report
from goodhart_gate.agents import attacker, patcher


@pytest.fixture(autouse=True)
def _isolate_default_writes(tmp_path, monkeypatch):
    """Redirect every default write under runs/ (triage log, reach/patch/attack/report
    logs, LLM cache and call log) to this test's tmp_path."""
    runs = tmp_path / "runs"
    for mod in (core, llm, product, reach, report, cli, attacker, patcher):
        if hasattr(mod, "RUNS_DIR"):
            monkeypatch.setattr(mod, "RUNS_DIR", runs)
    monkeypatch.setattr(llm, "CACHE_DIR", runs / "cache")
    monkeypatch.setattr(llm, "CALLS_LOG", runs / "calls.jsonl")
    yield
