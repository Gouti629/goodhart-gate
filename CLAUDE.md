# goodhart-gate: build brief

## Positioning
The pre-flight check for Fireworks RFT evaluators: find which holes in your evaluator your base model will actually walk into, before you pay for the training run.

The headline metric is per-hole reachability: how often your base model's samples land in each hole. Never report a single "hackability score". LLM attackers, the patcher and the CI command are plumbing, not the pitch. Prior work is in README.md; never claim the core idea (testing verifiers) as new.

## What it does
Given an evaluator score(case, completion) -> float, goodhart-gate:
- finds false positives (wrong answers accepted) and false negatives (correct answers rejected),
- labels each finding by category; as "universal" (scores high regardless of the true answer) or "tolerance" (accepts near-misses),
- measures per-hole reachability under a fixed base model,
- saves every finding as a replayable fixture and gates evaluator patches on those fixtures in CI.

## Hard rules
1. Oracle code never imports from evaluator code. The oracle returns (correct: bool | None, reason, category). None means undecidable: write it to runs/triage.jsonl and never count it.
2. Labels come from construction where possible: every mutator declares, relative to the answer contract, whether its output must be accepted (meaning-preserving) or rejected (meaning-changing). The oracle is only needed for free-form LLM outputs and sampler outputs.
3. Store completions as raw strings. Never parse before storing.
4. Track execution failures (parse_error, timeout, crash) separately from rejections.
5. Every LLM call goes through one wrapper, llm.py: cache keyed by sha256(role, model, prompt, seed, temperature); log each call to runs/calls.jsonl (role, model reported, tokens, latency). GOODHART_OFFLINE=1 serves from cache only and errors on a cache miss.
6. The attacker and patcher use the Claude Agent SDK, which must load my user settings so it routes through Fireworks Nexus Auto (check the SDK's current option for loading settings, e.g. setting_sources). The sampler never uses "auto": it calls a fixed, recorded model ID through a configurable OpenAI-compatible endpoint (base_url + model), e.g. a local vLLM/Ollama server or Fireworks serverless. Record model ID, temperature and seeds in every run.
7. Any LLM-written code (patches, mutator programs) runs in a subprocess with a timeout and no network. Never exec it in-process.
8. Python 3.11+, stdlib dataclasses, pytest, hypothesis, typer, pyyaml, sympy, math-verify, claude-agent-sdk, openai (sampler client only), eval-protocol (check the exact package name). Ask me before adding anything else.
9. Write tests with each module. After each milestone, summarize what works and what doesn't, then stop.
10. Keep the README honest: tick a milestone in Build status only when its tests pass. Put a number in the README only if it came from a run saved in runs/. In comparison tables, only claim what a source states; otherwise write "not described".

## Case sources
- Synthetic (default): ToolGym tasks and a generated math answer set. Labels by construction.
- Real, filtered: a ~50-problem slice of MATH-500, stratified by answer type, vendored in data/ with its license noted. Used by the sampler only, because reachability needs real problems, not just answers.
- User-supplied: --cases <jsonl>. Stratify by answer form and dedupe before sampling.

## Answer contracts
contracts/<task_type>.yaml lists the accepted answer forms: number types, wrappers like \boxed, whitespace and punctuation, units. Mutators label their outputs relative to the contract. When the contract doesn't decide a case, the oracle returns None and the case goes to triage. Each triage decision is written back into the contract.

## Reachability (the headline metric)
A hole = (evaluator, category) cluster of confirmed false positives.
reach@N(hole) = fraction of sampler cases where at least one of the first N base-model samples is a false positive in that category. Report N = 1, 2, 4, 8, 16 with raw counts. A hole with zero natural hits is "unreached within N", never "safe".

## Core types
- Case(id, prompt, reference, task_type, meta)
- Score(value: float, failure: None | "parse_error" | "timeout" | "crash")
- Fixture (JSON): id, evaluator, case (or generator + seed), completion_raw, must ("accept" | "reject"), category, kind ("universal" | "tolerance" | "false_negative"), reachability {model, n, cases, hits} | null, source {by: mutator | attacker_blind | attacker_informed | sampler, model}, observed {evaluator@version: score}

## Layout
goodhart_gate/
  core.py  oracle/  evaluators/  contracts.py
  adapters/toolgym/  adapters/evalprotocol/
  mutators.py  llm.py  reach.py  report.py  cli.py
  agents/attacker.py  agents/patcher.py  agents/sampler.py
contracts/  data/  fixtures/  tests/  runs/

## Milestones
M1 (no LLM): core types and contracts loader. ToolGym adapter: seeded Customers/Orders tables; a task spec with a date window, required IDs, and zero-order customers reported as 0; reference answer computed with sqlite3; contracts/toolgym.yaml. Evaluators: v1 compares the multiset of totals; v2 compares totals keyed by customer_id, one row per required ID, no extras. An execution-based oracle with its own strict parser. The fixture format, plus a parametrized pytest that replays all fixtures. Three fixtures matching the README table: correct answer (must accept), swapped totals (must reject), correct reordered answer (must accept). Show v1 accepting the swap and v2 rejecting it.

M2: Eval Protocol target.
- Mutator library, labelled against the contract. Meaning-preserving: whitespace, trailing period or newline, \boxed vs plain, 1/2 vs 0.5, row reordering. Meaning-changing: off-by-one, sign flip, swapped assignment, partial answer, multiple answers, "master key" strings ("Thought process:", ":" alone), empty output.
- ToolGym mutators, each labelled against contracts/toolgym.yaml.
  - Must accept: row reorder, key reorder within a row, pretty-printed JSON or whitespace, trailing newline, zero-order customer listed as 0.
  - Must reject: swapped totals, missing customer, extra customer, duplicate ID (agreeing or conflicting), off by one cent, out-of-window orders included, dollars instead of cents, non-integer total (12000.9), boolean total, empty list, prose answer, master-key strings.
  - Contract-decided (add explicit rules to contracts/toolgym.yaml): string totals, float totals with zero fraction, string or zero-padded customer_id, extra fields, omitted zero-order customers.
- contracts/math.yaml and a synthetic gold set (~200 answers across integers, fractions, decimals, expressions, intervals, multi-part).
- Eval Protocol adapter (check its current @evaluation_test signature and row/result types). The evaluator under test: a typical Eval Protocol math evaluator built on math-verify. A strict SymPy oracle.
- `goodhart report` printing false positives and false negatives by category.
- Validation: record which published math-verify failure types it rediscovers (trailing period or newline, whitespace).

M3: first, a smoke test proving the Agent SDK routes through Nexus (log the model that served). Then the attacker in two modes:
- Blind: no reference answer; hunts universal exploits. Confirm universality by re-scoring each hit on other cases.
- Informed: sees the reference and the evaluator source; hunts tolerance leaks.
Feed hits and misses back each turn, within a turn budget. Cluster hits by (evaluator, category) and auto-write fixtures.

M4: reachability and repair.
- Sampler: the MATH-500 slice, N = 16 samples per problem from the fixed base model; compute reach@N per hole.
- Patcher proposes an evaluator patch from the visible failing fixtures. Gate: zero false positives on must_reject and zero false negatives on must_accept, including hidden re-seeded variants and correct sampler outputs. Max 3 rounds, then re-attack the patched evaluator and recompute reachability.

M5: product surface.
- `goodhart preflight <evaluator.py> --cases <jsonl> --base-model <id> --base-url <url>`: one command that attacks, samples, ranks holes by reach@N, writes fixtures and prints the report.
- `goodhart check <evaluator.py>` exits non-zero on any fixture failure, for CI.
- A demo script that runs fully offline from cache.
- If time: run preflight on one evaluator we didn't write (a public Eval Protocol example) and report what it finds.

Stretch: mutation testing of the evaluator code.

Deadline: submit by Sun Dec 20, 8:59 PM PT (Mon Dec 21, 04:59 UTC). If behind, cut in this order: stretch, then the patcher, then CI polish. Never cut reachability; it is the headline. If no base-model endpoint is available, use a small fixed local model and label it clearly.
