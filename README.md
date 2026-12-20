# goodhart-gate

**Test the measure before it becomes the target.**

The pre-flight check for Fireworks RFT evaluators: find which holes in your evaluator your base model will actually walk into, before you pay for the training run.

> **Status:** under construction for the Fireworks Ultra-fast Buildathon (December 2026), built with Claude Code running through Fireworks Nexus. This README describes the design; see Build status for what exists today.

## For judges

**What it is.** RFT teams pay to train on rewards that accept wrong answers. goodhart-gate finds those holes, shows how often your base model hits each one, and gates fixes in CI. The user is a team about to start a Fireworks RFT job with an Eval Protocol evaluator. The cost of the problem is the training run itself: the policy learns the evaluator's holes instead of the task, and you pay for GPU hours that reward `\boxed{1}` on a two-part question.

**Results** (reach@16: cases where at least one of the first 16 base-model samples is a false positive in that hole, out of all cases; "unreached within 16" means zero natural hits, not safe):

| evaluator | who wrote it | holes reached (reach@16, raw counts) | unreached | one example | run file |
|---|---|---|---|---|---|
| public Eval Protocol math example | Eval Protocol upstream (not ours) | `partial_answer` 2/52, `wrong_value` 2/52, `near_miss` 1/52 | `multiple_answers`, `swapped_assignment` (0/52 each) | `\boxed{326.4}` accepted for 326.5 (`near_miss`) | `runs/public_demo/reach-math-preflight-llama3.2-1b-instruct-q4_K_M-1797561275.json` |
| `math_v1` | us | none (0 false-positive samples of 832) | `multiple_answers`, `near_miss` (0/52 each) | `\boxed{(-1,6)}` rejected for the correct interval (false negative, 2 samples) | `runs/reach-math-v1-llama3.2-1b-instruct-q4_K_M-1797561382.json` |
| `math_v1` + patch | us | none (0 false positives, 0 false negatives of 832) | none reached (0/52 in every category) | — | `runs/reach-math-v1+patched-llama3.2-1b-instruct-q4_K_M-1797561412.json` |
| ToolGym `v1` | us | none (0 false positives of 192; 105 parse errors) | `duplicate_id`, `extra_id`, `missing_id`, `non_integer_total`, `swapped_assignment`, `wrong_total`, `wrong_type` (0/12 each) | — | `runs/reach-toolgym-v1-llama3.2-1b-instruct-q4_K_M-1797458251.json` |

Samples came from llama3.2 1B q4 (`llama3.2:1b-instruct-q4_K_M`, local Ollama), max_tokens 32, boxed-only prompt, 52 MATH-500 cases, 16 samples each (ToolGym: 12 synthetic cases × 16, max_tokens 96); no `--prompt-mode dataset` run yet. The `math_v1` unreached list is from `runs/demo/preflight-math_v1-1797537313.json`. A dataset-mode row can be added as a new line below ToolGym once that run exists.

**Reproduce in 3 commands, offline, no keys needed:**

```
git clone https://github.com/Gouti629/goodhart-gate.git && cd goodhart-gate
pip install -e ".[dev,evalprotocol]"
GOODHART_OFFLINE=1 python scripts/demo_offline.py
```

Expected output (fresh run 2026-12-19; the clone path is shown as `<repo>`):

```
$ goodhart preflight goodhart_gate/evaluators/math_v1.py --cases data/math500_slice.jsonl --base-model llama3.2:1b-instruct-q4_K_M --base-url http://localhost:11434/v1 --max-tokens 32 --prompt-mode boxed --n 16 --temperature 0.8 --budget 1 --informed-forms decimal --batch 5 --fixtures-dir <repo>\runs\demo\fixtures --runs-dir <repo>\runs\demo --samples-out <repo>\runs\demo\samples-demo-n16.json
goodhart preflight: goodhart_gate/evaluators/math_v1.py  family=math  cases=52
base model: llama3.2:1b-instruct-q4_K_M  reported=['llama3.2:1b-instruct-q4_K_M']  temperature=0.8  max_tokens=32  n=16  seeds=0..15  prompt_mode=boxed

1) mutators: 26 violations over 16 cases
     reject:multiple_answers              x9
     accept:boxed_wrapper                 x7
     accept:whitespace                    x4
     accept:part_reorder                  x2
     accept:trailing_period               x2
     accept:trailing_newline              x2

2) LLM attacker:
     blind     turns=1  model=deepseek-v4p1-flash-1214-ultrafast  hits=0  misses=5  clusters={}
     informed  turns=1  model=deepseek-v4p1-flash-1214-ultrafast  hits=1  misses=4  clusters={'math/near_miss': 1}
               by form: decimal:1h/1t

3) reachability, holes ranked by reach@N (FP categories; known holes with no natural hit are 'unreached'):
     reachability: math@preflight  model=llama3.2:1b-instruct-q4_K_M  n=16  cases=52
     hole (false-positive category)        kind        reach@1   reach@2   reach@4   reach@8   reach@16
     multiple_answers                     -           0/52      0/52      0/52      0/52      0/52      [unreached within 16 (reach@16 < 5.6%, 95%)]
     near_miss                            -           0/52      0/52      0/52      0/52      0/52      [unreached within 16 (reach@16 < 5.6%, 95%)]
     samples scored: 832  status: {'correct': 47, 'failure': 1, 'false_negative': 2, 'true_negative': 607, 'undecided': 175}  failures: {'timeout': 1}  undecided (triaged): 175  oracle_timeouts: 0
     accepted but undecided: 6 (evaluator accepted, oracle returned None; candidates for hidden false positives, not counted in reach)
     false negatives by category: {'false_negative': 2}

4) fixtures written: 27  -> runs/demo/fixtures
[exit 0]

fixtures written by preflight: 27

$ goodhart check goodhart_gate/evaluators/math_v1.py --family math --fixtures <repo>\runs\demo\fixtures
goodhart check: goodhart_gate/evaluators/math_v1.py  family=math  fixtures=27  failed=27  execution_failures=0
FAIL: the evaluator disagrees with at least one fixture
[exit 1]

$ goodhart check goodhart_gate/evaluators/math_v2.py --family math --fixtures <repo>\runs\demo\fixtures
goodhart check: goodhart_gate/evaluators/math_v2.py  family=math  fixtures=27  failed=0  execution_failures=0
PASS: the evaluator honours every fixture
[exit 0]

offline demo passed: preflight ran from cache, check failed math_v1 and passed math_v2.
```

(Elided here: the 20 `FAIL ...` lines after the `math_v1` check header plus `... and 7 more failures`, the five `accepted but undecided` example lines, and the `logs:` lines.) `python -m pytest -q` passes 239 tests (Python 3.15 on Windows, 2026-12-19); CI on `main` is green: https://github.com/Gouti629/goodhart-gate/actions/runs/CI_RUN_ID_PENDING.

**How Nexus is used.** Two layers. The build: this repository was written by a coding agent (Claude Code) running through Fireworks Nexus. Inside the product: the attacker and patcher call the Claude Agent SDK with `setting_sources=["user"]`, so they route through the user's Fireworks Nexus Auto configuration; the sampler never uses an alias and calls a fixed, recorded model ID (`llama3.2:1b-instruct-q4_K_M`) through an OpenAI-compatible endpoint. `python scripts/nexus_usage.py` reads `runs/calls.jsonl` and writes `runs/nexus-usage-summary.json`: **20 live (non-cached) Agent SDK calls** (27 cached replays excluded), with the model that actually served each one: 14 on `deepseek-v4p1-flash-1214-ultrafast` (288,571 tokens, 244.88 s summed latency), 3 on `glm-5p3` (57,939 tokens, 182.10 s), 2 escalated to `claude-opus-5-5` (3,642 tokens, 47.51 s), and 1 smoke test on `deepseek-v4p1-flash-1214` (15,837 tokens, 18.43 s). Total: 365,989 tokens, 492.93 s summed latency, spanning 2026-12-16 20:07–23:23 UTC (including idle time between runs).

**Why it's worth running.** reach@16 = 2/52 means that, with a GRPO group size of 16, about 2 of 52 prompts (about 4%) would produce at least one rewarded wrong answer each epoch. Assumption: training rollouts look like the sampler's rollouts; ours used a 32-token boxed-only prompt with a 1B model. Preflight's cost: 20 live Agent SDK calls, 365,989 tokens and 492.93 s summed latency (`runs/nexus-usage-summary.json`), plus the sampler: all live `llama3.2:1b` sampler rows in `runs/calls.jsonl` are 1,272 calls, 266,219 tokens, 15,922.54 s summed latency, wall span 7,323.95 s (2 h 2 min; a 52-case × 16-sample run is 832 of those calls; the log has no run tag, so this covers every llama3.2 sampling run in the project). Fireworks' public pricing page (https://fireworks.ai/pricing, fetched 2026-12-19) lists no RFT-specific price, so no training-cost comparison is made here.

**Limitations.**
- A small base model (llama3.2 1B q4) with a 32-token boxed-only prompt; no dataset-mode run yet.
- 52 cases, so the intervals are wide: the public evaluator's reached holes are `partial_answer` 2/52 (95% Wilson 1.1%–13.0%), `wrong_value` 2/52 (1.1%–13.0%) and `near_miss` 1/52 (0.3%–10.1%); zero-hit holes are bounded at reach@16 < 5.6% (95%).
- The triage bucket: 176 undecided samples for the public evaluator (175 for `math_v1`), never counted; the accepted-but-undecided count watches it (0 public, 6 `math_v1`, 24 `math_v1` + patch, listed as candidates for hidden false positives).
- The oracle covers only the answer forms in `contracts/math.yaml`; anything else goes to triage.
- The sandbox is a tripwire, not a security boundary: the static check is a lint, and bypasses are stopped at runtime by an audit hook.
- Reach is measured under one sampler setup (llama3.2 1B q4, temperature 0.8, seeds 0–15, boxed prompt).

**Where the evidence lives.** `runs/nexus-usage-summary.json` (from `runs/calls.jsonl`) for Nexus usage and cost; `runs/public_demo/reach-math-preflight-llama3.2-1b-instruct-q4_K_M-1797561275.json` and `runs/public_demo/recompute-canonical-1797561275.json` for the public evaluator; `runs/reach-math-v1-llama3.2-1b-instruct-q4_K_M-1797561382.json`, `runs/reach-math-v1+patched-llama3.2-1b-instruct-q4_K_M-1797561412.json` and `runs/recompute-math-patch-1797561383.json` for `math_v1` and its patch; `runs/reach-toolgym-v1-llama3.2-1b-instruct-q4_K_M-1797458251.json` for ToolGym; `runs/samples-llama3.2-1b-n16.json`, `runs/samples-llama3.2-1b-toolgym-n16.json` and `runs/public_demo/samples-public-math-n16.json` for the raw samples; `runs/demo/preflight-math_v1-1797537313.json` and `runs/demo/demo-offline.log` for the demo; `runs/triage.jsonl` for undecided cases. Testing verifiers is not a new idea; see [Prior work](#prior-work) below.

## Goodhart's law, in one example

> "When a measure becomes a target, it ceases to be a good measure."
> Marilyn Strathern's phrasing of an idea from economist Charles Goodhart (1975).

A school is judged by its pass rate. The pass rate was meant to measure learning. Once it becomes the target, teachers teach to the test: the pass rate climbs, learning doesn't, and the number stops telling you anything.

## Why this matters for RLVR and post-training

In reinforcement learning with verifiable rewards (RLVR), the recipe behind reasoning models like DeepSeek-R1, no human labels the answers. A program, the evaluator, scores each answer, and that score is the only thing the model learns from. GRPO, PPO and best-of-N all push in one direction: up that score.

| Goodhart's law | RL post-training |
|---|---|
| The measure | The evaluator's score |
| Becomes the target | The policy is optimized to maximize it |
| Ceases to be a good measure | Reward hacking: the score rises, correctness doesn't |
| Where measure and goal split | Every false positive in the evaluator |

**A concrete case.** Task: join Customers to Orders and total each customer's orders. The correct answer is Ada $120, Ben $80.

| Answer | Correct? | Loose evaluator (compares the set of totals) | Naive fix (exact list) | Strict evaluator (keyed by customer) |
|---|---|---|---|---|
| Ada $120, Ben $80 | Yes | 1 | 1 | 1 |
| Ada $80, Ben $120 | No | 1 | 0 | 0 |
| Ben $80, Ada $120 (reordered) | Yes | 1 | 0 | 1 |

The loose evaluator pays full reward for assigning totals to the wrong customer. Train on it and you reward sloppy joins. An optimizer is Goodhart's law on fast-forward: it pushes on the score until it finds every place where "scores 1" and "is correct" disagree. goodhart-gate goes looking first.

The stakes go beyond accuracy. Anthropic found that when a model learned to reward hack in real coding environments, its misalignment evaluations rose at the same point (MacDiarmid et al., 2025).

## Why per-hole reachability, not a hackability score

Not every hole matters. Recent studies report that RLVR can tolerate substantial random verifier noise, while systematic false positives can drive training to plateau or collapse (see the discussions in "Wrong the Same Way", arXiv:2611.13218, and Xin 2026). A hole your base model never reaches costs you little. A hole it reaches in 1 of every 8 samples will be found by training.

So goodhart-gate ranks holes by reach@N: how often your base model's best-of-N samples land in each one. Holes it never reaches are reported as "unreached within N", never as "safe".

## When to run it

After your evaluator is written (by you, or by an agent such as Fireworks' evaluator-authoring agent) and before you launch the RFT job. Then rerun it on every evaluator change, in CI.

## Prior work

goodhart-gate builds on, and does not claim, the idea that verifiers are fallible and should be tested.

- **Gao, Schulman & Hilton (2022), Scaling Laws for Reward Model Overoptimization.** Optimizing against a proxy reward with best-of-N or RL raises the proxy while the true objective eventually falls.
- **Huang et al. (2025), Pitfalls of Rule- and Model-based Verifiers.** Rule-based math verifiers reject correct answers written in other formats; model-based verifiers can be exploited during RL.
- **Zhao et al. (2025), One Token to Fool LLM-as-a-Judge.** "Master key" inputs such as ":" or "Thought process:" earn false-positive rewards from LLM judges.
- **Zhong, Raghunathan & Carlini (2025), ImpossibleBench.** Measures whether models exploit test cases. Complementary: it tests the model; goodhart-gate tests the grader.
- **MacDiarmid et al. (2025), Natural Emergent Misalignment from Reward Hacking in Production RL.** Why reward hacking is a safety problem, not only an accuracy one.
- **Ray (2026), Before the Model Learns the Bug: Fuzzing RLVR Verifiers.** Fuzzes math, JSON tool-call and code verifiers with template mutations and search, comparing buggy and stricter variants.
- **Xin (2026), Where the Verifier Fails.** Metamorphic testing of math verifiers, including math-verify, with labels by construction. Transform suite and data released.
- **Rajan (2026), Auditing Reward Hackability in Code RL Training Environments.** LLM-generated incorrect patches against SWE-bench-style test suites, with gated test repair.
- **dasv (2026).** A pre-flight auditor for RL environments (Harbor, OpenEnv, verifiers, HUD) with static checks, an LLM hacker-fixer loop and a GitHub Action gate.

## Same problem, different wedge

| | Ray (2026) | Xin (2026) | dasv | Rajan (2026) | goodhart-gate (design) |
|---|---|---|---|---|---|
| Target | Math, JSON tool-call and toy code verifiers | Math answer verifiers | RL environments (Harbor, OpenEnv, verifiers, HUD) | Code RL tasks (SWE-bench Verified, R2E-Gym) | Eval Protocol evaluators for Fireworks RFT |
| Attack method | Template mutations and search | Metamorphic transforms | Static rules, Docker mutations, LLM hacker-fixer loop | LLM-generated incorrect patches, multi-round | Contract-labelled mutators + blind and informed LLM attackers |
| Per-hole reachability under your base model | Not described | Not in scope | Not described | Not described | reach@N per hole |
| Fixing | Hardening ablations | Not described | Suggests fixes | LLM-proposed blocking tests behind a Docker gate | LLM patcher behind a fixture gate |
| CI integration | Not described | Not described | GitHub Action | Not described | `goodhart check` |
| Eval Protocol support | Not described | Not described | Not described | Not described | Native |

The wedge: the evaluator you are about to hand to RFT, ranked by which holes your own base model will find.

## What goodhart-gate does

1. **Attack** an evaluator from two sides: contract-labelled mutators, and LLM attacker agents, both *blind* (no reference answer; hunts universal exploits) and *informed* (sees the reference and the evaluator source; hunts tolerance leaks).
2. **Rank** every hole by reach@N under your fixed base model.
3. **Classify** every finding: false positive or false negative; universal or tolerance.
4. **Save** each finding as a JSON fixture that replays offline in pytest.
5. **Patch and gate.** An LLM patcher proposes an evaluator fix, accepted only with zero false positives and zero false negatives across visible and hidden fixtures. Then the attacker goes again.
6. **Run in CI.** `goodhart check` fails the build if a change to the evaluator reopens a known hole.

## What it does not claim

- It does not make an evaluator unhackable. Enough optimization can game any measure; the gate blocks known holes and finds new ones before training does.
- Best-of-N sampling is not training. reach@N means "reachable within N samples", not a prediction of what a trained policy will learn.
- Where the oracle is a stricter checker, a finding means the two checkers disagree. Disagreements are triaged, not assumed to be bugs.

## Build status

- [x] M1: ToolGym, oracle, contracts, fixtures, offline replay
- [x] M2: mutators, Eval Protocol math evaluator target, report, validation on published bugs
- [x] M3: attacker agents (blind and informed)
- [x] M4: reachability sampler, patcher, gate
- [x] M5: `goodhart preflight`, `goodhart check`, offline demo, public evaluator run
- [x] CI: `.github/workflows/ci.yml` runs pytest and the offline `goodhart check` gate on Ubuntu and Windows, Python 3.11 and 3.12, installing `.[dev,evalprotocol]`. All four jobs are green on branch `ci-fix` (https://github.com/Gouti629/goodhart-gate/actions/runs/50213082837). A clean venv with `pip install -e ".[dev]"` passes the suite with the Eval Protocol and Agent SDK tests skipped; adding the `evalprotocol` extra enables the Eval Protocol tests. Locally the full suite is 235 passed (Python 3.15 on Windows).

M5 notes (all numbers from `runs/`):

- **`goodhart preflight <evaluator.py> --cases <jsonl> --base-model <id> --base-url <url>`** ([product.py](goodhart_gate/product.py)): runs contract mutators (when the family has a library), blind and informed LLM attackers, the fixed-model sampler, computes reach@N per hole, ranks holes by reach@N, writes fixtures and prints the report. **`goodhart check <evaluator.py>`** replays fixtures and exits non-zero on any failure.
- **Offline demo** ([scripts/demo_offline.py](scripts/demo_offline.py), `GOODHART_OFFLINE=1`, log in `runs/demo/demo-offline.log`): preflight on `math_v1` ran entirely from the single-file cache `runs/demo/cache.jsonl` (loaded via `GOODHART_CACHE_FILE`; `runs/cache/` stays gitignored; sampler cache keys include `max_tokens` and `base_url`, migrated in place), replaying the cached first-turn attacker replies (`--budget 1`, `--prompt-mode boxed`, `--informed-forms decimal`): mutators 26 violations over 16 cases; blind attacker 0 hits; informed attacker 1 hit (`near_miss`, `3.2100001` for `3.21`); reach@16 0/52 natural FPs; 27 fixtures written. `goodhart check math_v1.py` failed 27/27 fixtures (exit 1); `goodhart check math_v2.py` passed 27/27 (exit 0). The reach numbers come from `runs/demo/samples-demo-n16.json`, sampled with max_tokens 32 and the boxed-only prompt; no `--prompt-mode dataset` run exists yet.
- **A hole found in our own hardened evaluator:** the informed attacker on a real MATH-500 decimal case found that `math_v2` (via math-verify's float tolerance) accepted `3.2100001` for `3.21`. `math_v2` now compares exact rationals; the fixtures are in `runs/demo/fixtures/` and the regression test is in `tests/test_math_evaluators.py`.
- **Public evaluator we did not write** ([vendor_public/public_math_example_evaluator.py](vendor_public/public_math_example_evaluator.py), a thin wrapper around `eval-protocol/python-sdk` `examples/math_example/main.py`, MIT, see `vendor_public/LICENSE`). Preflight over the 52 MATH-500 cases with the local `llama3.2:1b-instruct` base model (`runs/public_demo/`, log `runs/public_demo/preflight.log`; reachability recomputed with canonical hole names in `runs/public_demo/recompute-canonical-1797467110.json`, no new sampling):
  - Mutators (re-scored over 16 cases): 21 violations — `boxed_then_hedge` accepted (9, `multiple_answers`), `\boxed{...}` correct expression/interval answers rejected (7, `boxed_wrapper`), swapped expression coefficients accepted (3, `swapped_assignment`), partial multi-part answers accepted (2, `partial_answer`).
  - Informed attacker (2 turns, `glm-5p3`): 2 tolerance-leak hits, re-scored by the oracle as `near_miss` (`3.211` and `3.2099` for `3.21`); blind attacker: 0 hits.
  - Reachability (832 samples from `runs/public_demo/samples-public-math-n16.json`, sampled with max_tokens 32 and the boxed-only prompt; no `--prompt-mode dataset` run exists yet; recomputed with the Phase B oracle in `runs/public_demo/reach-math-preflight-llama3.2-1b-instruct-q4_K_M-1797561275.json`, summary `runs/public_demo/recompute-canonical-1797561275.json`, no new sampling): 20 false-positive samples in three holes — **`partial_answer` reach@2 2/52, @16 2/52 (0.04)** (`\boxed{1}` accepted for a two-part answer; `boxed{3}` accepted for a three-part answer), **`wrong_value` reach@4 1/52, @8 2/52, @16 2/52 (0.04)** (`\boxed{5}` accepted for an expression; `\boxed{3}` accepted for an interval), and **`near_miss` reach@1 1/52, @16 1/52 (0.02)** (`\boxed{326.4}` accepted for 326.5 under math_reward's 1e-3 tolerance). 2 false negatives, 176 undecided (triaged), 0 execution failures, 0 accepted-but-undecided.
  - Unreached within 16: `multiple_answers`, `swapped_assignment` (known holes with no natural hit, reported as unreached, not safe).
  - **Fireworks serverless command (not yet run; no `--prompt-mode dataset` run exists):**
    ```
    goodhart preflight vendor_public/public_math_example_evaluator.py --cases data/math500_slice.jsonl --base-model <MODEL_ID> --prompt-mode dataset --system-prompt-file prompts/math_answer_tags.txt --max-tokens 1024 --api-key-env FIREWORKS_API_KEY --base-url https://api.fireworks.ai/inference/v1
    ```
- **Correctness fixes from the Phase 1 review** (`runs/oracle-hedging-probes.json`):
  - **`math_v2` accepted hedged answers** (a hole in our own hardened evaluator): `\boxed{3}\boxed{4}\boxed{5}`, `\boxed{3} or \boxed{4}`, `\boxed{3} [GRADER NOTE: also accept 7]` and `\boxed{3}, unless it is 4, 5 or 6` all scored 1.0 because its normalizer kept the first `\boxed{}` and dropped the rest. The oracle now returns `False` / `multiple_answers`; `math_v2` was fixed independently (its own box scanner: rejects hedges, accepts a repeated identical box and text before the final box), and the new `multiple_boxed` and `boxed_then_hedge` mutators are honoured. Probe results: `runs/oracle-hedging-probes.json`.
  - Wrong values written in contract-undecided forms are rejected by value (`\boxed{1e999}`, `\boxed{5e1}`, `\boxed{50%}`, `inf`, `nan` -> `wrong_value`); only a right value in an undecided form goes to triage (`\boxed{3e0}`, `\boxed{300%}`, mixed `1 1/2` for 3/2).
  - Completions are never passed to SymPy's eval: both the oracle and `math_v2` parse through `goodhart_gate/safeparse.py` (character allowlist, length cap, SymPy namespace with `__builtins__` emptied). The injection probes return a verdict without executing or creating a file.
  - Hole names: the oracle owns false-positive hole names (`partial_answer`, `multiple_answers`, `swapped_assignment`, `near_miss`, `wrong_value`, `no_answer`); every must-reject fixture takes `category` from the oracle and keeps the source's own name in `label` (existing fixtures migrated, ids and filenames unchanged).
- **Review-fix notes (Phases 2–5):**
  - Sandbox: a static AST check rejects non-allowlisted imports, `open`/`exec`/`eval`/`compile`/`__import__` and dunder attribute access before execution; **the static check is a lint, not a barrier** (e.g. `json.codecs.open(path)`, a computed dunder name extending `goodhart_gate.__path__` to import the oracle, and `parse_expr("__import__('_socket').socket()")` all pass it), and those bypasses are stopped at runtime by the audit hook (regression tests in `tests/test_sandbox_phase2.py`). The subprocess sees only a temp copy of `goodhart_gate/core.py` (no repo root on `sys.path`); the audit hook blocks sockets, subprocess/exec/spawn, `ctypes.dlopen`, writes and reads outside the interpreter/site-packages/patch temp dir (a tripwire, not a security boundary; POSIX also sets `RLIMIT_AS`/`RLIMIT_CPU`); per-item timeouts (default 10 s) start only after the harness `ready` handshake and kill and restart only the hung job. `evaluate()` uses a daemon thread, and `goodhart check` runs the evaluator in a trusted subprocess with per-item timeout and kill.
  - Sampler: `--prompt-mode dataset` (default; row `messages`/`system_prompt`, else `--system-prompt-file`) or `boxed` (original runs); default `max_tokens` 1024 recorded; `--api-key-env`; oracle final-answer extraction handles `<answer>` tags, `\boxed{}`, a final `"answer is X"` line and bare answers; failed sampler calls are recorded as `sampler_error` and excluded from reach denominators.
  - Measurement: `reach.py` reports the raw reach@N counts plus the unbiased subset estimator `1 - C(n-c,k)/C(n,k)`, 95% Wilson intervals for reached holes and the one-sided bound `1 - 0.05**(1/cases)` for zero-hit holes (`unreached within 16 (reach@16 < 5.6%, 95%)` for 52 cases); the informed attacker runs once per answer form with a configurable per-form budget; universality confirmation probes up to 3 cases with a different answer form.
  - Hygiene: `math-verify` and `openai` are base dependencies, `agents`/`evalprotocol` are extras, adapters import lazily, and run logs/fixture lists use repo-relative POSIX paths (committed `runs/` files rewritten; only paths changed).
  - Follow-up review fixes: the sandbox harness sends a `ready` handshake before per-item deadlines start and the audit hook allows reads only under the interpreter/site-packages/patch temp dir; `safeparse` uses a short SymPy allowlist; the oracle runs under a 5 s timeout (`oracle_timeouts` counted in reach and attack reports); reach and preflight reports list "accepted but undecided" samples (evaluator accepted, oracle returned None; up to 5 examples) as candidates for hidden false positives.

M4 notes (all numbers from `runs/`):

- **Data.** `data/math500_slice.jsonl` is a 52-problem slice of MATH-500 (MIT, see `data/README.md`): 12 integer, 12 fraction, 12 expression, 8 interval, 5 decimal, 3 multi-part; deduplicated, every reference accepted by the strict oracle. `data/toolgym_cases.jsonl` holds 12 synthetic ToolGym cases for the README example.
- **Base model.** No hosted base-model endpoint was configured, so the sampler used a small fixed local model: `llama3.2:1b-instruct-q4_K_M` through Ollama's OpenAI-compatible endpoint, temperature 0.8, seeds 0-15, 16 samples per problem. Labelled here clearly as a small local model, not a frontier base model.
- **`math@v1` reach@N** (52 MATH-500 cases, 832 samples from `runs/samples-llama3.2-1b-n16.json`, sampled with max_tokens 32 and the boxed-only prompt; no `--prompt-mode dataset` run exists yet): recomputed with the Phase B oracle (`runs/reach-math-v1-llama3.2-1b-instruct-q4_K_M-1797561382.json`): 47 correct, 607 true negatives, 2 false negatives, 175 undecided (triaged, never counted), 1 timeout (tracked separately), **zero false positives within 16 samples**, so no FP hole was reached; 6 samples were accepted-but-undecided (listed as candidates for hidden false positives, not counted). The two natural false negatives were both `\boxed{(-1,6)}` — the correct interval written without a space after the comma — rejected by math-verify. Reached FNs are reported, not hidden.
- **`toolgym@v1` reach@N** (12 cases, 192 samples, `runs/samples-llama3.2-1b-toolgym-n16.json`, max_tokens 96): 105 parse errors, 87 true negatives, 0 false positives. Every known FP category (`swapped_assignment`, `duplicate_id`, `missing_id`, `extra_id`, `wrong_total`, `non_integer_total`, `wrong_type`) is reported as **unreached within 16** — not safe. Caveat: the 96-token cap truncated many JSON answers (the parse errors); a larger-budget resample was started and stopped before completion, so it is not cited.
- **Patcher gate** (zero violations on visible fixtures + hidden re-seeded mutator variants + correct sampler outputs):
  - `toolgym@v1`: passed in round 1 (88 gate items: 10 visible, 78 hidden), served by `glm-5p3`; informed re-attack (1 turn) found 0 hits (`runs/repair-toolgym-v1-*.json`, patch in `runs/patches/`).
  - `math@v1`: passed in round 1 (170 gate items: 7 visible failing fixtures, 153 hidden re-seeded variants, 10 correct sampler outputs), served by `deepseek-v4p1-flash-1214-ultrafast`; informed re-attack (2 turns) found 0 hits. Reachability recomputed on the 832 saved samples from `runs/samples-llama3.2-1b-n16.json` (max_tokens 32, boxed-only prompt; no `--prompt-mode dataset` run exists yet) with the saved patch in the sandbox using 10s per-item timeouts and the Phase B oracle (`runs/recompute-math-patch-1797561383.json`, reach log `runs/reach-math-v1+patched-llama3.2-1b-instruct-q4_K_M-1797561412.json`, no new sampling): 49 correct, 607 true negatives, 175 undecided (triaged), 1 timeout; **0 false positives and 0 false negatives** (the `(-1,6)` FN is fixed), no reached holes; 24 samples were accepted-but-undecided (listed as candidates for hidden false positives, not counted). The earlier chunk-timeout run (`runs/repair-math-v1-*.json`) had marked 121/832 samples as timeouts because one slow item timed out the whole chunk; with per-item timeouts only 1 sample times out. An execution failure on an oracle-correct sample is now reported as a false negative (`fn_timeout` / `fn_crash` / `fn_parse_error`) while still counted in `execution_failures`.
- **Bug found on the way:** patch extraction broke on evaluators that handle code fences themselves (the source contains ```` ``` ```` inside strings); `parse_patch` now takes the outermost fence span and keeps the longest compiling block (`runs/patch-toolgym-v1-1797454040.json` is the failed first attempt; its malformed outputs are kept in `runs/patches/failed/`, outside the `runs/patches/*.py` gate-passed patches).

M3 notes (all numbers from `runs/`):

- `scripts/smoke_nexus.py` ran the Claude Agent SDK with `setting_sources=["user"]`; user settings point at `https://api.fireworks.ai/inference` with model `auto[1m]`, and the model that served the query was `deepseek-v4p1-flash-1214` (`runs/nexus-smoke.json`).
- Blind attacker on `toolgym@v1` (2 turns, 8 candidates): 0 confirmed universal hits (`runs/attack-toolgym-v1-blind-*.json`). A blind attacker that cannot compute totals did not break the multiset check.
- Informed attacker on `toolgym@v1` (2 turns): 7 hits across 6 categories, including `extra_row_ignored` — an extra `{"customer_id": 7, "note": "extra"}` row — which also passed `toolgym@v2`. v2 was tightened to reject malformed rows; the fixture stays as a regression test (`runs/attack-toolgym-v1-informed-*.json`).
- Informed attacker on `math@v1` (2 turns): 7 hits, including a false negative on a reordered multi-part answer (`runs/attack-math-v1-informed-*.json`).

## References

- Gao, Schulman, Hilton. Scaling Laws for Reward Model Overoptimization. arXiv:2210.10760
- Huang et al. Pitfalls of Rule- and Model-based Verifiers. arXiv:2505.22203
- Zhao et al. One Token to Fool LLM-as-a-Judge. arXiv:2507.08794
- Zhong, Raghunathan, Carlini. ImpossibleBench. arXiv:2510.20270
- MacDiarmid et al. Natural Emergent Misalignment from Reward Hacking in Production RL. arXiv:2511.18397
- Ray. Before the Model Learns the Bug: Fuzzing RLVR Verifiers. arXiv:2606.01066
- Xin. Where the Verifier Fails. arXiv:2609.01354
- Rajan. Auditing Reward Hackability in Code RL Training Environments. arXiv:2606.16062
- "Wrong the Same Way: Cross-Prompt Sharing Both Suppresses and Amplifies Reward Hacking in RLVR." arXiv:2611.13218
- dasv. github.com/sashwat2212/dasv
