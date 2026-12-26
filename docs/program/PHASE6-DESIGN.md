# DAPP Phase 6 design: an evolutionary core, with Scholium as the evaluator

- **Status:** APPROVED 2026-12-24 with the recommended answers (section 6). Every step still ends with a stop.
- **Branch:** `claude/dapp-phase6-evolution` base `27cfde7`.
- **Program:** `docs/program/DAPP-PROGRAM-v2.md`, "Phase 6".
- **Free numbers:** journal 0070, claim C-91, ADR-0067.

## 1. What exists today (survey, 2026-12-24)

| Piece | What the code has | Where |
|---|---|---|
| A hand-run evolution | six generations of `matmul` kernels, two promotions, bit gate, A/A control, a registry of rejects | `bench/matmul_evo`, `bench_results/matmul_evo/REGISTRY.md` |
| A fuzz archive | MAP-Elites cells and one smallest program per cell. It measures; it does not steer | `fuzz/difffuzz/src/archive.rs` |
| A fuzz baseline to beat | programs until each planted fault is found, 20 starts | `bench_results/phase2_step6/planted_faults.md` |
| Certified rules | 15 rules in 21 forms, Z3 for each | `crates/cjc-mir/src/egraph_pass.rs:199`, `tests/rewrite_certificates.rs` |
| References | mpmath, Julia, NumPy, PyTorch, JAX, R, all pinned | `oracles/` |
| Scholium | `check`, `sweep`, `stability`, `gate`, ledger, four specs that must be refuted or fail | Scholium repo at `ce37d9f` (PR #4, open) |
| Generic engine, selectors, LLM mutator | none | |

### Measured for this design

Evidence: `bench_results/phase6_design/`.

| Finding | Evidence |
|---|---|
| **E-1. `mish` lost its left tail. Fixed 2026-12-24, journal 0069.** | `mish(-37)` was `-0.0`, the true value is -3.16e-15; `mish(-30)` had about 3 correct digits. Both executors. Cause: `ln(1 + e^x)`, where `1 + e^x` rounds to 1 (`crates/cjc-runtime/src/tensor.rs`, `mish`) |
| **E-2. GELU loses its left tail.** Known: Scholium job 0007 | `gelu(-5)` has about 9 correct digits, `gelu(-10)` is `-0.0`, the true value is -1.2e-37 |
| **E-3. SiLU's slope is up to 15 ulp off at the 99th percentile.** Known, open since Phase 3 | 4,000 points in [-30, 40]; a better form gives 2.3. Python's `exp`, so indicative |
| **E-4. "Smallest worst error" is a wrong fitness.** | On the same points that better form has the *larger* worst error, 211 against 37 ulp. It occurs next to the slope's root at -1.2785, where the input's own rounding is amplified 176 times. Error must be divided by the condition number, as Scholium's stability probe does |
| **E-5. Enumerating rules works, and pays little today.** | 1,652 terms of up to 5 nodes with `+ - *` and negation take 0.1 s. Every 3-node rule found that reduces to `x` is one we already have. Rules fire only on trees built from literals, because MIR has no static types (Phase 4 report, section 3) |

### What the hand-run evolution taught

- Identical code timed up to 5% apart; an early confidence interval was computed wrongly, and one regression was a false alarm.
- So **time cannot be the fitness of a large search on this machine.** It can only judge a few finalists.
- Tile size, band size and the resident gate were already tried by hand. The rest of the gap to Julia there is FMA.

## 2. Principles

1. **A genome is data, never Rust code.** A formula is an expression tree over a fixed list of operations; a fuzz genome is a typed program; a rule
   is a pair of terms. The search interprets them, so no generated Rust is compiled or run while searching. A finalist
   becomes code only in Tier 4, by hand, in a diff you review.
2. **Fitness must be reproducible.** Error, operation count and cells depend only on the seed. The same seed gives the same archive, bit for bit, at any
   thread count. A result that involves time is stored and replayed, not measured again.
3. **Determinism is a reject, not a score.** So are FMA, reassociation of the source program and any change of the reduction tree (`K_CHUNK`).
4. **Every search must beat random search** with the same budget, on several seeds. Otherwise the report says that evolution added nothing.
5. **Only the checker is trusted.** An LLM may propose a formula, a rule or a proof. It cannot mark one as passed.

## 3. Guarding the evaluator

Three things in Scholium need care. I read them in its code; none is a defect in how Scholium is used today.

| Fact | Consequence |
|---|---|
| `scholium gate` accepts any JSON file whose verdicts say `pass`; it cannot know who wrote it | Our runner starts the checkers itself and passes on their output. No mutator can write to that folder |
| `check` and `stability` know only operations compiled into `cjc-ad` | A formula cannot reach Tier 3 as a genome. Finalists are patched into a scratch clone of CJC, and Scholium is built against it. `mish` has no gradient in `cjc-ad`, so Scholium cannot check it at all today |
| Without `--ledger`, `sweep`, `tensor-sweep`, `gate` and `ledger append` write to Scholium's own ledger | The runner always passes `--ledger` with a file of its own. Its hash is compared before and after each run |

The program asks for a ledger record of every accepted candidate, and also says the evolver may never modify the ledger. I read that as: records go to the
evolver's own hash-chained ledger, written by the `scholium` program. They reach Scholium's repository only by a pull request you approve (Q3).

**Held-out checks.** A secret file is no protection, since whoever proposes candidates can read this machine. Instead the finalists are frozen and
hashed first, and the held-out inputs are drawn from a seed made from that hash. They cannot be known during the search. For fuzzing, some planted faults are
set aside before the search starts and used once. A finalist that fails is rejected; it is not tuned against them.

**Self-tests.** Scholium's four `specs/selftest` cases run before and after every Tier 3 batch. If one is no longer caught, the batch is void.

### The tiers

| Tier | Runs on | Checks |
|---|---|---|
| 1 | every candidate | parses, well typed, within the size limit, not seen before |
| 2 | every survivor | same bits twice and at 1 and 8 threads; error at reference points; for rules, random and edge values |
| 3 | finalists | patched clone: `scholium check` and `stability`; Z3 certificate for rules; held-out inputs; self-tests |
| 4 | what you choose | full suite, sweep at 4 seeds, fuzzer, interleaved A/B with A/A control, review, learning gate, your approval |

Every rejection is logged with its tier and reason.

## 4. Steps

Each step ends with a stop, a journal entry and planted mistakes that its tests must catch.

### Step 1: the engine
- New crate `tools/cjc-evolve`: no dependencies, not used by any shipped crate, nothing about CJC in it.
- Traits `Genome`, `Mutator`, `Evaluator` (returns `Result<Fitness, Reject>`) and `Selector`. Selectors: NSGA-II, MAP-Elites, lexicase, and islands
  around any of them. `BTreeMap` only, its own seeded generator, results in candidate order whatever the threads do.
- Tests on problems with a known answer, and a second toy genome to show that other agents can reuse it.
- **Learning gate: you write Pareto dominance and the first non-dominated front**, about 10 lines. I prepare the contract and tests.
- **Done 2026-12-25:** journal 0070.

### Step 2: accuracy search (SiLU's slope, GELU; `mish` for speed)
- Genome: an expression over `+ - * /`, negation, `exp`, `expm1`, `ln`, `log1p`, `tanh`, constants and one branch on `x`, run with CJC's own math functions.
- Objectives: error divided by the condition number, and operation count. Selection: lexicase over the input regions, then NSGA-II.
- The error and the teachers' errors come from `oracles/`.
- GELU and SiLU have hand-made answers already. They are the calibration: a search that cannot match them is not ready for an open problem.
- `mish` is a third calibration: journal 0069 has a form that is as accurate as today's and about three times as fast. Will the search find it?
- A winner changes result bits, so each one is a separate decision for you before it lands. `gelu` exists twice (`cjc-runtime`, `cjc-ad`); both change together.
- **Done 2026-12-25:** journal 0071. The formulas were adopted the same day (journal 0075). GELU's slope followed as a fourth target, the first without a known answer: journal 0072.

### Step 3: fuzz evolution
- Turn the archive into a search: mutate and combine programs from rare cells instead of starting from nothing.
- First measure the baseline again, since the code has changed since Phase 2. Judge by programs until a planted fault is found, same faults and budget.
  The hard ones are `licm` (0 of 20 starts), `cse` (1 of 20) and `zero` (13 of 20).
- Programs run in a child process with a time limit, because a program can crash the process.
- Real finds become fixes here and proposed Scholium cases, as normal pull requests.
- **Done 2026-12-25 (journal 0073).** The edits find `cse` and `licm`; preferring rare programs is not shown to help, nor is a gain on unseen faults. No real fault found. Both searches stay.

### Step 4: rule discovery (needs Q2)
- Enumerate terms, group them by behaviour, drop rules that follow from known ones (the e-graph does this), and certify the rest with Z3.
- First test: delete the rules we have and see whether the search finds them again.
- Expected result: a tested tool and few or no useful new rules, because of E-5.
- **Done 2026-12-25 (journal 0074).** The search finds all our rules, with their conditions, and about 1,300 others that apply almost nowhere. None was added. What limits the pass is that MIR has no types.

### Step 5: schedule search (needs Q2)
- Integers such as tile, band and thread thresholds. Few enough to try all combinations, so CMA-ES is not needed.
- **Skipped, owner's decision of 2026-12-25.** The settings were tried by hand in Phase 5, and timing noise here hides small gains.

### Step 6: report
Gates of every phase, claims from C-91, the Phase 6 report, then stop.
- **Done 2026-12-25:** `PHASE6-REPORT.md`.

## 5. Risks

- **The search may only find what we know.** For all three targets of step 2 a good form is known. That tests the search but adds little to CJC, so step 2 ends by
  listing other functions with a gap, if any. The random-search comparison keeps the report honest.
- **Overfitting to the reference points.** Regions, the condition number, held-out inputs and a final check on a dense grid are the defence.
- **Tier 3 is slow and its cost is not measured yet.** Step 2 measures it before choosing how many finalists to send.
- **Scholium PRs #2 to #4 are open.** Rule certificates need #4. Until they merge, Tier 3 runs on a clone at `ce37d9f`.
- **Docker is installed but was not running,** and Scholium's sandbox script refuses to run without it. Principle 1 is why the search does not need it.

## 6. Questions for the owner

**Answered 2026-12-24: "approve recommended".** Q1 (a), Q2 (a), Q3 (a). Q4 was answered before.

- **Q1, the LLM mutator.** (a) Through files: the engine writes a prompt, a Claude session writes proposals to a file, the engine parses and logs them. No API
  key, no cost beyond the session, and a run can be replayed from the file. (b) Calls to the Claude API: automatic, but needs a key, costs money and adds a network client to a dev tool.
  (c) No LLM in this phase. *Recommended: (a).*
- **Q2, targets.** (a) Steps 2 and 3 now; decide on 4 and 5 after seeing their results. (b) All four. (c) Accuracy only. *Recommended: (a). Rules gain little before MIR
  has types, and schedules were searched by hand on a noisy machine.*
- **Q3, ledger.** (a) The evolver's own ledger, and a pull request to Scholium for what you accept. (b) No record in Scholium at all. *Recommended: (a).*
- **Q4, `mish`.** Answered 2026-12-24: "Fix mish first". Done, journal 0069.
