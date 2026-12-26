# DAPP Phase 6 report: search tools

- **Branch:** `claude/dapp-phase6-evolution`, 5 commits to `0978d4c` on base `27cfde7` (`master`). Pushed 2026-12-25, not merged, no pull request. This report comes after `0978d4c`.
- **Date:** 2026-12-25
- **Format:** `docs/program/DAPP-PROGRAM-v2.md` "Reporting format". Design: `PHASE6-DESIGN.md`.

## 1. What changed

**No CJC crate, test or golden changed.** CJC programs give the same results as on `master`. The phase built development tools and results:

1. **`tools/cjc-evolve`:** a search engine that repeats a run exactly, at any thread count (`11c980e`).
2. **`tools/cjc-formula`:** searches for more accurate or cheaper formulas (`871bdc3`, `c0e9b35`).
3. **`cjc-difffuzz evolve`:** breeds test programs from earlier ones (`2913bda`).
4. **`tools/cjc-rules` and `oracles/rule_cert.py`:** find rewrite rules and prove them with Z3 (`0978d4c`).

**What the searches found:**

| Search | Result | Did evolution help? |
|---|---|---|
| Formulas | better ones for GELU, GELU's slope, SiLU's slope and `mish`; **not adopted**, your decision | yes: cheaper than random search on 31 of 32 seeds, equal on one |
| Fuzz programs | finds two kinds of planted faults that the generator misses; no real fault | the edits help; choosing rare parents, the idea of the step, is not shown to |
| Rewrite rules | all 21 forms we have, and nothing worth adding | not a question: the search is complete within its limits |
| Schedules | not done, your decision of 2026-12-25 | |

## 2. Verification, on `0978d4c`

Evidence: `bench_results/phase6_report/`.

- **Workspace suite** (debug): 13,043 passed, 0 failed, 125 ignored. The phase added 56 tests.
- **Fuzzer:** 20,000 generated programs in five executors, 3,000 with 21,000 parallel schedules, 5,000 bred ones and 2,000 seeds of numeric functions. No disagreement.
- **Scholium**, seeds 20261117, 1, 42 and 987654321: gradient sweep 141 of 141 and tensor sweep 408 of 409 at each. The failure is the known argmax of an empty tensor (job 0006).
  As in Phase 5, so no regression. The runs wrote to their own ledgers; Scholium's four are unchanged.
- **Self-tests:** Scholium's four known-bad specs are still caught, before and after the sweeps. The checker has not been gamed.
- **Z3:** 31 of 31 records of today's rewrite rules pass.
- **Planted mistakes:** 157 in all, 153 caught, 4 harmless. 28 of the 153 were missed at first, until I added checks or removed redundant ones.
- **Dependencies:** no external package added. `Cargo.lock` gains the three tools.
- **CI has not run on this branch;** it runs on `master` and on pull requests. On `master` (`27cfde7`) both workflows are marked failed: every Linux and Windows job passed, and four macOS jobs never got a machine from GitHub.

**Not run:** the Lean proofs and Kani (nothing they cover changed), Scholium's stability probes and Julia oracle on this commit. The probes ran on the patched copy with the new formulas (journals 0071 and 0072).

## 3. Measurements

Windows 11, i7-11390H, release builds. Today's CJC against scratch copies with the new formulas (`bench_results/phase6_step2/`, `phase6_slope/`; the patch with all four is `phase6_slope/adopt.patch`):

| Function | lost bits, today | lost bits, new | time, new / today | A/A |
|---|---|---|---|---|
| GELU | 45 | 1.0 | **0.74** | 1.01 |
| GELU's slope | 64 (all) | 1.15 | 0.89 | 1.00 |
| SiLU's slope | 15.6 | 1.05 | 1.01 | 1.00 |
| `mish` | 1.10 | 1.05 | **0.34** | 1.00 |

Lost bits are those of the worst region of x, on points nobody could know during the search. Times are medians of 41 interleaved rounds. **Single rounds are noisy** (in brackets in `speed.txt`: A/A reaches from 0.67 to 1.58),
so 0.89 is a weak result and 0.34 a strong one.

Breeding costs 1.61 times the CPU time of generating, per program (A/A 1.08).

## 4. `docs/CLAIMS.md` updates

C-91 to C-96 are new; I read them again for this report. Three are qualified most:
- **C-92:** the first version of the formula search failed on the one target it had not been tuned on. C-94 is about the improved one, now tuned on all four.
- **C-95:** breeding is not shown to help on faults the search was not tuned on, and is worse at one.
- **C-96:** holds for terms of up to 5 nodes and this repository's programs.

## 5. Journal entries

0070 search engine · 0071 formulas · 0072 GELU's slope · 0073 breeding programs · 0074 rewrite rules. Each has an interview version. No new decision record: nothing in CJC was decided yet.

## 6. Learning gate

Pareto dominance and the first front (step 1), prepared with a contract and tests. You asked for the answer, so **it was not passed as a gate**. To revisit: why two equal points must not dominate each other, and why "nowhere worse"
alone is not enough.

## 7. Deviations from the plan

- **No LLM took part.** The engine can read proposals from a file, and tests cover that, but no search used it. All results come from fixed rules and random choice.
- **The engine is used by one search only.** Breeding needed a child process per search and has its own loop; the rule search enumerates.
- **Speed and memory were not objectives.** Time is too noisy here to steer a search (up to 5% between equal programs), so cost is a count of operations. The count is crude: it called the new GELU slope dearer, but it is faster.
- **No ledger record of an accepted candidate,** because none has been accepted. A record belongs to adoption.
- **Step 2 was to end with a list of other functions that have a gap.** I did not make that list; GELU's slope was the only one added.
- **Three held-back faults of step 3 could not be triggered** and were left out before the results of breeding were known.

## 8. Open risks and next step

**Decisions for you:**
1. **Adopt the four formulas?** I recommend it. GELU loses all its digits for negative x, and its slope is NaN for huge x. It changes result bits of GELU, `mish` and two gradients, and the test
   `shared_rules_keep_the_old_bits` must change with it. So far only the tests of `cjc-ad` and `cjc-runtime` ran with the patch, not the whole suite. **Done 2026-12-25:** journal 0075, ADR-0067.
2. Merge this branch into `master`. It is 5 commits ahead of it and 0 behind, before this report.
3. Should `cjcl run` use the MIR executor by default? Open since Phase 5.
4. Scholium's PRs #2, #3 and #4 are still open.
5. The ABNG determinism workflow: may its two later jobs run although the first one did not finish?

**Follow-ups found in this phase:**
- **Types in MIR.** They limit the rewrite pass more than missing rules do: rules apply at 2 places today, and at most at 28 if all types were known.
- **`cse` saves nothing inside functions,** because it renames only top-level variables. A lost speed-up, not a wrong result.
- `mish(-inf)` and the slopes of GELU and SiLU at infinity are NaN.
- The script function `mean_axis` accepts only tensors with two dimensions.
- From Phase 5, unchanged: ten gallery pictures, copies in `s.x` and `PagedKvCache.as_tensor`, the heat predictor, raw float decoders.

**Proposed next step:** adopt the formulas in one commit with a decision record, the full suite and Scholium's checks, then merge. The program has no Phase 7, so what follows is a new plan. Types in MIR would be my first candidate.
