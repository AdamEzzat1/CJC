# DAPP Phase 2 report: Differential fuzzer

- **Branch:** `claude/dapp-phase2-fuzzer`, base `ce35d09` (Phase 1), not pushed, not merged.
- **Date:** 2026-12-19.
- **Format:** `docs/program/DAPP-PROGRAM-v2.md` "Reporting format".

## 1. What changed

1. **`fuzz/difffuzz`**, a development-only crate. It writes random, well-typed CJC programs and checks
   each one in four executors: `cjc-eval`, MIR, `--mir-opt` and `--mir-mono`, to the bit (step 1).
2. It also checks CJC against itself: 7 schedules, and each tensor operation rewritten another way (step 2).
3. Other systems judge the values: NumPy, Julia, R, and exact arithmetic, which decides (step 3).
4. PyTorch, JAX, 80-digit differences and Scholium judge the gradients (step 4).
5. Coverage per crate, an archive of program kinds, and AddressSanitizer (step 5).
6. A baseline for a later, smarter search (step 6, §3 below).

### Bugs found and fixed

| Area | Bugs | Commit |
|---|---|---|
| Operations that worked in only one executor | B1, B2: 10 operations | `cc85285` |
| `--mir-opt` deleted globals, ignored scopes, lost values (two silent wrong results) | B3, B4, B5 | `0ac30d0` |
| `--mir-opt` removed or moved a division by zero, so a correct program could fail | B6 | `fc6c6c0` |
| Tensor / scalar and `mean_axis` rounded twice | 2 | `ed3b84a` |
| `df.view()` made integers floats in MIR | 1 | `8ce3663` |
| Integer power, NaN order in `arrange`, joins with a category that was never there | T1, T2, T5, T6 | `ede8bc6` |
| Wrong gradients without a warning: shared views, 3-D `cat`, struct and map fields | 3 | `87359bb` |
| Memory errors, reachable from safe Rust only | 4 | `7d7a0f7` |

Not all were found by random programs: B5 and half of B6 by hand, T6 and the memory errors by reading the code.

## 2. Verification

### Scholium (scratch clone of `9eebe04`, as in Phase 1; the Scholium repository is untouched)

| Run | Phase 1 end (`ba93fd5`) | Phase 2 (`d2bbd75`) | Last ledger hash |
|---|---|---|---|
| `sweep` (AD) | 136/141 | **136/141** | `af13932dd68f00c7ce330033788ba571da5e40d8803d28d2f1259ba06a2d6fd5` |
| `tensor-sweep` | 408/409 | **408/409** | `3e371a9f26cea3ee48df6a6a0d11873f2a8d0b31bd2c3012ed92ed795bdc0798` |

Apart from the revision, both reports are identical to Phase 1's: the same 5 and the same 1 fail. So
Scholium's fixed cases saw none of the bugs above, and no fix broke what Scholium checks. Both ledgers are intact.

### Lean, SMT certificates, Kani

None in this phase.

### Tests

- Workspace suite (355 binaries): 12,684 passed, 0 failed, 125 ignored. Phase 1 ended with 12,625 at its step 6.
- No test was changed to make a candidate pass. One comment that stated the opposite NaN order was replaced (journal 0012).
- AddressSanitizer: clean on 1,972 tests, 5,060 programs and 3,984 gradient graphs (journal 0014).
- Shipped crates: no `Cargo.toml` under `crates/` changed. The only change to the root file adds
  `fuzz/difffuzz` as a workspace member.

## 3. Measurements: the baseline

Tool: `fuzz/difffuzz/baseline.py`. Evidence: `bench_results/phase2_step6/`.

### How many programs until a planted fault is found

Profile `all`, 20 separate starts of at most 4,000 programs. These counts depend only on the seeds.

| Fault | Found | Median | Range |
|---|---|---|---|
| `cse` | 1 of 20 | over 4000 | 298 to over 4000 |
| `licm` | 0 of 20 | over 4000 | over 4000 to over 4000 |
| `early` | 20 of 20 | 20 | 5 to 56 |
| `noguard` | 20 of 20 | 14 | 1 to 120 |
| `unroll` | 20 of 20 | 607 | 69 to 3507 |
| `mod` | 20 of 20 | 62 | 5 to 288 |
| `zero` | 13 of 20 | 2275 | 20 to over 4000 |
| `stride` | 20 of 20 | 25 | 4 to 145 |
| `view` | 20 of 20 | 272 | 9 to 810 |
| `softview` | 20 of 20 | 373 | 80 to 1925 |
| `matmul` | 20 of 20 | 7 | 1 to 97 |
| `batch` | 20 of 20 | 35 | 2 to 141 |
| `sched_k` | 20 of 20 | 100 | 50 to 550 |
| `sched_order` | 20 of 20 | 100 | 50 to 550 |
| `sched_div` | 20 of 20 | 250 | 50 to 1600 |

The control, code without a fault, had no finding in 80,000 programs. `sched_*` only shows in the large parallel
programs, which are one in 50, so their counts are multiples of 50.

### Real bugs

The same 4,000 programs on the code of every commit. A program counts for the fix after which it passes.

| Fixed by | Programs that showed it | First one |
|---|---|---|
| `cc85285` (B1, B2) | 558 | 9th |
| `0ac30d0` (B3 to B5) | 1,247 | 4th |
| `fc6c6c0` (B6) | 123 | 3rd |
| `ed3b84a` (rounding) | 29 | 120th |

On the Phase 1 code 1,861 of the 4,000 programs disagree, and none does now. Data frames: 1,218 of 2,000
chains before `8ce3663`, none after. Gradients: 6 kinds of disagreement in 3,983 graphs before
`87359bb`, none after.

This flatters the fuzzer: it was built while these bugs were being found, so it knows their shapes.

### Cost

Measured alone, one process, i7-11390H, release build without LTO. One run each, so read it as a rough size.

| Search | Programs | CPU seconds | Programs per CPU-hour | Disagreements |
|---|---|---|---|---|
| `mixed` | 20,000 | 94 | 760,000 | 0 |
| `scalar` | 20,000 | 30 | 2,400,000 | 0 |
| `tensor` | 20,000 | 138 | 520,000 | 0 |
| `parallel` | 400 | 79 | 18,000 | 0 |
| `all` | 20,000 | 228 | 316,000 | 0 |
| gradients, CJC against itself | 20,000 | 7 | 10,700,000 | 0 |

**Bugs per CPU-hour** depends on how many bugs are left, so it is two numbers:

- Phase 1 code: all four fixes of the table above are needed within the first 120 programs, about 1 CPU second.
  (The tool counts 67 "kinds" in 4,000 programs. One bug makes many kinds, so that is not a number of bugs.)
- Today's code: **0 bugs in 0.16 CPU-hours** (80,400 programs and 20,000 graphs). More of the same finds little.

The teachers (NumPy, Julia, R, PyTorch, JAX) are not in these times.

### Kinds of program

The archive of journal 0014, 12,000 programs: 245 cells of at most 2,880, 62 of them seen once, in 142 seconds.
After 1,600 programs it has 142 cells, after 6,400 it has 212.

### Is evolution worth doing?

**Yes, for three things, and only for those:**

1. **Faults that need a rare combination:** `licm` (0 of 20), `cse` (1 of 20) and `zero` (13 of 20).
2. **Cells:** 245 in 12,000 programs, and each doubling still adds about 35.
3. **Speed to the middle group:** `unroll`, `softview` and `view` take 270 to 610 programs.

For the other nine faults random search needs 7 to 250 programs. There is little left to win.

**Evolution cannot fix coverage.** The fuzzer reaches 9% of the lines of `cjc-runtime` and 26% of
`cjc-mir-exec`, and 30 times more programs changed almost nothing. That needs new syntax and builtins in
the generator, such as structs, closures and `match`.

**Rules for the comparison,** so that it is fair:

- the same program type, checks, 20 starts and budget of 4,000 programs; every program that is run counts,
  also those the search throws away;
- report every fault, also where evolution is slower;
- keep faults that the search was never tuned on. `licm` and `cse` are known now, so new ones are needed;
- report CPU time as well, since a search that learns has its own cost.

## 4. `docs/CLAIMS.md` updates

New: C-36 (executors agree), C-37 (the fuzzer finds planted optimizer faults), C-38 (schedules), C-39 (rewrites), C-40
(NumPy, Julia), C-41 (dplyr), C-42 (gradients), C-43 (memory), C-44 (coverage, **refuted**), C-45 (baseline).

## 5. Journal entries

`docs/journal/0008` to `0045`.

## 6. Learning gate

| Step | Gate | Result |
|---|---|---|
| 1 | Adam writes `same_outcome` (Q5): when do two results count as equal? | **waived by Adam** (2026-12-20): Claude wrote it, journal 0045 |
| 1 to 6 | explain-back, quiz | not run |

The gates of Phase 1 are also still open (side session "Phase 1 learning gates").

**Owner decision (2026-12-20):** Phase 1 and Phase 2 merge into `master` without waiting for these gates (journal 0045). The
gate sessions go on as learning only.

## 7. Open risks and next step

**Risks**

- Most of CJC is not fuzzed: the type checker, quantum, Locke and Vizor not at all.
- `licm` was missed here and in step 2 (once in 300,000 programs in step 1). Its regression tests are the
  real protection.
- AddressSanitizer does not see data races or aliasing errors.
- Timings come from one laptop.

G1 (`cross_entropy` with targets that do not sum to 1) was fixed after this report: journal 0016. So
were G2 and G3 (`ln` and `silu`, last bit): journal 0017, G4 (`pow(x, 0)`): journal 0018, and G5
(`batch_norm`): journal 0019. T3 (NaN in `max`, `min` and `relu`): journal 0020. T4 (overflow in `var` and `std`): journal 0021.
`left_join` (missing integers, booleans and dates): journal 0023.

**Next step:** done in journal 0045: `same_outcome` written, Phase 1 and then Phase 2 merged into `master` before the gates.
Phase 3 (autodiff through Scholium) is next in the program; Scholium job 0001 belongs there. The
evolution experiment can start from this baseline at any time after `same_outcome` is fixed, because that rule
defines what counts as a find.
