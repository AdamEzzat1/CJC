# DAPP Phase 5 report: performance and memory

- **Branch:** `claude/dapp-phase5-performance`, 10 commits to `9b27049` on base `dc7ef1c` (`master`). Pushed 2026-12-24, not merged, no pull
  request. This report comes after `9b27049`.
- **Date:** 2026-12-24
- **Format:** `docs/program/DAPP-PROGRAM-v2.md` "Reporting format". Design: `PHASE5-DESIGN.md`.

## 1. What changed

1. **Element writes happen in place** when nobody else holds the value. A map can no longer contain itself (`7dcb068`, ADR-0063).
2. **`@memoize` no longer returns another function's result** (`8d658e8`, journal 0061).
3. **Deep recursion is error `E8003`** after 10,000 nested calls; it crashed at about 105 (`f56a31f`, ADR-0064).
4. **Numeric functions run as register code** in the MIR executor (`7f18108`, ADR-0065). No machine code, as you decided (`3ed7e54`).
5. **The optimizer's planner** no longer explodes with the number of functions (`749a2c9`, journal 0064).
6. **Tensor operations allocate twice, not ten times**, and results go into temporaries (`3e8ef57`, ADR-0066).
7. **`push`, broadcasting and method calls** make fewer small allocations (`1bffd5f`, ADR-0048 amended).
8. **Error bounds** for `matmul`, `dot`, `sum` and `exp` (`9b27049`, `docs/spec/ACCURACY-BOUNDS.md`).

**Behaviour that changed:**

| Change | Who sees it |
|---|---|
| An insert that closes a map cycle is an error | programs that leaked memory |
| `a = array_push(a, x)`, where evaluating `x` assigns `a`, uses the old `a` | such programs; the result was wrong |
| `@memoize` and `memo_call` results; `@trace` in MIR logs every exit | programs with two memoized functions, or tail calls into one |
| Recursion beyond 10,000 calls gives `E8003` | programs that crashed |

No numerical result of a correct program changed.

## 2. Verification, on `9b27049`

- **Workspace suite** (debug): 12,977 passed, 0 failed, 125 ignored.
- **Fuzzer:** 20,000 new programs, 0 disagreements between the executors; 36,526 rewrites checked.
- **Scholium**, seeds 20261117, 1, 42 and 987654321: gradient sweep 141 of 141 at each. Tensor sweep 408 of 409 at each. The failure is the
  known argmax of an empty tensor (job 0006). This is the Phase 4 result, so there is no regression. All ledgers intact.
- **Z3:** 31 rewrite records pass, 3 known-bad rules refuted.
- **Outputs before and after:** 14 programs in both executors print the same, except two that print their own timings.
- **Planted mistakes:** steps 5, 6 and 7 planted 32 in all. All were caught.
- **Dependencies:** no external package added. `Cargo.lock` gains two lines, both CJC crates.

**Not run in this step:** the Lean proofs (Phase 5 changed none), Kani, and Scholium's stability probes and Julia oracle. CI has not run on
this branch.

## 3. Measurements

Windows 11, i7-11390H, release builds. No temperature reading without administrator rights.

### Whole programs, `cjcl run`, before and after Phase 5

9 to 30 interleaved rounds; medians of the paired ratios with quartiles. The old version against itself gave 0.93 to 1.14.

| Program | `--mir-opt`, new / old | default executor, new / old |
|---|---|---|
| chess demo | **0.43** (0.36-0.47) | 1.05 (0.87-1.10) |
| MLP benchmark | **0.48** (0.40-0.53) | **0.53** (0.44-0.55) |
| XOR network | **0.59** (0.55-0.69) | **0.66** (0.57-0.78) |
| PINN, heat equation | **0.69** (0.63-0.79) | 0.82 (0.80-0.89) |
| physics-informed ML | 0.78 (0.66-0.91) | 0.82 (0.70-0.93) |
| RNN latency benchmark | 0.79 (0.76-0.93) | **0.74** (0.68-0.83) |
| Ising ground state | 0.84 (0.75-1.08) | 0.84 (0.74-1.04) |
| reinforcement learning | 0.97 (0.83-1.15) | 0.99 (0.93-1.10) |
| transformer attention | 1.00 (0.92-1.14) | 0.99 (0.88-1.13) |
| RNN sequence | 1.03 (0.92-1.08) | 1.07 (0.97-1.25) |

Bold: the quartiles do not overlap those of the old version against itself. **Of ten real programs, four are faster beyond the noise with `--mir-opt` and three with
the default executor.** Three more in each column are probably faster, by about 20%; the rest show no change.

Small programs written for one change each:

| Program | `--mir-opt` | default executor |
|---|---|---|
| 4,000 array writes | 0.10 | 0.10 |
| float loop, 1,000,000 iterations | 0.12 | 0.98 |
| `fib(25)` | 0.24 | 1.09 (noise) |
| chain `a * b + c - d`, 64 elements | 0.44 | 0.50 |

### Against Rust and Julia

Same harness and machine as at the start of the phase, on another day. **The noise floor was 44.6%, against 17.9% then**, so only large differences
between the columns mean anything. CJC time / teacher time, 1 thread.

| Case | Rust, start | Rust, now | Julia, start | Julia, now |
|---|---|---|---|---|
| float loop, MIR | 317 | **19** | 301 | **17** |
| `fib(18)`, MIR | 537 | **42** | 208 | **18** |
| 4,000 array writes, MIR | 36,078 | **634** | 3,247 | **43** |
| 4,000 tensor writes, MIR | 2,310 | 1,241 | not run | not run |
| `dot`, 1e6 | 7.3 | **3.7** | 11.6 | **5.5** |
| `sum`, 1e6 | 3.3 | 3.7 | 13.4 | 16.5 |
| `exp`, 1e6 | 1.4 | 1.6 | 1.5 | 1.5 |
| `matmul`, 256 | 0.07 | 0.08 | 1.5 | 1.3 |
| chain, 1e6 elements, Rust API | 2.9 | 3.1 | 2.9 | 2.6 |
| float loop, default executor | 638 | 562 | not run | not run |

Exact memory counts, no noise: 4,000 array writes allocate 1.2 MB, was 1,153 MB; 4,000 tensor writes 2.5 MB, was 130 MB.

**What did not get better:**
- **`cjcl run` uses the AST executor by default, and register code does not reach it.** Loops and calls there are as slow as before.
- `sum`, `exp` and large `matmul`: no work was done on them. Their price is exactness, pinned bits and no FMA.
- Long chains on large tensors still make one pass for each operation; one fused pass would take 0.4 to 0.8 of the time at 1e6 elements.

## 4. `docs/CLAIMS.md` updates

C-77 to C-88 are new; C-04, C-16, C-19, C-21, C-22 and C-23 are updated. I read C-77 to C-88 again for this report and checked that each test file they
name ran in the suite. C-77, C-82, C-83 and C-85 record defects that are fixed. Two are qualified most: C-82 (a memoized function that returns a map
shares it) and C-88 (`exp` is proved within 1.0216 ulp, not below 1).

## 5. Journal entries

0059 measured again · 0060 writes in place · 0061 memoize keys · 0062 recursion limit · 0063 register code · 0064 planner · 0065 tensor
operations · 0066 small allocations · 0067 accuracy bounds. Each has an interview version. Decision records: ADR-0063 to 0066, and amendments to 0048 and
0060.

## 6. Learning gate

The linear-scan register allocator, prepared with a contract, tests and a brute-force checker. You asked for the answer, so **it was not passed
as a gate**. To revisit: why the interval that ends last is the one to spill, and why an interval must cover the whole loop when its value is used in
the next iteration.

## 7. Deviations from the plan

- **Fusion was not built.** Counting allocations showed that copies of shapes cost more than the extra passes on small tensors.
- **Reuse of named tensors, a tensor pool and tape checkpointing were not built.** Ten real programs need at most 1.5 MB at once.
- **Gappa and FPTaylor were not used:** not installed. A script and tests with exact references replace them.
- **Three repairs were not planned:** memoize, recursion and the planner. All were found on the way, and older than Phase 5.

## 8. Open risks and next step

**Decisions for you:**
1. Merge this branch into `master`. It is 10 commits ahead of it and 0 behind, before this report.
2. Should `cjcl run` use the MIR executor by default? That is where register code runs. It needs its own check first: two
   differences between the executors are known (below).
3. Scholium's PRs #2, #3 and #4 are still open.

**Follow-ups:**
- `t += 2` on a tensor is an error in the AST executor and works in MIR.
- A top-level `return g(1);` behaves differently in the two executors. **Both fixed 2026-12-24, journal 0068.**
- Ten gallery pictures have broken dashes in their titles and need to be generated again.
- Reading `s.x` copies the whole struct; `PagedKvCache.as_tensor` copies all tokens at each read.
- The heat predictor never reports heat, so the thermal-aware plan has nothing to act on.
- From Phase 4, unchanged: the cost of `egraph`, static types in MIR, shape rules in `cjcl check`, raw float decoders.

**Proposed next step:** Phase 6 (evolutionary core, with Scholium as the evaluator), after the two executor differences above are fixed. A
search that compares candidates needs executors that agree.
