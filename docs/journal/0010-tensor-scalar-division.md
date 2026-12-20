# 0010: Dividing a tensor by a scalar, and `mean_axis`, round once

- **Date:** 2026-12-19
- **Phase / step:** Phase 2, found by step 2 (journal 0009); decision Q6 of `docs/program/PHASE2-DESIGN.md`
- **Claims:** C-39
- **Owner decision (2026-12-19):** "Commit, then fix now", ahead of step 3's teachers; then
  "Also fix mean_axis"
- **Commit(s):** the commit that adds this file (on `8404847`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,657 passed, 0 failed

## The problem

`t / s` was computed as `t * (1/s)` in every executor: one rounding for `1/s` and one for the product.
IEEE-754 division rounds once, and so do CJC's own scalar `/`, tensor / tensor and scalar / tensor.

| Expression | Before | Now |
|---|---|---|
| `[5.0] / 3.0` | 1.6666666666666665 | 1.6666666666666667 |
| `[49.0] / 49` | 0.9999999999999999 | 1.0 |
| `[0.0] / 1e-310` | NaN | 0.0 |
| `[1e-310] / 1e-310` | infinity | 1.0 |

The last two are not rounding: `1/s` overflows when `s` is below about 5.6e-309.

## What changed

- `BinOp::Div` for Tensor / Float and Tensor / Int: three places in `crates/cjc-eval/src/lib.rs`, two in
  `crates/cjc-mir-exec/src/lib.rs`, now `t.map(|x| x / s)`.
- Regression test `dividing_a_tensor_by_a_scalar_rounds_once` in `tests/tensor_op_parity.rs`.
- The fuzzer's tier C has no known gaps left, so every run checks this operation.

**`mean_axis`** (method form) had the same pattern, `sum * (1/n)`, in both executors, and now divides. The
builtin `tensor_mean_axis` already divided. Before the fix, tier C got a rule `mean_axis = sum_axis / n`
and found the bug in 3,000 programs (first at seed 505, `mean_axis/before_fix.txt`). Regression test:
`mean_axis_rounds_once`.

## Alternatives rejected

- *Keep the reciprocal and document it:* faster, but `t / s` differs from `t.get(i) / s`, and tiny
  divisors give NaN.

## Results

- **Values that moved:** none. No golden, hash or expected value in the suite changed, and no existing test was edited.
- Workspace suite: 12,657 passed, 0 failed, 125 ignored (347 binaries; 2 new tests).
- Campaign (seeds from 40,000,000 and 41,000,000), no known gap skipped: 40,000 programs with 76,327 rewrites and
  150 large programs under 1,050 schedules, no disagreement. After the `mean_axis` fix:
  30,000 programs (seeds from 50,000,000) with 56,850 rewrites, no disagreement. Output: `bench_results/phase2_div/`.
- **Speed of `t / s`** (`mean_axis` was not timed), against `8404847`, 31 interleaved rounds, release with LTO, i7-11390H, `--mir-opt`, loops that
  divide by a new scalar on each pass:

  | Tensor | new / old time (median) | range |
  |---|---|---|
  | 16 elements | 0.98 | 0.75 to 1.20 |
  | 4,096 elements | **1.27** | 0.91 to 1.90 |
  | 100,000 elements | 1.03 | 0.67 to 1.38 |
  | control: `t * s`, 4,096 elements | 1.01 | 0.74 to 1.39 |

  Only the middle size is clearly slower: a division costs more than a multiplication, and there the
  arithmetic is not hidden by interpreter or memory cost. An earlier 9-round run gave 0.90, 1.23, 1.14
  and 1.07. A program that wants the old speed can write `t * (1.0 / s)`.

## Sharp edge

Code that stored results of `t / s`, such as a hash of trained weights, can see a change in the last bit.
