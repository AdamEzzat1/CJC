# Phase 5 step 7 design: accuracy bounds for matmul, dot, sum and exp

- **Status:** APPROVED 2026-12-24 with the recommended answers: Q1 (a), Q2 (a).
- **Parent:** `docs/program/PHASE5-DESIGN.md`, step 7. Method approved there (Q4 (a)): bounds by hand, tested on hard inputs.
- **Trials:** `bench_results/phase5_step7/`
- **Free numbers:** journal 0067, claim C-88, ADR-0067

## 1. Notation

u = 2^-53, the largest relative error of one rounding. After m roundings in a row the error is at most g(m) = m u / (1 - m u). An *ulp* is the
gap between two neighbouring f64 values. Below the normal range a product can also lose up to 2^-1075.

## 2. What can be stated

| Function | Bound | Why |
|---|---|---|
| `matmul`, one entry of inner length k | g(m) * sum of abs(a*b) + k * 2^-1075 * (1 + g(m)), with **m = min(k, 64) + ceil(log2(ceil(k / 64)))** | one rounding for the product, at most 63 inside a chunk (the first add is exact), then the depth of the fixed tree (`fixed_tree.rs`) |
| `sum` | correctly rounded: at most 0.5 ulp | the accumulator is exact and rounds once (ADR-0049) |
| `dot` | 0.5 ulp of the sum of rounded products; against the true value also u * sum of abs(a*b) + k * 2^-1075 | each product is rounded, the sum is exact (C-16) |
| `exp` | about 1.17 ulp with a first, simple analysis | rounding of each line of `dmath::exp`, over 600 slices of the reduced range |

These hold when no intermediate value overflows.

## 3. What the trials show

- **`matmul`:** m is 70 for k = 4,096, where a plain loop has 4,096. The tree was chosen for determinism and makes the bound 58 times smaller. On nine lengths
  up to 20,000 the largest error was 0.71 of the bound (k = 2), and 0.0057 of it at k = 20,000.
- **`exp`: the documentation says "< 1 ulp" and no proof says so.** The analysis points at a reduced argument near -0.346 as the worst. A
  search there found **0.895 ulp** at x = 547.9412383102643; the largest on record was 0.83 (ADR-0046), from random tests. So "< 1 ulp" may well be true, and we
  do not know it.

## 4. What I would build

1. **`docs/spec/ACCURACY-BOUNDS.md`:** the four bounds with their derivations, conditions, and beside each the largest error measured here and by Scholium.
2. **`exp`, a careful analysis by script** (`oracles/exp_bound.py`): interval arithmetic over all slices, both signs, with and without scaling, tiny
   arguments and subnormal results. The simple one counts the error of the reduced argument twice, so I expect to get lower than 1.17. Whether it gets below 1
   is open, and the document will state what comes out.
3. **Tests that bounds hold** (`tests/accuracy_bounds.rs`): exact references from Python fractions; lengths around 64 and around powers of two; cancellation, mixed
   sizes, subnormal products. For `exp`, the worst inputs found.
4. **Wrong wording corrected** in `dmath.rs` (comments) and C-04; C-16 and C-19 get the bound.

**Results do not change:** no kernel is touched.

## 5. Checks

- The formula for m against a count of roundings on the real tree, for every k up to 5,000.
- Planted mistakes: a plain loop in place of the tree, a wrong constant in `exp`, a rounded accumulator. The tests must fail.
- The `exp` script against 10^6 points: no measured error above its bound, slice by slice.
- The full suite.

## 6. Questions for the owner

- **Q1, `exp`.** (a) Keep the function; publish the proved bound and the largest error found. (b) Replace it with a more accurate one. This changes result bits of
  every program that uses `exp`, and the goldens. *Recommended: (a).*
- **Q2, how formal.** (a) Derivations in the document, a script for `exp`, tests. (b) Also prove the `matmul` bound in Lean, beside the proofs in
  `proofs/lean`. Lean would need a model of rounding first, which is a project of its own. *Recommended: (a).*

## 7. Your part, if you want it

The function behind the `matmul` bound, about five lines: given k, how many roundings can one product pass through?
