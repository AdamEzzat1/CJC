# Accuracy bounds: `matmul`, `dot`, `sum`, `exp`

What the results of four kernels are guaranteed to be, and why. Every bound is tested against exact references
(`tests/accuracy_bounds.rs`). The derivations are by hand, or by script for `exp`. Since 2026-12-31 Lean has checked those of `matmul` and
`dot`, for a model of the kernels (`lib/blas/certs/bounds.lean`, journal 0112).

## Notation and conditions

- **u** = 2^-53. A result of `+ - * /` in the normal range is the exact one times (1 + d), with abs(d) <= u.
- **g(m)** = m u / (1 - m u) bounds the product of m such factors, minus 1 (Higham, *Accuracy and Stability of Numerical Algorithms*, section 3.1).
- **ulp**: the gap between neighbouring doubles at the exact value.
- **S** = the sum of abs(a[i] * b[i]).
- An addition is exact when its result is below the normal range. A product there is off by at most 2^-1075.
- The bounds hold when no input, product or partial sum overflows or is NaN.

## Summary

| Function | Bound on the error | Largest found here | Measured by Scholium |
|---|---|---|---|
| `matmul`, an entry of inner length k | g(m) S + k 2^-1075 (1 + g(m)), **m = min(k, 64) + ceil(log2(ceil(k / 64)))** | 0.98 of the bound (k = 65) | 28.9% of the plain-loop bound g(k) S at k = 5; 4.3% at 64; 0.1% at 1,000 |
| `sum` | correctly rounded: 0.5 ulp | equal bits on 80 inputs | 0 ulp from the correctly rounded sum, on 3 inputs of up to 10^6 values |
| `dot` | 0.5 ulp of the result + u S + k 2^-1075 | equal bits to the rounded sum of rounded products, 80 inputs | not measured |
| `exp` | **1.0216 ulp** | 0.895 ulp | 0 on its grid, in whole ulps |

Scholium's figures are from `reports/latest/tensor-sweep.json` and `reports/latest/stability/exp.fwd.json` in its repository, for CJC-Lang revision
`ebc0cfe`. Its bound for `matmul` is the one for a plain loop, so from k = 65 the bound here is the stricter one.

## `matmul`

`crates/cjc-runtime/src/fixed_tree.rs` computes each entry as a sum of k products in a fixed order. Follow one product:

1. It is rounded: 1.
2. In its chunk of at most 64 products the sum starts from 0. Adding the first product to 0 is exact, so the first product meets
   (chunk length - 1) roundings, and every other one fewer.
3. The c = ceil(k / 64) chunk sums are combined in a tree that splits at a power of two. Its depth is ceil(log2 c): 1 rounding per level.

So no product meets more than m = min(k, 64) + ceil(log2 c) roundings. Each carries a factor within 1 +- g(m), and the errors add up to at
most g(m) S.

| k | 64 | 1,000 | 4,096 | 1,000,000 |
|---|---|---|---|---|
| m here | 64 | 68 | 70 | 78 |
| m of a plain loop | 64 | 1,000 | 4,096 | 1,000,000 |

The vector kernels, tiles and threads give the same bits (ADR-0059), so the bound covers them too. It is nearly reached: 1 followed by 64 values of
2^-53 loses 63 of them in the first chunk, 0.98 of the bound at k = 65. A plain loop on that input at k = 4,096 exceeds this bound more than 50 times.

A small error compared with S is not a small error compared with the result: when large products cancel, S is much larger than the entry.

## `sum` and `dot`

`BinnedAccumulatorF64` holds the exact sum as an integer of 2,176 bits and rounds once at the end (ADR-0049). So `sum` is the double nearest to
the exact sum, whatever the order.

`dot` rounds each product before adding: product i is off by at most u abs(a[i] b[i]) + 2^-1075. The sum of these rounded products is exact until the one rounding
at the end. `dot` is therefore not correctly rounded in general.

## `exp`

`dmath::exp` is fdlibm's algorithm. `python oracles/exp_bound.py` proves the bound from the constants in the source file:

- x = k ln2 + r, with abs(r) <= ln2 / 2 + 2^-29. The script checks the branch thresholds for this, and that `hi` is exact.
- The range of r is cut into 1,000 slices. On each, every rounding counts as half an ulp of the largest value it can have there.
- The rational function against e^r: with exact polynomials and a Taylor remainder.
- The error of the reduced argument is counted once. It cancels in part, because e^r - 1 - r changes slowly.

| Case | Bound, ulp |
|---|---|
| abs(x) <= 2^-28 | 0.5625 |
| abs(x) up to about ln2 / 2 | 0.9171 |
| other x, normal result | 1.0216 |
| other x, subnormal result | 1.0109 |

**"Below 1 ulp" is not proved.** It is, except for r between -0.3466 and -0.3438, 0.4% of the range. There the bound reaches 1.0216 while the
largest error found is 0.895, at x = 547.9412383102643. The search looked where the analysis is worst; random tests had found 0.83 (ADR-0046).

The script reads the constants from `dmath.rs`, not the formula. If the formula changes, the analysis has to change too; the golden hash in
`dmath.rs` fails when any result bit does.

Overflow gives infinity above 709.782712893384, and 0 below -745.1332191019411.

## Not covered

`exp` of an x that is itself rounded: an error e in x changes the result by a factor of about 1 + e. The other functions of `dmath` have measured
errors only.
