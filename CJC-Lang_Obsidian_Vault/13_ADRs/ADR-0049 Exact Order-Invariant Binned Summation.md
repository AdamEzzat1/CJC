---
title: "ADR-0049: Exact Order-Invariant Binned Summation"
tags: [adr, determinism, runtime, accumulator, numerics, perf]
status: Accepted
date: 2026-12-03
---

# ADR-0049: Exact Order-Invariant Binned Summation

- **Status:** Accepted (2026-12-03)
- **Crates:** `cjc-runtime` (`src/accumulator.rs`)
- **Amends:** [[ADR-0005 Binned Accumulator]]. ADR-0005 promised order
  invariance; this ADR makes that promise true and records what it costs.
- **Related:** [[ADR-0002 Kahan Accumulator]] (the serial path, unchanged),
  [[ADR-0011 Parallel Matmul]] (relies on a commutative, associative merge),
  [[Determinism Contract]]
- **Origin:** Julia gap analysis, bug P5 / issue I-05 / "ADR-A"
  (`docs/julia_comparison/`)
- **Implementation:** commit 170f5ed on `claude/p0-accuracy-fixes` (PR #19)
- **Tests:** `tests/test_binned_order_invariance.rs`, oracle
  `tests/refs/binned_exact.py`

## Context

`BinnedAccumulatorF64` backs every determinism-critical reduction in the
runtime: `Tensor::sum`/`mean`, the `dot` builtin, sequential `matmul`, plus
linalg, stats, optimize, clustering and others (about 150 references in 18 other
files). Its header said it was "commutative + associative". The
determinism contract depends on that claim to promise the same result for
any element order, chunking or thread count.

The claim was false. The accumulator kept one f64 per exponent bin and
added with plain IEEE `bins[e] += v`. That addition rounds, so the result
depended on the order of the input. With `b = 1 + 2⁻⁵²`, `[1, b, b]`
summed to `3.0` and `[b, b, 1]` to `3.0000000000000004` (probe P5). The
2Sum merge and the paths where overflows cancel (`[MAX, MAX, −MAX]` gave
`Inf` or `NaN` depending on order) were order-dependent too. The rounding
error inside each bin also grew with n: for 10⁶ uniform values in [−1, 1)
the result was about 17 ulps away from the exact sum.

Executor parity could not catch this, because both executors call the same
runtime code with the same order of input.

## Options considered

1. **Exact fixed-point superaccumulator** (Kulisch; ExBLAS style). Every
   finite f64 is an integer multiple of 2⁻¹⁰⁷⁴, so the sum can be held
   exactly as one long integer, and integer addition is exactly commutative
   and associative.
2. **Per-bin TwoSum with an error carry.** Cheaper per add, but making it
   order-invariant needs extra levels of carries and a careful proof. Every
   step remains a rounding operation whose order-independence must be
   argued case by case.
3. **Sort, then sum.** O(n log n), allocates, and still rounds; the result
   depends on the sort key and tie-breaking rather than on the multiset.
4. **Keep the fast accumulator and weaken the contract.** Document
   "bit-identical for the same order of input only". That gives up the
   property the accumulator exists for, and with it deterministic parallel
   reductions.

## Decision

Option 1. `BinnedAccumulatorF64` keeps its public API (`new`, `add`,
`merge`, `finalize`, `binned_sum_f64`). It now holds:
- the exact sum as an integer in units of 2⁻¹⁰⁷⁴, stored in 68 `i64` limbs
  of radix 2³² with deferred carry propagation;
- counts of +Inf and −Inf, and a NaN flag.

Its operations:
- `add` converts the input to that fixed-point integer and adds it in.
- `merge` adds the two integers limb by limb.
- `finalize` rounds the exact sum to the nearest f64, ties to even. This is
  the only rounding step.

The result is therefore a function of the input multiset alone: the same
for every order, chunking, merge tree and thread count. It is also
*correctly rounded*, which the old accumulator was not.

Special values:
- NaN gives NaN.
- +Inf together with −Inf gives NaN.
- A single signed infinity wins.
- A sum that is exactly zero is `+0.0`.
- Overflow is decided on the exact sum, so `[MAX, MAX, −MAX]` gives `MAX`
  in any order.

**The fast, order-dependent accumulator is not kept as an option.** A
reduction that changes in the last bit when the data is reordered is the
kind of nondeterminism CJC-Lang exists to rule out. Kahan
([[ADR-0002 Kahan Accumulator]]) is still the serial path where
`dispatch_sum_f64` selects it.

`BinnedAccumulatorF32` is unchanged. Its bins are exact, and so
order-invariant, while a bin holds fewer than 2²⁹ values.

## Measured cost

**Method.**
- Interleaved A/B in one session: the same benchmark source compiled
  against `cjc-runtime` at 31058a8 (old accumulator) and at de00188 (new).
  Between those commits `accumulator.rs` is the only change to
  `accumulator.rs`, `tensor.rs` and `builtins.rs`.
- Release build, Windows 11, 8 logical cores, a normally loaded desktop.
- 5 old/new pairs per case. Each run reports the median of 9 timed batches.
- The table shows the median of the 5 paired ratios (new ÷ old), and the
  range of those ratios.
- Inputs: deterministic SplitMix64 values in [−1, 1).

| Case | Old | New | New ÷ old (median, range) |
|---|---:|---:|---|
| `binned_sum_f64`, n = 8 | 1.51 µs | 0.17 µs | **0.11×** (0.09–0.12) |
| `binned_sum_f64`, n = 1,000 | 4.2 µs | 7.9 µs | **1.70×** (1.70–2.13) |
| `binned_sum_f64`, n = 10⁶ | 2.92 ms | 9.10 ms | **3.06×** (2.61–3.41) |
| `Tensor::mean`, n = 10⁶ | 2.75 ms | 9.36 ms | **3.33×** (3.22–3.63) |
| `dot` builtin, n = 10⁶ | 11.1 ms | 17.5 ms | **1.65×** (1.48–1.81) |
| `matmul` 32×32 (sequential path) + `sum` | 161 µs | 176 µs | **1.10×** (0.43–1.40, noisy) |

**Memory and allocations.**
- The accumulator went from 40,984 bytes (`[f64; 2048]` bins and
  compensation, plus `[u32; 2048]` counts) to 568 bytes
  (`size_of::<BinnedAccumulatorF64>()`).
- Neither version allocates on the heap: both are fixed-size arrays, so the
  allocation count of every reduction is unchanged. The `dot` builtin's
  `products` vector exists in both versions.

**Reading the numbers.**
- Long reductions pay up to about 3.3× per element. Per-add work went from
  one f64 add to a 128-bit shift and three integer limb adds.
- Short reductions got about 9× *faster*, because `new()` no longer zeroes
  40 KiB. This is why sequential `matmul` (one accumulator per output
  element, with k ≤ 63) costs about the same as before.
- `dot` pays less than `sum`, because its multiply loop and allocation are
  unchanged.
- No test, CI job or wall-clock gate regressed. PR #19 passed all 18 checks
  on Linux, macOS and Windows.

## Consequences

**Positive.**
- The determinism contract's order-invariance claim holds by construction,
  not by testing a few orders. The proof is in the module docs of
  `accumulator.rs`.
- Sums are correctly rounded. They are more accurate than both the old
  accumulator and Julia's pairwise `sum`, which is neither correctly rounded
  nor order-invariant.
- Parallel and chunked reductions ([[ADR-0011 Parallel Matmul]], future
  sharded reductions) can merge partial accumulators in any tree shape and
  get bit-identical results.
- The state is 72× smaller, which makes the accumulator cheap to create, to
  keep per row or per output, and to keep on the stack.

**Negative.**
- Long sums are about 3× slower and long dot products about 1.65× slower.
  If this shows up in a profile, the remedy is to speed up the exact
  accumulator, not to bring back an inexact one. Candidates: batching the
  carry propagation further, or a dedicated loop for blocks of normal
  numbers with the same exponent.
- Results changed wherever the old accumulator was not correctly rounded.
  That is usually a few ulps, and cancelling-overflow inputs go from
  Inf/NaN to a finite value. Golden values that depended on the old
  rounding were re-locked in PR #19 with explanations in the commit
  messages.

## Verification

- **Oracle:** `fractions.Fraction` exact sums (`tests/refs/binned_exact.py`).
  An independent Python port by the reviewer matched on 3,000 random
  multisets.
- **Permutations and chunkings:** every permutation and chunking tested
  gives one bit pattern, including the Ogita–Rump–Oishi ill-conditioned
  sequences and cancelling overflows.
- **Probe P5:** prints `true`; both orders give `3.0000000000000004`.
- **Mutation check:** reverting the accumulator fails 10 of 10 new tests.
- **Cross-platform:** both executors agree on the probes, and three-OS CI
  passed on PR #19.

## Amendment 2026-12-14: kept as CJC's accumulator; streaming `dot`

**Decision (Adam, 2026-12-14).** CJC keeps this accumulator. Scholium's `ExactAccumulator`
(one `i128` per bin) serves only as the oracle and will not replace it. Swapping designs
would change code without fixing a bug: this accumulator is already exact and
order-invariant, and it passes Scholium's checks.

**Change (DAPP Phase 1 step 1, `docs/journal/0001-binned-dot-no-alloc.md`).**
- `add_slice` now keeps `total_count` and `pending` in locals.
- Signed limb adds are branchless: `(d ^ m) - m`.
- New `binned_dot_f64(a, b)` streams the rounded products into the accumulator.
- The `dot` builtin and the private `dot`/`norm_l2` helpers in `optimize.rs` and
  `sparse_solvers.rs` now use it.

None of this changes the contract. The same rounded products reach the same exact integer
state, and `finalize()` reads only that state.

**Measured cost (update to the table above).** Interleaved A/B, 9 rounds, `560452b` against
the working tree, release build, Windows 11. Ratio is new ÷ old.

| Case | New ÷ old (median, range) | Bits |
|---|---|---|
| exact `sum`, n = 10⁶ | **0.67×** (0.63–0.72) | equal |
| exact `sum`, n = 1,000 | **0.70×** (0.64–0.71) | equal |
| `dot` builtin path, n = 10⁶ | **0.70×** (0.62–0.72) | equal |
| `dot` builtin path, n = 1,000 | 1.00× (0.74–1.14), no change | equal |

This recovers about a third of the 3.06× long-sum cost recorded above. That is an estimate
from multiplying two separate measurements, not a direct comparison with the pre-ADR code.
`dot` now makes one fewer allocation, because the products vector is gone. The two input
copies remain (Scholium patch 0003).

**Not decided here.** An exact `dot` with unrounded products (two-product) would change the
output bits and needs FMA or Dekker splitting. It is a contract change, left for Adam.

## `mean` of an array, and the counters (2026-12-30)

- The builtin `mean` of an array used compensated summation. It uses `binned_sum_f64` now, then
  divides once, as `Tensor.mean` does. **Owner decision (2026-12-30):** use the exact sum. This
  changes the last digits of some results (journal 0107).
- The counters of infinities, of values and of values per f32 bin stop at their maximum. Before,
  they went back to zero, and 2^32 infinities gave a finite sum. The limbs have room for the sum
  of any 2^100 values.
- Tests: `tests/test_exact_mean.rs`, against Python's `math.fsum`.
