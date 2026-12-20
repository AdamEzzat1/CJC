# 0021: `var` and `std` do not overflow needlessly

- **Date:** 2026-12-19
- **Phase / step:** Phase 2, decision T4 of journal 0011
- **Claims:** C-40
- **Owner decision (2026-12-19):** "Commit, then T4"
- **Commit(s):** the commit that adds this file (on `55238b5`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,700 passed, 0 failed, 125 ignored (357 binaries; 3 new tests)

## The problem

Both square the deviations, and the square of anything above about 1e154 leaves the range of f64. So the standard deviation
of `[1e200, -1e200]` was infinity instead of 1e200. Equal values near 1e300 could also give infinity instead of 0,
because the mean was off by one rounding.

## What changed

One rule in `crates/cjc-runtime/src/spread.rs`: compute as before. Only if finite data gives a result that is not finite,
subtract the first element, scale by 2^-600, compute again and scale back. Used by

- `t.var()` and `t.std()` in both executors
- `variance`, `sample_variance`, `sd`, `sample_sd`, `se`, and `pop_variance` and `pop_sd` in Rust
- `tensor_var_axis` and `tensor_std_axis`, which now call `pop_variance` and `pop_sd` instead of repeating the formula

**Alternative rejected:** always scale, by the largest value. It rounds every element, so ordinary results would change.

## Which results move

Only results that were infinite or NaN although all inputs were finite. A variance that really exceeds f64 is still
infinity. Infinity or NaN in the input gives what it gave before.

Measured on 115,851 operations computed before and after: 230 changed, 228 `std` and 2 `var`. Those are exactly
the cases the teachers had flagged, and all were infinite before.

## Checks

- Three tests in `tests/spread_overflow.rs`. The one for the finite results fails on the old code. The other two pass on
  both: true overflow and bad input, and the old formula against the new code, to the bit, on 200 random tables.
- Exact arithmetic, with NumPy and Julia beside it, and the exception for overflow removed from `oracles/fuzz.py`:
  0 findings in 233,347 operations (seeds from 60,000,000 and 600,000,000). The list of exceptions is now empty.
- 12,000 programs with 1,680 schedules and 14,679 rewrites: no disagreement.
- Scholium `sweep`: the same 138 of 141.

Evidence: `bench_results/phase2_t4/`.

## Limits

- **The same problem at the small end remains:** the squares of deviations below about 1e-162 become 0, so `std` of
  `[1e-170, 3e-170]` is 0 instead of 1e-170. Fixing it would change finite results.
- Sums and means still overflow when the sum exceeds 1.8e308.
- The data-frame verbs have their own formulas (`var` and `sd` in `summarise`, rolling and streaming) and still overflow.
- `crates/cjc-data/src/tidy_dispatch.rs` holds a second `sd` and `variance`. Scripts never reach them, because both
  executors ask the runtime first.
- The speed was not measured. Ordinary data pays for one check of the result.
