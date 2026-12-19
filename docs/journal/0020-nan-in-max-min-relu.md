# 0020: `max`, `min` and `relu` let NaN through

- **Date:** 2026-12-19
- **Phase / step:** Phase 2, decision T3 of journal 0011
- **Claims:** C-40
- **Owner decision (2026-12-19):** "Commit, then T3"
- **Commit(s):** the commit that adds this file (on `824eb21`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,697 passed, 0 failed, 125 ignored (356 binaries; 5 new tests)

## The problem

`max` and `min` skipped NaN and `relu(NaN)` was 0, so a broken value could disappear. `[NaN, NaN].max()` gave minus
infinity. NumPy and Julia return NaN.

## What changed

One rule in `crates/cjc-runtime/src/extremum.rs`: NaN in gives NaN out. These now use it:

- `max(a, b)` and `min(a, b)`, `t.max()` and `t.min()`, `t.max_axis(k)` and `t.min_axis(k)`, `broadcast2("max" | "min", ...)`
- `relu` of a number and of a tensor, its AVX2 kernel, and `relu` in the gradient graph and its dense layers

The Rust functions `Tensor::max_axis` and `min_axis` also return an index. It points at the first NaN.

**Alternative rejected:** swap the operands of the AVX2 maximum. That lets NaN through, but `relu(-0.0)` becomes `-0.0`.

## Which results move

Only results with NaN in the input. Numbers, infinities and both zeros keep their bits.
The gradient of `relu` at NaN stays 0, as in JAX. The value of the loss now shows the NaN.

The 11 scripts in `bench/`, `demos/`, `examples/` and `jupyter/` that use these functions print the same as before, except for
timings. `jupyter/examples/pinn_burgers.cjcl` relies on the old rule: `min(loss, 100.0)` is there "to prevent NaN explosion".
Its loss never becomes NaN, so nothing changes today. If it did, the NaN would now reach the weights.

## Checks

- Five tests in `tests/nan_extremum.rs`. Four fail on the old code, the fifth pins results without NaN.
- NumPy, Julia and exact arithmetic, the exceptions for NaN removed from `oracles/fuzz.py`. Old code: 16 of 30,955
  operations differ. New code: 0 of 232,988 (seeds from 60,000,000 and 570,000,000), apart from T4.
- 12,000 programs with 1,680 schedules and 14,645 rewrites, and 19,901 gradient graphs: no disagreement.
- Scholium `sweep`: the same 138 of 141.

Evidence: `bench_results/phase2_t3/`.

## Limits

- The teachers do not cover `max(a, b)`, `min(a, b)`, `broadcast2` and `relu` in the gradient graph. Only the tests do.
- The speed was not measured.
- **Related functions still hid NaN, and were not part of this decision (fixed in journal 0022):** `clamp` (NaN becomes the lower bound),
  `argmax` and `argmin`, `cummax` and `cummin`, `window_max` and `window_min` (the result depends on where the NaN stands),
  and `Min` and `Max` in the older `DataFrame` aggregation (`eval_agg_expr`); the tidy verbs return NaN.
