# CJC trap catalog

Adapted from the jestyr-audit design-trap and implementation-bug catalogs to a language with
two interpreters and no backend. Each entry: what to look for, where it lives in CJC, and
the Phase 0 status, so you start from the known state rather than from zero. Re-check the
status: it was written against master `ebe9cf7` (findings A-NN are in
`docs/audit/PHASE0-AUDIT.md`, hazards H-N in `docs/DETERMINISM-HAZARDS.md`).

## 1. Front-end values (above the executor split: parity cannot see these)
- **Literal values.** Every documented literal form (`docs/SYNTAX.md` §literals) must produce
  its value or a diagnostic. Look for `unwrap_or(0)`-style fallbacks in
  `crates/cjc-lexer/src/lib.rs` (`int_value`, `float_value`) and in the parser.
  *Phase 0:* A-01, suffixed and malformed literals evaluate to 0.
- **Constant folding vs runtime.** `crates/cjc-mir/src/optimize.rs` (`fold_float_binop`,
  int folding) must agree bit for bit with both executors on overflow, shifts, `%` on
  negatives, NaN, ±0, ±inf and division by zero. *Phase 0:* 19 edge expressions agree
  (`docs/audit/repros/fold_vs_runtime.cjcl`); re-probe any new fold rule.
- **Float rewrites.** `x+0 → x` is wrong for `-0.0`; `x*0 → 0` is wrong for NaN/inf; `x-x → 0`
  is wrong for NaN/inf; reassociation is always forbidden. Check `strength_reduce` and
  `ssa_optimize` for new rules.

## 2. Shared runtime (below the split: parity cannot see these either)
- **NaN and ±0 ordering.** `partial_cmp(..).unwrap_or(Equal)` is not a total order: sorts
  return unsorted output, and since Rust 1.81 they may panic. `partial_cmp(..).unwrap()`
  panics. `fold(NEG_INFINITY, f64::max)` drops NaN. *Phase 0:* A-02 (`sort`), A-03 (`argmax`),
  about 33 sites listed in H-5.
- **Hidden copies and rounding.** Builtins that `to_vec()` their inputs, or round
  intermediates before an exact accumulator (A-15: `dot`).
- **Units.** String length in bytes vs code points (A-04); angle units; index base.

## 3. Reductions (D2)
- Which accumulator does each reduction use? There are three kinds:
  - `BinnedAccumulatorF64`: exact and order-invariant (`crates/cjc-runtime/src/accumulator.rs`).
  - `KahanAccumulatorF64`: fixed order.
  - Naive `+=` or `.sum()`: fixed order.
- A reduction whose *path* changes with size, thread count, build feature or dispatch mode
  changes its bits:
  - A-05: matmul paths at 64/256/512.
  - A-06: dispatch modes.
  - A-07: `var`/`std`.
- A parallel split must never put a float combine across threads, unless the combine tree
  is fixed independently of the thread count.
- `BinnedAccumulatorF32` is not exact (H-4 residual).

## 4. Threads, throttling, thermal (D2)
- `crates/cjc-runtime/src/runtime_policy.rs` sets the thread count from `ThermalMode` and a
  wall-clock throttle. It may change *who runs which chunk and when*. It must never change
  chunk boundaries that feed a combine, nor the combine order.
- `crates/cjc-cana/src/thermal_cost_model.rs`: thermal pressure may only choose among
  float-exact passes. Check that every pass in `THERMALLY_AGGRESSIVE_PASSES` is float-exact.

## 5. Portability (D3)
None of these is lint-enforced yet (A-11):
- Platform libm (`.sin()`, `.exp()`, `.powf()` …) instead of `cjc_repro::dmath`, including in
  test-harness code that feeds canaries.
- FMA (`mul_add`, `fmadd`, `target-feature=+fma`).
- `DefaultHasher` output that is persisted or compared to goldens.

## 6. Integer semantics (S2 until decided)
- Overflow is an error (E8006, C-141), also for `i64::MIN / -1`; `i64::MIN % -1` is 0. So whole-number
  `+ - *` can fail: a pass must not drop, hoist or fold it without `int_arith_may_fail`.
- Shift count mod 64, truncating `/` and `%` (A-08). These are consistent everywhere.
- Flag any change that breaks consistency between eval, MIR and the folder.
- Flag any build-profile-dependent arithmetic: plain `+` in Rust panics in debug.

## 7. Autodiff (hand to Scholium)
Run the Scholium checks; don't decide these by reading:
- duplicated derivative formulas (job 0003);
- output-based derivatives that cancel in the tails (job 0001);
- finite-difference second order (job 0002);
- view-unaware reductions (patch 0003);
- batch invariance (job 0005).

## 8. Verification gaps to name explicitly
- A test that checks the token *kind* but not the *value*, or `is_ok()` but not the number.
- A "byte-identity" CI job that compares two runs on one OS but claims cross-OS identity
  (A-12).
- A claim in docs or ADRs with no running check: record it in `docs/CLAIMS.md` as UNTESTED.
