# Phase 1, step 1: design note (exact accumulation)

2026-12-14 · branch `claude/dapp-phase1-determinism` (from Phase 0 commit `560452b`).

## Decision (Adam, 2026-12-14)

**Keep CJC's accumulator.** `BinnedAccumulatorF64` (ADR-0049: Kulisch-style, 68 `i64`
limbs, exact, order-invariant) stays the one exact accumulator. Scholium's `ExactAccumulator`
(one `i128` per bin) is **not** ported. Scholium is used as the oracle: its order-invariance
sweep and job 0004 counterexample must keep passing. The program text for step 1 ("port
Scholium's accumulator, retire the non-order-invariant one") predates ADR-0049; this decision
is recorded as an amendment to ADR-0049 (vault), not a new design.

So step 1 becomes: **make every f64 reduction route through the exact accumulator without
extra allocation, and change no output bits.**

## 1. Analysis (what is affected)

| layer | change |
| --- | --- |
| lexer / parser / AST / HIR / MIR | none |
| `cjc-runtime/src/accumulator.rs` | new `binned_dot_f64`; `add_slice` codegen (G-1, G-2) |
| `cjc-runtime/src/builtins.rs:1194-1197` | `dot` builtin uses `binned_dot_f64` (shared by both executors, so parity is automatic) |
| `cjc-runtime/src/optimize.rs:306`, `sparse_solvers.rs:30`, `optimize.rs:300` (`norm_l2`) | private `dot`/`norm` helpers use `binned_dot_f64` (same products, same sum) |
| `BinnedAccumulatorF32` | no caller outside `accumulator.rs` (grep, 2026-12-14). Not exact (hazard list). Proposal: mark `#[deprecated]` with a note pointing at the F64 one; no removal in this phase (backward compatibility) |

## 2. Design

```rust
/// Exact dot product: Σ a[i]·b[i] with each product rounded once (as `x * y`), the sum
/// accumulated exactly and rounded once. Bit-identical to
/// `binned_sum_f64(&a.iter().zip(b).map(|(x, y)| x * y).collect::<Vec<_>>())`,
/// with no allocation.
pub fn binned_dot_f64(a: &[f64], b: &[f64]) -> f64;
```

Why the bits cannot change: the old code computes the same rounded products in the same
order and feeds them to the same exact accumulator; `finalize()` depends only on the exact
integer state, which is the same multiset sum. (Order would not matter even if it changed.)

**Not** in scope: an exact dot with *unrounded* products (two-product / `fma`-based
error-free transform). That would change bits, needs FMA or Dekker splitting, and is a
separate decision for Adam (better accuracy vs the current contract).

`add_slice` codegen, both integer-only, so exactness is unaffected:
- G-1: keep `pending` in a local, add `values.len()` to `total_count` once.
- G-2: branchless sign (`d ^ m) - m` with `m = -(sign as i64)`) instead of `if`/`else`.

The builtin still calls `a.to_vec()` / `b.to_vec()` (it handles strided views). Removing those
two copies needs a borrow-a-contiguous-slice API on `Tensor`; proposed as a follow-up so this
step does not touch the tensor/view layer (Scholium patch 0003 is open there).

## 3. Tests (in `tests/`)

| category | test |
| --- | --- |
| unit | `binned_dot_f64` == old formula, bit for bit, on SplitMix64 inputs of length 0, 1, 7, 1e3, 1e5, with ±0, subnormals, ±Inf, NaN, huge/tiny mixes |
| integration | `dot` builtin result unchanged on every `oracles/cases/dot-*` case |
| compile-fail | none (no syntax change) |
| determinism | same seed twice → same bits; permuted inputs → same bits |
| parity | `dot` through `cjc-eval` and `cjc-mir-exec` gives identical bits |
| property | (bolero) old formula vs new on arbitrary `f64` pairs, `to_bits` equality |
| allocation | counting allocator: `binned_dot_f64` allocates 0 bytes |

Gates: full `cargo test --workspace`, Scholium `sweep` + `tensor-sweep` + `ledger verify`
before/after (must be equal), oracle rerun, and a cjc-ab-bench A/B with allocation counts
(wall-clock alone cannot show < 1.5× here: C-26).

## 4. Learning gate for Phase 1

The program reserves the **fixed-tree combine** (step 2) for Adam to write. Step 1 has no
reserved piece; the choice above about unrounded products is his.
