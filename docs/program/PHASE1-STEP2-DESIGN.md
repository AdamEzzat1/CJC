# Phase 1 step 2: fixed reduction structure (design note)

- **Date:** 2026-12-14
- **Branch:** `claude/dapp-phase1-determinism` (after `d6cea15`)
- **Program text:** "Fixed reduction structure: fixed-size chunks combined in a fixed tree,
  independent of thread count. Fix matmul batch invariance (Scholium job 0004)."
  **Correction:** matmul batch invariance is Scholium **job 0005**. Job 0004 was the binned
  accumulator, which ADR-0049 fixed (`docs/DETERMINISM-HAZARDS.md`). The code wins.
- **Findings:** A-05 (extends job 0005); milestone M3 in part. A-06, A-07 and A-10 belong to
  later steps (see Scope).
- **Learning gate:** Adam writes the fixed-tree combine (`fixed_tree_reduce`).

## The problem, from the code

`Tensor::matmul` (`crates/cjc-runtime/src/tensor.rs:920-958`) picks one of four ways to sum
an entry `C[i,j] = Σ_p A[i,p]·B[p,j]`. The choice depends on **all three** dimensions, and
on a build feature:

| Condition | Path | Sum over p |
| --- | --- | --- |
| m, n, k all < 64 | `matmul_sequential` | Kahan |
| any dimension ≥ 64 (and below the parallel thresholds) | `matmul_tiled` (`tensor_tiled.rs:49`) | plain, left to right from 0.0 |
| `parallel` feature, any dimension ≥ 256, not (m ≥ 512 and n ≥ 512) | `matmul_parallel_mode_a`, row-parallel | Kahan |
| `parallel` feature, m ≥ 512 and n ≥ 512 | banded tiled | plain |

So row i of C changes bits as m (the batch) grows past 64, 256 or 512. It also changes
between a default build and a `--no-default-features` build. Thread count does **not**
change the bits today, because each entry is computed whole by one thread (audit A-10). But
that holds only because nothing splits an entry's reduction, and nothing enforces it.

## Design

**Contract D-1.** The value of `C[i,j]` depends only on row i of A, column j of B and k.
It never depends on m, n, the thread count, thermal state or build features.

**Reduction structure D-2.** Each entry's reduction over p works the same way:
1. Split `0..k` into consecutive chunks of `K_CHUNK = 64` products (the last may be
   shorter).
2. Sum each chunk with plain f64 adds, left to right, starting from 0.0. This is what the
   tiled AXPY kernel already does per tile.
3. Combine the chunk partials with `fixed_tree_reduce`. The tree's shape depends only on
   the number of chunks, `ceil(k / 64)`.

Why this is enough:
- Steps 1 and 3 depend only on k. Step 2 is serial inside one chunk.
- Any parallel or tiled execution only decides *who* computes which chunk or subtree, and
  *when*. Those are exactly the freedoms step 3 of the program gives the thermal layer.

**`fixed_tree_reduce` D-3** (new module `crates/cjc-runtime/src/fixed_tree.rs`). Generic over
the combine, so it also serves non-associative combines: f64 `+`, Kahan pairs, later
`var`/`std` partials. The tree must be a pure function of the leaf count. Phase 1 step 7's
Lean theorem proves the model of this function.

**Matmul D-4.** One path, structured as D-2. Small, tiled and parallel versions may stay as
*execution strategies*, but they must all compute D-2's tree. Tiling over k must use
`K_CHUNK`-aligned tiles, and partials are combined across k-tiles by the tree, not
accumulated straight into C.

## Decisions for Adam

**Decided 2026-12-14 (Adam):** **plain** sums inside each chunk, and the **power-of-two
split** for the tree. Reasons: the large-matmul error bound improves about 60× while the
tiled speed is kept; the tree is prefix-stable and a binary-counter stack can stream it, so
online `sum`/`var` can reuse it later. Accepted cost: small all-under-64 matrices lose their
Kahan bits, and their golden values will be re-locked with an explanation.

The options as they were laid out:

1. **Tree shape** (inside the TODO). Midpoint split, or split at the largest power of two
   below n? The trade-offs are in the module's doc comment.
2. **The sum inside a chunk: plain or Kahan?**
   - *Plain* (recommended). It is what the tiled path already does, and it vectorizes across
     j without changing any entry's order. The error bound is about (64 + ⌈log₂(k/64)⌉)·u·Σ|terms|,
     against k·u for today's tiled path.
   - *Kahan*. Matrices with k ≤ 64 keep today's small-path bits, but large matmuls slow down
     by up to about 4×.

   Either way some golden values change: small matrices (Kahan today) under *plain*, or the
   tiled range (plain today) under both. Tests that pin bits will be re-locked with an
   explanation, as was done for PR #19.

## Scope

- **In:** the `fixed_tree` module and its tests; matmul rebuilt on D-2; a batch-invariance
  test for m ∈ {1, 8, 63, 64, 65, 256, 1000} (milestone M3's list), run with and without
  `parallel` and at several thread counts; journal 0002.
- **Also in (added during implementation, 2026-12-15):** `Tensor::bmm` for every rank ≥ 3
  (it has no broadcast path; each batch slice now calls `matmul_fixed_tree`) and the three fused kernels in `accumulator.rs`
  (`fused_matmul_matmul_kernel`, `fused_matmul_norm_kernel`, `fused_matmul_dot_kernel`, which
  now use `fixed_tree::tree_dot_strided`). Reason: both promise bit identity with
  `Tensor::matmul` ("fused == unfused", "bmm == matmul per batch"). Leaving them on Kahan would
  have broken that promise for every shape instead of only for shapes ≥ 64. The fused
  property tests' hand-written Kahan references (copies of the deleted `matmul_sequential`)
  now call `Tensor::matmul` directly.
- **Out (later steps):** `kernel_bridge::matmul_raw` (still Kahan; A-06,
  dispatch-dependent accumulator); `var`/`std` (A-07); the thermal API boundary (step 3,
  A-10); the Lean proof (step 7).

## Verification plan

- **Unit:** tree shape is a pure function of n; in-order leaves; each leaf used exactly
  once; depth ⌈log₂ n⌉.
- **Property:** matmul row i is bit-identical for every m in the list; identical across 1,
  2 and 8 threads; identical with `--no-default-features`.
- **Parity:** both executors give the same `matmul` result through `.cjcl`.
- **Oracle:** error against an exact (`Fraction`) dot per entry stays within the D-2 bound.
- **A/B:** old vs new at n = 32, 64, 128, 256, 512, reporting the cost of the tree combine.
