---
title: "ADR-0059: Fixed-Tree Matmul Reduction"
tags: [adr, determinism, runtime, numerics, perf]
status: Accepted
date: 2026-12-15
---

# ADR-0059: Fixed-Tree Matmul Reduction

- **Status:** Accepted (2026-12-15); shape decided by Adam 2026-12-14
- **Crates:** `cjc-runtime` (`src/fixed_tree.rs`: `fixed_tree_reduce`, `tree_dot_strided`,
  `matmul_fixed_tree`; `src/tensor.rs`: `Tensor::matmul`, `Tensor::bmm`;
  `src/accumulator.rs`: `fused_matmul_matmul_kernel`, `fused_matmul_norm_kernel`,
  `fused_matmul_dot_kernel`)
- **Supersedes:** the path selection of [[ADR-0011 Parallel Matmul]] (size- and
  feature-dependent Kahan / tiled / row-parallel / banded paths)
- **Plan:** `docs/program/DAPP-PROGRAM-v2.md` Phase 1 step 2; design note
  `docs/program/PHASE1-STEP2-DESIGN.md`; journal `docs/journal/0002-fixed-tree-matmul.md`
- **Related:** [[ADR-0049 Exact Order-Invariant Binned Summation]], [[Determinism Contract]];
  Scholium job 0005; audit A-05, milestone M3; hazard H-1
- **Tests:** `tests/test_phase1_matmul_tree.rs` (8), `fixed_tree::tests` (9), the fused
  property tests `tests/fused_matmul_{dot,norm,matmul}/proptest.rs`

## Context

`Tensor::matmul` picked one of four summation schemes from the shape and the `parallel`
Cargo feature (hazard H-1, `docs/DETERMINISM-HAZARDS.md`):

| Condition | Path | Per-entry sum |
| --- | --- | --- |
| all dims < 64 | `matmul_sequential` | Kahan |
| any dim ≥ 64 | `matmul_tiled` | plain, k ascending |
| `parallel`, any dim ≥ 256 | row-parallel | Kahan |
| `parallel`, m, n ≥ 512 | banded tiled | plain |

So the bits of row i depended on how many *other* rows were in the batch. Scholium
tensor-sweep on `ebe9cf7` failed 2 batch-invariance checks (row 0 of [64,40]×[40,16] and
[100,40]×[40,16] ≠ [1,40]×[40,16]). In 256–511 the default build and
`--no-default-features` disagreed, and `bmm` disagreed with `matmul` on the same matrix.

## Options considered

1. **Exact entries (binned dot per entry).** Batch-invariant and correctly rounded from
   the rounded products, but the exact accumulator is ~3× a plain sum on long dots
   (ADR-0049 measured cost) and needs a 568 B state per entry in flight. Rejected for the
   default path; remains possible as an opt-in.
2. **Kahan everywhere, k ascending.** Batch-invariant, but sequential in k, blocks
   vectorising across columns in the same way as now, and keeps no structure that a
   parallel-in-k kernel could reuse.
3. **Fixed chunks + fixed tree (chosen).** The grouping is a pure function of k, so any
   tiling, threading or batching that respects it gives the same bits.

Inside option 3, two sub-choices were decided by Adam on 2026-12-14 (pros and cons in the
design note): **plain** sums inside a chunk (vs Kahan inside a chunk) and the
**power-of-two split** tree (vs midpoint split).

## Decision

### D1: `C[i,j]` depends only on row i of A, column j of B and k

Not on m, n, the tile, the band, the thread count, `ThermalMode` or the `parallel` feature.

### D2: chunks of 64 products, plain sums, combined in a power-of-two-split tree

`K_CHUNK = 64`. Chunk c sums `a[i,p]*b[p,j]` for p in `64c .. min(64c+64, k)` with plain
f64 adds from `0.0`, p ascending (separate multiply and add; no FMA). The chunk sums are
combined by `fixed_tree_reduce`: split at `n.next_power_of_two() / 2`, the largest power of
two strictly below n. Example, 5 chunks: `(((0 1) (2 3)) 4)`. The tree is prefix-stable,
so the kernel streams it with a binary-counter stack (merge the top two while they are
equal-sized blocks, then fold from the top), with no allocation per entry.

### D3: every matmul-shaped kernel uses D2

`Tensor::bmm` (every rank ≥ 3) calls `matmul_fixed_tree` per batch slice; the three fused
kernels use `tree_dot_strided`. They are therefore bit-identical to the unfused chain for
every shape, where before only for all dims < 64.

### D4: parallelism is over fixed 64-row bands

With `parallel` and `m > 64`, `m·n·k ≥ 2²¹`, rows are split into fixed bands of 64; each
band runs the same serial kernel. Band boundaries do not affect any entry (D1).

## Measured cost

Interleaved A/B (`cjc-ab-bench`), 2026-12-15, release, Windows 11 desktop, nothing else
building. Old = `560452b` (matmul unchanged up to `d6cea15`), new = working tree on
`d6cea15`. `matmul_cjc:n` is an n×n×n `Tensor::matmul`; 9 rounds, order alternated;
ratio = new/old per pair.

| n | Old path | Old | New | New ÷ old (median, range) | Bits equal | Allocs old → new |
| ---: | --- | ---: | ---: | --- | --- | --- |
| 32 | Kahan | 72.2 µs | 11.3 µs | **0.16×** (0.10–0.22) | no | 10 → 12 |
| 64 | tiled | 95.5 µs | 117.8 µs | **1.18×** (0.92–1.74); 15-round rerun 1.28× (0.93–1.97) | **yes** | 10 → 12 |
| 128 | tiled | 0.699 ms | 0.571 ms | **0.80×** (0.61–0.89) | no | 10 → 115 |
| 256 | row-parallel Kahan | 11.7 ms | 2.92 ms | **0.24×** (0.23–0.31) | no | 111 → 119 |
| 512 | banded tiled | 14.95 ms | 14.15 ms | **0.89×** (0.68–1.12) | no | 119 → 127 |

Reading:
- n = 64 is the one case where new is likely slower (~1.2–1.3×), but both ranges straddle
  1. Its bits are equal because k = 64 is one chunk, which is exactly the old tiled sum.
  The cause of the slowdown is not measured; the per-chunk zero-fill and copy-out of the
  row stack are the suspects.
- n = 128: 128³ = 2²¹ is exactly the parallel threshold, so rayon runs (115 allocations)
  and the gain is small. The threshold is not tuned.
- +2 allocations at every size: the per-band `stacks` and `sizes` scratch (64 KB at k = 64).
- Bits differ wherever the old path was Kahan or k > 64. This is the intended change.
- Not re-measured: CJC vs naive Rust and vs Julia (claim C-22 baseline).

## Consequences

- Changing `K_CHUNK`, the split rule, the in-chunk order or the in-chunk accumulator
  changes result bits. Pinned by `GOLDEN_MATMUL_HASH = 0x1f74_89ba_5f5d_518b`
  (`fixed_tree::tests::golden_hash_same_in_every_build`, 300×90×260, identical with and
  without `parallel`) and the golden tree shapes for n = 2..9.
- Any new matmul-shaped kernel (fused, batched, transposed) must use `tree_dot_strided` or
  `matmul_fixed_tree`, or it breaks the fused == unfused and bmm == matmul promises.
- Results changed relative to `d6cea15` for small matmuls (were Kahan) and for k > 64.
  Within the error bound; worst entry 11.5% of the D2 bound γ_{h+2}·Σ|p| in our oracle,
  28.9% of Higham's γ_K·|A||B| in Scholium.
- Plain in-chunk sums are less accurate than the old Kahan small path on ill-conditioned
  dots (a 3-term cancellation example gives tree 4.001, left-to-right 5.001, exact 6.001).
  Accepted by Adam for speed; an exact opt-in remains possible (option 1).
- Out of scope, still dispatch-dependent: `kernel_bridge::matmul_raw` (Kahan; audit A-06).

## Verification

- `fixed_tree::tests` (9): tree shape is a pure function of n; leaves in order, each used
  once; depth ⌈log₂ n⌉; golden shapes n = 2..9; prefix stability; kernel = scalar entry;
  golden hash equal in both builds.
- `tests/test_phase1_matmul_tree.rs` (8): every entry equals an independent reference
  (chunk sums collected, then `fixed_tree_reduce`) for shapes including k ∈ {0, 63, 64,
  65, 129, 1000} and m = 520; row bits independent of m ∈ {1, 8, 63, 64, 65, 256, 1000};
  column bits independent of n; bits independent of thread count and `ThermalMode`;
  `bmm` = `matmul` per batch; fused = unfused at large shapes; `.cjcl` parity in both
  executors; error within the D2 bound against `binned_dot_f64`.
- Fused property tests: their references were hand-written Kahan copies of the deleted
  `matmul_sequential` (5 failures after the change, 1 ulp at shape (8,3)); they now call
  `Tensor::matmul`, so they test the stated guarantee directly.
- Mutation: disabling the stack merges in `matmul_band` made the reference test and the
  fused-kernel test fail.
- Scholium tensor-sweep (scratch clone of `9eebe04` built against this tree; the clone's
  `second_order.rs` adapter needed `.map(|t| t.to_vec())` for the `Result`-returning
  `hessian` API): 362/409 pass, up from 360. Exactly the 2 batch-invariance checks changed
  to pass; no check changed to fail; all 33 checks in the matmul family pass, as do the matmul
  edge-shape and view-consistency checks.
- Workspace: `cargo test --workspace` 2026-12-15: 12,548 passed, 5 failed (the fused
  references above). After the reference fix the affected targets were rerun (the five
  `fused_*` suites, `test_phase1_matmul_tree`, `cjc-runtime --lib`: 916 passed, 0 failed; the oracle test was added after);
  then the full workspace was rerun: 331 suites, 12,554 passed, 0 failed, 125 ignored
  (pre-existing).
