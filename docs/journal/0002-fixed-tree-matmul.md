# 0002: Matmul on one fixed reduction tree (batch invariance)

- **Date:** 2026-12-15
- **Phase / step:** Phase 1 step 2 (design: `docs/program/PHASE1-STEP2-DESIGN.md`)
- **Findings addressed:** audit A-05, hazard H-1, Scholium job 0005, claims C-15 and C-22,
  milestone M3 (A-05 part)
- **Decision record:** ADR-0059 (`CJC-Lang_Obsidian_Vault/13_ADRs/ADR-0059 Fixed-Tree Matmul Reduction.md`)
- **Commit(s):** `e047d64` (branch `claude/dapp-phase1-determinism`)
- **Status:** committed `e047d64`, kernel speed-up (same bits) in the commit after it; learning gate **not run**

## Problem and how it surfaced

`Tensor::matmul` chose among four summation schemes by shape and Cargo feature: Kahan below
64, plain tiled sums from 64, row-parallel Kahan from 256 with `parallel`, banded tiled from
512. A row's bits therefore depended on how many other rows were in the batch. Scholium
tensor-sweep on `ebe9cf7` failed two checks: row 0 of [64,40]×[40,16] and of
[100,40]×[40,16] differed from the same row computed alone. The audit (A-05) added two
traced divergences: default build vs `--no-default-features` in 256–511, and `bmm` vs
`matmul` on the same matrix.

## Alternatives rejected

1. **Exact entries (`binned_dot_f64` per entry).** Batch-invariant and accurate, but about 3×
   a plain sum on long dots (ADR-0049). Kept as a possible opt-in.
2. **Kahan everywhere, k ascending.** Batch-invariant, but sequential in k with no structure a
   parallel-in-k kernel could reuse.
3. **Kahan inside each chunk** (Adam, 2026-12-14: rejected for speed). More accurate on
   ill-conditioned dots; plain was chosen.
4. **Midpoint-split tree** (Adam, 2026-12-14: rejected). Balanced, but not prefix-stable, so
   the kernel would need k up front to stream it; the power-of-two split streams with a
   binary-counter stack.

## The change

- `crates/cjc-runtime/src/fixed_tree.rs` (new): `fixed_tree_reduce` (the reference tree),
  `K_CHUNK = 64`, `tree_dot_strided` (one entry, stack in fixed arrays, no allocation),
  `matmul_fixed_tree` (64×64 tiles; with `parallel`, fixed 64-row bands when m > 64 and
  m·n·k ≥ 2²¹).
- `tensor.rs`: `matmul` and `bmm` call `matmul_fixed_tree`; `matmul_sequential`,
  `matmul_tiled` and `matmul_parallel_mode_a` deleted.
- `accumulator.rs`: the three fused matmul kernels use `tree_dot_strided`; their unit-test
  references call `Tensor::matmul`.
- `tests/fused_matmul_{dot,norm,matmul}/proptest.rs`: references were hand-written Kahan
  copies of `matmul_sequential`; they now call `Tensor::matmul`.

## Verification

| Kind | Evidence |
| --- | --- |
| Scholium | tensor-sweep from a scratch clone of `9eebe04` built against this tree: 362/409 (Phase 0: 360). Exactly the 2 batch-invariance checks changed to pass; none changed to fail; all 33 matmul-family checks pass, incl. Higham's bound (worst 28.9%). The clone's `second_order.rs` needed `.map(\|t\| t.to_vec())` because `hessian` now returns `Result` (Scholium HEAD does not build against this branch as-is). Ledger and report in the scratchpad, not in the Scholium repo |
| Tests | `fixed_tree::tests` 9; `tests/test_phase1_matmul_tree.rs` 8 (independent reference per entry, row bits for m ∈ {1, 8, 63, 64, 65, 256, 1000}, column bits, threads × `ThermalMode`, bmm = matmul, fused = unfused at large shapes, `.cjcl` parity in both executors, D-2 error bound) |
| Oracle | `error_within_d2_bound_against_exact_sum`: every entry within γ_{h+2}·Σ\|p\| of `binned_dot_f64` (exact sum of the same rounded products); worst 11.5% of the bound |
| Builds | golden hash `0x1f74_89ba_5f5d_518b` (300×90×260) identical with and without `parallel` |
| Mutation | stack merges disabled in `matmul_band` → the reference test and the fused test fail |
| Workspace | `cargo test --workspace` 2026-12-15: 12,548 passed, 5 failed, all fused-reference tests (1 ulp at shape (8,3): plain vs Kahan inside one chunk). After the reference fix and the oracle test: full rerun, 331 suites, 12,554 passed, 0 failed, 125 ignored (pre-existing) |

## Measurements

Interleaved A/B (`cjc-ab-bench`), 2026-12-15, release, Windows 11 desktop, nothing else
building; old = `560452b` (matmul unchanged to `d6cea15`), new = working tree; n×n×n
`Tensor::matmul`, 9 rounds; ratio new/old per pair. Noise floor (Phase 0): ±52%.

| n | Old path | New ÷ old (median, range) | Bits equal | Allocs old → new |
| ---: | --- | --- | --- | --- |
| 32 | Kahan | **0.16×** (0.10–0.22) | no | 10 → 12 |
| 64 | tiled | **1.18×** (0.92–1.74); 15 rounds: 1.28× (0.93–1.97) | yes | 10 → 12 |
| 128 | tiled | **0.80×** (0.61–0.89) | no | 10 → 115 |
| 256 | row-parallel Kahan | **0.24×** (0.23–0.31) | no | 111 → 119 |
| 512 | banded tiled | **0.89×** (0.68–1.12) | no | 119 → 127 |

n = 64 is probably ~1.2× slower (cause not measured). n = 128 sits exactly on the parallel
threshold (2²¹), which is not tuned. +2 allocations: per-band stack scratch.

## Trade-off

Output bits change for small matmuls (were Kahan) and for k > 64. Plain in-chunk sums are
less accurate than Kahan on ill-conditioned dots; the D-2 bound and Scholium's Higham bound
both hold with room.

## Teacher

vLLM batch-invariant mode and JAX `vmap` (program text): fix the reduction split
independently of the batch. Not copied: the shape-dependent split-K heuristics of
standard GPU GEMM libraries, which is exactly what batch-invariant mode switches off.

## Follow-up: kernel speed-up, same bits (2026-12-15)

Adam held the learning gate to A/B alternatives against Julia first. Each option was tried
alone, then in combination, in a scratch harness that rejects any variant whose bits differ
from `e047d64`. Kept: register-blocked chunk kernels picked by CPU (AVX-512 4×16, AVX2 4×8,
scalar), small-size fixes (one chunk writes straight to C; stack sized to the tile), and
32-row thread bands from m·n·k ≥ 2²⁴. Rejected: packing B (no gain), AVX2 4×12 (register
spill), larger AVX-512 blocks (no gain). Full tables: ADR-0059 "Kernel speed-up".

Through `Tensor::matmul` vs `e047d64`, 9 paired rounds, bits equal at every size: n = 32
0.10× (0.06–0.19), 64 0.40× (0.25–0.57), 128 0.66× (0.39–0.81), 256 0.45× (0.41–0.48), 512
0.47× (0.42–0.56). Against Julia OpenBLAS, interleaved: single thread 0.26× at n = 32,
0.54× at 64, 1.17× at 128, 1.35× at 256, 1.61× at 512; with 8 threads each 1.26× at 256 and
1.01× at 512. The single-thread gap left at n ≥ 128 is mostly FMA, which the contract
forbids.

Verification: `every_isa_kernel_gives_the_same_bits` forces each kernel; an FMA mutation
in the AVX-512 kernel fails it, `kernel_equals_scalar_entry` and the golden hash;
`parallel_bands_equal_serial` covers the new threshold; golden hash unchanged in both
builds; workspace 12,556 passed, 0 failed, 125 ignored.

Measurement trap found: `bench/baseline/julia/kernels.jl` pins BLAS to 1 thread, so the
first "Julia 4/8 threads" comparison was single-threaded Julia. The multi-thread numbers
above come from a scratch copy that reads the thread count from the environment.

## Learning gate

The Phase 1 gate says Adam writes the fixed-tree combine. **Not met as written.** Adam chose
the shape (plain chunks, power-of-two split, 2026-12-14) and asked Claude to write it;
Claude scaffolded `fixed_tree_reduce` and wrote the three expressions (`split`, the two
recursive calls, the combine). The why-pass / explain-back / quiz has not been run. Adam to
decide whether to rewrite the function himself or run the gate on this code before merging.

## Interview version

**60 seconds:** A matrix product adds up k products per entry. Floating-point addition isn't
associative, so *how* you group those additions decides the last bits. CJC used to pick the
grouping from the matrix size and the build, so the same row came out differently depending
on how many other rows were in the batch. I fixed the grouping: always chunks of 64 products
summed left to right, and the chunk sums combined in one tree whose shape depends only on
how many chunks there are. Any tiling or threading that respects that tree gives the same
bits, and tests check row bits across batch sizes, thread counts and builds.

**Q1.** Why does a fixed *order* not suffice, and what does the tree fix instead?
**A.** Order was already fixed in each path; the paths differed in *grouping* (Kahan vs plain,
tile boundaries). The tree fixes grouping as a function of k alone.

**Q2.** Why split at the largest power of two below n rather than the midpoint?
**A.** It is prefix-stable: complete power-of-two blocks never change as n grows, so a
binary-counter stack can build the tree while streaming, without knowing k up front.

**Q3.** Why are the bits at n = 64 unchanged while they change at 32 and 128?
**A.** k = 64 is one chunk, a plain k-ascending sum, which is what the old tiled path did.
At 32 the old path was Kahan; at 128 there are two chunks, so a tree combine replaces the
running sum.
