# 0002: Matmul on one fixed reduction tree (batch invariance)

- **Date:** 2026-12-15
- **Phase / step:** Phase 1 step 2 (design: `docs/program/PHASE1-STEP2-DESIGN.md`)
- **Findings addressed:** audit A-05, hazard H-1, Scholium job 0005, claims C-15 and C-22,
  milestone M3 (A-05 part)
- **Decision record:** ADR-0059 (`CJC-Lang_Obsidian_Vault/13_ADRs/ADR-0059 Fixed-Tree Matmul Reduction.md`)
- **Commit(s):** `e047d64`, `5d90c7c`, `e090d00`, `37febd4` (branch `claude/dapp-phase1-determinism`)
- **Status:** committed (`e047d64` fixed tree; `5d90c7c`, `e090d00`, `37febd4` speed-ups, same bits); learning gate: explain-back and quiz **passed** 2026-12-16, writing `fixed_tree_reduce` **pending**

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

## Follow-up: evolution round, masked edges (2026-12-15)

Adam asked to keep what is faster and improve what is still slower before the gate, as a
ratchet: the committed kernel is the champion and a candidate must reproduce its bits and
beat it credibly with no regression. The scratch harness became `bench/matmul_evo` (gate
first, paired rounds, order-statistic CI, an A/A control that voids a case when the
champion disagrees with itself); every candidate and why it lost is in
`bench_results/matmul_evo/REGISTRY.md`.

Promoted: the AVX-512 kernel now handles a tile's ragged edges itself, masked lanes for the
last 1..15 columns and a 1..3-row block for the last rows, instead of handing them to AVX2
and then to the scalar loop. Kernel level, 1000×20×150 runs in 0.63× and 0.59× of the
time (two runs); every square size is unchanged, as it should be (no ragged edge there).

Two traps, both caught by the harness rather than by reasoning:
- The first CI used the wrong order statistics (82% coverage), which made one-run "wins"
  look significant. Fixed and re-judged at 15 rounds; two of the four gen-1 "wins" vanished.
- A throttling laptop made the champion "1.28× worse" than itself. The A/A control now
  voids such a case instead of letting it promote or reject anything.

What is left: square single-thread sizes run at 27–30 GFLOP/s against a measured 27–30
ceiling for no-FMA code on this CPU, so the single-thread gap to OpenBLAS (1.2–1.6×) is FMA,
which D2 forbids. The open lead is 8 threads at n = 256 (a hybrid kernel, 0.82–0.88 in three
runs, not promoted because one n = 512 run flagged it as slower).

Update 2026-12-16: that n = 512 flag was on code identical to the champion (8 chunks is
outside the hybrid's gate), so it was a false positive. Rebased on the masked-edge kernel, the
hybrid held at 8 threads, n = 256 (0.88, fifth run) and on three held-out 8-thread shapes
(0.89–0.94), with no regression anywhere, and is promoted: block-resident AVX-512 path for
65 ≤ k ≤ 256. Through `Tensor::matmul` (101 rounds with an A/A control) it is 0.87× at
n = 128 single thread, but **not** significant at 8 threads n = 256 (0.95, CI 0.88–1.03).
Reason found: `Tensor::matmul` copies both inputs before the kernel, and those copies cost
about as much as the kernel at n = 64–256 (probe: 1.5–1.7×). That is the biggest cost left
at those sizes and is outside this kernel.

Update 2026-12-16, later: removed. `Tensor::matmul` reads contiguous inputs from their buffer
and copies only views (`e090d00`); 0.59× at n = 64, 0.67–0.76× at 128–512, same bits. Against
Julia through the API, CJC is now faster at n = 32 (0.27–0.33) and n = 64 (0.80–0.88), even
within noise at 128 on 8 threads and at 512 on 4 and 8, and still slower at 256 (1.11–1.34)
and at 512 single thread (1.49). The small-size "threaded overhead" in the first Julia table
came from a harness that threaded every size, not from the library.

## Learning gate

Run 2026-12-16 after `37febd4`: why-pass on the step → Adam's explain-back → corrections →
3 quiz questions → re-explain. **Explain-back and quiz: passed.** The phase gate's other part,
Adam writing the fixed-tree combine himself, is **pending**: Claude wrote the library body
(Adam chose the shape, 2026-12-14), so a scratch copy with the body blanked and the golden
shape tests was prepared; Adam has the split point (`n.next_power_of_two() / 2`, his answer
after a hint) and will finish the base cases, recursion and combine later.

| Step | Adam's answer | Verdict / correction |
| --- | --- | --- |
| Explain-back | "The tree fixes the grouping, so every optimization only changes scheduling" | Core correct. Missing: D2 also fixes each chunk's inside (64 products, p ascending from 0.0, no FMA), and threads are safe because they split rows (D1), not k |
| Q1 tree for 5 chunks; does `K_CHUNK = 32` change bits? | "((c0+c1)+(c2+c3))+c4, yes bits change" | Tree correct; reason missing (grouping moves inside chunks and in the tree) |
| Q2 binary-counter stack for 6 chunks | "((c0+c1)+(c2+c3)) and (c4+c5), fold adds them, matches" | Correct (sizes 4 and 2: 6 in binary) |
| Q3 split-k with 8 and 6 chunks | "8 yes, 6 no; split must match the tree" | Correct; sharpened: only at subtree boundaries (6 → 4/2, never 3/3), which is step 3's thermal contract |
| Re-explain (with a worked `1e16 + 1 + 1` example, at Adam's request) | "Inside a chunk D2 fixes order, grouping and rounding"; "Changing K_CHUNK moves the parentheses, so rounding happens elsewhere" | Correct |

Weak spot to revisit: telling the arithmetic contract (what must never change) apart from the
schedule (who computes what, when), stated without prompting.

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
