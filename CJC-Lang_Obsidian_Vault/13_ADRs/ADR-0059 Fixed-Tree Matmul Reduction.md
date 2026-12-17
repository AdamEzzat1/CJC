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

**Amended 2026-12-15 (kernel speed-up, below):** bands are now 32 rows and threads start at
`m > 32`, `m·n·k ≥ 2²⁴`. Same reason as before: band boundaries cannot change any entry.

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

## Kernel speed-up (2026-12-15)

Same bits, faster execution. Adam asked to A/B alternatives against Julia before moving on.
Nothing in D1–D3 changed; the golden hash `0x1f74_89ba_5f5d_518b` is unchanged in both
builds.

### What changed (`crates/cjc-runtime/src/fixed_tree.rs`)

- **Register-blocked chunk kernels, chosen by CPU at run time.** AVX-512: 4 rows × 16
  columns (8 zmm accumulators); AVX2: 4 × 8 (8 ymm); otherwise scalar rows. A block of C
  stays in registers for the whole 64-product chunk. Accumulators start at `setzero` and
  add `mul(a, b)`, so each lane does exactly the scalar loop's `0.0 + a·b + …` (including
  `+0.0` for a `-0.0` product). Never FMA. The CPU therefore changes speed, never bits.
- **Small sizes:** AVX detection once per call; the tree stack is sized to the real tile
  and shared by the tile's rows (all rows walk the same chunk sequence); when k ≤ 64 there
  is one chunk, so sums go straight to C with no stack, zero-fill or copy-out.
- **Threads:** 32-row bands, threshold `m·n·k ≥ 2²⁴` (was 64 rows, 2²¹).

### Alternatives measured and rejected

Standalone harness (kernels copied verbatim, each checked bit-identical to the committed
kernel on ragged and square shapes before timing; 7–9 rounds, rotating order, paired ratio
vs the step 2 kernel, single thread unless stated). Windows 11, Intel i7-11390H (Tiger Lake,
4 cores / 8 threads), release.

| Option | Effect alone | Verdict |
| --- | --- | --- |
| AVX2 4×8 register block | 0.32–0.35× at every n | the main win |
| Small-size fixes | 0.77–1.10× | kept: with the micro-kernel, n = 32 goes 0.34 → 0.24 |
| Pack B panel | 0.89–1.14× | rejected: no gain alone or combined (64×64 tile is L1-sized, already unit stride) |
| Threads, 64-row bands | slower below n = 256 | threshold raised to 2²⁴ |
| AVX2 6×8 | ≈ 4×8 | no gain |
| AVX2 4×12 | 0.52–0.63× (half the 4×8 speed) | rejected: 16 live ymm, spills |
| AVX-512 4×16 | 0.18–0.32× (best by 0.02–0.06) | **kept** |
| AVX-512 8×16, 12×16, 6×24 | ≈ 4×16 or worse | no gain |
| 32-row bands, 8 threads | n = 256: 0.17 → 0.13 | **kept** |

Why AVX-512 is not 2×: this CPU has one 512-bit FP port but two 256-bit ones, so both
widths peak at 8 flops/cycle without FMA. All good kernels sit near 25 GFLOP/s, about the
no-FMA ceiling here.

### Measured cost

Through `Tensor::matmul` (`cjc-ab-bench`), 2026-12-15, old = `e047d64`, new = working
tree, default `RuntimePolicy`, 9 rounds:

| n | Old | New | New ÷ old (median, range) | Bits equal | Allocs |
| ---: | ---: | ---: | --- | --- | --- |
| 32 | 75.2 µs | 5.75 µs | **0.10×** (0.06–0.19) | yes | 12 → 10 |
| 64 | 249 µs | 110 µs | **0.40×** (0.25–0.57) | yes | 12 → 10 |
| 128 | 982 µs | 650 µs | **0.66×** (0.39–0.81) | yes | 115 → 11 |
| 256 | 4.37 ms | 1.94 ms | **0.45×** (0.41–0.48) | yes | 119 → 119 |
| 512 | 19.4 ms | 9.05 ms | **0.47×** (0.42–0.56) | yes | 127 → 127 |

Absolute times were taken right after a build on a laptop and are high; the paired ratios
are the result. This supersedes the "n = 64 ~1.2× slower" and "128 is on the threshold"
readings in Measured cost above.

Against Julia 1.10 OpenBLAS, interleaved process by process (scratch copy of
`bench/baseline/julia/kernels.jl`, because the repo script pins BLAS to 1 thread), CJC
z4x16 ÷ Julia, median (range), 5 rounds:

| n | 1 thread each | 8 threads each |
| ---: | --- | --- |
| 32 | 0.26 (0.19–0.30) | — (CJC stays serial) |
| 64 | 0.54 (0.43–0.81) | — |
| 128 | 1.17 (0.97–1.49) | — |
| 256 | 1.35 (1.11–1.48) | 1.26 (1.02–1.41) |
| 512 | 1.61 (1.47–1.95) | 1.01 (0.92–1.06) |

The remaining single-thread gap at n ≥ 128 is mostly FMA (one instruction per multiply-add,
twice our flop rate per port), which the determinism contract forbids.

### Verification

- `fixed_tree::tests::every_isa_kernel_gives_the_same_bits`: scalar, AVX2 and AVX-512
  kernels forced one by one, every entry equal to `tree_dot_strided`, shapes with ragged
  rows and columns and k ∈ {1, 3, 64, 65, 200, 1000}.
- `fixed_tree::tests::parallel_bands_equal_serial`: 300×260×260 (above 2²⁴) threaded =
  serial. The golden-hash shape (7.0 M multiply-adds) no longer reaches the threshold.
- Mutation: replacing one `add(mul)` with `_mm512_fmadd_pd` in the 4×16 kernel fails the
  per-ISA test, `kernel_equals_scalar_entry` and the golden hash.
- Workspace: 331 suites, 12,556 passed, 0 failed, 125 ignored (pre-existing).

## Evolution round (2026-12-15): masked AVX-512 edges, same bits

Adam asked to keep improving before the learning gate, under a ratchet: the committed kernel
is the champion, a candidate is promoted only if it reproduces its bits and is credibly
faster with no regression anywhere. Harness `bench/matmul_evo` (`mmevo`); registry, rules,
every candidate and its rejection reason: `bench_results/matmul_evo/REGISTRY.md`, raw runs
in `bench_results/matmul_evo/runs/`.

### Method

- **Gate before timing:** each candidate must equal `matmul_fixed_tree` bit for bit on 10
  ragged shapes plus every timed shape, serially and in 3-thread bands; else it is not timed.
- **Paired rounds**, rotating order, ratio candidate ÷ champion per round, median with a
  distribution-free 95% CI from binomial order statistics (2..8 of 9, 4..12 of 15, 6..16
  of 21). Better = whole CI < 1; worse = whole CI > 1.
- **A/A control:** the champion runs twice in every case. If champion ÷ champion is not
  noise, the case is void. Added after an identical code path came out "1.28× worse"
  while the laptop throttled (peak probe 29.7 → 23 GFLOP/s).
- **Validation shapes kept apart from screening:** 9 rectangular shapes (e.g. 1000×20×150,
  77×513×190, 333×129×250, 256×256×1000).
- A bug in the first CI (order statistics 3..7 of 9, about 82% coverage instead of 95%) was
  found and fixed; generation-1 verdicts were re-judged at 15 rounds.

### What changed

`x86::chunk_4x16` now covers every column and every row of a tile itself: 4-row blocks,
then one block of the 1..3 leftover rows (`rows_x16::<MR>`, MR = 1..3), and a ragged right
edge of 1..15 columns under AVX-512 lane masks (`_mm512_maskz_loadu_pd` /
`_mm512_mask_storeu_pd`). Masked-off lanes are never loaded or stored; each active lane
does exactly the scalar `0.0 + a·b + …` in p order, so bits are unchanged. Before, those
edges went to the AVX2 kernel and its own leftovers (< 8 columns) to the scalar loop.
AVX2 and scalar kernels are unchanged.

### Candidates (kernel level, single thread unless stated)

| Candidate | Idea | Result | Verdict |
| --- | --- | --- | --- |
| unroll p ×2 | fewer loop branches | noise everywhere | rejected |
| 8×8 (1 zmm per row) | more rows per B load | noise; worse at 8 threads n = 256 | rejected |
| resident 4×16 (+/− packed B) | one block over all chunks with its own stack | 0.87–0.89 at n = 128, worse at 32, 64 and (unpacked) 512 | archived |
| fused tree epilogue | merges done in registers | 3.2× worse at n = 32 (zeroed a 64 KB stack per call), noise elsewhere | rejected as built |
| 16- / 64-row bands | thread granularity | noise or worse | rejected; 32 stays |
| shape-gated hybrid (resident when k is 2–4 chunks) | best of both | 8 threads n = 256: 0.82–0.88 in 3 runs; one t8 n = 512 "worse" at 15 rounds, noise at 21 | open here; **promoted 2026-12-16**, below |
| **masked edges** | no scalar tail | 1000×20×150: **0.63 and 0.59**; 333×129×250: 0.82 (1 of 2 runs); all else noise | **promoted** |

Ceiling probe (`mmevo peak`, the 4×16 inner loop on L1-resident data): 26.8–29.7 GFLOP/s.
The champion reaches 27–30 GFLOP/s at n = 128–512 when the machine is cool, so square
single-thread sizes are at the no-FMA ceiling of this CPU; the gap to OpenBLAS there is FMA
(2× the flops per port), which D2 forbids. Gains are left only in shapes, threads and
overheads.

### Block-resident path for 2–4 chunks (2026-12-16), same bits

**What changed.** `matmul_band` now dispatches: with AVX-512 and 2 ≤ chunks ≤ 4
(`RESIDENT_MAX_CHUNKS`, i.e. 65 ≤ k ≤ 256), the 4-row × 16-column interior of the band runs
`x86::resident_band`: each 4×16 block walks all of its chunks in order with its sums in
registers and its tree levels in an on-stack array of at most 32 zmm (2 KB), doing exactly
the tiled path's merges and final fold. The ragged right strip and the bottom rows go
through the tiled path, which gained a start column (`matmul_tiled(.., j_lo)`). Everything
else is unchanged.

**Why the bound is 4 chunks.** The tiled path's tree stack for a 32-row band is levels × 32 ×
64 × 8 B = 64 KB at k = 256, more than the 48 KB L1d, and two hyperthreads share each L1.
The resident path instead re-reads a k × 16 B panel: 32 KB at k = 256 (fits L1), 64 KB at
k = 512 (does not). Measured consistently with this: the gain appears at 8 threads only (4
and 2 threads, single thread: noise), and widening the gate to 8 chunks leans worse at
n = 512 (1.023, CI 0.998–1.069; an earlier variant 1.14). The bound is a measured fit for
this CPU (i7-11390H), not derived for others.

**Measured (kernel harness, A/A controlled).** 8 threads n = 256: 0.882 (CI 0.83–0.96) at
21 rounds, five independent runs at 0.82–0.91. Held-out shapes at 8 threads: 512×512×200
0.935, 1024×256×128 0.895, 2048×64×256 0.889 (all CI < 1); 9 other shapes noise; no
regression on any protected or validation case.

**Measured (`Tensor::matmul`, 101 rounds vs `5d90c7c`, A/A 1.04 and 0.99).** n = 128 (single
thread) **0.867** (CI 0.831–0.890), allocations 11 → 10; n = 256 (8 threads) 0.954 (CI
0.878–1.026), **not significant**. The API copies both inputs before the kernel; a probe of
just those copies (plus the bench's result copy) costs 1.69× at n = 64 and 1.52× at n = 256
over the library call alone, which dilutes kernel gains at those sizes. About 1.1 ms of the
2.35 ms API time at 8 threads, n = 256 is not yet accounted for. Neither is changed here.

**Verification.** New test `resident_path_in_bands_equals_entry` (322×260×256, above the
thread threshold: resident path inside bands with i0 ≠ 0, ragged strip, 2-row last band;
every entry against `tree_dot_strided`). Mutations, each caught: no tree merges in the
resident path (2 tests fail), FMA in the resident path (2), ignoring the band offset i0 (only
the new test). The golden hash does **not** cover this path (its k = 260 is 5 chunks).
`fixed_tree` tests 12/12 in both builds.

### Input copies removed (2026-12-16, `e090d00`), same bits

`Tensor::matmul` (`crates/cjc-runtime/src/tensor.rs`) borrows a contiguous input's buffer
(`Tensor::with_row_major`) and copies only views, which the kernel sees as the same values.
New ÷ old, 101 rounds, A/A 0.96–0.98, bits equal: n = 32 0.865, 64 0.592, 128 0.704,
256 0.669, 512 0.756 (all CI < 1); allocations −2 per call. Tests:
`crates/cjc-runtime/tests/matmul_borrowed_inputs.rs` (transposed and sliced views, offset,
buffer longer than the tensor, same tensor on both sides, threaded size).

CJC ÷ Julia through the API afterwards (15 rounds; `bench_results/matmul_evo/REGISTRY.md`),
1 / 4 / 8 threads: n = 32 0.30 / 0.27 / 0.33; 64 0.84 / 0.80 / 0.88; 128 1.13 / 1.07 / 0.91;
256 1.34 / 1.17 / 1.11; 512 1.49 / 1.09 / 1.03. The single-thread gap at n ≥ 256 is
attributed to FMA (hypothesis: the kernel runs at the measured no-FMA ceiling; OpenBLAS's
FMA rate was not measured).
