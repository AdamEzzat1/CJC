# Matmul evolution registry (ADR-0059 kernel)

Persistent state of the evolutionary optimisation of `cjc_runtime::fixed_tree::matmul_fixed_tree`.
Resume from here: harness `bench/matmul_evo` (`cargo build --release`, then
`target/release/mmevo <rounds> <cases> <variants>`; `mmevo peak` for the ceiling probe). Raw outputs
in `runs/`. Machine for every number below: Windows 11, Intel i7-11390H (Tiger Lake, 4 cores /
8 threads, AVX-512 with one 512-bit FP port), release build, desktop apps running.

## Rules (hard)

- **Correctness gate:** a candidate is timed only after it reproduces the library kernel's bits on
  10 gate shapes (ragged included) plus every screened shape, serially and in 3-thread bands.
  Golden hash `0x1f74_89ba_5f5d_518b` and all `fixed_tree` tests unchanged. No FMA, no regrouping.
- **Statistics:** paired rounds (rotating order), ratio candidate ÷ champion per round, median and
  a distribution-free 95% CI for the median (binomial order statistics: 2..8 of 9, 4..12 of 15).
  BETTER = CI wholly < 1, worse = CI wholly > 1, else noise.
- **A/A control:** the champion runs twice in every case (`c0`, `c0-aa`). If A/A is not noise the
  case is VOID and none of its verdicts count. (Added in gen 3 after an identical code path was
  flagged "worse" 1.28× on a throttling machine.)
- **Promotion:** gate passed; no valid "worse" on any protected case or validation shape; at least
  one BETTER confirmed in ≥ 2 independent runs. Julia is used only to report milestones, never to
  judge a candidate (its own drift must not create fake wins).

## Champion

| Id | Commit | Genome |
| --- | --- | --- |
| **c2** | uncommitted (on `5d90c7c`) | c1 + h1: with AVX-512 and 2..=4 chunks (65 ≤ k ≤ 256), the 4×16 interior of each band runs block-resident (`x86::resident_band`: each block walks all chunks, tree levels in a 2 KB on-stack array; B panel k×16 ≤ 32 KB stays in L1); ragged strip and bottom rows take the tiled path (`matmul_tiled`, new `j_lo`). Same bits. Promoted 2026-12-16 |
| c1 | uncommitted (on `5d90c7c`) | c0 with g6: AVX-512 kernel covers every column (masked tail) and every row (MR = 4, then 1..3); AVX2 and scalar unchanged. Same bits (gate + golden). Promoted 2026-12-15 |
| c0 | `5d90c7c` | 64×64 tiles, tile-shared binary-counter stack in memory; chunk kernel by CPU: AVX-512 4×16 (8 zmm), AVX2 4×8, scalar; k ≤ 64 direct to C; threads: 32-row bands from m·n·k ≥ 2²⁴ |

## Protected thresholds

CJC ÷ Julia 1.10 OpenBLAS, interleaved process by process, 5 rounds (`runs/julia_vs_champion_5d90c7c.txt`),
thread counts verified (`CJC_BLAS_THREADS`, `bench/baseline/julia/kernels.jl`):

| Case | Threads | Ratio (median, range) |
| --- | ---: | --- |
| 32³ | 1 | 0.26 (0.19–0.30) |
| 64³ | 1 | 0.54 (0.43–0.81) |
| 128³ | 1 | 1.17 (0.97–1.49) |
| 256³ | 1 | 1.35 (1.11–1.48) |
| 512³ | 1 | 1.61 (1.47–1.95) |
| 256³ | 8 | 1.26 (1.02–1.41) |
| 512³ | 8 | 1.01 (0.92–1.06) |

Candidates are judged against `c0` directly; this table is updated only when a champion is promoted.

## Ceiling

`mmevo peak` (4×16 inner loop on L1-resident data): **26.8–29.7 GFLOP/s** single thread. c0 measures
26.8–30.1 GFLOP/s at 128–512 when the machine is cool, i.e. at the no-FMA ceiling (8 flops/cycle:
one 512-bit or two 256-bit FP ports, separate mul and add). OpenBLAS's ceiling is 2× (FMA). The
single-thread gap to Julia at 256/512 is therefore structural on this CPU, not tunable.

## Generations

| Gen | Id | Parent / operator | Genome change | Result | Verdict |
| --- | --- | --- | --- | --- | --- |
| 1 | c0copy | c0 / copy | none (harness copy) | noise everywhere | harness copy faithful |
| 1 | g1-unroll2 | c0 / mutation | p loop unrolled ×2 | noise everywhere | rejected (no effect) |
| 1 | g2-z8x8 | c0 / mutation | 8×8 block, 1 zmm/row | noise (15 rounds); worse t8:256 | rejected |
| 1 | g3-resident | new architecture | per 4×16 block over all chunks, own stack, B packed k×16 | s128 0.89 BETTER; worse s32, s64 | archived (packing cost) |
| 1 | g4-res-nopk | g3 / mutation | g3 without packing | s128 0.87 BETTER; worse s32, s512 (1.18), t4:512 | archived → h1 |
| 1 | c0-b16, c0-b64 | c0 / mutation | 16- or 64-row bands | noise or worse | rejected; 32 stays |
| 2 | g5-fused | c0 × g4 / crossover | tree merges + final fold in kernel epilogue | noise 128–512; worse 32/64 (always zeroes a 64 KB stack) | rejected; idea untested without the stack bug |
| 3 | h1-hybrid | c0 × g4 / crossover + shape gate | g4 when 2 ≤ chunks ≤ 4, else c0; ragged strips via c0 | t4:256 0.88, t8:256 0.87–0.88 BETTER (also g4 0.92 earlier); s128/s256 better in 3/4 and 2/4 runs; no valid regression on protected or 9 validation shapes; validation gains not significant | **candidate**, not promoted yet |
| 4 | g6-masked | c0 / mutation | ragged right edge (1..15 cols) under AVX-512 lane masks; 1..3 leftover rows through the same kernel with MR = 1..3 (c0 sent both to AVX2 then scalar) | r1000x20x150 **0.63, 0.59** BETTER (2 runs); r333x129x250 0.82 BETTER (1 of 2); s128 0.92 "BETTER" (1 of 2) is not credited: square 128 has no ragged edge, so g6 runs the same arithmetic as c0 there; every other protected and validation case noise | **PROMOTED → c1** |
| 5 | h2-h1xg6 | h1 × g6 / crossover | h1 with g6 for strips and non-gated shapes | t8:256 0.91 BETTER, r1000x20x150 0.50, r333x129x250 0.90; t8:512 1.05 "worse" at 15 rounds, noise (1.03, CI 0.94–1.11) at 21 rounds | candidate; t8:512 flag needs a third run before promotion |
| 6 | h1-hybrid (on c1) | gen 3, rebased | as h1; outside the gate it is now the c1 library call | 21 rounds: t8:256 **0.882** (CI 0.83–0.96) BETTER (5th run at 0.82–0.91); t4/t2/s256/s128 noise. Validation (15 rounds, A/A ok): 8 threads 512×512×200 **0.935**, 1024×256×128 **0.895**, 2048×64×256 **0.889** BETTER; 9 other shapes noise; no worse anywhere | **PROMOTED → c2** |
| 6 | h1-c3 | h1 / gate mutation | resident only for 2..=3 chunks | identical to c1 at k = 256: noise everywhere (control) | rejected (no effect at targets) |
| 6 | h1-c8 | h1 / gate mutation | resident up to 8 chunks (B panel 64 KB > 48 KB L1d) | t8:256 0.936 (same code as h1 there: spread between identical code ≈ 0.05); t8:512 1.023 (CI 0.998–1.069), leaning worse | rejected; supports the L1 bound |

Gen 1 single-thread verdicts in `runs/gen1_kernels.txt` used a CI bug (order statistics 3..7 of 9,
≈82% coverage); everything was re-judged in `runs/gen1_confirm.txt` (15 rounds, correct CI).

## Open leads (next generations)

1. ~~Ragged edges~~: done in gen 4 (g6 → c1). 300×200×100 did not move (its 8-column tail was
   already AVX2); still ~12–19 GFLOP/s there, cause not yet measured.
2. ~~h2/h1 promotion~~: done in gen 6 (c2). The t8:512 "worse" flag on h1 was on code identical to
   the champion (8 chunks, outside the gate): a false positive.
5. ~~API copies~~: done 2026-12-16. `Tensor::matmul` now reads contiguous inputs in place
   (`Tensor::with_row_major`), copying only views. See "API-level checks" below: 0.59–0.86× at
   every size, same bits.
6. **Unexplained at 8 threads, n = 256:** API ≈ 2.35 ms vs kernel ≈ 0.6 ms + copies ≈ 0.6 ms.
   ~1.1 ms unaccounted (global rayon pool wake-up? not measured). Still open after lead 5.
7. **Small-size threaded overhead: not real in the library.** The old Julia table's 4- and
   8-thread CJC columns came from the `mmvar` harness, which threads every size. The library
   threads only from m·n·k ≥ 2²⁴; through `Tensor::matmul` n = 32–128 time the same at 1, 4 and
   8 threads (`runs/julia_vs_c2_api_15.txt`).
3. g5 without the stack bug (allocate only when chunks > 1, sized to the tile).
4. Coverage: 16, 1024, 2048, 4096; tall/wide; threads 2/4/16 (validation set kept separate).

## API-level checks (`Tensor::matmul`, process per sample, `cjc-ab-bench` method)

c2 vs `5d90c7c`, bits equal at every size. 101 rounds with an A/A control (champion vs itself:
n = 256 1.04, CI 0.99–1.09; n = 128 0.99, CI 0.96–1.03):

| Case | c2 ÷ 5d90c7c | 95% CI | Verdict |
| --- | --- | --- | --- |
| n = 256 (8 threads, library path) | 0.954 | 0.878–1.026 | noise: the 12% kernel gain is diluted by the copies (lead 5) |
| n = 128 (single thread) | **0.867** | 0.831–0.890 | BETTER (also 0.871, CI 0.84–0.91 at 25 rounds); allocs 11 → 10 |

At 15–25 rounds process-level noise was ±30% at n = 256 (A/A CI 0.80–1.37): do not read API
ratios from fewer than ~100 rounds there. n = 128 gains through the API but was noise in the
kernel harness in this round (4 of 6 earlier kernel runs of the resident idea at s128 were
BETTER); mechanism not established (the resident path also drops one heap buffer).

### Input copies removed (2026-12-16)

`Tensor::matmul` with inputs borrowed in place (`crates/cjc-runtime/src/tensor.rs`) vs c2 with the
copies, both built from this tree, default threads (8). 101 rounds, A/A control clean (n = 64 0.98,
CI 0.93–1.03; n = 256 0.96, CI 0.92–1.01). Bits equal at every size; 2 fewer allocations per call.

| n | new ÷ old | 95% CI | Verdict |
| ---: | --- | --- | --- |
| 32 | 0.865 | 0.833–0.882 | BETTER |
| 64 | **0.592** | 0.559–0.639 | BETTER |
| 128 | 0.704 | 0.678–0.731 | BETTER |
| 256 | 0.669 | 0.620–0.701 | BETTER |
| 512 | 0.756 | 0.735–0.772 | BETTER |

Raw: `runs/api_ab_nocopy_vs_c2_101.txt`, `runs/api_AA_nocopy_101.txt`.

## Julia re-run through the API (c2, before the copy removal)

`Tensor::matmul` + `to_vec` (bench/baseline `matmul_cjc`) vs Julia `vec(permutedims(A * B))`
(`matmul_julia`), 15 rounds, process by process, alternating order. CJC threads via
`RAYON_NUM_THREADS`, Julia via `CJC_BLAS_THREADS` (verified). Ratio CJC ÷ Julia
(`runs/julia_vs_c2_api_15.txt`). This measures the API, copies included; the protected table
above measured the kernel alone, so the two tables are not comparable row by row.

| n | 1 thread | 4 threads | 8 threads |
| ---: | --- | --- | --- |
| 32 | 0.28 (0.23–0.40) | 0.27 | 0.28 |
| 64 | 1.48 (1.14–1.68) | 1.36 | 1.27 |
| 128 | 1.33 (1.17–1.60) | 1.36 | 1.39 |
| 256 | 1.73 (1.57–1.93) | 1.32 (0.99–1.42) | 1.12 (0.90–1.27) |
| 512 | 1.65 (1.41–1.90) | 1.35 (1.08–1.53) | 1.33 (1.16–1.74) |

## Julia re-run through the API after the copy removal (`e090d00` + c2)

Same method as the table above, 15 rounds (`runs/julia_vs_nocopy_api_15.txt`). Ratio CJC ÷ Julia,
median (95% CI). Below n·n·n = 2²⁴ CJC runs one thread in every column; the column differences
there are Julia's threading and noise.

| n | 1 thread | 4 threads | 8 threads |
| ---: | --- | --- | --- |
| 32 | **0.30** (0.27–0.39) | **0.27** (0.25–0.34) | **0.33** (0.30–0.36) |
| 64 | 0.84 (0.73–1.07) | **0.80** (0.70–0.96) | **0.88** (0.78–0.95) |
| 128 | 1.13 (1.03–1.26) | 1.07 (1.04–1.23) | 0.91 (0.78–1.08) |
| 256 | 1.34 (1.18–1.54) | 1.17 (1.09–1.29) | 1.11 (1.02–1.20) |
| 512 | 1.49 (1.46–1.88) | 1.09 (0.93–1.17) | 1.03 (0.87–1.27) |
