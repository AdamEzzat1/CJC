# Phase B, library 2: closing report for `cjc-blas`

- **Branch:** `claude/cjc-blas`, draft pull request 25. Steps: B1 `14d4345`, B2 `f7400e3`, B3 `22b0193`; B4 comes with this report.
- **Date:** 2027-01-01
- **Format:** ecosystem prompt, "Reporting format". Design: `BLAS-DESIGN.md`.

## 1. What changed

1. **The rounding error of `matmul` and `dot` is bounded by a proof in Lean**, for every length (B1). `cjcl pkg verify` checks such bounds, and no function can be Tested or better without a comparison with other results.
2. **A library with six functions**, `lib/blas` (B2, B3). `roundings(k)` gives a program the number it needs to compute the bound for its own data.
3. **Programs can use sparse matrices**, as a record `Csr` and with the new builtin `csr_matvec` (B3).
4. **Between B1 and B2 you had five faults in the numerics fixed first.** The fixes are in `master`: number literals, whole numbers where `f64` is declared, the rolling functions of Bastion (also faster now), variance and the like, and whole numbers that do not fit.

## 2. Trust table

| Function | Level | Certificates | Code hash |
|---|---|---|---|
| `vdot` | **Bounded** | parity, replay, tests, bound | `45deda481841` |
| `axpy` | **Bounded** | the same | `d5000d20b1a7` |
| `gemv` | **Bounded** | the same | `1d87482cb49d` |
| `gemm` | **Bounded** | the same | `65a7a437f568` |
| `spmv` | **Bounded** | the same | `ef289f32bcac` |
| `compact` | Tested | parity, replay, tests | `e4e506d3ce27` |
| `roundings` | Tested | the same | `e8bd20097649` |

The certificate files (first 12 digits of SHA-256): bound `3b333d083e0a`, parity `f9f55cc10cc3`, replay `62e647f8bc35`, tests `8cbd92c2536b`.

With u = 2^-53, S the sum of the sizes of the k products, and m = `roundings(k)`:

| Function | Scope, in short |
|---|---|
| `vdot` | adds the rounded products exactly: off by at most half an ulp of the result + u S, and a tiny term for products below the normal range |
| `axpy` | two roundings on the product, one on `y` |
| `gemm`, `gemv` | off by at most ((1 + u)^m - 1) S + (1 + u)^m k 2^-1075 |
| `spmv` | the same, where k is the number of stored entries of the row |
| `roundings` | min(k, 64), and one for each level of the tree |

**Assumptions of the five bounds:** all inputs and the result are finite, and the processor rounds to the nearest float, ties to even, and keeps numbers below the normal range. The full texts are in `lib/blas/cjc.toml`.

**What Bounded means here:** the proof is about a model of the kernels. Tests connect the model with the code, and the simple loop with the fast kernels for AVX2 and AVX-512. Nothing is Proven-Code. And small compared with S is not small compared with the result: if large products cancel, every digit can be wrong.

## 3. Verification

- `cjcl pkg verify --no-cache lib/blas`: 4 of 4 certificates pass, 7 functions, 0 worth less than declared. `reduce` and `bastion`: also 0.
- **Replay:** 180 lines, equal to the recorded ones, in every executor and with 1 and 8 threads.
- **Against Python:** an own version of each function, whose errors are compared with the bounds in exact fractions first. The library then gives the same bits. The largest error is 0.80 of its bound; inputs built for it reach 0.90.
- **The bound says something about this kernel:** a plain loop breaks it at k = 4,096.
- **Audit probes of Phase 0:** they pass in the suite. SNAP-1 is still open and yours to write.
- Full suite at `22b0193`: 13,346 passed, 0 failed, 125 ignored. This report changes no code of the language.
- **CI has not run on B2 and B3**, because the workflows start only for `master`. B1 is in `master`, and passed there.

**Planted mistakes: 52, of which 50 were caught.**

| Where | Planted | Caught | The rest |
|---|---|---|---|
| the Lean model | 15 | 15 | one of them by the table, not by the proof |
| the kernels in Rust | 7 | 7 | |
| the library | 16 | 15 | one changes no result |
| `csr_matvec` and `spmv` | 14 | 13 | one showed a missing test, which was added and catches it |

## 4. Performance

**Replaced on 2027-01-01** after the work on speed (journal 0120). The first version of this table gave `vdot` 35 times, `spmv` 14 times and `gemv` 8 times the teacher's time.

Teachers: NumPy 2.2.6 (OpenBLAS) and SciPy 1.16.1. Release build, the same floats, 9 alternating rounds, the fastest of 25 batches in each, strictly one thread unless noted, Windows 11. A is commit `22b0193`. Repeat the comparison with the teachers with `bench/blas_vs_numpy/run.py`.

| Product | A, before, µs | B, now, µs | A / B (range) | B / teacher (range) | B / B |
|---|---|---|---|---|---|
| `vdot`, 100 values | 1.1 | 1.2 | 0.99 (0.86 to 1.05) | 1.17 (1.07 to 1.34) | 0.90 to 1.17 |
| `vdot`, 100,000 values | 430 | 41 | **10.7** (8.9 to 13.1) | 2.85 (1.75 to 5.26) | 0.90 to 1.19 |
| `axpy`, 100 values | 1.4 | 1.0 | **1.35** (1.15 to 1.44) | 0.95 (0.84 to 1.08) | 0.90 to 1.06 |
| `axpy`, 100,000 values | 86 | 35 | **2.5** (0.3 to 2.8) | 0.38 (0.07 to 0.73) | 0.13 to 7.16 |
| `gemv`, 100 x 100 | 13.6 | 5.6 | **2.5** (2.3 to 2.7) | 2.58 (1.99 to 2.86) | 0.93 to 1.06 |
| `gemv`, 500 x 500 | 274 | 71 | **3.9** (3.6 to 4.2) | 1.72 (1.49 to 2.03) | 0.93 to 1.08 |
| `gemm`, 32 x 32 | 3.2 | 3.3 | 0.99 (0.88 to 1.04) | 1.38 (1.25 to 1.56) | 0.86 to 1.09 |
| `gemm`, 128 x 128 | 140 | 143 | 1.00 (0.90 to 1.04) | 1.74 (1.55 to 1.95) | 0.85 to 1.09 |
| `gemm`, 512 x 512 | 9,888 | 10,079 | 1.00 (0.81 to 1.03) | 1.94 (1.70 to 2.16) | 0.92 to 1.11 |
| `spmv`, 1,000 entries | 11.9 | 6.9 | **1.75** (1.28 to 2.07) | 1.76 (1.34 to 2.13) | 0.93 to 1.20 |
| `spmv`, 200,000 entries | 2,559 | 889 | **2.8** (2.5 to 3.4) | 5.25 (4.22 to 6.43) | 0.68 to 1.12 |
| the same after `compact` | | 423 | about **6** | 2.54 (1.93 to 3.14) | 0.76 to 1.23 |
| `gemm`, 512 x 512, all threads | 3,535 | 3,371 | 1.06 (0.90 to 1.18) | 1.78 (1.60 to 2.05) | 0.78 to 1.31 |

Above 1 in "A / B" means that the new code is faster. Above 1 in "B / teacher" means that ours is slower. A and B give the same bits.

**Noise floor:** "B / B" is the range of the ratio of two runs of the same program in one round: mostly within 20%, for long `axpy` up to a factor of seven. That one line is uncertain in single rounds; its medians agree in three measurements.

**What it shows**
- **The exact `vdot` now costs about three times as much as a plain sum in NumPy**, not 30 times.
- **Products of matrices take about twice the time of NumPy.** NumPy uses fused multiply-add, which our rules exclude. No new design beat the old one here by more than the noise.
- **`spmv`** still checks every position in every call. That is part of the remaining gap.

One kind of data only: numbers between -500 and 500, and sparse rows with 10 entries each.

## 5. Agent results

None. The agent is Phase D.

## 6. Journal and learning gate

- Journals 0112, 0118, 0119 and 0120, each with an interview version. Claims C-136, C-142, C-143, and C-144 and C-145 for the speed.
- **The learning gate was `roundings`.** You asked for the answer, so I wrote it. Study it together with the theorem `Blas.entry_bound` in `proofs/lean`.

## 7. Decisions that wait for you

1. **Speed of `spmv`:** done without a new kind of value, with `compact` and a builtin that reads once (journal 0120).
2. **When does this go to `master`?** I recommend after 0.2.0 is published, because B3 changes the runtime.
3. **The names without an implementation** (`SparseCsr.matvec`, `SparseCsr.to_dense`, `SparseCoo.to_csr`): remove them?
4. **Negative sizes:** `Tensor.eye(-1)` never returns, `Tensor.full([-1], 1.0)` and `Tensor.linspace(0.0, 1.0, -1)` crash. Found in B3, not changed.

## 8. Risks

- **The model and the kernels can drift apart.** The bits are compared in every `verify`, and a change of the runtime needs a person.
- **The link to the fast kernels is tested, not proved.**
- **The bound is for the worst case.** Real errors are usually much smaller, so it says little about typical accuracy.

**Proposed next step:** library 3 of the prompt, `cjc-ad-rules`, beginning with a design.
