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
| `gemv` | **Bounded** | the same | `e272bd672f7a` |
| `gemm` | **Bounded** | the same | `65a7a437f568` |
| `spmv` | **Bounded** | the same | `7dba115da672` |
| `compact` | Tested | parity, replay, tests | `d9fb0634ffca` |
| `roundings` | Tested | the same | `e8bd20097649` |

The certificate files (first 12 digits of SHA-256): bound `9a7115a751dd`, parity `bf0787c68003`, replay `d8c721a98439`, tests `b6e9fdb934dc`.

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

**Replaced twice on 2027-01-01**, after two rounds of work on speed (journals 0120 and 0121). The first version of this table gave `vdot` 35 times, `spmv` 14 times and `gemv` 8 times the teacher's time.

Teachers: NumPy 2.2.6 (OpenBLAS) and SciPy 1.16.1. Release build, the same floats, 11 alternating rounds, the fastest of 25 batches in each, strictly one thread, Windows 11. Repeat the comparison with `bench/blas_vs_numpy/run.py`.

| Product | Commit `22b0193`, µs | Round 1, µs | Round 2, now, µs | Now / teacher (range) |
|---|---|---|---|---|
| `vdot`, 100 values | 1.1 | 1.0 | 0.91 | 1.06 (0.93 to 1.20) |
| `vdot`, 100,000 values | 430 | 35.5 | 22.9 | 1.98 (1.66 to 3.59) |
| `axpy`, 100 values | 1.4 | 0.87 | 0.91 | 1.00 (0.88 to 1.09) |
| `axpy`, 100,000 values | 86 | 30.5 | 29.6 | uncertain, below 1 |
| `gemv`, 100 x 100 | 13.6 | 5.1 | 2.8 | 1.41 (1.25 to 1.66) |
| `gemv`, 500 x 500 | 274 | 60.6 | 45.1 | 1.32 (1.18 to 1.42) |
| `gemm`, 32 x 32 | 3.2 | 2.8 | 2.9 | 1.42 (1.08 to 1.61) |
| `gemm`, 128 x 128 | 140 | 123 | 127 | 1.77 (1.34 to 1.90) |
| `gemm`, 512 x 512 | 9,888 | 8,690 | 8,941 | 1.97 (1.75 to 2.06) |
| `spmv`, 1,000 entries | 11.9 | 6.2 | 4.6 | 1.35 (1.11 to 1.63) |
| `spmv`, 200,000 entries | 2,559 | 805 | 798 | 5.55 (5.12 to 6.93) |
| `spmv`, 1,000, `compact` | | 6.4 | 4.2 | 1.24 (1.06 to 1.52) |
| `spmv`, 200,000, `compact` | | 369 | 205 | 1.49 (1.08 to 1.74) |

Above 1 in the last column means that ours is slower. All three versions give the same bits. The first column was measured on another day's load: `gemm` did not change, and differs there by about 10%. The paired ratios of each round are in the journals.

**Noise floor:** two runs of the same program in one round differ mostly by less than 20%, for long `axpy` by up to a factor of eight. NumPy's time for that line varied as much, so it gets no ratio.

**What it shows**
- **The exact `vdot` costs twice as much as a plain sum in NumPy**, not 30 times. For 100 values the two are equal.
- **Products of matrices take up to twice the time of NumPy.** NumPy uses fused multiply-add, which our rules exclude.
- **`spmv` should be used with `compact`** if the matrix is used more than a few times. Without it, most of the time goes into loading positions of 72 bytes.
- **Slower than round 1:** `vdot` on short vectors that nearly cancel, and on vectors with many products near 1e-310 (0.6 to 0.8; journal 0121).

Mostly one kind of data: numbers between -500 and 500, and sparse rows with 10 entries each. Journal 0121 has `vdot` on four other kinds.

## 5. Agent results

None. The agent is Phase D.

## 6. Journal and learning gate

- Journals 0112, 0118, 0119, 0120 and 0121, each with an interview version. Claims C-136, C-142, C-143, and C-144 to C-146 for the speed.
- **The learning gate was `roundings`.** You asked for the answer, so I wrote it. Study it together with the theorem `Blas.entry_bound` in `proofs/lean`.

## 7. Decisions that wait for you

1. **Speed of `spmv`:** done without a new kind of value, with `compact` and a builtin that reads once (journals 0120 and 0121).
2. **When does this go to `master`?** I recommend after 0.2.0 is published, because B3 changes the runtime.
3. **The names without an implementation** (`SparseCsr.matvec`, `SparseCsr.to_dense`, `SparseCoo.to_csr`): remove them?
4. **Negative sizes:** `Tensor.eye(-1)` never returns, `Tensor.full([-1], 1.0)` and `Tensor.linspace(0.0, 1.0, -1)` crash. Found in B3, not changed.

## 8. Risks

- **The model and the kernels can drift apart.** The bits are compared in every `verify`, and a change of the runtime needs a person.
- **The link to the fast kernels is tested, not proved.**
- **The bound is for the worst case.** Real errors are usually much smaller, so it says little about typical accuracy.

**Proposed next step:** library 3 of the prompt, `cjc-ad-rules`, beginning with a design.
