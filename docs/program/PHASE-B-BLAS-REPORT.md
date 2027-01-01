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
| `axpy` | **Bounded** | the same | `3229adac583c` |
| `gemv` | **Bounded** | the same | `1d87482cb49d` |
| `gemm` | **Bounded** | the same | `65a7a437f568` |
| `spmv` | **Bounded** | the same | `ef289f32bcac` |
| `roundings` | Tested | parity, replay, tests | `e8bd20097649` |

The certificate files (first 12 digits of SHA-256): bound `500ba5249ce8`, parity `4a584565d008`, replay `208662287e2f`, tests `489c57b4cc27`.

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

- `cjcl pkg verify --no-cache lib/blas`: 4 of 4 certificates pass, 6 functions, 0 worth less than declared. `reduce` and `bastion`: also 0.
- **Replay:** 176 lines, equal to the recorded ones, in every executor and with 1 and 8 threads.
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

Teachers: NumPy 2.2.6 (OpenBLAS) and SciPy 1.16.1. Release build, the same floats, 7 alternating rounds, the fastest of 25 batches in each, one thread unless noted, Windows 11. Repeat it with `bench/blas_vs_numpy/run.py`.

| Product | Ours, µs | Teacher, µs | Median ratio (range) | Earlier run | A/A |
|---|---|---|---|---|---|
| `vdot`, 100 values | 1.7 | 1.1 | **1.44** (1.17 to 1.70) | 1.23 | 0.66 to 1.89 |
| `vdot`, 100,000 values | 576 | 16.7 | **34.54** (20.47 to 52.13) | 31.85 | 0.90 to 1.37 |
| `axpy`, 100 values | 2.1 | 1.3 | **1.78** (1.11 to 2.21) | 1.58 | 0.40 to 1.78 |
| `axpy`, 100,000 values | 126 | 534 | **0.30** (0.16 to 0.68) | 0.23 | 0.72 to 3.54 |
| `gemv`, 100 x 100 | 19.1 | 2.5 | **7.88** (5.04 to 11.31) | 6.26 | 0.63 to 1.38 |
| `gemv`, 500 x 500 | 334 | 44.2 | **7.62** (7.07 to 10.11) | 6.73 | 0.60 to 1.62 |
| `gemm`, 32 x 32 | 4.0 | 2.9 | **1.47** (1.10 to 2.09) | 1.71 | 0.67 to 1.46 |
| `gemm`, 128 x 128 | 171 | 92.4 | **1.86** (1.63 to 2.24) | 1.71 | 0.74 to 1.25 |
| `gemm`, 512 x 512 | 13,735 | 6,936 | **2.17** (1.78 to 2.64) | 1.91 | 0.73 to 1.53 |
| `spmv`, 1,000 entries | 16.2 | 4.9 | **3.72** (2.03 to 4.61) | 3.12 | 0.54 to 1.29 |
| `spmv`, 200,000 entries | 3,220 | 264 | **14.00** (8.43 to 28.65) | 14.44 | 0.20 to 1.39 |
| `gemm`, 512 x 512, all threads | 4,841 | 2,597 | **1.83** (1.44 to 1.95) | 1.58 | 0.69 to 1.01 |

A ratio above 1 means that ours is slower. The sums of the results agree to 14 digits or more.

**Noise floor:** the column A/A is the ratio of two runs of our own program in the same round. Other programs were running, so the times themselves are uncertain: mostly by less than a factor of two, in single rounds by up to five. A single ratio below 2 is uncertain too. The medians of two measurements agree better ("Earlier run").

**What it shows**
- **Products of large matrices take about twice the time of NumPy**, without FMA and with a fixed order of adding.
- **`axpy` on long vectors is faster than `a * x + y` in NumPy.** NumPy makes two new arrays for that; the reason was not examined.
- **`gemv` takes 6 to 8 times as long.** It is a product with a matrix of one column, where the fast kernels do not help.
- **`vdot` takes about 30 times as long on long vectors.** That is the price of exact adding, which you chose (decision 4 of the design). A value costs about 6 ns in `vdot` and 1.3 in `gemv`, which rounds as it adds.
- **`spmv` takes about 14 times as long on a large matrix**, about 16 ns per entry. Adding is not the reason: `gemv` has the same order of adding for 1.3 ns. I think it is mostly the reading and checking of `columns`, an array of general values, at each call; this was not measured on its own. It is still about 130 times faster than a loop in CJC-Lang.

One kind of data only: numbers between -500 and 500, and sparse rows with 10 entries each.

## 5. Agent results

None. The agent is Phase D.

## 6. Journal and learning gate

- Journals 0112, 0118 and 0119, each with an interview version. Claims C-136, C-142, C-143, and C-144 for the speed.
- **The learning gate was `roundings`.** You asked for the answer, so I wrote it. Study it together with the theorem `Blas.entry_bound` in `proofs/lean`.

## 7. Decisions that wait for you

1. **Speed of `spmv`:** leave it, or keep the checked matrix between calls? The second needs a new kind of value in the language, so it wants a design of its own.
2. **When does this go to `master`?** I recommend after 0.2.0 is published, because B3 changes the runtime.
3. **The names without an implementation** (`SparseCsr.matvec`, `SparseCsr.to_dense`, `SparseCoo.to_csr`): remove them?
4. **Negative sizes:** `Tensor.eye(-1)` never returns, `Tensor.full([-1], 1.0)` and `Tensor.linspace(0.0, 1.0, -1)` crash. Found in B3, not changed.

## 8. Risks

- **The model and the kernels can drift apart.** The bits are compared in every `verify`, and a change of the runtime needs a person.
- **The link to the fast kernels is tested, not proved.**
- **The bound is for the worst case.** Real errors are usually much smaller, so it says little about typical accuracy.

**Proposed next step:** library 3 of the prompt, `cjc-ad-rules`, beginning with a design.
