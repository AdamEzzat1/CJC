# 0120: The same bits, sooner

- **Date:** 2027-01-01
- **Work:** Run 2 ecosystem prompt, Phase B, library 2, after step B4: the slow products of `lib/blas`, as A/B designs
- **Claims:** C-145, C-144
- **Code:** `crates/cjc-runtime/src/{accumulator,fixed_tree,sparse,tensor,builtins}.rs`, `lib/blas/mod.cjcl`
- **Tests:** the unit tests in these files, `tests/test_blas_library.rs`

## Problem

The report of step B4 showed that `vdot` takes 30 times as long as NumPy, `spmv` 14 times and `gemv` 7 times. Here A is the code as it was. B has to give **the same bits**, so the accuracy and the proofs stay as they are, and only time and memory may change.

## The five products

| Product | A | B | Kept |
|---|---|---|---|
| `vdot` | every product goes into the exact adder | a quick sum that also knows how far off it can be; the exact adder only if that leaves a doubt | **B** from 256 values |
| `gemv` | `matmul` with a matrix of one column, one row at a time | 8 rows side by side, each with its own tree | **B** |
| `axpy` | `a * x + y` with two operators | the builtin `fused_axpy`, one pass | **B** |
| `spmv` | reads the positions, checks them, copies the entries of `x`, then adds | one pass, which checks each position as it is used | **B** |
| `gemm` | tiles | tiles on copied, packed panels | **A**: packing gave 4 to 12% on large matrices, inside the noise, and lost 7% at 256 |

**How can a quick sum give the exact answer?** Each addition also computes its own rounding error, exactly. Only the sum of these small errors is rounded, and its error has a limit, `off`. So the exact sum lies between `result - off` and `result + off`. If both ends round to the same float, that float is the answer, and nothing else can be. If not, A decides. With random numbers that was needed in 3 of 20,000 cases at 1,000 values.

**New: `compact(a)`.** A sparse matrix holds its positions in arrays of general values, 80 bytes per entry together with the number. `compact` puts them into tensors, 16 bytes per entry, and `spmv` reads those twice as fast. The matrix stays the same, and both forms work.

## Measured

Release, Windows 11, i7-11390H, strictly one thread, 9 alternating rounds, NumPy 2.2.6 and SciPy 1.16.1 in the same rounds. Above 1 in "A / B" means that B is faster; below 1 in "B / teacher" means that ours is faster than the teacher.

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

**Where B is not better**
- If nearly everything cancels, `vdot` needs both ways: 16 to 37% slower than before.
- Peak memory of `axpy` is the same. The operators already write into the temporary (ADR-0066).
- `compact` shrinks what a program keeps. While the matrix is built, the arrays still exist, and the peak is the same.
- `gemm` stays at about twice the time of NumPy. NumPy uses fused multiply-add, which rounds differently, and our rules exclude it. A already runs near the limit without it.

## Three corrections on the way

- **`axpy` was 16% slower on 100 values at first.** In Rust it was faster, but calling a builtin by name costs more than two operators. The library also checked the shapes, which the builtin does itself. Without the second check it is 1.35 times as fast as A. Only a measurement through the language showed this.
- **"One thread" needs two settings.** `RAYON_NUM_THREADS=1` stops to hold after about two seconds of load, and `--threads 1` alone only begins then. `--threads 1 --no-adaptive` is strict. The benchmark uses that now. The earlier numbers were near to one thread, but this was luck.
- **One line of the quick sum did nothing.** It added the smallest float to `off`. Where that could matter, all errors are so small that they are added exactly. It is removed.

## Checks

- **Same bits as A** on 60,000 pairs of vectors, 3,000 products with a vector and 300 matrix products, with NaN, infinities and heavy cancelling.
- New tests for sums next to the middle between two floats, where one wrong `off` changes the result, for errors that cancel, for bands of rows, and for both register widths.
- 20 planted mistakes, all noticed. One was not at first: the sizes of the errors without their absolute value. A test covers it now.
- The certificates of the three libraries are renewed. The one proof in question, for `axpy`, still fits: one multiplication and one addition per element.

**An existing test changed:** four error texts of `spmv`, because the builtin now checks while it reads. The same inputs are errors.

## Interview version

"I made our dot product ten times faster without changing a single bit. It was slow because it adds exactly. Now it adds quickly and keeps a proven limit for its error. If the whole range rounds to one number, that is the exact answer. Otherwise it falls back to the slow way, which almost never happens with ordinary data."

**Q: Why not just accept a faster, less accurate sum?**
A: The library promises one correct rounding. With the limit we get the speed and keep the promise.

**Q: Why did a faster kernel make the function slower?**
A: For 100 values the call costs more than the arithmetic. I had measured the kernel alone. Measuring through the language showed it.

**Q: Why are you still twice as slow as NumPy for matrices?**
A: NumPy multiplies and adds in one step with one rounding. That gives other bits, and processors without it could not repeat them.
