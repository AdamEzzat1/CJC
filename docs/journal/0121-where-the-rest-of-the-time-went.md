# 0121: Where the rest of the time went

- **Date:** 2027-01-01
- **Work:** Run 2 ecosystem prompt, Phase B, library 2: a second round of A/B designs, with the result of journal 0120 as the new A
- **Claims:** C-146, C-144
- **Code:** `crates/cjc-runtime/src/{accumulator,fixed_tree,sparse,builtins}.rs`, `crates/cjc-eval/src/lib.rs`, `crates/cjc-mir-exec/src/lib.rs`, `lib/blas/mod.cjcl`
- **Tests:** the unit tests in these files, `tests/test_blas_library.rs`

## Problem

After journal 0120 our products still took 1.2 to 5 times as long as those of NumPy and SciPy. The task: a new B, faster again, with the same bits.

## What took the time

| Product | Where the time went | B |
|---|---|---|
| `vdot` | the quick sum did six additions per product to learn its own error | three: each lane starts at a large number, so the error is easier to find and its limit is known in advance |
| `gemv`, kernel | 8 rows side by side | 16 rows with AVX2, where the processor has it |
| `gemv`, call | seven steps in the language around one product | one new builtin, `matvec(a, x)` |
| `spmv`, compact | whole numbers read back out of floats | 4 bytes per position, packed by the new builtin `pack_positions` |
| `spmv`, call | each `a.field` copied **the whole record** first | both executors read the field where it is |

**The last row helps every program with records.** `a.cols` copied the record with all its names and values, and then took one of them. Nothing in the result showed this. Only measuring single steps did.

**Why may the lanes start at a large number?** Next to 1.5 * 2^e all floats have the same spacing. If 2^e is far above the sum of all products, each lane stays in that region. Then two subtractions give the exact error of each addition, and it is at most half a spacing. Before, the size of every error had to be added up to get the limit. The idea is from the indexed sums of Demmel, Ahrens and Nguyen (ReproBLAS).

## Measured

Release, Windows 11, i7-11390H, strictly one thread, 11 alternating rounds, NumPy 2.2.6 and SciPy 1.16.1 in the same rounds. A is commit `7e56c7a`.

| Product | A, µs | B, µs | A / B (range) | B / teacher (range) | B / B |
|---|---|---|---|---|---|
| `vdot`, 100 values | 1.01 | 0.91 | **1.10** (1.03 to 1.21) | 1.06 (0.93 to 1.20) | 0.85 to 1.17 |
| `vdot`, 100,000 values | 35.5 | 22.9 | **1.57** (1.10 to 1.65) | 1.98 (1.66 to 3.59) | 0.80 to 1.11 |
| `gemv`, 100 x 100 | 5.1 | 2.8 | **1.84** (1.76 to 2.01) | 1.41 (1.25 to 1.66) | 0.80 to 1.08 |
| `gemv`, 500 x 500 | 60.6 | 45.1 | **1.34** (1.28 to 1.48) | 1.32 (1.18 to 1.42) | 0.86 to 1.05 |
| `spmv`, 1,000 entries | 6.2 | 4.6 | **1.34** (1.20 to 1.43) | 1.35 (1.11 to 1.63) | 0.89 to 1.10 |
| `spmv`, 200,000 entries | 805 | 798 | 1.04 (0.88 to 1.22) | 5.55 (5.12 to 6.93) | 0.90 to 1.09 |
| `spmv`, 1,000, `compact` | 6.4 | 4.2 | **1.59** (1.37 to 1.92) | 1.24 (1.06 to 1.52) | 0.75 to 1.17 |
| `spmv`, 200,000, `compact` | 369 | 205 | **1.85** (1.55 to 2.26) | 1.49 (1.08 to 1.74) | 0.69 to 1.40 |
| `axpy`, 100 values | 0.87 | 0.91 | 0.98 (0.91 to 1.04) | 1.00 (0.88 to 1.09) | 0.83 to 1.13 |
| `gemm`, 128 x 128 | 123 | 127 | 1.00 (0.95 to 1.05) | 1.77 (1.34 to 1.90) | 0.78 to 1.05 |
| `gemm`, 512 x 512 | 8,690 | 8,941 | 0.98 (0.91 to 1.07) | 1.97 (1.75 to 2.06) | 0.85 to 1.06 |
| 50 reads of a field | 29 | 13 | **2.2** (2.2 to 2.4) | | |

`axpy` and `gemm` are as before; they show the noise. Reading a field is also 1.9 times as fast with the default executor.

**Memory:** a stored entry of a compact matrix takes 12 bytes, before 16, and 80 without `compact`. The peak while the matrix is built is the same.

**Where B is slower than A**
- Vectors of 64 to 200 numbers that nearly cancel: 0.8. B tries the quick sum from 64 values on, A from 256.
- Vectors of only tiny products, near 1e-310: 0.6 from 300 values on.
- A bell curve with 1,000 values, which has many such products: 0.8. With 100,000 it is 0.85 to 1.05.

**What is left**
- `gemm`: NumPy uses fused multiply-add, which our rules exclude.
- `spmv` without `compact`: the positions are general values of 72 bytes each, and most of the time goes into loading them.
- `vdot`: three additions per product, where NumPy needs one.

## Two corrections on the way

- **The first version was ten times slower if everything cancelled exactly.** It always assumed some error, so a result of exactly 0 was never decided. A had known that whole numbers add without error. Now the bits of all errors are collected, and if all are 0, the limit is 0. My first measurement had only ordinary numbers and did not show this.
- **The first cure for tiny products was worse than the problem.** I sent them straight to the exact adder, and that is the slowest of all ways for them. It is taken out.

## Checks

- **Same bits as A** on all measured products. The final code also has the bits of the exact sum on 144,000 pairs of vectors, and of the written definition on 6,000 dense and 6,000 sparse matrices, with NaN, infinities and cancelling.
- New tests: sizes that grow and shrink along the vector, whole numbers that cancel, zeros with a sign, records read by both executors, packed positions that are damaged.
- 27 planted mistakes: 24 noticed at once. One was a gap, and a test covers it now: a product of `-0.0` leaves `-0.0` as its error, which must count as no error. One showed a needless line, which is removed. One is no mistake: starting a lane at 2^e is correct too, only harder to explain.
- The certificates of the three libraries are renewed.

**Existing tests changed**
- One error text of `spmv`: `x` with two dimensions now gets the message of the builtin. It stays an error.
- The tests for `compact` with positions in tensors are now tests with packed positions. `compact` is not released yet, so no program depends on the old form.

## Interview version

"After the first round I asked where the rest of the time went, and measured single steps. For small sparse products much of it was not arithmetic: reading one field of a record copied the whole record. I fixed that for every program. The dot product got half as fast again by starting each sum at a large number, which makes its rounding error easy to find."

**Q: Does starting at a large number not destroy the small digits?**
A: They move into the error, and two subtractions give that error exactly. The sum and the errors together still hold everything.

**Q: How did you find the case that became ten times slower?**
A: I measured the worst cases on purpose: everything cancels, all numbers are tiny, a bell curve. Ordinary random numbers showed only a gain.

**Q: Why not take the library that is twice as fast?**
A: Its result depends on the processor and on the number of threads. Ours has the same bits everywhere, and for `vdot` it is the exact sum, rounded once.
