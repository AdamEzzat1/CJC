# 0118: A bound you can call

- **Date:** 2027-01-01
- **Work:** Run 2 ecosystem prompt, Phase B, library 2, step B2 (`docs/program/BLAS-DESIGN.md`)
- **Claim:** C-142
- **Code:** `lib/blas/mod.cjcl`, `lib/blas/cjc.toml`, `lib/blas/certs`
- **Tests:** `tests/test_blas_library.rs`, `tests/refs/blas.py`

## Problem

Step B1 proved how far `matmul` and `dot` can be from the exact result. But no function that a program can call said so.

## What there is now

`import blas` gives five functions.

| Function | Result | Level |
|---|---|---|
| `vdot(x, y)` | dot product, added exactly and rounded once | Bounded |
| `axpy(a, x, y)` | `a * x + y` for each element | Bounded |
| `gemv(a, x)` | matrix times vector, as a vector | Bounded |
| `gemm(a, b)` | matrix times matrix | Bounded |
| `roundings(k)` | how many roundings one of k products can meet | Tested |

The functions are thin: they call the kernels that exist, and check shapes. `+` repeats a tensor with one element, so `a * x + y` would accept a wrong `y`. `axpy` refuses it. The numeric code of the runtime did not change.

**`roundings(k)` is the number in the theorem.** A program can use it to compute the bound for its own data. Three sources agree on it: the library, Lean's definition (k = 0 to 399 and seven larger ones), and a Python script that follows every product through the sum and counts, without a formula. Its body is my answer, because Adam asked to see it.

## How a result is checked

The reference is an own version in Python, written from the description. **Before it writes a result, it compares the error with the proved bound, in exact fractions.** The library must then give the same bits. So for these inputs the bound holds for the real code, not only for the model.

- 51 pairs of vectors with up to 4,097 values: similar sizes, very different sizes, and products below the normal range.
- The largest error of an entry is 0.80 of its bound. Inputs built for it reach 0.90.
- A plain loop leaves the bound at k = 4,096. So the bound says something about our kernel, and is not simply generous.

## Checks

- All results are equal in `cjc-eval`, MIR and optimized MIR, with 1 and 8 threads.
- 14 wrong calls, such as vectors of different lengths, are errors.
- 16 planted changes of the library: 15 caught. The last one, `k < 65` for `k < 64`, changes no result.
- `cjcl pkg verify --no-cache lib/blas`: 5 functions, 0 worth less than declared. CI runs it too.

## Limits

- The proof is about a model. That the real kernel does the same is tested, and this machine uses only the AVX-512 version of it.
- The bound is small compared with S, the sum of the sizes of the products. If large products cancel, every digit can be wrong.
- Nothing is promised once a result is infinite or NaN.
- The hash in `certs/bound.toml` is written by hand: a person must agree that the proof still describes the code.
- No speed was measured. That is step B4.

## Interview version

"My library gives a matrix product together with a proved limit for its rounding error. A program can compute the limit for its own data. The proof is about a model in Lean. To connect it with the real code, an independent Python version checks each test result against the limit in exact fractions, and the library must return the same bits."

**Q: Why not simply test that errors are small?**
A: Small compared with what? The bound gives the yardstick. It also holds for inputs that nobody tried.

**Q: What is `roundings(k)` good for?**
A: It is the only part of the bound that depends on how we add. For 4,096 products it is 70; a plain loop has 4,096.

**Q: What does the level Bounded not say?**
A: That the proof covers the compiled code. It covers a model, and tests connect the two.
