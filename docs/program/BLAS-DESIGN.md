# Phase B, library 2: `blas` (vector and matrix products with proven error bounds)

Date: 2026-12-31. Source: Run 2 prompt, Phase B, item 2 (`cjc-blas`): "dot, axpy, GEMV, GEMM, SpMV, each Bounded (LAProof-style), with bounds holding for the optimized kernel." **Approved by Adam on 2026-12-31, with all five recommendations.**

## 1. In one minute

Four of the five functions exist already as fast kernels in Rust, and their error bounds are derived by hand. The new library gives them names and proves the bounds in **Lean, without a new tool**. The hard step of that proof was tried for this design, and it works. The fifth, the sparse product, has no base at all: today a program cannot even create a sparse matrix.

## 2. What exists

| Function | Kernel today | Bound by hand (`docs/spec/ACCURACY-BOUNDS.md`) |
|---|---|---|
| dot | builtin `dot`: rounds each product, then adds them exactly | half an ulp of the result + u S |
| axpy, `a * x + y` | the tensor operators | none written; two roundings per element |
| GEMV, matrix times vector | only by turning the vector into a matrix; `matmul` refuses a tensor with one dimension | as for `matmul` |
| GEMM, matrix times matrix | `matmul`, on the fixed tree, with AVX2 and AVX-512 versions | g(m) S, with m = min(k, 64) + ceil(log2(ceil(k / 64))) |
| SpMV, sparse matrix times vector | **none that a program can reach** | none |

u is 2^-53, S is the sum of the sizes of the products, k is their number, and g(m) is about m u. So m counts the roundings that one product can meet.

**Sparse matrices.** `sparse_transpose`, `sparse_matmul` and others want a sparse matrix, but no builtin makes one. `SparseCsr.matvec`, `SparseCsr.to_dense` and `SparseCoo.to_csr` stand in the lists of both executors, and nothing is behind them. Only Rust tests build sparse matrices.

**Speed today** (release build, three short runs on a busy machine, so read them as sizes; NumPy 2.2.6 with OpenBLAS on one thread):

| Operation | CJC-Lang | NumPy |
|---|---|---|
| dot, 100,000 values | 6.2 to 8.5 ns per value | 0.6 to 1.9 |
| the same with `matmul` | 1.9 to 3.3 | |
| axpy, 100,000 values | 2.3 to 4.0 | 13 to 18 |
| GEMV, 500 x 500 | 1.6 to 2.8 ns per entry | 0.3 to 0.4 |
| GEMM, 500 x 500 | 4.4 to 8.3 ms, may use several threads | 11 to 12 ms, one thread |
| SpMV as a loop in CJC-Lang | 1200 to 4900 ns per nonzero | not measured |

## 3. How can a bound be proved?

| Way | For | Against |
|---|---|---|
| **Lean** | works for every length; no new tool; `cjcl pkg verify` runs it already | the bound is about a model of the kernel |
| Gappa or FPTaylor | made for rounding errors | they check a formula of a fixed size. For "every length" one needs an induction, so Lean or Coq anyway. Not installed |
| Stay at Tested | no work | misses the point of the library |

**I recommend Lean.** Gappa or FPTaylor can become useful for library 4 (`log1p`, `sigmoid`), where the formulas are short and fixed.

**Tried for this design.** Floats are multiples of 2^-1074, and exact products of two floats are multiples of 2^-2148. So everything is a whole number, and the bound needs no real numbers. The central step says: *if two results have met at most m roundings each, their rounded sum has met at most m + 1.* Lean 4.36.0 accepts it, about 40 lines, with the axioms `propext` and `Quot.sound` only. The rest is induction over the block of 64 and over the tree.

**The rounding is not an assumption in the model.** The theorem holds for every rounding with error at most u. A second theorem shows that rounding to the nearest float, ties to even, is one of them. That the processor rounds like this is an assumption.

## 4. What the library exports

| Function | Returns | Bound that gets proved |
|---|---|---|
| `vdot(x, y)` | the exact sum of the rounded products, rounded once | half an ulp of the result + u S |
| `axpy(a, x, y)` | `a * x + y`, element by element | two roundings on the product, one on `y` |
| `gemv(A, x)` | matrix times vector, as a vector | m roundings, m as above |
| `gemm(A, B)` | matrix times matrix | the same |
| `spmv(A, x)` | sparse times dense; A is a record of values, columns and row starts | the same, where k is the number of nonzeros **of that row** |
| `roundings(k)` | m, so that a program can compute the bound for its own data | exact; Tested |

- All bounds also have a tiny term for products below the normal range.
- **When does a bound count? When all inputs and the result are finite.** An overflow on the way gives an infinity or NaN, and these never turn back into a number. So a finite result shows that there was none. Example: 1e308 + 1e308 - 1e308 - 1e308 gives `inf` with `gemm`. `vdot` gives the right answer 0, because it adds exactly.
- **A small error compared with S is not a small error compared with the result.** If large products cancel, nearly all digits can be wrong. The scope of each function says so.
- **Underflow is inside the bounds, overflow is not** (added on 2026-12-31). The theorems have no condition on the sizes of the products. 1e-200 * 1e-200 gives 0, and 3e-162 * 3e-162 is off by a tenth; the tiny term k 2^-1075 covers both. For 1e200 * 1e200 the model gives a number, and the code an infinity.
- `vdot` and `gemm` can differ in the last digits for the same row and column. The name `dot` stays with the builtin.
- No `alpha` and `beta` as in the old Fortran interface: `axpy` does that.

**The limits, as they stand in `cjc.toml` since step B2** (added on 2026-12-31):

- `scope` of `gemm`, `gemv` and `spmv`: "... Off by at most ((1 + u)^m - 1) S + (1 + u)^m k 2^-1075, where S is the sum of the sizes of the k products, m = roundings(k) and u = 2^-53. This is small compared with S, not with the result: if large products cancel, every digit can be wrong. Products below the normal range can be lost entirely: 1e-200 * 1e-200 gives 0. Beyond the largest float the result is an infinity or NaN, and the bound says nothing. Proved in Lean about a model of the kernel; tests compare the model with it."
- `vdot` and `axpy`: the same sentences with their own bounds.
- `assumptions` of all: "all inputs are finite", "the result is finite", "the processor rounds to the nearest float, ties to even, and does not replace numbers below the normal range by 0".

## 5. SpMV: where does it run?

| Option | For | Against |
|---|---|---|
| **One new builtin `csr_matvec`** (values, columns, starts, x) | a real kernel; a plain Rust loop over each row, summed on the same tree as `matmul` | a new primitive, in both executors |
| All in CJC-Lang | no new builtin | microseconds per nonzero |
| Make sparse matrices usable everywhere | serves the eigenvalue solvers too | a larger piece of its own; `SparseCsr::matvec` uses compensated sums, so it needs another bound |

**I recommend the first.** It checks its input: starts in order, columns in range, equal lengths. A loop in CJC-Lang stays in the tests, as the definition that the builtin must match bit for bit.

The three names without an implementation should go, or get one. That is a separate small fix, unless you want it here.

## 6. Which level?

A bound proved in Lean fits two of our levels: **Bounded** ("a machine-checked error bound on the implementation, LAProof-style") and **Proven-Model** ("a theorem about a model"). LAProof itself is such a proof, in Coq.

**I recommend Bounded.** It tells the reader the most important thing: the result is not exact, but the error has a proven limit. `sum_exact` is Proven-Model because it promises the exact answer. In our order Bounded is also the lower one, so nothing is overstated.

For that, `cjcl pkg verify` has to accept a certificate of the kind `bound` that Lean checks. Today this kind always says "no tool for bounds is in use yet". A comparison with other results is needed too, as for every level from Tested on. Parity is needed as well, and a change of the runtime needs a person.

**"Holding for the optimized kernel".** The AVX2 and AVX-512 kernels, the tiles and the threads give the bits of the simple loop. That is tested, not proved (ADR-0059). So the bound holds for them as far as these tests reach, and the scope says it.

## 7. Tests

- **Same bits** as an independent version in Python, for lengths around 64, 128 and 4,096, where blocks and tree change shape.
- **The error against exact fractions** stays below the bound, also for inputs built to come close to it. The known worst case reaches 0.98 of it.
- **A plain loop breaks the bound** at k = 4,096. This shows that the bound says something about our kernel.
- `axpy` and `spmv` in every executor, with wrong shapes and damaged sparse input.
- **Planted mistakes** in the kernels, the library and the Lean model.

## 8. Steps

Each ends with tests, planted mistakes, a journal entry and your OK.

| Step | Content |
|---|---|
| B1 (built, journal 0112) | The Lean proof of the bounds, and `cjcl pkg verify` accepts Lean for the kind `bound`. No numeric code changes |
| B2 (built, journal 0118) | `lib/blas` with `vdot`, `axpy`, `gemv`, `gemm`, `roundings`; references, certificates, level Bounded |
| B3 (built, journal 0119; the record also has `cols`, the number of columns) | The builtin `csr_matvec` and `spmv`. The runtime changes, so all certificates are renewed, and a person confirms the two proofs of `reduce` |
| B4 (built, `PHASE-B-BLAS-REPORT.md`) | Speed against NumPy and SciPy with a noise floor, and the closing report. Then I stop |
| After B4 (journal 0120) | `vdot`, `gemv`, `axpy` and `spmv` made faster with the same bits; `compact(a)` for sparse matrices that need less memory |
| A second round (journal 0121) | faster again with the same bits: new builtins `matvec` and `pack_positions`; `compact` packs positions into 4 bytes; fields of records are read without a copy |

## 9. Decisions for you

| # | Question | Options | Recommended |
|---|---|---|---|
| 1 | What proves the bounds? | Lean; or install Gappa or FPTaylor | **Lean** |
| 2 | Which level? | Bounded; or Proven-Model | **Bounded** |
| 3 | Where does SpMV run? | a new builtin; all in CJC-Lang; or leave it out for now | **A new builtin** |
| 4 | Which dot product? | the exact adding of the builtin, more accurate; or the tree of `matmul`, two to three times faster and equal to `gemm` | **The builtin** |
| 5 | Pull request | a new branch and pull request on top of number 24; or the same one | **A new one** |

## 10. For you to write

`roundings(k)`, about six lines: how many roundings can one of k products meet? `min(k, 64)` inside the block, plus the depth of the tree over `ceil(k / 64)` blocks. The tests compare it with a count in Python, and the Lean theorem uses the same number. You can also ask for the answer.

## 11. Risks

- **The model and the kernel can drift apart**, as with `reduce`. The bits are compared again in every `verify`.
- **The link to the fast kernels is tested only.** A proof would need a model of the vector instructions.
- **The bound is for the worst case.** Real errors are usually much smaller, so it says little about typical accuracy.
- **SpMV is the largest unknown**, because everything about it is new. It comes last, so it cannot hold up the other four.
- **Three pull requests in a row** wait on each other (23, 24, and this one). Each further one makes merging harder.
