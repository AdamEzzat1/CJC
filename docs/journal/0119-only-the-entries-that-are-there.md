# 0119: Only the entries that are there

- **Date:** 2027-01-01
- **Work:** Run 2 ecosystem prompt, Phase B, library 2, step B3 (`docs/program/BLAS-DESIGN.md`)
- **Claim:** C-143
- **Code:** `csr_matvec` in `crates/cjc-runtime/src/{sparse,builtins}.rs`; `Csr` and `spmv` in `lib/blas/mod.cjcl`
- **Tests:** `tests/test_blas_library.rs`, `tests/refs/blas.py`

## Problem

A program could not multiply a sparse matrix with a vector. The builtins for sparse matrices want a sparse matrix, and no builtin makes one. A loop in CJC-Lang takes microseconds per entry.

## What there is now

A sparse matrix is a record: `Csr { values, columns, starts, cols }`, in compressed rows. `spmv(a, x)` multiplies it with a vector. The work is done by one new builtin, `csr_matvec(values, columns, starts, x)`, in both executors.

**No new way of adding.** For each row, the builtin collects the matching entries of `x`, and then calls `tree_dot_strided`, the function that defines the bits of `matmul`. So the theorem of step B1 covers `spmv` too, with k as the number of **stored entries of the row**, and not of columns. A row with 5 entries meets at most 5 roundings, however wide the matrix is.

**The record has one field more than the design said.** Without `cols`, an `x` that is too long would pass: no stored column shows how wide the matrix is.

## What it refuses

Columns outside the matrix, negative numbers, row starts that do not begin with 0, go back, or do not end at the number of values, different numbers of values and columns, and an `x` of another length. All are errors with a text that says what is wrong, not crashes.

It accepts columns in any order. If a column occurs twice in a row, both entries count, as in SciPy.

## Checks

- **30 rows against an own version in Python**, with 0 to 200 entries of three kinds of numbers. Python compares each error with the bound in exact fractions first; the library must give the same bits.
- **The definition:** 61 rows equal `gemv` of the stored entries, bit for bit.
- 17 damaged matrices or wrong vectors, each with the error that is expected.
- `cjc-eval`, MIR and optimized MIR agree, with 1 and 8 threads.
- 14 mistakes were planted in the builtin and the library. 13 were noticed. The other one accepted more columns than values, and no test had such a matrix; one has now.

## The other libraries

The runtime changed, so all certificates were renewed. Results are the same. Three proofs are renewed by hand: two of `reduce`, whose code (`accumulator.rs` and `lib/reduce`) did not change, and the one of `blas`, which names `spmv` now.

## Limits

- Level Bounded: the proof is about a model, and tests connect it with the code.
- A row that stores zeros can give other last digits than one without them, because the blocks of 64 begin elsewhere. Both are within their bounds.
- `SparseCsr::matvec` in Rust adds in another way (compensated sums). Programs cannot reach it.
- `SparseCsr.matvec`, `SparseCsr.to_dense` and `SparseCoo.to_csr` are still names without an implementation.
- One thread. Speed is step B4.

## Interview version

"I added a sparse matrix-vector product with a proved error bound, without writing a new proof. Each row collects its entries and then goes through the same summing routine as the dense product. The theorem counts products, so it holds for a sparse row as soon as k means the stored entries."

**Q: Why not reuse the sparse code that was there?**
A: It uses compensated sums. That is a different algorithm and would need its own bound.

**Q: Why does the record store the number of columns?**
A: Otherwise a vector that is too long is accepted. The result looks right, but the shapes do not fit.

**Q: What does copying the entries of x cost?**
A: One extra pass over the row in a buffer that is used again. In return there is one summing routine to trust, not two.
