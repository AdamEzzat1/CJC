# 0112: How wrong can it be?

- **Date:** 2026-12-31
- **Work:** Run 2 ecosystem prompt, Phase B, library 2, step B1 (`docs/program/BLAS-DESIGN.md`)
- **Claim:** C-136
- **Code:** `lib/blas/certs/bounds.lean`, `proofs/lean/BlasBits.lean`, `crates/cjc-cli/src/pkg/{certificate,verify}.rs`
- **Tests:** `tests/test_blas_proof.rs`, `tests/test_pkg_verify.rs`

## Problem

A matrix product rounds at almost every step. We had a bound for its error, derived by hand. A mistake there would not show in tests, because real errors are much smaller than the worst case.

## The idea of the proof

**Count the roundings.** Each rounding changes a value by at most the factor 1 + u, with u = 2^-53. A product that meets m roundings is off by at most (1 + u)^m - 1 of its size.

- In a block of 64 products the first one meets the most roundings: one for the product itself and 63 additions.
- The tree over the blocks adds one rounding per level.
- So no product meets more than m = min(k, 64) + ceil(log2(ceil(k / 64))).

**The central step:** two results with at most m roundings each, added and rounded, give one with at most m + 1. All the rest is induction.

**No real numbers.** Every float is a whole multiple of 2^-1074, and an exact product of two floats is one of 2^-2148. In this unit all values are whole numbers, and plain Lean is enough.

**Nothing is assumed about rounding.** The bounds hold for every rounding with an error of at most u. A separate theorem shows that rounding to the nearest float, ties to even, is one.

## What is proved

| Function | Bound on the error |
|---|---|
| an entry of a matrix product, k products | ((1 + u)^m - 1) S + (1 + u)^m k 2^-1075 |
| `vdot` | u abs(exact) + u (1 + u) (S + k 2^-1022) |
| `axpy`, one element | u (2 + u) abs(a x) + u abs(y) + (1 + u) 2^-1075 |

S is the sum of the sizes of the products. (1 + u)^m - 1 is at most m u / (1 - m u), the form in the books.

## Very small and very large numbers

**The theorems have no condition on the size of a product.** `entry_bound` and `vdot_bound` hold for every list; `axpy_bound` asks only that `y` is a float.

- **Underflow is covered.** A product below the normal range can lose half the smallest float, 2^-1075, and the last term of the bound counts that. 1e-200 * 1e-200 gives 0. 3e-162 * 3e-162 is about 9e-324 and gives 2 * 2^-1074, a tenth too much. Model and code agree on both.
- **Overflow is not in the model.** Floats have no upper limit there, so for 1e200 * 1e200 it gives a number and the code an infinity. The bound is about the code only if its result is finite.

## The tree of `matmul`

`matmul_fixed_tree` does not call `fixed_tree_reduce`, as the design of `reduce` said by mistake. It joins the blocks with a stack while they arrive. The result is the same tree. A test compares both for every number of blocks from 1 to 200, with data on which adding from left to right gives other bits.

## The checker

`cjcl pkg verify` now checks certificates of the kind `bound` with Lean, in the same way as proofs: no `sorry`, no own axioms, a second check by `leanchecker`.

**One rule is stricter, for every level from Tested on.** It needs a certificate of the kind `tests`, a comparison with other results. Before, a replay could stand in for it. But parity says that the executors agree, and a replay that nothing changed: **a function that always returns 0 has both.** Adam pointed this out. `cjcl pkg selftest` has two new cases, this function without and with `tests`, so 16 in all. All 60 functions of `bastion` and `reduce` have such a certificate, so no level changes. The test libraries of five test files had none; they got one, and the tests that expected the old rule were changed on purpose.

## Checks

- **The model and the Rust code give the same bits**: 76 pairs of vectors with up to 1,000 values of four kinds (similar sizes, very different sizes, products below the normal range, many ties), 10 single products near or below the smallest float, and 96 cases of `a x + y`. For `matmul`, all entries of a 5 x 21 result.
- **15 planted mistakes in the model, all noticed.** 14 break a proof. Ties to odd does not, because the bound does not depend on ties, but the table differs.
- **7 planted mistakes in the Rust kernels, all noticed**, five by the new table. The other two are found by tests in the runtime: this machine never picks the AVX2 kernel, and one line belongs to a function that `matmul` does not call.
- **With the old rule put back**, `cjcl pkg selftest` reports that the function that always returns 0 is accepted.
- **Full suite** on Windows: 13,300 passed, 0 failed, 125 ignored.

## Limits

- The proof is about a model. The link is a test, and this machine checks only the AVX-512 kernel.
- No overflow in the model. In the code an overflow gives an infinity or NaN, so a finite result was not touched by one.
- The bound is relative to S. If large products cancel, the result can be wrong in every digit and still be within the bound.
- The sign of a zero is not in the model.
- No library function uses the bounds yet; that is step B2.

## Interview version

"I proved how large the rounding error of our matrix product can be, for matrices of any size. The trick is to count how often one product gets rounded. Summing in blocks and a tree keeps that number at 70 for 4,096 products, instead of 4,096."

**Q: Why not simply measure the error?**
A: Measuring shows typical errors. A bound covers the inputs that nobody thought of.

**Q: How do you prove something about floats without real numbers?**
A: Every float is a whole multiple of one tiny unit. In that unit, everything is a whole number.

**Q: Does it hold for the vectorised code?**
A: The proof is about the simple loop. Tests show that the vectorised code gives the same bits, so the bound holds for it as far as those tests reach.
