# 0108: `reduce`, a library for sums that do not depend on luck

- **Date:** 2026-12-30
- **Work:** Run 2 ecosystem prompt, Phase B, library 1, step R2 (`docs/program/REDUCE-DESIGN.md`)
- **Claim:** C-133
- **Code:** `lib/reduce/mod.cjcl`, manifest `lib/reduce/cjc.toml`, evidence `lib/reduce/certs/`
- **Tests:** `tests/test_reduce_library.rs`, references by `tests/refs/reduce.py`

## Problem

The exact sum and the fixed tree of `matmul` were in the runtime, but a program could not see what they promise. The tree could not be used from CJC-Lang except through `matmul`.

## The library

| Function | Promise |
|---|---|
| `sum_exact(xs)` | the exact sum, rounded once to the nearest float; the order does not matter |
| `mean_exact(xs)` | that sum divided by the number of values; two roundings |
| `reduce_tree(xs, f)` | combines the values with `f` in a tree whose shape depends only on their number |
| `sum_tree(xs)` | the bits of one entry of `matmul` |

All four are declared Tested. The manifest gives the rules for NaN, infinities, `-0.0` and empty arrays.

**The tree.** The private function `combine` splits `n` values so that the left part has the largest power of two **below** `n`: 4 of 5, and also 4 of 8. It does the same with both parts and joins them, left first. If the left part could have all `n` values, the function would call itself forever.

**Whole numbers** are turned into floats before they are added. The builtin `sum` keeps them whole and wraps around at 64 bits, so `sum_exact` does not use it.

## Checks

- `sum_exact` and `mean_exact`: 10,000 random lists have the bits of Python's `math.fsum`, and of that divided by `n`, in plain and in optimized MIR. This was run once. The 200 lists of journal 0107 are a permanent test, also in `cjc-eval`.
- `reduce_tree`: the trees that Lean printed for 1 to 64 values, and those of the Rust function for 14 sizes up to 700.
- `sum_tree`: the bits of `matmul` for 14 sizes up to 1,000.
- `cjcl pkg verify lib/reduce`: 85 lines are equal in the three executors with 1 and 8 threads, and 77 calls match their references bit for bit. CI runs it too.
- 22 planted mistakes in the library. 21 are caught. The other one adds `b + a` instead of `a + b`, which gives the same bits.
- Full suite: 13291 passed, 0 failed, 125 ignored.

## Limits

- Tested, not proved. The Lean proof is the next step.
- `sum_exact` is exact for the floats that it gets. `0.1` is not exactly one tenth.
- `mean_exact` and the builtin `mean` treat `NA` differently: `mean` skips it without a message, `mean_exact` stops with an error.
- `sum_tree` counts `true` as 1.
- The cost of the library's own calls was not measured. `reduce_tree` calls `f` once for each value but the first, so for sums `sum_exact` is the one to use.

## Interview version

"I wrote a small library for sums that come out the same on every machine. One function adds without any rounding until the end. Another combines values in a fixed tree, so the grouping never depends on the number of threads. Each function says in a file what it promises and how that was checked."

**Q: Why does the grouping of a sum matter?**
A: Floats round after each addition. Another grouping rounds in other places, so the last digits differ.

**Q: Why a power of two on the left, and not the middle?**
A: The left part then keeps its shape when more values come. So `matmul` can join blocks as they arrive and still get the same tree.

**Q: Why have both an exact sum and a tree?**
A: The exact sum works only for adding floats. The tree works for any function, for example one that joins texts, and it matches `matmul` bit for bit.
