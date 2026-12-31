# Phase B, library 1: `reduce` (exact and reproducible sums)

Date: 2026-12-30. Source: Run 2 prompt, Phase B, item 1 (`cjc-reduce`). **Approved by Adam on 2026-12-30, with all four recommendations.** R1 (journal 0107), R2 (journal 0108) and R3 (journal 0109) are built.

## 1. In one minute

The exact sum exists already, in Rust, and it is as fast as the compensated one. The new library gives it a name, says exactly what it promises, and proves that. The hard question is not the sum. It is how to tie a proof to the Rust code (section 5).

## 2. What exists

| Piece | State |
|---|---|
| `BinnedAccumulatorF64` (`crates/cjc-runtime/src/accumulator.rs`) | Adds floats as one long integer, 68 limbs of 32 bits, and rounds once at the end. So the order cannot matter |
| Builtin `sum`, `Tensor.sum` | use it |
| Builtin `mean` of an array | does **not** use it; see 3.2 |
| `fixed_tree_reduce` | the tree whose shape depends only on the number of values. `matmul` does **not** call it (corrected on 2026-12-31): `matmul_fixed_tree` joins blocks of 64 with a stack of its own, which gives the same tree. Tests compare the two |
| `proofs/lean/CJCProofs/FixedTree.lean` | proves that the tree's result does not depend on the scheduler. About a model; a test compares the tree shapes with Rust |
| Proof of the exact sum | none, only the argument in a comment |
| Kani, Aeneas, Gappa, FPTaylor | not installed |

**Measured on 2026-12-30** (Windows 11; the runs were short, so read them as sizes, not as benchmarks):

- **Correct:** 300 lists that are hard to add (up to 27 values, sizes from 1e-300 to 1e300, much cancelling) give the bits of Python's `math.fsum`, in `cjc-eval` and in optimized MIR.
- **Fast enough**, 1 million values, release build, median of 15:

| Sum | Time per value |
|---|---|
| plain loop | 1.1 ns |
| compensated (Kahan) | 4.6 ns |
| exact | 4.4 ns |

- An exact sum written only in CJC-Lang (Shewchuk's method, 40 lines) gives the same bits. It needs about 8 µs per value with `--mir-opt`, several hundred times as much as the builtin.

## 3. Two faults found on the way

### 3.1 A sum with an infinity can become finite
The accumulator counts infinities in 32 bits. `merge` adds the counts. An accumulator with one infinity, merged with its own copy 32 times, has 2^32 of them: the counter is 0 again and the result is `4294967296` instead of `inf` (reproduced in a release build; a debug build stops with an error). No program will do this by accident. But a proof of "exact for every input" would be false.

**Fix:** the counters stop at their maximum. No other result changes.

**Found while fixing it:** the f32 accumulator counts the values in each bin in the same way and skips a bin with count 0. There, 2^32 ordinary values would be lost. It is fixed too.

### 3.2 `mean` of an array is not the sum divided by the number
For `[1.0, 1e100, 1.0, -1e100]` the sum is 2, `Tensor.mean` gives 0.5, and `mean` of the array gives **0**. It uses the compensated sum. `weighted_mean` with equal weights gives 0.5.

**Proposed:** `mean` of an array uses the exact sum too. The two cost about the same. It changes the last digits of some results, so it is your decision (question 3).

## 4. What the library exports

Folder `lib/reduce`: one module, its manifest and its evidence. The package is called `reduce`, because `import cjc-reduce` does not parse.

| Function | Promise | Level now | Level at the end |
|---|---|---|---|
| `sum_exact(xs)` | the exact sum, rounded once to the nearest float, ties to even; does not depend on the order | Tested | Proven-Model, then see section 5 |
| `mean_exact(xs)` | that sum divided by the number of values: two roundings, so **not** always the nearest float to the mean | Tested | Tested |
| `reduce_tree(xs, f)` | `f` applied in the fixed tree; the shape depends only on the number of values | Tested | Proven-Model |
| `sum_tree(xs)` | plain sums of blocks of 64, joined in the tree: the bits of one entry of `matmul` | Tested | Tested |

**Rules for special values** (they become part of the scope):
- NaN gives NaN; `inf` with `-inf` gives NaN; one kind of infinity gives itself.
- An empty list gives 0.0, and so does a list of `-0.0`.
- Whole numbers are turned into floats first, which is exact up to 2^53. The builtin `sum` keeps them whole and wraps around at 64 bits, so it is not used for them.

**Not here:** an exact `dot`. The builtin rounds each product once, and `dot` belongs to `cjc-blas`.

## 5. What can be proved

**The theorem** (Lean, only `propext` and `Quot.sound`): for finite inputs, adding to the limbs, carrying and merging keep the integer that the limbs stand for. So the final integer is the exact sum, in any order. The last step returns a nearest float, and the even one of two.

It is about integers, not about floats. That is why it should fit in core Lean, without Mathlib. The rounding step is the part most likely to be hard.

**Proven-Model** needs this theorem and a test that compares the model with the Rust code, as for the fixed tree. That is reachable with what is installed.

**Proven-Code** needs a link to the Rust code that a machine checks. Your prompt sets it as the target for `sum_exact`. The ways:

| Way | What it gives | Price |
|---|---|---|
| **Kani** | checks the real Rust function `add` for *every* float, one step at a time; Lean then goes from one step to n steps | new tool, runs on Linux and macOS, so in CI or a container and not on this machine directly. The statement about one step exists twice, in Rust and in Lean, and a person must see that they agree. The final rounding may be too large for it |
| **Aeneas** | translates the Rust code to Lean, the closest link | new tools in OCaml and Rust. As far as I know its Lean library needs Mathlib, and with that `Classical.choice`, which our check refuses. Both need a look before anything is decided |
| **Own translator** from CJC-Lang to Lean | links proofs to `.cjcl` code, useful for every later library | our translator would be part of what must be trusted. It says nothing about the Rust builtin, and `sum_exact` in CJC-Lang is several hundred times slower |

**I propose:** first Proven-Model, with no new tool. Then a small trial of Kani on `add` alone, and you decide with its result. Until then the manifest says Proven-Model and not more. `cjcl pkg` cannot give Proven-Code today at all, on purpose.

## 6. Tests

- **Teacher:** Python's `math.fsum`, on thousands of random lists. It is in the standard library, so nothing is installed. It raises an error for `inf` with `-inf`; there the rules of section 4 count.
- Order, chunks and merge trees at random; subnormal numbers; ties; sums that overflow in the middle but not at the end.
- `sum_tree` against `matmul`, bit for bit. `reduce_tree` against the shapes that Lean prints.
- Parity of `cjc-eval`, MIR and optimized MIR with 1 and 8 threads (`cjcl pkg attest`).
- Planted mistakes in the library, the accumulator and the model.

## 7. Steps

Each ends with tests, planted mistakes, a journal entry and your OK.

| Step | Content |
|---|---|
| R1 | The counter of infinities; `mean`, if you agree. After that all certificates of Bastion are renewed, because the runtime changes |
| R2 | `lib/reduce` with manifest, references and evidence: everything Tested |
| R3 | The Lean proof and its comparison with the Rust code: `sum_exact` and `reduce_tree` become Proven-Model |
| R4 | The trial of Kani, and a report. Then I stop |

## 8. Decisions for you

| # | Question | Options | Recommended |
|---|---|---|---|
| 1 | Where does the exact sum run? | the Rust builtin behind a small library function; or all in CJC-Lang | **Rust builtin.** Same bits, several hundred times faster |
| 2 | How far now? | Proven-Model, then a trial of Kani; or install a tool for Proven-Code first | **Proven-Model first.** The Lean theorem is needed in every case |
| 3 | `mean` of an array | use the exact sum; or leave it | **Use it.** Then `mean(xs)` agrees with `sum(xs) / n` and with tensors. Some last digits change |
| 4 | Pull request | a new branch and pull request on top of number 23; or the same one | **A new one.** Your prompt asks for one per library, and number 23 is large |

## 9. For you to write

`reduce_tree` is about eight lines, and it is the function that the Lean theorem describes: split at the largest power of two below n, reduce both sides, join left and right in this order. Everything around it will be ready, with tests that compare your tree with the shapes from Lean. You can also ask for the answer.

## 10. Risks

- **The model and the code can drift apart.** The certificate counts only for one exact runtime, and the comparison runs again in `verify`.
- **"Exact" is easy to misread.** The sum is exact for the floats that are given. `0.1` is not one tenth, so ten times `0.1` gives 1 only because of the rounding at the end.
- **The rounding proof may take much longer than the rest.** If so, I say it, and the scope covers only the part that is proved.
