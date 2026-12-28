# 0093: The same, but not equal

- **Date:** 2026-12-27
- **Work:** Run 2 ecosystem prompt, Phase 0, core blocker 6
- **Design:** `docs/program/CORE-BLOCKERS-DESIGN.md`, part 3 (approved)
- **Claims:** C-116, C-117
- **Code:** `crates/cjc-runtime/src/equality.rs`, `sum` in `crates/cjc-runtime/src/builtins.rs`, both executors
- **Tests:** `tests/test_equality_and_sum.rs`

## Problem

`[1, 2] == [1, 2]` was an error, and `assert_eq([1, 2], [1, 2])` failed with "`[1, 2]` != `[1, 2]`". Worse, two structs that both contained `Some(1)` compared as different, without an error.

There were three equality functions: one in each executor and one for `assert_eq`. Each listed the types it knew and answered `false` for the rest. So "I do not know this type" looked like "not equal".

There was also no `sum` for arrays, only for tensors.

## The change

**One function**, `equality::equal`, is behind `==`, `!=` and `assert_eq`. It returns a `Result`: two values of a type that cannot be compared are an error, at any depth. Parts follow the rule for plain values, so `1` and `1.0` are equal everywhere, and NaN and NA are equal to nothing.

**`sum`** gives an Int for Ints and otherwise the exact sum, rounded once, as `Tensor.sum` does.

**Changes for programs:** `P { x: 1 } == P { x: 1.0 }` and `assert_eq(1, 1.0)` are now true. Structs with equal enums are equal. Structs with tensors, maps or functions give an error instead of `false`.

**A changed test:** the unit test `test_values_equal` expected that Int 1 and Float 1.0 differ. The approved rule says the opposite, so that one line was changed. No other existing test was touched.

**Rejected:** `t == u` for tensors as one Bool. NumPy users expect one result per element. **Rejected:** Kahan summation for `sum`. It loses the `1` in `[1e16, 1, -1e16]`.

## Checks

- 38 pairs in both orders, in three places, and 144 pairs of plain values alone and inside an array. Everything runs in `cjc-eval`, MIR and MIR with `--mir-opt`.
- 16 planted mistakes, all caught. See the next section for the one that was not caught at first.
- 68 runs of the shipped programs print the same as before.
- Full suite: 13,164 passed, 0 failed, 125 ignored.

## A mistake in the first version

Both executors keep a list of builtin names, and `sum` was added to it like every other builtin. One planted mistake removed that entry, and no test failed. Looking for the reason showed that the entry was the mistake: a name on the list wins over a variable. A program with `let sum = |a: Any| ...` would have called the new builtin without any message, although the design promised that no program changes. The entry is gone, and four such programs are now tests.

## Found, not changed

- **The executors disagree when a parameter has a builtin's name** (also in journal 0092). With `fn g(mean: i64)`, a call `mean([4.0])` inside works in `cjc-eval` and is an error in MIR. `sum` behaves the same.
- The main file's own `sum` also replaces `sum` inside a library, as with `mean` (journal 0092).

## Interview version

"Comparing two arrays was an error, and comparing two structs with an optional value inside gave false even when they were equal. The reason was a catch-all at the end of the comparison that said false for every type it did not know. I replaced three such functions with one that returns an error for types it cannot compare."

**Q: Why is a wrong false worse than an error?**
A: An error stops the program where the problem is. A wrong false takes the other branch, and the program goes on with a wrong result.

**Q: Is `[t] == [t]` always an error if `t` is a tensor?**
A: Yes, but `[1, t] == [2, t]` is false. The comparison stops at the first difference and never reaches the tensor. The result is the same in every run.

**Q: Why does `sum` not use the same method as `mean`?**
A: `mean` uses Kahan summation, which can lose small numbers next to large ones. `sum` uses the exact method that tensors already have. Changing `mean` would change existing results, so that is a separate decision.
