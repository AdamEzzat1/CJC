# 0099: Loops over vectors

- **Date:** 2026-12-28
- **Work:** Run 2 ecosystem prompt, Phase 0; decided by Adam after journal 0098
- **Claim:** C-124
- **Code:** `for_len` in `crates/cjc-runtime/src/builtins.rs`, `exec_for` in `crates/cjc-eval/src/lib.rs`
- **Tests:** `loops_over_vectors`, `both_executors_refuse_other_tensors` in `tests/test_generated_calls.rs`

## Problem

`for x in t`, with `t` a tensor with one dimension, ran in MIR and was an error in `cjc-eval`, the default of `cjcl run`. Nobody had decided this. MIR allowed it because a loop there is an index counted up, and `t[i]` works for such tensors.

## The change

Both executors run it now. Each `x` is a Float, as with `t[i]`. A tensor with 0, 2 or more dimensions is an error in both: "for-in expression must be an Array or a Tensor with one dimension, got a Tensor with 2 dimensions". MIR said "use multi-index for tensors with ndim > 1" before, and ran zero times for the shape `[0, 3]`.

One function, `for_len`, decides what can be looped over, and both executors ask it.

**Not chosen:** looping over the rows of a matrix. It is a reasonable meaning, but another one is too (all elements), and an error can still become either later.

## Checks

- 7 programs with vectors: empty, `-0.0`, `break` and `continue`, a transposed and reshaped matrix, the variable replaced during the loop. 4 tensors with other shapes. `cjc-eval`, MIR and `--mir-opt` agree.
- 4 planted mistakes, all caught.
- Full suite: 13193 passed, 0 failed, 125 ignored.

## Found, not changed

- `cjcl check` does not know the loop variable: `for x in t { s = s + x; }` in a function gives E0106 "undefined variable `x`".

## Interview version

"A loop over a one-dimensional tensor worked in one of our two executors only. That was an accident of how the loop is translated. I allowed it in both, and moved the decision into one function that both of them call."

**Q: Why not refuse it in both?**
A: It is what people expect from a vector, and programs that ran in MIR keep working.

**Q: Why are matrices an error?**
A: It is not clear whether `x` should be a row or a number. An error can become a feature later; a wrong guess cannot be taken back without changing results.

**Q: What keeps the executors the same from now on?**
A: They share the function that decides, and the tests run each program in both and compare.
