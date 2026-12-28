# 0098: The loop that called you

- **Date:** 2026-12-28
- **Work:** Run 2 ecosystem prompt, Phase 0; found while building journal 0095
- **Claim:** C-123
- **Code:** `desugar_for_expr` and f-strings in `crates/cjc-hir/src/lib.rs`, `for len` in `crates/cjc-runtime/src/builtins.rs`
- **Tests:** `tests/test_generated_calls.rs`

## Problem

```
fn len(a: Any) -> i64 { 1 }
for x in [1, 2, 3] { print(x); }
```

In MIR this printed only 1, without a message. `cjc-eval` was right.

MIR has no `for`. The compiler writes a `while` loop that first asks for the length, and it wrote the call as `len(..)`. Nothing separated this `len` from one that the programmer wrote, so the program's own function was called.

**f-strings had the same fault.** `f"v={x}"` became a call of `to_string`. With a function of that name in the program, MIR printed `v=mine`, `cjc-eval` `v=4`.

## The change

The compiler now calls names that no program can write, because they contain a space. Casts have worked like this since journal 0082.

- Loops call `for len`, a new builtin.
- f-strings call `as String`, the one behind `x as String`. It gives the same text as `to_string`.

**Changes for programs in MIR:** the two results above. Also, `for x in ".."`, and loops over tuples or numbers, now give the same error as in `cjc-eval`: "for-in expression must be an Array, got String". Before, an empty string or tuple ran zero times and the others gave another error.

## Checks

- Six ways to have an own `len` or `to_string` (function, parameter, local, top-level, closure), with several loops, f-strings and wrong results. `cjc-eval`, MIR and `--mir-opt` agree.
- `nogc` functions may still contain such loops.
- 5 planted mistakes, all caught, one after a test was added.
- Speed: no difference found for short loops, empty loops and f-strings (release build, 12 interleaved rounds, CPU time). The measurement is coarse: the old version against itself differed by up to 11%.
- Full suite: 13192 passed, 0 failed, 125 ignored.

## Found, not changed

- **Loops over tensors:** MIR runs `for x in t` for a tensor with one dimension. `cjc-eval` refuses it. This has to be decided before MIR becomes the default.

## Interview version

"Our compiler turns a `for` loop into a `while` loop that asks for the array's length. It called the function by its ordinary name, `len`. If the programmer had a function `len`, the loop called that one and could stop early. Now the compiler uses names that cannot be written in the language."

**Q: What is the general name of this?**
A: Hygiene. Code that a compiler or macro adds must not be able to touch names of the user, and the other way round. The loop's hidden variables were already safe; the function that it called was not.

**Q: Why a space in the name and not a list of reserved words?**
A: Reserving `len` would forbid programs that are fine. A name with a space cannot come out of the lexer, so no check is needed.

**Q: How did you know to look at f-strings?**
A: By asking which other calls the compiler writes itself. There were two in that file with an ordinary name.
