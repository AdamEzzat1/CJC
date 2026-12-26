# 0081: Method calls in register code

- **Date:** 2026-12-26
- **Work:** MIR types, step 4b (`docs/program/MIXED-CODE-DESIGN.md`)
- **Claims:** C-103
- **Decision record:** ADR-0069, section "Method calls (step 4b)"
- **Code:** `crates/cjc-mir/src/regcode.rs`, `crates/cjc-mir-exec/src/regexec.rs`
- **Tests:** `tests/regcode_values.rs`, `tests/small_allocations.rs`, `cjc-difffuzz values`
- **Evidence:** `bench_results/mir_types_step4b/`

## Problem

After step 4a, a method call such as `t.sum()` still kept a whole function in the interpreter. For 55 functions in the programs of this repository it was the only obstacle.

## The change

- `x.m(..)` is compiled. The arguments are evaluated first, then the receiver, then the interpreter's own `dispatch_method` runs. That is the interpreter's order.
- `t = t.set(i, x)` writes in place, as in the interpreter. Only if something else shares the tensor is it copied.
- If `x.m` is also the name of a function or builtin, that one wins, and the function stays in the interpreter.

Two things were not in the design. Nobody can say what kind of value a method returns, so these patterns became common:

- `&&` and `||` with a side of unknown kind, as in `!done && t.sum() > 1.0`.
- Such a value as one of several indices, as in `t[0, n]` with `n = x.len()`.

## Result

Release build, Windows 11, 9 interleaved rounds, ratio of step 4a to step 4b:

| Program | 4a | 4b | Ratio | Control |
|---|---|---|---|---|
| `06_reinforcement_learning.cjcl` | 57 ms | 34 ms | **1.7** (1.3 to 2.1) | 1.00 |
| 400,000 times `t = t.set([i], x)` | 317 ms | 167 ms | 2.0 (1.4 to 2.3) | 0.96 |
| 200,000 times | 169 ms | 95 ms | 1.9 (1.4 to 3.6) | 0.93 |
| loop with `t.sum()` and `t.len()` | 284 ms | 140 ms | 2.0 (1.2 to 2.6) | 1.03 |
| PINN example | 312 ms | 268 ms | 1.05 (0.79 to 1.53) | 1.02 |
| nine other programs | | | 0.97 to 1.11 | 0.92 to 1.13 |

Twice as many writes take twice the time, so a write copies nothing. The machine was busy, about 40% slower than for journal 0080, so these absolute times cannot be compared with those. The interleaved ratios can be used, but the ranges are wide: a slowdown of a few percent would not be seen. The gate, a clear gain on the first program and no measurable loss elsewhere, is met.

308 of 571 functions in 212 programs are compiled, before 255. None is left for which methods are the only obstacle. The others read globals or fields, use `match`, or call function values.

## What the checks found

- **The fuzzer showed the follow-up obstacles.** It fails if a function is not compiled, and 2% were not: `&&` first, then the indices.
- **A list that was not needed.** I first put the receiver in the list of arguments. Then each `t.sum()` allocated that list. An older test, that counts allocations, caught it.
- **An assignment inside the receiver.** `n + (if c { n = 10; t } else { t }).len()` must use the old `n`. The check for later assignments did not look inside the receiver of a call.
- **A gap in the tests of step 4a.** No test had direct calls first and then calls through the interpreter, so a wrong call depth would not have been noticed there. The code was right.

## Checks

- `cjc-difffuzz values`: 149,346 runs of 25,000 programs, no disagreement, every function compiled.
- 202 programs of the repository give the same output; 17 more print timings.
- 23 of 23 planted mistakes are caught, 8 of them new. The first round missed three of the new ones, and new cases were added.
- Full suite: 13,083 passed, 0 failed, 125 ignored.

## Purposeful changes of tests

`tests/regcode.rs`: two examples, `x.sum()` and `x && true` with an integer, move from the list of functions that are not compiled to the one of those that are. No expected result changed.

## Known limits

A debug build of the interpreter overflows its stack at 9,000 nested method calls, before the limit of 10,000 calls stops the program. That is not new and does not happen in a release build at this depth.

## Interview version

*60 seconds.* My register machine could run functions with arrays and tensors, but a method call sent the whole function back to the slow interpreter. I added method calls by calling the interpreter's own method table from compiled code, so there is no second definition of any method. The care went into order and sharing: arguments run before the receiver, and `t = t.set(i, x)` must still write in place. A fuzzer that fails when a function is not compiled then showed me what blocked functions next: logic and indices with values of unknown type.

**Why is the gain only 1.7 times here, and eight times on the other program?** Most of the time of this program is now inside the builtins and methods. Compiling the code around them cannot make them faster.

**How do you test that nothing is copied?** By counting allocated bytes per turn of a loop. The result is the same with and without the copy, so comparing results cannot show it.

**Why not infer the type that a method returns?** It depends on the receiver, which is often unknown, too. Handling unknown values correctly was smaller and covers every case.
