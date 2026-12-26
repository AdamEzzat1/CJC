# 0082: No known difference left between `cjc-eval` and MIR

- **Date:** 2026-12-26
- **Work:** MIR as default, step 1 (`docs/program/MIR-DEFAULT-DESIGN.md`)
- **Claims:** C-104
- **Code:** `crates/cjc-runtime/src/cast.rs`, `crates/cjc-runtime/src/methods.rs`, `crates/cjc-hir/src/lib.rs`, `fuzz/difffuzz/src/sweep.rs`
- **Tests:** `tests/executor_differences.rs`, `fuzz/difffuzz/tests/sweep.rs`, `tests/regcode.rs`
- **Evidence:** `bench_results/mir_default_design/`, `bench_results/mir_default_step1/`

## Problem

`cjcl run` shall use the MIR executor by default. The comparison for the design found where the two executors differ. Before the switch, a program must do the same in both.

## The change

| Program | `cjc-eval` before | MIR before | Now, both |
|---|---|---|---|
| `0 as bool` | `false` | `0` | `false` |
| `"5" as i64` | cannot cast String to i64 | int requires a number, got String | cannot cast String to i64 |
| `1 as f64` in a program with its own `fn float` | the cast | **the program's function** | the cast |
| `Some(3).unwrap()`, `" a ".trim()`, `[1].first()`, 20 methods in all | error, no such method | works | works |
| `print(\|x: i64\| x)` | `<fn <lambda@6>(1)>` | `<fn __closure_0(1)>` | `<fn <lambda>(1)>` |
| `pinn_train_wave(1)` | the error lists the arguments | it does not | it lists them |
| `__main()` | undefined function | runs the program again | undefined function |

- **Casts.** MIR has no casts: `x as f64` became a call of the function `float`. Now it calls a builtin whose name is `as f64`. The space makes sure that no function of a program has that name.
- **Methods.** The code of the 20 methods moved from the MIR executor to `cjc-runtime`, and both use it. The MIR executor lost about 250 lines.
- **`cjc-difffuzz sweep`** compares the executors on every program in the repository, also those inside Rust tests, and on a call of every builtin, method and cast. It reads the names from the source code. A new method is checked without anybody adding it.

Two of these were not in the design: the function that replaces a cast, and the printed names of lambdas. The sweep found the second one, because it passes a lambda to every method.

## Result

`cjc-difffuzz sweep`: 76,613 programs, 76,059 the same, 0 different. 544 do not parse or do not give the same result twice, 218 were left out because they may write files or depend on the machine. 10 took too long: 8 of them were compared through `cjcl run` and are the same, the other 2 are endless loops.

Before the change, a smaller sweep of about 64,000 programs had 338 differences.

Known gap: with `--mir-opt`, the optimizer still removes a calculation that would fail if its result is not used. The new default will not use the optimizer.

Speed, LTO release build, 11 interleaved rounds, ratio of before to now: a loop of casts 0.96 (0.25 to 1.14; control 1.08), string methods 1.24 (1.10 to 1.59; control 1.08), three other programs 0.97 to 1.08. The machine was busy; there is no measurable slowdown, but one of a few percent would not be seen.

## What the checks found

- **My first list of methods was incomplete.** The scripts for the design read the names with a pattern that missed `unwrap`. I noticed only because I knew that `unwrap` differs. So the test now asserts that the search finds a few names, and that every generated call was compared.
- **Compare like with like.** The first timing seemed to show that casts were 10% slower. The old program was built with LTO and the new one without.
- **A test of an earlier step caught a slip.** A cast builtin with two arguments answered "I am not a builtin", not with an error. No program can write that. The code was corrected, not the test.

## Checks

- 16 of 17 planted mistakes are caught. The other one changes no result; it makes a cast a little slower.
- `cjc-difffuzz`: 150,573 runs of `values`, 36,024 of `numeric`, every function compiled, and 6,000 programs of `run --profile all`; no disagreement.
- Full suite: 13,091 passed, 0 failed, 125 ignored. A first run had 1 failure, the slip above.

## Changed results

Named here because they change what a program prints: `x as bool` in MIR, the printed name of a lambda in both executors, and the error texts in the table. No golden file or existing test had to change.

## Interview version

"We had two executors for one language, an old simple one and a fast one, and wanted to make the fast one the default. First I had to know where they differ. The fuzzer said nowhere, but it generates programs from a grammar and cannot find what the grammar does not know. So I wrote a sweep that reads the names of all methods and functions from the source code of the executors and calls each with many kinds of values. It found a cast that did nothing, 20 methods that one side lacked, and different error texts. I fixed them by moving the code to one place that both use."

**Why did a fuzzer with a hundred thousand programs not find this?** Its grammar had no casts to `bool` and no `unwrap`. A fuzzer only tests what somebody thought of.

**Why not simply test the methods you fixed?** That protects against the old mistake. The sweep protects against the next one: a method added to only one executor makes a test fail.

**Why is the cast's name `as f64`, with a space?** Before, a cast called `float`, and a program could define its own `float`. No program can define a name with a space.
