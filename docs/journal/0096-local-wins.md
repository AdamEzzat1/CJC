# 0096: A local variable named `mean`

- **Date:** 2026-12-27
- **Work:** Run 2 ecosystem prompt, Phase 0; found in journal 0092
- **Decision:** a local variable that holds a function wins over a builtin; otherwise the builtin is called
- **Claim:** C-121
- **Code:** `dispatch_call` in `crates/cjc-eval/src/lib.rs`, `eval_call` in `crates/cjc-mir-exec/src/lib.rs`, closure captures in `crates/cjc-hir/src/lib.rs`
- **Tests:** `tests/test_local_function_names.rs`

## Problem

With `fn f(mean: Any) { mean([1.0]) }`, the executors did different things:

| `mean` holds | `cjc-eval` | MIR |
|---|---|---|
| a function | called the builtin | called the variable |
| a number | called the builtin | error |

## The change

- `cjc-eval` looks at the local variables of the *running* function first.
- MIR calls the builtin if the variable holds no function.
- MIR now captures a variable such as `len` in a closure. A fixed list of 20 builtin names was never captured.

The top level stays as it was: there the builtin wins over a variable. A function of the program still wins over both.

**Changes for programs:** only those where the two executors disagreed.

## Checks

- 48 programs where the local function wins, and 16 where the builtin is called, for `mean`, `sum`, `abs` and `len`.
- 6 planted mistakes, all caught, one after a test was added.
- Full suite, with journals 0096 and 0097 together: 13184 passed, 0 failed, 125 ignored.

## Found, not changed

- **In `cjc-eval`, a function sees and can change its caller's local variables.** `let x = 1; fn g() -> Any { x } fn f(x: Any) -> Any { let r = g(); r }`: `f(5)` gives 5, and 1 in MIR. After a tail call the caller's variables are gone, so the result also depends on whether the call is the last thing in the function.
- **In MIR, `for x in array` calls the program's own `len`** if there is one. With `fn len(a: Any) -> i64 { 1 }`, a loop over three elements runs once.

## Interview version

"If a parameter had the name of a builtin and held a function, one executor called the builtin and the other the parameter. Now the parameter wins in both, as in most languages. If it holds something that cannot be called, the builtin is used."

**Q: Why not always the local variable, with an error for a number?**
A: That is the rule of Python. Here `let mean = mean(xs);` is common, and a second `mean(ys)` after it worked in the default executor. An error would break such programs.

**Q: What does "local" mean exactly?**
A: Declared in the function that is running, or captured by the closure that is running. The variables of the function that called it do not count.

**Q: How was the list of captures found?**
A: The tests run each program with four builtin names. Three passed and `len` failed inside a closure, so something treated `len` differently.
