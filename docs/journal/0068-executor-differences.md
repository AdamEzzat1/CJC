# 0068: two programs that the executors did not agree on

- **Date:** 2026-12-24
- **Phase:** after DAPP Phase 5; both were found in its step 6 and earlier and left open
- **Claim:** C-89
- **Tests:** `tests/executor_differences.rs`, and one in `fuzz/difffuzz/tests/tier_a.rs`
- **Evidence:** `bench_results/executor_differences/`

## Problem

`cjcl run` and `cjcl run --mir-opt` must do the same. They did not on:

1. `t += 2` with a tensor `t`: an error in the AST executor, the sum in MIR.
2. `if true { return g(1); }` outside a function: the AST executor ran `g` and said "uncaught return". MIR did not run it and said "internal:
   uncaught tail call to `g`".

A comparison of 2,513 small programs (15 x 15 kinds of value, 11 operators, 38 programs by hand) found 117 differences. All had these two causes. The first was wider
than known: half-precision numbers, complex numbers, and tensors in arrays and structs.

## Cause and change

- The AST executor had two copies of its operator code, one for `a + b` and one for `a += b`. Only the first was kept up to date. Now there is one, and
  both forms call it. MIR never had the problem: it rewrites `a += b` to `a = a + b`.
- In MIR, `return g(1)` is a signal that asks the function around it to make the call. At the top level there is none. Now the executor makes the
  call there and then reports the return.

**Behaviour that changes:** `a op= b` works in the AST executor wherever `a = a op b` does; the message for two Bools is the one that `a + b` gives. A top-level
`return` of a call is still an error, now the same in both.

**Why the fuzzer missed it:** it never wrote `+=`. Now it prints `v = v op e` as `v op= e` in about half of the cases. The programs of a seed are the same
apart from this form.

## Checks

- Every operator on 17 x 17 values: `a op= b` against `a = a op b`, in four executors. Fourteen top-level returns, with their output.
- Seven planted mistakes: all caught.
- The old tensor bug, planted again: the fuzzer finds it in 5,000 programs. On the fixed code: 20,000 programs, 0 disagreements.
- Full suite: 12,983 passed, 0 failed, 125 ignored (`bench_results/executor_differences/suite.txt`).

## Found, not changed

- `return` directly at the top level, not inside a block, is a parse error, but inside a top-level `if` it is an error only when it runs. `cjcl check` could report both.
- The CFG executor (`run_program_cfg`, used only by tests) returns the value of a top-level `return` instead of an error. Read in the code, not run.

## Interview version

**60 seconds.** "My language has two executors that must agree, and a fuzzer that compares them. After 20,000 clean programs, `t += 2` still failed in one of them. The
reason was a second copy of the operator code, used only for `+=`, that nobody updated. I removed the copy. Then I asked why the fuzzer was silent: it never
wrote `+=`. So I taught it to, put the bug back, and checked that it finds it."

**Why put the bug back?** A fuzzer that reports nothing may be right or blind. Only a known bug tells which.

**Why not just add the missing case?** The next operator or type would have the same problem. One function cannot disagree with itself.

**Should a top-level return be allowed?** It could mean "end the program". That is a language decision, so I kept the error and only made it the same.
