# 0077: two lambdas, one name

- **Date:** 2026-12-26
- **Work:** found while building types in MIR, step 2
- **Claims:** C-99
- **Tests:** `tests/test_mir_kinds.rs` (`two_lambdas_...`, `a_local_of_a_lambda_...`), `test_module_visibility.rs` (`each_module_calls_its_own_lambdas`)

## Problem

Three wrong results, without any error. With `cjcl run --mir-opt`:

- `let f = |x: i64| x + 1; let g = |x: i64| x * 2; print(f(10));` printed 20, not 11.
- A `let` inside a lambda overwrote a local variable of the function that called the lambda.

`cjcl run` without `--mir-opt` uses `cjc-eval` and was right. Only lambdas that capture nothing were affected.

With `cjcl run --multi-file`, for lambdas that do capture:

- A lambda in an imported module called the lambda of the main file: 8 instead of 15. If the main file had none, the program failed with "undefined function `__closure_0`".

## Cause

The compiler turned a lambda with captures into a function of its own, but left one without captures in place. The executor then

- stored it under a name made of the number of its parameters, so a second lambda with as many parameters replaced the first;
- ran its body without a frame, although the body's `let`s had been given slots of the function around it. They were written to the frame on top, which belongs to the caller.

The first is as old as the project's first public commit. The second came with slot-resolved closures (`5edadd6`, 2026-05-20).

The third has another cause. Merging modules renames each function to `module::name`. For a lifted lambda that renamed the definition, but not the place that uses it.

## The change

Both kinds of lambda are now lifted by the same function, `HirToMir::lift_lambda`. Each has its own name and its own frame. In an imported module the name gets the prefix of the module when it is
made, so the definition and the use agree.

**Results change** for programs that had the problem. No program in this repository does: of 219 run before and after, 17 print something else, and those print timings and differ from run to run anyway.

## How it was found

By an assumption. To say "this slot only ever holds an integer", nobody else may write to it. I checked whether that is true, and it was not. No fuzzer had found it: none of them writes two capture-free lambdas, or a `let` in one.

The third was found by the full suite. An old test has a capture-free lambda in a module. After the first fix that lambda was lifted too, and failed like those with captures always had.

## Checks

- Three new tests. Two compare eval, MIR and optimized MIR, one compares both executors on two modules. The old build prints the wrong values above.
- The NoGC verifier gives the same answers as before on four programs with lambdas, after the correction below.
- Full suite: 13,065 passed, 0 failed, 125 ignored.

## Correction, the same day

The comparisons with the old build, as first committed (`3d67ada`), were worthless. I had built the package `cjc-cli`, whose binary is `cjc.exe`, and then copied `cjcl.exe`, which was still an earlier build. "Old" and "new" were the
same file, so they agreed on everything. I noticed when the next prototype did not produce the file I expected.

Repeated with builds of the two commits, and a script that refuses two equal binaries:

- **Programs:** as reported. 202 of 219 print the same, 17 print timings and differ from themselves.
- **NoGC: wrong.** The verifier had become less strict. `nogc fn f(..) { let g = |x: i64| { gc_alloc("a"); x }; .. }` was rejected before and passed after, because the body of `g` was no longer inside `f`. In the four programs a function that *calls*
  such a lambda was still rejected. Now a lifted lambda counts as part of the function that creates it, as before; `a_nogc_function_may_not_create_a_lambda_that_allocates` tests it.
- **Speed:** see journal 0078.

Full suite with the correction: 13,066 passed, 0 failed, 125 ignored.

A comparison that finds no difference needs a check that it could have found one.

## Limits

- The fuzzers still do not generate such lambdas.
- `MirExprKind::Lambda` still exists and its old execution too, but lowering no longer produces it.

## Interview version

**60 seconds.** "My compiler has two ways to run a program, and one had a silent bug: if you wrote two small lambdas with the same number of parameters, both names called the second one. Lambdas that capture variables were compiled to
separate functions, but lambdas that capture nothing took an older path that named them by their parameter count. I found it by checking an assumption before relying on it: my new analysis needs every variable slot to have one owner,
and a lambda broke that. The fix was to delete the special case."

**Why did tests miss it?** They used one lambda at a time, or lambdas of different sizes. The fuzzers do not generate this shape.

**Why remove the path instead of repairing the name?** A unique name fixes the first bug and not the second. The other path was already right in both ways.

**What is the general lesson?** An optimization makes the code's hidden assumptions matter. Writing each one down and testing it is cheaper than finding it later as a wrong number.
