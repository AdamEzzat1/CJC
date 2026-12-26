# 0076: one line kept a function out of register code

- **Date:** 2026-12-26
- **Work:** types in MIR, step 1 (`docs/program/MIR-TYPES-DESIGN.md`)
- **Claims:** C-98; C-84 corrected
- **Decision record:** ADR-0065, amended
- **Tests:** `tests/regcode.rs`, `cjc-difffuzz numeric`
- **Evidence:** `bench_results/mir_types_step1/`

## Problem

A numeric function is compiled to register code. Adding `let i = k * 3;` to its loop sent the whole function back to the interpreter, about 17 times slower. Nothing told the user.

## Cause

Escape analysis gives every `let` a label for where its value should live. MIR has no types, so for `k * 3` it cannot see a number and answers `Arena`, as for a string. The compiler refused any function with that
label, because the interpreter counts such `let`s. The count is used only while tracing, and register code is off then.

The label appears only on a local that is computed, never assigned with `let mut`, and not part of the result. That is why many functions escaped the trap.

## The change

The refusal is gone. It was not needed: a value gets a register only once it is proved to be a number, whatever its label says.

Results, errors and output do not change. The public counter `arena_alloc_count` no longer includes the `let`s of compiled functions; nothing outside `cjc-mir-exec` reads it.

| 300,000 iterations, 21 interleaved rounds | before | after |
|---|---|---|
| with `let i = k * 3` | 74.3 ms | 4.3 ms |
| the same loop without it (control) | 4.5 ms | 3.8 ms |

Median of the paired ratios: 17.3 (range 14.6 to 21.4); control 1.04 (0.63 to 1.96, so single runs are noisy). In this repository's programs it frees one function more: 44 instead of 43.

## Why no test saw it

**The tests did not run what users run.** `cjcl` adds the labels after lowering. The register-code tests and the numeric fuzzer called `lower_to_mir`, which does not, so no program of theirs ever had a label. "All 16,044 generated
functions were compiled" was true of those programs and wrong as a statement about `cjcl`: with the labels and the new generator, the old refusal keeps out 163 of 580.

- Both now add the labels as `cjcl` does.
- The fuzzer also writes `let` without `mut`; before, it never did, and that changes the label.
- It now fails if a function is not compiled. Before, it only printed the number.

## What went wrong on the way

I explained the gap wrongly twice: first only by `let mut`, then I believed that an older test passed because of the trap. Both times the new test, which first checks that its program has the label at all, showed that I was wrong.

## Checks

- 15 tests, one of them new. 3 planted mistakes, refusing each of the three labels: all caught by the tests and by the fuzzer.
- Fuzzer: 10,000 programs of numeric functions, 59,901 runs, all 19,967 functions compiled; 1,500 mixed programs. No disagreement.
- Full suite: 13,049 passed, 0 failed, 125 ignored.

## Limits

- Other tests also use `lower_to_mir` without the labels. No other code that runs a program reads them, except the counter.
- Arrays, strings, builtins and `Any` still keep a function out. That is steps 2 and 3.

## Interview version

**60 seconds.** "My compiler has a fast path for numeric functions. While measuring something else, I found that one harmless line, `let i = k * 3`, made a function 17 times slower. An analysis without type information had labelled the integer as a heap
value, and the fast path refused that label. The fix was deleting four lines. The interesting part was why 16,000 fuzzed functions had not shown it: the fuzzer built its programs through a helper that skipped the labelling step, so it tested
a program that no user runs. I fixed the harness, and made it fail when the fast path is not taken."

**Why is it safe to ignore the label?** The compiler proves each value to be an integer, float or boolean before it gives it a register. The label is a guess made with less information.

**What did you learn about testing?** That equal results are not enough for an optimization. A test must also check that the optimization happened, and it must enter through the same door as the user.

**Why not fix the analysis?** It has no types yet; giving MIR types is the next step. The compiler already had the better answer.
