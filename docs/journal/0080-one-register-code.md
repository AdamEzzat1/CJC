# 0080: One register code for numbers and values

- **Date:** 2026-12-26
- **Work:** MIR types, step 4a (`docs/program/MIXED-CODE-DESIGN.md`)
- **Claims:** C-102
- **Decision record:** ADR-0069
- **Code:** `crates/cjc-mir/src/regcode.rs`, `crates/cjc-mir-exec/src/regexec.rs`, `crates/cjc-mir/src/kinds.rs`
- **Tests:** `tests/regcode_values.rs`, `tests/regcode.rs`, `cjc-difffuzz values`
- **Evidence:** `bench_results/mir_types_step4a/`

## Problem

Register code was for functions of numbers only. A prototype showed that it can also run functions with arrays, tensors and strings (journal 0079), but as a second compiler and a second loop beside the first.

## The change

There is now one compiler and one loop. A function has two sets of registers: plain 64-bit ones for what is certainly a number or a boolean, and a second set for any other value. The kinds of step 2 decide which one a variable gets.

Compiled functions call each other directly if the kinds of the arguments are certain. Otherwise the call goes through the interpreter's dispatch, which checks them.

## Result

Release build, Windows 11, 9 interleaved rounds, ratio old to new:

| Program | Old | New | Ratio | Control |
|---|---|---|---|---|
| `08_pinn_heat_equation.cjcl` | 1763 ms | 200 ms | **8.6** (6.4 to 9.3) | 1.00 |
| sum over an array, through a helper function | 378 ms | 114 ms | 3.1 (2.7 to 3.4) | 1.00 |
| numeric loop | 596 ms | 535 ms | 1.04 (0.91 to 1.22) | 1.01 |
| `fib(32)` | 213 ms | 202 ms | 1.05 (0.99 to 1.22) | 0.99 |
| loop with a numeric call | 183 ms | 174 ms | 1.06 (0.99 to 1.12) | 1.01 |
| six tensor and example programs | | | 0.95 to 1.02 | 0.99 to 1.06 |

The gate was 5 times. Compiling the PINN example takes 0.2 ms (0.7 ms the first time), before 2 to 3 ms. Peak memory changes by at most 0.2 MB. 255 of the 571 functions in 212 programs are compiled; 212 of the rest are the top level of a file.

## Five things that were not obvious

- **Code that does not run made code slower that does.** With the operations on values inside the loop, a numeric loop took 5 to 7% longer: the compiler had fewer machine registers left. They are now in a function of their own, and only the few hot ones are in the loop.
- **Do not drop, overwrite.** In a loop, a register still holds the float of the last iteration. Overwriting it in place, not dropping the old value first, made the PINN example about a quarter faster.
- **A forgotten temporary is a hidden copy.** A register that still holds an array makes the next `array_push` copy the whole array. Every temporary is therefore moved out or cleared.
- **A tail call inside a direct call** cannot be handed to the interpreter's own loop, as the prototype did. Its result belongs to the function in the middle, not to the outermost one.
- **Slow but correct passes every comparison.** The interpreter runs four builtins in place, and I had written only `array_push` into the compiler. `push` then copied the whole array at every call. The first full suite found it, with a test that counts allocated bytes. The compiler now asks the runtime's own list, and the fuzzer writes `push` and `array_reverse` too.

## Checks

- 202 programs of the repository give the same output; 17 more print timings.
- The 45 edge cases of the prototype are now a test. New tests cover what is new here: tail calls across both kinds of code, call depth, windows, sharing, builtins that work in place, and later runs in one session.
- `cjc-difffuzz values` writes functions with arrays, tensors, strings and unknown values, and functions that cannot be compiled. It fails if one is not compiled that should be. 25,000 programs, 149,397 runs: no disagreement.
- 15 of 15 planted mistakes are caught. The first round caught 11 of 14: two of the others needed a sharper test, one a fairer mistake and a new case. The last one is the bug with `push`.
- Full suite: 13,079 passed, 0 failed, 125 ignored. The first run had one failure, the one above.

## Purposeful changes of tests

`tests/regcode.rs` lists which functions are compiled. Four expectations changed, because more functions are. No expected result changed.

## Found, not changed

`--mir-opt` deletes an unused calculation even if it would have failed: `let dead = p * 2.0;` with `p = "x"` is an error in `cjcl run` and none with `--mir-opt`. This is older than this work. The fuzzer now treats it as a known gap.

## Not compiled yet

Method calls (step 4b), `match`, structs, creating closures, `a[i] = x`, globals, top-level code.

## Interview version

*60 seconds.* My interpreter had a fast path for functions that only use numbers: they were compiled to a small register machine. Real programs also use arrays and tensors, so most of them did not profit. I gave the machine a second set of registers for general values, and let type inference decide which set a variable gets. Unknown operations call the interpreter's own functions, so there is only one definition of what `+` means. A physics-informed network example became more than eight times faster with identical output. I trusted that because a fuzzer compared 149,000 runs with two interpreters, and because I planted 15 bugs to see whether the tests would notice.

**Why not two loops, one fast and one general?** Each operator would exist three times. I measured that one loop costs the numeric code nothing, once the rare operations are in a separate function.

**What if the inferred type is wrong?** The program stops with an internal error where the value is used. It never goes on with a wrong number.

**When does a call skip the check of its arguments?** When each argument's kind is proved to be the annotated one, or the parameter is `Any`. `half(a[0])` must be checked, because an integer there would mean integer division.
