# 0063: register code for numeric functions

- **Date:** 2026-12-24
- **Phase:** DAPP Phase 5, step 3; design in `docs/program/PHASE5-STEP3-DESIGN.md`
- **Claim:** C-84. **Decision:** ADR-0065
- **Tests:** `tests/regalloc.rs`, `tests/regcode.rs`, `cjc-difffuzz numeric`

## Problem

The MIR executor walks a tree. Every `s + i` matches on the node, matches on both values, and builds a new `Value`. A
100,000-iteration integer loop takes about 34 ms.

## The change

- `cjc_mir::regcode` compiles a function whose parameters, locals and result are all `i64`, `f64` or `bool`, and which uses
  only scalar operators, control flow and calls to other such functions. Each instruction has one type.
- `cjc_mir::regalloc::linear_scan` gives each value one of 256 registers. When none is free it spills the interval that ends
  last. A function that needs a spill is left to the interpreter.
- `cjc_mir_exec::regexec` runs the code on a flat array of 64-bit words, one window per call, without `unsafe`.
- It is on by default in the MIR executor. `set_register_code(false)` turns it off. It is always off while tracing, whose
  events describe the interpreter.

**Annotations are not enforced in CJC**, so the actual argument types are checked at each entry. If they do not match, the
call runs in the interpreter, as before.

**Behaviour that changes:** none intended: same bits, same errors, same recursion limit. Only the time changes.

## Measured

Release, Windows 11, 41 interleaved rounds, median of ratios. The interpreter against itself gave 0.98 to 1.07; single
rounds varied by about a factor of two.

| Inside the executor | Interpreter | Register code | Speed-up |
|---|---|---|---|
| integer loop, 100,000 iterations | 33.8 ms | 2.0 ms | 14.9x |
| float loop, 100,000 iterations | 33.2 ms | 2.1 ms | 15.2x |
| `fib(20)` | 9.7 ms | 0.68 ms | 13.2x |
| Collatz lengths below 1,000 | 25.3 ms | 3.3 ms | 8.3x |
| 20,000 tiny calls from an interpreted loop | 10.8 ms | 9.5 ms | 1.1x |

Whole process, `cjcl run --mir-opt`, against `f56a31f`; the old one against itself gave 0.94 to 1.02:

| Program | new/old |
|---|---|
| `fib(22)` | 0.38 |
| integer loop, 200,000 iterations | 0.23 |
| 1,000 tail recursions of 40 | 0.44 |
| loop over builtins (not compiled) | 1.03 |
| empty program | 0.98 |

The process ratios are smaller because start-up, about 23 ms in this run, is in both.

A first run of this comparison showed no gain at all. The binary was a stale `cjcl.exe`, which another package builds.

## Verification

- 13 tests of the allocator, including a comparison with the smallest possible number of spills. Six planted mistakes (ends
  treated as free too early, no expiry, always spilling the new or the old one, spilling the one that ends first, one shared
  slot) each fail at least two tests.
- 14 tests of the register code against the interpreter, on plain and optimized MIR. Of 12 planted mistakes 11 are caught. The
  last one, no fixpoint in the liveness analysis, cannot change a result for structured loops.
- Fuzzer: 8,000 programs of numeric functions and 10,000 mixed programs, no disagreement. All 16,044
  generated numeric functions were compiled.
- `tests/recursion_limit.rs` now also runs MIR with register code off. Otherwise the compiled functions would have hidden
  the tree interpreter from its own tests.
- The first run of the full suite failed four tests with a panic in the compiler: a function without any value, such as
  `fn main() -> i64 { add() }`, has no registers, and the code looked up register 0. Neither my tests nor the fuzzer had such
  a function. Both do now, and both find the bug when it is put back.
- Full suite, after the fix: 12,950 passed, 0 failed, 125 ignored.

## Limits

- `cjcl run` without `--mir-opt` uses eval and gains nothing.
- Entering register code from interpreted code costs about as much as an interpreted call. The gain comes when the loop is
  compiled too, and top-level code never is.
- No array, tensor, string or builtin call, not even `sqrt`.
- Found, not changed: the planner that `--mir-opt` uses by default grows much faster than the program. 20 functions take
  25 ms, 40 take 107 ms, and 300 more than 60 s. `--no-thermal-aware` stays at 25 ms for 40.

## Interview version

**60 seconds.** "My interpreter walked a tree and checked the type of every value at every step. For functions that only
handle numbers I compile to a small typed instruction set and run that in one loop over an array of 64-bit registers. That
is about 15 times faster on loops and 13 on recursion, without `unsafe` and without a compiler dependency. A function
that does anything else stays in the interpreter, so the fast path only has to be right about integers, floats and
booleans, and a fuzzer checks that it gives the same bits."

**Why spill the interval that ends last?** When no register is free, one of the values alive now must go. The one that ends
last would block a register for longest, so removing it is never worse for what comes later.

**Why check argument types if the function is annotated?** The language does not enforce annotations: `f(x: f64)` called with
`3` works on the integer 3, where `x / 2` is an integer division. Trusting the annotation would change the result.

**Why not go straight to machine code?** This needed the same front half: types, live intervals, register allocation.
Measuring it first shows how much is left to gain.
