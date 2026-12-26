---
title: "ADR-0065: Typed Register Code"
tags: [adr, perf, interpreter, mir]
status: Accepted
date: 2026-12-24
---

# ADR-0065: Typed Register Code

- **Status:** Accepted (2026-12-24)
- **Crates:** `cjc-mir` (`src/regcode.rs`, `src/regalloc.rs`), `cjc-mir-exec` (`src/regexec.rs`, `run_register_code`)
- **Plan:** `docs/program/PHASE5-DESIGN.md` step 3, `docs/program/PHASE5-STEP3-DESIGN.md`
- **Related:** [[ADR-0064 Counted Recursion Limit]], [[Determinism Contract]]
- **Tests:** `tests/regalloc.rs`, `tests/regcode.rs`, `cjc-difffuzz numeric`

## Context

The MIR executor walks a tree and tests the type of each value at each step. A 100,000-iteration integer loop takes about
34 ms. The program allows no compiler dependency.

## Options considered

- **Repair the SSA builder and lower from it.** It ignores `VarLocal`, so it does not see function locals. Linear scan needs
  only live intervals, which the tree gives directly.
- **Machine code now.** Needs the same front half, and `unsafe`. Decided separately in step 4.
- **Compile every function, with a general value type.** It keeps the type tests that make the interpreter slow.

## Decision

### D1: A function is compiled only if every parameter, local and result is `i64`, `f64` or `bool`
Its body may use scalar operators, control flow and calls to functions that qualify. Anything else runs in the tree
interpreter, which stays the definition of the semantics.

### D2: Argument types are checked at every entry from the interpreter
CJC does not enforce annotations. A call with other types runs in the interpreter.

### D3: 256 registers, linear scan, and no spill code
The interval that ends last is spilled. A function with a spill is not compiled.

### D4: On by default in the MIR executor, off while tracing
Trace events describe the interpreter's statements and feed CANA.

**Owner decision (2026-12-24):** "Approve recommended for the step 3 design": lower from the tree without SSA, and the
recursion limit of ADR-0064.

## Measured cost

Release, Windows 11, 2026-12-24, 41 interleaved rounds. The interpreter against itself gave 0.98 to 1.07.

| Inside the executor | Speed-up |
|---|---|
| integer loop, float loop | 14.9x, 15.2x |
| `fib(20)` | 13.2x |
| Collatz lengths | 8.3x |
| tiny calls from an interpreted loop | 1.1x |

`cjcl run --mir-opt` as a whole, against `f56a31f`: `fib(22)` 0.38x the time, integer loop 0.23x, tail calls 0.44x, builtins
1.03x, empty program 0.98x.

## Consequences

- A change to a scalar operator, to an error text or to the call limit must be made in both paths. Division errors, `int_pow`,
  `det_powf` and the depth message are shared code; the other operators are written twice.
- A test that means to cover the tree interpreter with a numeric function must call `set_register_code(false)`.
- eval, the default for `cjcl run`, gains nothing.

## Verification

- 27 tests, against the interpreter by bits. 18 planted mistakes, 17 caught; the last cannot change a result.
- Fuzzer: 8,000 programs of numeric functions and 10,000 mixed programs, no disagreement. All 16,044
  generated numeric functions were compiled.
- Full suite: 12,950 passed, 0 failed, 125 ignored.

## Escape labels are ignored (2026-12-26)

A function with an `Arena` label on a `let` was refused, though D1 does not say so. Escape analysis has no types and gives that label to a computed number, so
`let i = k * 3;` cost a function its register code and a factor of 17. The refusal is removed: D1's rule, that every local is proved to be a number, is enough.

- `MirExecutor::arena_alloc_count` counts only `let`s run by the tree interpreter. It matters only while tracing, when register code is off.
- The tests and the fuzzer now add the labels, as `cjcl` does. Before, the fuzzer's count of compiled functions did not hold for `cjcl`.
- Journal 0076, claim C-98.
