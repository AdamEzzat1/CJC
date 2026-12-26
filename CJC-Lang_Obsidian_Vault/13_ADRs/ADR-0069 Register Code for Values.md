---
title: "ADR-0069: Register Code for Values"
tags: [adr, mir, perf, determinism]
status: Accepted
date: 2026-12-26
---

# ADR-0069: Register Code for Values

- **Status:** Accepted (2026-12-26); Adam: "approve recommended"
- **Crates:** `cjc-mir` (`src/regcode.rs`, `src/kinds.rs`), `cjc-mir-exec` (`src/regexec.rs`)
- **Amends:** [[ADR-0065 Typed Register Code]], which was for functions of `i64`, `f64` and `bool` only
- **Plan:** `docs/program/MIXED-CODE-DESIGN.md` steps 4a and 4b; journals 0079, 0080, 0081
- **Related:** [[ADR-0068 Kinds in MIR]], [[ADR-0048 Executor Move on Last Use]]
- **Tests:** `tests/regcode_values.rs`, `tests/regcode.rs`, `cjc-difffuzz values`

## Context

57 functions in the programs of this repository qualified for register code. Those with an array, a tensor or a string ran in the tree interpreter, and they hold most of the work: a prototype that compiled them removed 89% of the evaluated expressions.

## Options considered

- **A second compiler and loop beside the first** (the prototype): each operator would exist three times. One loop is not slower.
- **`Value` registers only:** simpler, but gives up what ADR-0065 won for numbers.
- **A type check at each instruction:** pays at run time for what inference proves once.

## Decision

### D1: One instruction set and one loop, with two sets of registers
Raw registers hold an `i64`, `f64` or `bool`. The others hold any `Value`. The inferred kind of a variable decides, once for the whole function.

### D2: The interpreter defines what an operation on a `Value` does
Both paths call the same functions. Done in place are only: `+ - * /` of two floats, and reading a float from an array or a 1-D tensor.

### D3: Arguments are checked at entry, unless the caller has proved them
A direct call needs every argument's kind to be the annotated one, or the parameter to be `Any` (`kinds::accepts`). Any other call goes through `dispatch_call`.

### D4: What cannot be compiled does not hold back its callers
Under ADR-0065 it did. Now the call goes through the interpreter, with the same count of nested calls.

### D5: A wrong kind is an internal error
It is found where the value is taken out of its register. The program stops.

### D6: In a later run of the same executor, names are unknown
A REPL line can change a global that an earlier line set, so nothing is concluded from the names of one line.

## Measured cost

Release build, Windows 11, 2026-12-26, 9 interleaved rounds, base `3d67ada`, ratio old to new: PINN example 8.6 (6.4 to 9.3, control 1.00); array sum 3.1; numeric loop 1.04; `fib` 1.05; loop with calls 1.06; six tensor and example programs 0.95 to 1.02. Compiling: 0.2 ms for the PINN example. Peak memory within 0.2 MB.

Only `--mir-opt` profits. Programs whose time is inside tensor builtins do not change.

## Consequences

- The semantics of an operator are changed in one place (`binary_values`, `unary_value`, `index_values`), but the float shortcuts in `regexec::quick` must follow.
- A new instruction that reads a `Value` in place must release it if it is a temporary. Otherwise the next `array_push` copies the array.
- Which builtins may reuse their array is `builtins::OWNED_ARG_BUILTINS` (ADR-0048), for the interpreter and for register code.
- Rare work does not belong in `run_registers`. It makes the numeric instructions slower even when it does not run.
- `match`, structs, `a[i] = x`, closures, globals and top-level code are not compiled.

## Verification

45 edge cases, 202 programs, 25,000 generated programs (149,397 runs): no difference. 15 of 15 planted mistakes caught. The live intervals agree with a simple version of the same definition on 4,000 random programs.

## Method calls (step 4b, 2026-12-26)

### D7: A method call runs `dispatch_method`, in the interpreter's order
Arguments, then the receiver, then the call. `x.m` that names a function or builtin wins over the method, and leaves the function to the interpreter. `t = t.set(..)` writes in place (ADR-0048).

### D8: A value of unknown kind is checked where it is used
A method's result has no known kind. `&&`, `||` and each of several indices check their value when they run, with the interpreter's errors. The alternative, a table of what each method returns, helps only where the kind of the receiver is known.

**Measured:** step 4a to 4b, 9 interleaved rounds, busy machine: `06_reinforcement_learning.cjcl` 1.7 (1.3 to 2.1, control 1.00); `t.set` in a loop 2.0 and still linear; ten other programs 0.97 to 1.11 (controls 0.92 to 1.13). 308 of 571 functions compiled, before 255.

**Verification:** 202 programs and 149,346 runs of generated programs without a difference; 23 of 23 planted mistakes caught.
