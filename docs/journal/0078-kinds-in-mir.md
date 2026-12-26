# 0078: MIR knows what a variable holds

- **Date:** 2026-12-26
- **Work:** types in MIR, step 2 (`docs/program/MIR-TYPES-DESIGN.md`)
- **Claims:** C-100
- **Decision record:** ADR-0068
- **Code:** `crates/cjc-mir/src/kinds.rs`, `crates/cjc-types/src/builtin_kinds.rs`, `crates/cjc-mir-exec/src/kind_check.rs`
- **Tests:** `tests/test_mir_kinds.rs`, `cjc-difffuzz kinds`
- **Evidence:** `bench_results/mir_types_step2/`

## Problem

MIR has no types. The optimizer could say what `2 * 3` is, but not what `i` is after `let i = 2 * 3;`. An annotation does not help: `f("a")` runs even if the parameter says `i64`.

## The change

`kinds.rs` finds the kind of each variable: integer, float, boolean, string, tensor, array, or unknown. It collects everything that is stored in the variable. If all of it has one kind, that is the kind; otherwise it is unknown.
It repeats this until nothing changes.

There are two views of a program:

- **One function alone.** Parameters and results of calls are unknown. The optimizer uses this one, because it may be given a function without the rest of the program.
- **The whole program.** It follows calls and knows what 46 builtins return. Each function has one answer that holds for every call and one that holds if the arguments match their annotations. Nothing uses this view yet; it is for step 3.

Strength reduction and the e-graph pass now ask for the kind of a variable, and share one definition of the kind of `a op b` instead of two copies.

## What must stay unknown

A wrong kind is a wrong result without an error, so each case needs a proof:

- `a < b` is not always a boolean: with a missing value it is `NA`. `a == b` is always one, also with `NA`.
- `x * 0` is `0` for an integer, but `-0.0` for a negative float and `NaN` for infinity.
- An `if` without `else` may have no value.
- A global can be set by a call whose argument does not match its annotation.
- `sqrt(x)` is a float, unless the program defines its own `sqrt`.

## Checks

The main check compares each inferred kind with the real value while a program runs.

| | programs | comparisons | wrong |
|---|---|---|---|
| this repository | 208 of 224 | 2.2 billion | 0 |
| generated | 1,500 | 3.1 million | 0 |

Each program ran three times: plain, after the default passes and after the e-graph pass. 5 PINN programs took longer than the limit of 25 seconds and are not covered; in 11 files there was nothing to compare or they do not parse alone.

- Every builtin in the table is called with every combination of up to three of 18 sample values.
- Every operator is tried on every pair of 9 kinds of value, `NA` among them.
- 14 planted mistakes. The first version of the tests missed 3 of them: the `if` without `else`, and `x * 0` for a float in both optimizers. With two more tests, all 14 are caught.
- 7,500 numeric and 1,400 mixed generated programs: no disagreement between the executors.
- Full suite: 13,065 passed, 0 failed, 125 ignored.

**Speed:** no change, as expected. An interpreted loop: median ratio old to new 0.997 over 24 rounds (0.895 to 1.189), control 0.987. A loop that calls a lambda: 1.21 times faster (1.11 to 1.53), control 1.00, because lifted lambdas use slots. (Corrected: the first measurement compared a build with itself, journal 0077.) The checker is behind a Cargo feature and not in `cjcl`.

## What went wrong on the way

- The analysis needs every slot to have one owner. Lambdas broke that; see journal 0077.
- Only the planted mistakes showed that a wrong `x * 0` would have passed all my tests and both fuzzers.

## Limits

- The elements of an array are unknown.
- The analysis ignores order: a variable that holds an integer first and a string later is unknown everywhere.
- The SSA optimizer does not use it.

## Interview version

**60 seconds.** "My intermediate language had no types, and the type annotations in the source are not enforced. So I wrote an analysis that proves what each variable holds from what is stored in it, and says 'unknown' when it cannot. The danger
is that a wrong answer produces a wrong number and no error. So I built a checker into the interpreter that compares every prediction with the real value: 2.2 billion comparisons, none wrong. Then I planted 14 mistakes to see whether my
tests notice, and three got through at first."

**Why not trust the annotations?** The language does not enforce them. There is a second answer that assumes them, and it may only be used after checking the arguments at the start of the call.

**Why does it end?** Each variable can only go from 'nothing seen' to one kind to 'unknown'. That is at most two steps per variable.

**If it is not faster, why do it?** It is the basis for compiling functions that mix numbers and arrays. That is a prototype with a gate: at least 3 times faster on a real program, or it is dropped.
