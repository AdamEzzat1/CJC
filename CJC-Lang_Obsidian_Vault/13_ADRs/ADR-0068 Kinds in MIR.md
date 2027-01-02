---
title: "ADR-0068: Kinds in MIR"
tags: [adr, mir, optimizer, types]
status: Accepted
date: 2026-12-26
---

# ADR-0068: Kinds in MIR

- **Status:** Accepted (2026-12-26); Adam: "approve recommended"
- **Crates:** `cjc-mir` (`src/kinds.rs`), `cjc-types` (`src/builtin_kinds.rs`), `cjc-mir-exec` (`src/kind_check.rs`)
- **Plan:** `docs/program/MIR-TYPES-DESIGN.md` step 2; journals 0077, 0078
- **Related:** [[ADR-0062 Rewrite Contract and Quiet NaNs]], [[ADR-0065 Typed Register Code]], [[MIR]]
- **Tests:** `tests/test_mir_kinds.rs`, `cjc-difffuzz kinds`

## Context

MIR expressions have no types, and annotations are not enforced. The optimizer knew the kind of literals and operators only, in two copies of the same rules. Compiling functions that mix numbers and arrays needs the kinds of variables.

## Options considered

- **A type field on `MirExpr`:** every pass would have to keep it right. A stale one is a wrong result.
- **A table by expression:** expressions have no identity, and passes move them.
- **Believe the annotations:** `f("a")` runs for `x: i64` today. Enforcing them would change the language.

## Decision

### D1: A kind is proved from what is stored
The kind of a slot joins everything stored in it; two different kinds are `Unknown`. It speaks only about values that exist: an expression that fails has no kind.

### D2: One table of slots per function, computed when needed
The kind of an expression follows from the table. A pass computes the table for the function as it is then.

### D3: Rewrites see one function
Parameters and calls are unknown to them. So optimizing a function alone gives the same result as optimizing the program, which CANA's plan search relies on.

### D4: The whole-program view has two answers
*Unchecked* holds for every call. *Checked* holds only after checking at entry that the arguments match the annotations. Globals always use unchecked. Only step 3 will use this view.

### D5: Builtins are unknown unless listed
46 are listed. A builtin that can return `NA` must not be. Each entry is tested by calling the builtin.

### D6: Lambdas without captures are lifted
A slot must have one owner. Such lambdas broke that and gave wrong results (journal 0077). The NoGC verifier still counts a lifted lambda as part of the function that creates it.

## Measured cost

24 interleaved rounds, release build without LTO, Windows 11, 2026-12-26, ratio old to new: an interpreted loop 0.997 (0.895 to 1.189), control 0.987; a loop that calls a lambda 1.21 (1.11 to 1.53), control 1.00. (Corrected the same day: the first numbers compared a build with itself, journal 0077.)

## Consequences

- An expression added to `MirExprKind` must be added to `kinds.rs::in_expr`, which has no default case: a hidden assignment would give a wrong kind.
- A pass that lets two variables share a slot stays correct, but makes both `Unknown`.
- A change of operator semantics in the executors must be made in `kinds::binary` too. The tests compare the two.

## Whole numbers for `f64` (2026-12-31)

**Owner decision (2026-12-31):** "Yes, build it": a whole number where `f64` or `f32` is declared is an error when the program runs. All other declared types stay hints.

- MIR has an expression for it, `DeclaredFloat`. It is left out where a whole number is impossible: arithmetic gives one only if both sides are.
- It can fail, so no pass may remove it. A pass that walks expressions must look inside it, as with `Unary`.
- `DeclaredFloat` of an `Int` never has a result, so its kind is `Float`.
- Details, limits and cost: `docs/journal/0114-a-whole-number-is-not-an-f64.md`.

## Verification

0 wrong kinds in 2.2 billion comparisons on 208 programs of this repository and 3.1 million on 1,500 generated ones; 14 of 14 planted mistakes caught (`bench_results/mir_types_step2/`). 5 PINN programs were too slow for the check.
