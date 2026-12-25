# 0058: unit variants in eval (F1), Maranget exhaustiveness, typed indices

- **Date:** 2026-12-22
- **Phase:** DAPP Phase 4, step 6 (`docs/program/PHASE4-DESIGN.md`)
- **Claims:** C-75 (F1), C-76 (exhaustiveness)
- **Design note:** `docs/program/PHASE4-TYPED-INDICES.md`

## Problem

Three things the type system's teachers (OCaml, Rust, Dex) do that CJC did not:

1. **F1, an executor disagreement.** `cjc-eval` treated a bare unit-variant name in a pattern as a new
   binding unless it was `None` (`crates/cjc-eval/src/lib.rs`, `match_pattern`). HIR, and so both MIR
   executors, treat every declared variant name as the variant (`crates/cjc-hir/src/lib.rs`, `lower_pattern`).
   With `enum Color { Red, Green, Blue }`, `match Green { Red => 1, Green => 2, Blue => 3 }` printed 1 in eval
   and 2 in MIR. Eval also bound `None` against a non-enum value: `match 5 { None => 1, _ => 2 }` was 1 in eval
   and 2 in MIR. Present since `3b84f0b`.
2. **A flat exhaustiveness check.** It looked only at top-level variant names. `match o { Some(0) => 1,
   None => 2 }` passed, though `Some(5)` reaches no arm; nested variants, tuples and structs were not checked;
   unreachable arms were never reported.
3. **Shapes that are not checked.** See the design note.

## Alternatives rejected

- **Fix F1 by making MIR bind like eval.** Then `Red` in a pattern would bind any value and every arm after it
  would be dead; no ML-family language works that way, and HIR's rule is the one the exhaustiveness checker,
  the docs and every test with unit variants assume.
- **Extend the flat check** with special cases for nesting. Maranget's usefulness algorithm is about the same
  size, handles every combination uniformly, gives unreachable arms for free and produces example patterns.
- **Report non-exhaustiveness only for enums and bools, as before.** A `match` on an `i64` with literal arms
  and no `_` fails at run time ("no arm matched") in both executors; Rust rejects it and OCaml warns. It is now
  an error (E0130) in `cjcl check`. No tracked program has one.

## The change

- **F1.** `match_pattern` takes eval's existing `variant_to_enum` map (prelude plus declared enums, collected
  before execution, as HIR does). A bare name in it is the unit variant: it matches that variant with no fields
  and nothing else, including non-enum values. Any other name binds. This changes eval's output for programs
  that match on such names; they now print what MIR always printed.
- **Exhaustiveness** (`crates/cjc-types/src/exhaustive.rs`, 335 lines): patterns lower to constructors
  (variant, `true`/`false`, tuple, struct or record, literal) and wildcards, with the same variant rule as F1.
  A column's constructors come from the checker's type, or, where it has none (`Any`, a generic field), from the
  patterns: a variant name finds its enum, a tuple pattern its arity. Integers, floats and strings have
  infinitely many constructors. `useful` and `witness` follow Maranget's paper. A missing case is an error with
  up to three example patterns (E0131 for a `bool` scrutinee, E0130 otherwise, so existing tests and tools keep
  their codes); an unreachable arm is a warning (W0003, "dead code"). `-0.0` and `0.0` literals are one
  constructor, because the runtime compares floats with `==`. A variant with the wrong number of fields matches
  nothing, as at run time.
- **ADT suite** (`tests/adt/`): six programs (unit variants, tuple variants, nested enums and `Option`,
  a recursive list, variant-name shadowing, `Result`), each run in eval, MIR and optimized MIR against output
  worked out by hand, plus a determinism test; and 11 exhaustiveness tests.

## Verification

- With the old eval restored, the ADT suite fails 3 of 6 programs in eval only, with F1's signature: every arm
  after the first unit variant collapses into it (`["1", "1", "1", "1", "1"]` for `unit_variants`). MIR was
  right throughout.
- With the old flat checker restored, 8 of 11 exhaustiveness tests fail; the 3 that pass are the cases it
  handled (a missing top-level variant, a `bool`, complete matches).
- Witnesses checked: `X(B)` for a missing nested variant, `Some(_)` behind `Some(0)`, `(false, false)` for a
  pair of booleans, `P { flag: false, .. }` for a struct, `Cons(_, Cons(_, _))` for a recursive list.
- **Effect on existing programs**, all 184 tracked `.cjcl` files, by AST scan and checker run:
  - F1: no program uses a bare variant name (or `None`) as a pattern; no tracked output changes. The scan
    finds the names in the new ADT programs, so it can see them.
  - Exhaustiveness: no new diagnostic. The first run flagged `CJC V 0.1/examples/04_structs_and_enums.cjcl`:
    a `record` pattern was treated as unknown. Records now destructure like structs, with a test.
- Existing exhaustiveness tests pass: `cjc-types` 46, `final_phase_hardening_before_vm` 3, `test_hardening` h2 7.
- Workspace suite (`cargo test --workspace --no-fail-fast`, debug, 2026-12-22): 392 test binaries, 12,886
  passed, 0 failed, 125 ignored, exit 0; `golden_hash_same_in_every_build` passed.

## Tradeoff

`cjcl check` now rejects programs it accepted: matches that really are incomplete. It runs only in `check`,
`ci` and `doctor`, so no program stops running. Eval's output changes for programs F1 affected, to agree with
MIR.

## Interview version

**60 seconds.** CJC has two interpreters, and they disagreed on something basic: in a `match`, is `Red` the
enum variant or a new variable? The compiler said variant; the tree-walking interpreter said variable unless it
was `None`, so it took the first arm every time. I made the interpreter use the declared variant names, the same
rule as the compiler, and wrote a suite of programs that runs in all three execution paths against answers
worked out by hand. Then I replaced the exhaustiveness check, which only looked at top-level variant names,
with Maranget's algorithm, the one OCaml and Rust use. It checks nested patterns, tuples, structs and booleans,
reports unreachable arms, and prints an example of a missing case, like `X(B)`.

**Follow-up questions.**

1. *What is "usefulness"?* A pattern row is useful against earlier rows if some value matches it and none of
   them. A match is exhaustive when a row of wildcards is not useful against all arms; an arm is unreachable
   when it is not useful against the arms before it. One recursive function answers both, by specializing the
   matrix on each constructor of the first column.
2. *How do you check types you don't know, like `Any`?* From the patterns: a variant name tells you its enum,
   so `Ok(v)`/`Err(_)` on an `Any` is complete. Integers and strings have infinitely many constructors, so only
   a wildcard completes them.
3. *How did you know F1 changed nothing else?* I scanned every tracked program's AST for patterns that are bare
   variant names: none outside the new tests. The scan does find them in the new tests, so it is not blind.
