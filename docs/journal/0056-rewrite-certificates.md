# 0056: certificates for the rewrite rules

- **Date:** 2026-12-22
- **Phase:** DAPP Phase 4, step 4 (`docs/program/PHASE4-DESIGN.md`)
- **Decision:** ADR-0062 D6 (certificates by kind); owner decision Q2 (Z3 in a venv under `oracles/`)
- **Claim:** C-73
- **Scholium:** job 0008, commit `ce37d9f` in a local clone (branch `cjc-phase4-rewrites`, on top of
  the open PR #3); not pushed, no PR yet

## Problem

ADR-0062 D1 lets a rule in only if it is exact for every input its condition admits. Step 3's tests
sample inputs; they cannot show "every". For 64-bit integers and IEEE doubles, "every" is 2^64 inputs
per variable, so it needs a proof.

## Alternatives rejected

- **Exhaustive testing over special values** (`±0`, `±inf`, NaN, `MIN`, `MAX`, ...). It finds the
  known traps but proves nothing about the other 2^64 values, and it cannot see R8's trap at all:
  the failing case is not a value but an operand that errors.
- **Lean only.** Lean core has no IEEE semantics, so the Float forms (where the traps are) would be
  unproved. Lean proves the ring and Bool forms; Z3 proves all forms.
- **Certificates kept in CJC.** The program puts verification in Scholium. CJC keeps a copy of the
  records and a test that ties them to the rule table.

## The change

**Z3** (`z3-solver` 5.5.0 in `oracles/.venv-z3`, pinned in `oracles/teachers.lock.json`; the venv is
git-ignored). Scholium's `tools/smt/rewrite_cert.py` reads `specs/rewrite/r01.json` ... `r15.json`
(21 rule forms) and, for each kind of `x` a rule's condition admits, asks Z3 for an `x` on which the
two sides give different CJC results. The model follows `crates/cjc-mir-exec/src/lib.rs`:

- each value has a kind and the kinds must match (`2 * 1.0` is a Float);
- Int is a 64-bit bit-vector with wrapping `+ - * /` and negation; `/ 0` is an error;
- Float is IEEE binary64, round to nearest even; equal means both NaN or the same value and sign;
- mixed operands convert with `as f64`; `&&` and `||` short-circuit;
- `x` may fail unless the condition says it cannot; both sides must fail on the same inputs.

**Known-bad rules** (`specs/selftest/rewrite_*.json`) must be refuted:

| Rule | Z3's counterexample |
| --- | --- |
| `x + 0.0 → x`, Float | `x = -0.0` (`-0.0 + 0.0 = +0.0`) |
| R8 without "x cannot fail" | `x` fails: `x * 0 → 0` hides it |
| R5 for an Int `x` | any `x`: `x * 1.0` is a Float |

**Lean** (Scholium `lean/ScholiumProofs/Rewrite.lean`, core only): R1, R2, R4, R8, R9, R14 over any
`Lean.Grind.CommRing` (ℤ, ℝ, and `BitVec 64`, which is CJC's Int), R6 as `BitVec.sdiv x 1 = x`, and
the Bool forms R10-R13, R15. Axioms: `propext`, `Classical.choice`, `Quot.sound` for ring forms, none
for Bool forms.

**Gate:** Scholium's gate gains a record kind: an op starting with `rewrite::` needs a passing
`rewrite_certificate`. A solver `unknown` is an error, never an acceptance. `scripts/check-all.sh`
runs both spec sets.

**CJC:** `tests/refs/rewrite_certificates.jsonl` is the record output; `tests/rewrite_certificates.rs`
fails if `egraph_pass::rules()` has a rule with no passing certificate, if a certificate names a rule
the pass does not have, or if a numeric rule lacks its Int or Float certificate.

**Deviation from the design:** the design put the specs in `specs/proposed/rewrite_*.json`. Scholium's
CAS step feeds every file in `specs/proposed/` to the VJP checker, which would reject them, so they
live in `specs/rewrite/`.

## Verification

- 31 records (21 forms × admitted kinds), all `unsat`; 3 known-bad rules refuted.
- Mutations of the specs, each refuted: R3 with `-0.0` (`x = -0.0`); R8 without totality; R14 with
  rhs `-x` (`x = 2^62`, `x = +0.0`); R15 admitting Int.
- Mutation of the coupling: renaming R7 in `rules()` fails `tests/rewrite_certificates.rs`.
- Scholium gate tests: 21 pass, including two new ones (a rewrite record needs its certificate and
  nothing else stands in for it; a VJP record cannot pass as a rewrite record).
- Lean builds (`lake build`, 14 jobs); axiom audit as above.
- Checked against the runtime: `false && 5` and `true || 2.5` print `false` and `true` in eval and
  mir-opt, so the short-circuit model is right.

## What is not proved

- **NaN payloads.** Z3's FP theory has a single NaN. Payloads rest on ADR-0062 D2 (no signaling
  NaNs) and the hardware test in `cjc-repro`. Rust does not promise payload propagation across
  platforms; the test pins it on this one.
- **That the model is the runtime.** The model is transcribed from `binop_int`, `binop_float` and
  `eval_unary`; the step 3 gate and fuzzer test the runtime directly. A change to those functions
  must be mirrored in the model.
- **The pass's side conditions.** Z3 proves "if x is an Int, the rule is exact". That the pass only
  fires when x is an Int is tested (step 3), not proved.

## Interview version

**60 seconds.** A compiler rewrite like `x * 1 → x` looks obviously right, but in CJC it's wrong if `x`
is a string, it changes the type if the 1 is `1.0` and `x` is an Int, and `x + 0.0 → x` is wrong for
`-0.0`. So every rule needs a proof for every input its condition allows. I wrote a Z3 model of CJC's
runtime: wrapping 64-bit integers, IEEE doubles with signed zeros, short-circuit booleans, value
kinds, and operands that can fail. For each rule and each kind, Z3 searches for a counterexample;
`unsat` is the proof. Three deliberately wrong rules are in the suite and must be refuted, so the
checker can't silently pass everything. Lean proves the ring identities a second way. A CJC test ties
the certificates to the rule table, so a new rule without a proof fails the build.

**Follow-up questions.**

1. *Why model failing operands at all?* Because `x * 0 → 0` is exact on values but drops `x`'s
   evaluation. If `x` is `1 % 0`, the original errors and the rewrite returns 0. Z3 finds that only if
   the model lets `x` fail; with the "cannot fail" condition it proves the rule.
2. *What does `unknown` from Z3 mean for the gate?* It is an error, never a pass. Floating-point
   queries can be slow; these finish in seconds, and a timeout would block the rule, not accept it.
3. *Why both Z3 and Lean?* They fail differently. Z3 covers floats but is a large trusted solver;
   Lean's kernel is small but has no IEEE floats. Where they overlap (integers, booleans), two
   independent proofs agree.
