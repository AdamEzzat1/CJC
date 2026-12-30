# 0106: Testing the checker

- **Date:** 2026-12-30
- **Work:** Run 2 ecosystem prompt, Phase A, step A6 (`docs/program/PHASE-A-DESIGN.md`, section 8)
- **Claim:** C-131
- **Code:** `crates/cjc-cli/src/pkg/selftest.rs`
- **Tests:** `tests/test_pkg_selftest.rs`
- **Decision record:** ADR-0071, which replaces ADR-0013

## Problem

`cjcl pkg verify` says "passed". Someone who installed `cjcl` cannot see whether it would ever say anything else.

## The change

`cjcl pkg selftest` builds a small library, checks that `verify` accepts it, and damages it in 14 ways, one at a time: a changed proof, a proof with `sorry`, old hashes, a forged Scholium ledger, a wrong level, a broken policy, an invented cache entry and so on. Each must be refused.

## Two rules that make it a test

- **The undamaged library must pass first.** A checker that refuses everything would refuse all 14 cases too.
- **The reason must be the right one.** A case that fails because of a typing mistake in the test would look like a success. So each case names a text that must stand in the answer.

A case whose tool is missing is "not run", never "refused". With `--require-tools` that is an error.

## Who tests the self-test?

- One test gives it a checker that accepts everything. It must report every case as accepted.
- One gives it a checker that refuses everything. It must stop at the undamaged library.
- 11 faults planted in the real checker. The self-test noticed 10. The last one lets a Scholium certificate count for functions in CJC-Lang; the forged ledger was still refused, because `verify` runs Scholium again. `test_pkg_verify` catches it.
- Full suite: 13274 passed, 0 failed, 125 ignored.

## Limits

- Case 13, two executors that disagree, changes an output by hand. No program is known on which they disagree. So it tests the comparison, not the executors.
- The Lean case needs Lean 4.36.0.
- The 14 cases are the forgeries that I thought of. Passing them does not show that there is no other one.
- The prompt asks for these as cases of Scholium's own self-test. Scholium does not know libraries or policies, so they are here, as approved with the design.

## Interview version

"Our package tool checks whether claims about functions still hold. To check the checker, it builds a tiny library, forges it in 14 ways, and makes sure that each forgery is refused for the right reason."

**Q: Why does the reason matter?**
A: A forged library can fail for a boring cause, like a missing file. Then the test is green, and the protection was never tried.

**Q: Why start with a library that is fine?**
A: Without it, a program that always says no would get full marks.

**Q: What does it not show?**
A: That the evidence is good. A test can compare with the wrong numbers, and a theorem can be about something else. A person has to read that.
