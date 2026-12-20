# 0045: `same_outcome` is written, and Phases 1 and 2 merge before their learning gates

- **Date:** 2026-12-20
- **Phase / step:** Phase 2, Q5 of `docs/program/PHASE2-DESIGN.md`
- **Claims:** C-36 (the rule it states)
- **Owner decision (2026-12-20):** asked "Should I write `same_outcome` myself instead of you, and merge Phase 1 and then Phase 2
  into master without waiting for the learning gates?", Adam answered "yes"
- **Commit(s):** the commit that adds this file (on `2b101c9`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** the fuzzer's 27 tests pass; 41,000 programs without a disagreement

## What this changes in the program

The program asked Adam to write one core piece per phase, and Q5 chose `same_outcome`. Adam chose instead that Claude writes
it, and that Phase 1 and Phase 2 merge into `master` without waiting for their learning gates. The gates are no longer a
condition for these merges. The two gate sessions stay open as learning, without blocking anything.

## The rule

`same_outcome` in `fuzz/difffuzz/src/run.rs`:

- values agree only bit for bit (`Canon` has made every NaN the same already)
- errors agree by kind, whatever their wording (Q3)
- **new: two errors of kind `Other` agree only with the same text.** `Other` holds every error that fits no other kind, such
  as "p must be in (0,1)" and "need at least 4 values", so the kind alone says nothing about why the programs failed.
- a value, an error and a panic never agree, and a panic not even with a panic

**Alternative rejected:** any two `Other` errors agree, as in the stand-in. Simpler, but it hides a program that fails in one
executor for one reason and in the other for another. The cost of the strict rule: an error worded differently in one
executor alone is a false alarm. 20,000 programs before the rule (5,000 each of `stats`, `mixed`, `scalar`, `tensor`) gave
none, and `Other` errors came only from `stats`.

## Checks

- A new unit test, `other_errors_agree_only_with_the_same_text`; the four earlier ones pass unchanged.
- 41,000 programs from seed 980,000,000: 10,000 each of `stats`, `mixed`, `scalar`, `tensor`, and 1,000 of `parallel` with
  7,000 schedules. 0 disagreements (`bench_results/phase2_same_outcome/campaigns.txt`).
- The rule is stricter than the stand-in in one case only, so every fault the stand-in found (C-37, journal 0043) is still
  found. The planted faults were not rerun.

## Limits

- The workspace suite was not rerun for this commit: only the fuzzer crate changed. The suite of journal 0044 (12,773
  passed) left this crate out, and its 27 tests pass now.
