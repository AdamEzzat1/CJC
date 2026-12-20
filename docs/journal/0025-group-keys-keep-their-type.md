# 0025: group keys keep the type of their column

- **Date:** 2026-12-19
- **Phase / step:** Phase 2, found by the dplyr judge while checking journal 0023
- **Claims:** C-41
- **Owner decision (2026-12-19):** "Commit both, then fix the text group keys"
- **Commit(s):** the commit that adds this file (on `f440f81`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,710 passed, 0 failed, 125 ignored (359 binaries; 3 new tests)

## The problem

`group_by(["price"]).summarise(...)` gave the prices as text: `"2.5"`, not 2.5. Integer and boolean keys kept their type,
dates became text such as `"1000ms"`. Since journal 0023 an integer column with missing cells is a Float column, so more
scripts ran into this. Two versions for Rust callers, `summarise_across` and `summarise_streaming`, wrote every key as text.

## What changed

`key_column` in `crates/cjc-data/src/lib.rs` turns the keys back into the type they came from. All three versions use it. The
keys are still compared as text inside. That loses nothing: Rust prints a Float with enough digits to read it back exactly.

Categorical keys of `summarise` and `summarise_across` still become text, as before.

## Which results move

Only the type of Float and date keys in `summarise`, and of integer, boolean, Float and date keys in the two Rust versions.
The groups, their order and all aggregates are the same. A script that relied on the text has to convert the key.

## Checks

- Three tests in `tests/group_keys.rs`: six key types in all three versions, and a script in both executors. All fail on the
  old code.
- The fuzzer now also groups by Float columns, which it avoided before. dplyr 1.2.1 judges the result, without the special
  rule that journal 0023 needed. Old code: 112 of 1,000 chains differ.
  New code: 2 of 10,000, both because CJC tells -0 from 0 (see Limits).
- 12,000 programs and their rewrites, schedules included: no disagreement.
- Scholium `sweep`: the same 138 of 141.

Evidence: `bench_results/phase2_group_keys/`.

## Limits

- -0 and 0 are two groups, as in `distinct`. In dplyr they are one. Open.
- The speed was not measured.
