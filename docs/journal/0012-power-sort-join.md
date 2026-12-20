# 0012: Integer power is exact, NaN sorts last, joins invent no category

- **Date:** 2026-12-19
- **Phase / step:** Phase 2, decisions from step 3 (T1, T2, T5 and T6 in journal 0011)
- **Claims:** C-40, C-41
- **Commit(s):** the commit that adds this file (on `5ad5ad6`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,669 passed, 0 failed. Results change, by decision of the owner.

## What changed

| | Before | Now |
|---|---|---|
| **T1** `(-2197) ** 5` | -51185893014090752 (through f64) | -51185893014090757, exact |
| **T2** `2 ** 63`, `65536 ** 5` | the largest integer | wraps, like `+ - *`: the smallest integer, and 0 |
| **T5** `arrange` with `desc`, NaN | first | last, as in an ascending sort |
| **T6** `left_join`, unmatched row, categorical column | the first category | `""`, like a string column |

- **Power:** `int_pow` in `crates/cjc-repro/src/dmath.rs`, used by `cjc-eval`, `cjc-mir-exec` and the
  constant folder, so the three cannot drift apart. Negative exponents keep their results: the fraction
  truncated toward zero, and the largest integer for `0 ** -1`. One exception: `(-1) ** b` with an odd
  `b` past 2^53 was 1 and is -1. `pow(a, b)` is the float function and is unchanged.
- **Sort:** `TidyView::arrange`. The lazy path calls it.
- **Join:** `gather_column_nullable` in `crates/cjc-data/src/lib.rs`, for the eager, lazy and suffixed
  left join. The level `""` is added only when a row is missing and no such level exists. It goes first,
  because `arrange` compares codes instead of strings when the levels are sorted. A right table without
  rows used to leave a code that pointed at no level.

## A test that said otherwise

`test_arrange_nan_sorts_last_desc` had a comment calling "NaN first in descending" the specified
behavior, but asserted no position. Two comments in `cjc-data` said the opposite, and `fct_reorder` puts
NaN last in both directions "same rule as arrange". The comment is replaced, and the test now asserts that
NaN is last. No other existing test changed.

## Checks

- `tests/owner_decisions.rs`: 7 tests. Power runs in every executor, folded and not folded.
- The teachers confirm it: the exceptions for `**` in `oracles/fuzz.py` and for descending sorts in
  `oracles/r/batch.R` are gone. 60,298 operations (seeds from 70,000,000) and 8,000 data-frame chains
  (from 60,000,000 and 70,000,000): nothing outside T3 and T4.
  Reports: `bench_results/phase2_step3_decisions/`.
- Executors and rewrites: 15,000 programs, 28,139 rewrites, no disagreement.
- Workspace suite: 12,669 passed, 0 failed, 125 ignored (350 binaries; 7 new tests).

## Limits

- An integer column still fills missing rows with 0, a boolean one with false and a date with 0: values
  that also occur in real data. The same problem as T6, but those types have no "empty" value.
- The fuzzer does not reach T6: scripts have no direct way to load a categorical column, so only the Rust
  tests cover it.
- The speed of `**` was not measured.
