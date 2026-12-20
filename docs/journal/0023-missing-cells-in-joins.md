# 0023: a join marks missing cells with NaN

- **Date:** 2026-12-19
- **Phase / step:** Phase 2, the `left_join` row under "Decisions for Adam" in `docs/program/PHASE2-REPORT.md`
- **Claims:** C-41
- **Owner decision (2026-12-19):** "NaN, then fix CSV"
- **Commit(s):** the commit that adds this file (on `f409878`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,707 passed, 0 failed, 125 ignored (358 binaries; 4 new tests), run with journals 0023 and 0024 together

## The problem

A left join filled an integer column with 0 where a row had no match, a boolean column with false and a date column with
1970-01-01. Nothing told these apart from real data. With scores 40 and 60 and one unmatched row the mean was 33.3, and
`df_fill_na` and `df_drop_na` did nothing. Float columns already got NaN. The specification promised a third thing, `i64::MIN`.

## What changed

`Column` has no value for "missing" in integers, booleans and dates. So a column of these types that gets a missing cell
becomes Float, as in pandas: NaN where the cell is missing, 1 and 0 for booleans, milliseconds for dates. Strings keep `""`.

- The same rule in `left_join` (all three versions), `right_join`, `full_join` and `pivot_wider`.
- If every row has a match, the column keeps its type and values.
- An integer that Float cannot hold exactly (some above 2^53) is an error that names the column and the value, not a rounded number.
- For Rust callers: `to_column_filled` and its three relatives still cannot fail, and round such integers. The new
  `try_to_column_filled` and `try_to_tidy_view_filled` return the error. Scripts use the latter.

## Which results move

Integer, boolean and date columns of a join or `pivot_wider` with at least one missing cell. Their type changes as well.

## Checks

- Three tests in `tests/missing_cells.rs`: every join, the integer limit, and scripts in both executors. The last one needs the
  new CSV reader and comes with journal 0024.
- One existing test pinned the 0 and was changed on purpose: `test_nullable_frame_to_dataframe_filled`.
- dplyr 1.2.1 judges chains of verbs: the rule "fills with 0" is gone from `oracles/r/batch.R`. Old code, 1,000 chains: 143 differ.
  New code, 10,000 chains: no wrong cell in a join. One chain differs in `distinct`, see Limits.
- 12,000 programs and their rewrites, schedules included: no disagreement.
- Scholium `sweep`: the same 138 of 141.

Evidence: `bench_results/phase2_joins/`.

## Limits

- A missing string is still `""`, like a real empty string.
- A date column with missing cells loses its type.
- dplyr judges only `left_join`, with one integer and one float column. `right_join`, `full_join`, `pivot_wider`, booleans
  and dates are covered by tests only.
- **Grouping by a Float column gives text keys** (`"2.5"`), where integer keys stay integers. That is older than this
  change, but an integer column with missing cells now runs into it: 105 of the 10,000 chains. The judge accepts a text key that
  reads as R's number and counts it. Fixed next, journal 0025.
- `distinct` tells -0 from 0, dplyr does not (one chain). Also older, and open.
- **`LazyView`, which scripts cannot reach, gives wrong rows for a filter after a left join.** The optimizer moves a filter on a
  right-hand column into the right frame, so rows that should go come back as unmatched: 3 rows instead of 1 in the probe.
  Older than this change. (Fixed in journal 0030.)
