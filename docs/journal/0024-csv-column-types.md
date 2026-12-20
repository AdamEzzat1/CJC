# 0024: the CSV reader decides a column's type from all its cells

- **Date:** 2026-12-19
- **Phase / step:** Phase 2, found while checking journal 0023
- **Claims:** C-46 (new)
- **Owner decision (2026-12-19):** "NaN, then fix CSV"
- **Commit(s):** the commit that adds this file (branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,707 passed, 0 failed, 125 ignored (358 binaries; 4 new tests), run with journals 0023 and 0024 together

## The problem

The reader took the type from the first data row, where `0` and `1` meant boolean. Later cells that did not fit were replaced
without an error:

| Column | Was read as |
|---|---|
| `1,2,3` | `true, false, false` |
| `0,5,7` | `false, false, false` |
| `3,2.5,4.25` | `3, 0, 0` |

## What changed

All cells of a column decide. The first rule that fits gives the type: no text at all → Str; only `true` and `false` → Bool;
integers → Int; numbers → Float; anything else → Str. No cell is replaced by a made-up value any more.

An empty cell is missing. It follows the rule of journal 0023: `""` in a Str column, NaN in any other, and Int and Bool
become Float. Integers that `i64` or Float cannot hold exactly stay text.

This also closes the gap that ADR-0042 describes: an empty first cell no longer turns a numeric column into text.

## Which results move

- Columns of `0` and `1`, or starting with one of them: now Int, not Bool.
- Columns whose later cells do not fit the first one.
- Columns with empty cells: NaN instead of 0.

## Checks

- A test with 15 columns, a short row and kept white space in `tests/missing_cells.rs`, among them the three above.
- New judge `oracles/csv_types.py`: random columns against pandas 2.3.2. Old code: 3,069 of 9,000 columns differ. New code: 0.
- The fuzzer no longer has to keep 0 and 1 out of the first row (`fuzz/difffuzz/src/tidy.rs`).
- Speed: slower, because every cell is now looked at before it is read. Loading 200,000 rows of 6 columns took 1.24 times as long
  (median of 9 interleaved pairs, whole program, 0.40 s before; range 1.07 to 2.08, so the machine was noisy).

Evidence: `bench_results/phase2_csv/`.

## Limits

- `NA` and `?` are still text, as before. pandas would read `NA` as missing. The judge switches that off.
- Leading zeros are lost: `007` is the integer 7, as in pandas.
- `cjcl locke` has its own type rule, in which `0` and `1` still mean boolean. `StreamingCsvProcessor` reads each cell alone.
