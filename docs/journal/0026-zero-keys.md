# 0026: -0 and 0 are one key

- **Date:** 2026-12-19
- **Phase / step:** Phase 2, open point of journals 0023 and 0025
- **Claims:** C-41
- **Owner decision (2026-12-19):** "Commit, then fix -0"
- **Commit(s):** the commit that adds this file (on `8a7d279`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,714 passed, 0 failed, 125 ignored (360 binaries; 4 new tests)

## The problem

Data frames compare keys as text, and -0 prints as `-0`. So `group_by` and `distinct` saw two values where `==` sees one.
A multiplication such as `0 * -1.5` gives -0 without a hint. Joins had the same fault, which the dplyr judge could not see
because it joins on text: two frames that each hold 0 and -0 gave 2 matching rows, not 4.

## What changed

`Column::key_text` in `crates/cjc-data/src/lib.rs` is the text of a cell as a key. It adds 0 to a Float, which turns -0 into 0 and
changes no other number. These use it: `group_by`, `distinct`, all joins, `pivot_wider`, factors, the streaming summary and the older
`DataFrame` pipeline. Printing a frame still shows -0.

`n_distinct` compared bits. It now counts -0 and 0 as one value, and all NaN as one, for arrays and in `summarise`.

## Which results move

Only results for Float data with -0 as a key, or with NaN of different signs in `n_distinct`. A group of zeros now has the key 0, also if
all its cells were -0. `distinct` keeps its first row as it is.

## Checks

- Four tests in `tests/zero_keys.rs`. All fail on the old code.
- The fuzzer now writes -0 into its frames. dplyr 1.2.1: old code, 9 of 1,000 chains differ. New code, 0 of 10,000.
- 12,000 programs and their rewrites, schedules included: no disagreement.
- Scholium `sweep`: the same 138 of 141.

Evidence: `bench_results/phase2_zero_keys/`.

## Limits

- **Ranks still compare bits:** `rank`, `dense_rank`, `cume_dist`, `percentile_rank`, `spearman_cor`, Mann-Whitney,
  Kruskal-Wallis and Wilcoxon, and also `mode`. (Fixed in journal 0027. Wilcoxon was never affected.) `rank([0.0, -0.0, 2.5])` is `[2, 1, 3]`; with ties it would be
  `[1.5, 1.5, 3]`. This can change the result of a statistical test, so it is a decision for the owner.
- dplyr does not judge joins on Float keys, `pivot_wider` and `n_distinct`. Only the tests do.
- The speed was not measured.
