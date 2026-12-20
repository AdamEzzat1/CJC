# 0027: -0 and 0 are tied in ranks

- **Date:** 2026-12-19
- **Phase / step:** Phase 2, open point of journal 0026
- **Claims:** C-47 (new)
- **Owner decision (2026-12-19):** "Commit, then fix ranks"
- **Commit(s):** the commit that adds this file (on `4449ba5`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,719 passed, 0 failed, 125 ignored (361 binaries; 5 new tests)

## The problem

The rank functions sort with `total_cmp` and find ties with `to_bits`. Both tell -0 from 0, so `rank([0.0, -0.0, 2.5])` was
`[2, 1, 3]`. Statistical tests are built on these ranks: for `[1, 0]` against `[-0, 0]` Mann-Whitney gave U = 0.5, not 1.

A second fault was found on the way: in a data frame, `DExpr::Rank` never ended on a column with NaN, because NaN is not equal to
itself. Only Rust callers can use it.

## What changed

- `one_zero` in `crates/cjc-runtime/src/stats.rs` turns -0 into 0. These call it first: `rank`, `dense_rank`, `row_number`, `ntile`,
  `cume_dist`, `percentile_rank`, `kendall_cor`, `mode`, `mann_whitney` and `kruskal_wallis`. `percent_rank` and `spearman_cor` use
  `rank`.
- `DExpr::Rank` and `DExpr::DenseRank` use the functions of the runtime instead of copies. NaN is ranked as there.

Journal 0026 named Wilcoxon too. That was wrong: it ranks absolute differences without the zeros.

## Which results move

Only results for data with -0. `mode` reports 0, never -0. For data frames, also ranks of columns with NaN.

## Checks

- Five tests in `tests/zero_ranks.rs`. Four fail on the old code, the fifth pins that neighbours of zero stay apart.
- New judge `oracles/ranks.py`: SciPy 1.16.1 on arrays with ties and both zeros, 13 functions. Old code: 23,397 of 76,866
  calls differ. New code: 0.
- dplyr on 10,000 chains: no difference.
- 12,000 programs and their rewrites, schedules included: no disagreement.
- Scholium `sweep`: the same 138 of 141.

Evidence: `bench_results/phase2_ranks/`.

## Limits

- **`auc_roc` ignores ties altogether**, zeros or not: two equal scores give 1 or 0, depending on the order of the rows. 0.5 is right. (Fixed in journal 0028.)
- The p-values of Mann-Whitney and Kruskal-Wallis have no correction for ties, unlike SciPy's. The judge compares U and H only.
- The sign of a NaN still decides whether it ranks first or last (audit A-02, open). The judge uses no NaN.
- The speed was not measured.
