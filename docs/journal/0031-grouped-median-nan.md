# 0031: a group with a NaN has no median

- **Date:** 2026-12-20
- **Phase / step:** Phase 2, found by the random test of journal 0030
- **Claims:** C-49
- **Owner decision (2026-12-20):** "Commit, then medians"
- **Commit(s):** the commit that adds this file (on `5780c16`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,736 passed, 0 failed, 125 ignored (366 binaries; 3 new tests)

## The problem

The grouped `Median`, `Quantile` and `Iqr` sorted with `partial_cmp(..).unwrap_or(Equal)`. That makes NaN equal to every number,
which is no order. With a NaN in the group the result depended on the order of the rows, and the sort could panic.
Only Rust code reaches them: a script cannot build these summaries.

## What changed

A NaN in the group gives NaN, as the grouped `sum`, `mean`, `min` and `max` already do. `sort_numbers` in
`crates/cjc-data/src/agg_kernels.rs` looks for a NaN before it sorts. It replaces nine copies of the sort: `agg_median_f64`,
`agg_quantile_f64`, two paths of `summarise`, and an unused `median` in `tidy_dispatch.rs`.

NumPy 2.2.6 also gives NaN. R 4.4.0 gives NA for `median`, and stops with an error for `quantile` and `IQR`.

## Which results move

- Groups with a NaN.
- The sign of a zero: -0 now sorts before 0, so this no longer depends on the order of the rows either.

All other results keep their bits.

## Checks

100,000 random groups of 1 to 60 values, 41,898 of them with a NaN, through `summarise` and the two kernels:

| | Old code | New code |
|---|---|---|
| Panics | 27,863 | 0 |
| Differs from NumPy | 10,450 | 0 |
| Depends on the order of rows, or panics | 47,171 | 0 |

Of the 58,102 groups without NaN, 50,375 keep all bits, 7,727 change only the sign of a zero, and none differ otherwise.

- Three tests in `tests/group_median.rs`. Two fail on the old code. The third checks that a NaN stays in its group.
- dplyr on 5,000 chains: no difference.
- The program fuzzer and Scholium were not rerun, because no script reaches this code.

Evidence: `bench_results/phase2_group_median/`.

## Limits

- The script functions `median`, `quantile` and `iqr` are other code (`cjc-runtime`). They don't panic, but the sign of a NaN still decides
  whether it counts as the smallest or the largest value (audit A-02, fixed in journal 0032): with n = 0.0 / 0.0, `median([n, 1.0, 2.0])` is 1 and
  `median([-n, 1.0, 2.0])` is 2.
- `Quantile` with an infinity next to the position can give NaN: at 0.5 of `[-inf, 1]` NumPy and R give -inf. Not changed.
- `Quantile` does not check that p is between 0 and 1.
- The speed was not measured.
