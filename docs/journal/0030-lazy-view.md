# 0030: a lazy view gives what its steps give

- **Date:** 2026-12-19
- **Phase / step:** Phase 2, open point of journal 0023
- **Claims:** C-48
- **Owner decision (2026-12-19):** "Commit, then LazyView"
- **Commit(s):** the commit that adds this file (on `276afff`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,733 passed, 0 failed, 125 ignored (365 binaries; 8 new tests)

## The problem

`LazyView` (`crates/cjc-data/src/lazy.rs`, Rust only, no script can reach it) collects steps, reorders them and then runs them. Journal 0023
found that a filter on a right column moved below a left join and gave wrong rows. A random test against the same steps run one by one
found more: 45,260 of 200,000 chains differed. The faults:

1. A filter on a right column moved below a left join. Rows that it should remove came back with missing cells.
2. A filter on a left column moved below a left join. Which rows match decides whether an integer column of the right side becomes
   Float, so its type could change, and with it the result of a later division.
3. A filter on a column that the join drops (the right key, or any right column of a semi or anti join) should be an error. It ran on
   the right side instead.
4. A filter moved below a `mutate` with a window function. `cumsum`, `lag`, `rank` and the like then saw fewer rows.
5. Two filters became one, so the second ran on rows that the first had removed. A division by zero there was an error.
   A filter that divides had the same problem below a join.
6. A `select` of all columns in a new order was dropped.
7. `collect_batched` ran window functions on 2,048 rows at a time, lost computed columns if no row was left, and ignored unknown
   columns in a `select`.

## What changed

- A filter stays above a left join, and above a `mutate` in which a new value depends on other rows.
- A filter moves to the right side of an inner join only, and never if it uses a right key.
- A filter that divides is not merged into the one before it and does not move below a join.
- `select` is dropped only if the order is the same too.
- In `collect_batched`, a `mutate` with a window function runs on the whole frame, `select` is the normal one, and an empty result keeps its
  columns.

## Checks

- Eight tests in `tests/lazy_view.rs`. One runs 3,000 random chains of up to six steps, with joins, through `collect`, `collect_batched` and
  the direct steps, and compares names, types and bits. All eight fail on the old code.
- The random test with 1,000,000 chains: no difference.
- The 35 older tests of `lazy.rs` pass unchanged.
- The dplyr judge, the program fuzzer and Scholium were not run again: nothing outside `lazy.rs` uses it.

Evidence: `bench_results/phase2_lazy/`.

## Limits

- The promise holds for steps that are valid one by one. If one is not, the lazy view may still give a result, because a filter that moved
  below a `mutate` can remove the row that fails.
- If all summaries of a `group_summarise` can stream, the groups come in key order instead of first-seen order, `min` and `max` skip NaN, and
  `var` and `sd` can differ in the last bits. This is as before and needs an owner decision. The random test leaves these out.
- A computed column is Float if the frame has no rows, whatever the expression is. This is how the direct `mutate` works. So a filter that
  leaves no rows can still change a type. The random test avoids the one shape where that shows.
- Filters above a left join now run later, so such a chain can be slower. The speed was not measured.

## Found on the way

- The grouped `median`, `quantile` and `iqr` of data frames sort with a comparison that calls NaN equal to everything. With NaN in a
  group the result can depend on the row order, and the sort can panic, which the random test hit. Rust only: scripts have no such
  summaries. Fixed in journal 0031.
- `summarise` accepts a summary with the name of a key and then has two columns of that name. The streaming version refuses.
