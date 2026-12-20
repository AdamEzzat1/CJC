# 0032: NaN has one place in every sort

- **Date:** 2026-12-20
- **Phase / step:** Phase 2, audit A-02, open point of journals 0027 to 0031
- **Claims:** C-50 (new), C-47
- **Owner decision (2026-12-20):** "Commit, then NaN sign", for the rule that NaN in gives NaN out
- **Commit(s):** the commit that adds this file (on `fb1f78f`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,741 passed, 0 failed, 125 ignored (367 binaries; 5 new tests)

## The problem

A NaN has a sign bit that says nothing: on x86, `0.0 / 0.0` has it set. Sorts with `total_cmp` put such a NaN first and others last.
So `median([n, 1.0, 2.0])` was 1 for `n = 0.0 / 0.0`, and 2 for `-n`. `sort` and `tensor_sort` treated NaN as equal to every
number, and returned arrays that were not sorted (audit A-02).

## The rule

`order` in `crates/cjc-runtime/src/stats.rs`: NaN is larger than every number, all NaN are equal, and -0 equals 0.

1. **Functions that order values** use it: `sort`, `array_sort_by`, `argsort`, `tensor_sort`, `tensor_argsort_axis`, `topk`, `nth_element`,
   `rank`, `dense_rank`, `row_number`, `ntile`, `percent_rank`, `cume_dist`, `fdr_bh`, `mode`. In descending order NaN comes first,
   so `topk` agrees with `argmax`.
2. **Statistics** are NaN if the data holds a NaN, like `max` and `min`: `median`, `quantile`, `iqr`, their fast versions, `mad`,
   `trimmed_mean`, `percentile_rank`, `spearman_cor`, `kendall_cor`, `auc_roc`, `mann_whitney`, `kruskal_wallis`,
   `wilcoxon_signed_rank`, Levene's test and the bootstrap. `winsorize` makes every value NaN.

Found on the way and fixed by the same rule:

- `wilcoxon_signed_rank` left out pairs with a NaN without a word.
- The Kolmogorov-Smirnov and Anderson-Darling tests gave ordinary numbers for data with a NaN, because `f64::max` skips it.
- Nelder-Mead took a NaN with the sign bit for the minimum. It is now the worst value.
- `qcut` with a NaN is an error, because there are no quantiles to cut at. Before, the NaN shifted the cuts.

## Which results move

Data with a NaN. Without NaN, only `argsort`, `topk` and `array_sort_by` with both zeros: -0 and 0 are now tied and keep their order, as in
NumPy. Before, `argsort` of `[0, -0]` was `[1, 0]`.

## Checks

`oracles/ranks.py` now also judges the sorts and medians, and has `--nan`. SciPy 1.16.1 and NumPy 2.2.6, three seeds:

| Calls that differ | Old code | New code |
|---|---|---|
| Without NaN | 1,757 of 165,950 (all `argsort`) | 0 |
| With NaN of both signs | 65,364 of 166,744 | 0 |

- Five tests in `tests/nan_order.rs`, in both executors and with both signs. All fail on the old code.
- 12,000 programs and their rewrites, schedules included: no disagreement.
- Scholium `sweep`: the same 138 of 141.
- dplyr was not rerun: data-frame verbs have their own order, which did not change.

Evidence: `bench_results/phase2_nan_order/`.

## Speed

Two million random numbers, whole process minus setup, 7 alternating pairs on one machine, median ratio new / old (range), release
build without LTO:

| `argsort` | `topk` | `sort` | `median` | `rank` | `tensor_sort` |
|---|---|---|---|---|---|
| 1.22 (1.15 to 1.34) | 1.20 (1.13 to 1.28) | 1.06 (0.98 to 1.20) | 0.97 (0.64 to 1.24) | 0.92 (0.82 to 0.99) | 0.83 (0.73 to 0.87) |

`argsort` and `topk` are about 20% slower, and `tensor_sort` is faster.

## Where the teachers disagree

- SciPy gives NaN for all ranks if one value is NaN. R ranks NaN last, and so does CJC.
- SciPy's `trim_mean` may trim the NaN away. R gives NA, and CJC gives NaN.
- R's `wilcox.test` leaves NaN out. SciPy gives NaN, and so does CJC.

## Limits

- `fdr_bh` and `bonferroni` turn a NaN p-value into 1 and count it as a test. R keeps it NaN and does not count it.
  Fixed in journal 0034.
- `cut` puts a NaN into the highest bin. Not changed. Fixed in journal 0044: `NA`.
- `sort` leaves strings in their old order without an error. Not changed.
- One sort in `cjc-abng` still treats NaN as equal to every number. So did the charts (`cjc-vizor`), fixed in journal 0033.
