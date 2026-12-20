# 0028: `auc_roc` counts a tie as half a win

- **Date:** 2026-12-19
- **Phase / step:** Phase 2, open point of journal 0027
- **Claims:** C-47
- **Owner decision (2026-12-19):** "Commit, then fix AUC"
- **Commit(s):** the commit that adds this file (on `c6a7f5f`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,722 passed, 0 failed, 125 ignored (362 binaries; 3 new tests)

## The problem

The AUC is the share of (positive, negative) pairs in which the positive one has the higher score, with a tie as half. `auc_roc`
broke ties by the order of the rows. So the scores `[0.5, 0.5]` gave 1 if the positive row came first, and 0 if it came last.

## What changed

`auc_roc` in `crates/cjc-runtime/src/ml.rs` takes all rows with the same score as one step of the ROC curve. -0 and 0 are the same score.
Locke's `binary_target_auc` already did this.

## Which results move

Only results where a positive and a negative row have the same score. Without ties the arithmetic is the same, to the bit:
2,000 random cases printed the same result before and after.

## Checks

- Three tests in `tests/auc_ties.rs`: small cases by hand, at least 400 random ones against a count of all pairs, in both row orders, and
  the bits of a case without ties. The first two fail on the old code.
- `oracles/ranks.py` now judges it too: SciPy 1.16.1, U of the positive rows over the number of pairs. Old code: 2,629 of 5,396
  differ. New code: 0, and 0 of 76,896 calls of the other 13 functions.
- dplyr on 10,000 chains: no difference.
- 12,000 programs and their rewrites, schedules included: no disagreement.
- Scholium `sweep`: the same 138 of 141.

Evidence: `bench_results/phase2_auc/`.

## Limits

- All NaN scores of one sign are tied, and the sign decides whether they come first or last (audit A-02, open). scikit-learn
  refuses NaN.
- The p-values of Mann-Whitney and Kruskal-Wallis still have no correction for ties. (Fixed in journal 0029.)
- The speed was not measured.
