# 0033: charts leave out missing values

- **Date:** 2026-12-20
- **Phase / step:** Phase 2, open point of journal 0032 (audit A-02)
- **Claims:** C-51
- **Owner decision (2026-12-20):** "Commit, then charts"
- **Commit(s):** the commit that adds this file (on `4fba531`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,748 passed, 0 failed, 125 ignored (368 binaries; 7 new tests)

## The problem

A NaN in the data broke charts in four ways:

- A step chart panicked. Box, violin, boxen and swarm charts sorted with NaN equal to every number, so they could be wrong or panic.
- Lines, areas, bars and error bars wrote `NaN` into the SVG file, which browsers do not draw.
- A fitted line, its equation in `vizor_lmplot`, a density and a pie chart were lost entirely through one NaN.
- In a heatmap a NaN cell was transparent, so on a white background it looked like the lowest value. A cluster map with one NaN in its data merged a cluster with
  itself, and showed only the first variable.

## The rule

NaN and infinities are missing, and a chart leaves them out. `finite` and `finite_pairs` in `crates/cjc-vizor/src/stats.rs` are the only
places that decide this.

- **Points, bars, error bars, fitted lines, histograms, densities, boxes and the rest** use the rows with good values. The chart is byte
  for byte the one without the other rows.
- **Lines, areas and steps** have a gap. A line across it would show values nobody measured. ggplot2 and matplotlib do the same.
- **A category without a good value** keeps its place on the axis, so labels stay with their values.
- **A NaN cell in a heatmap** is grey (`#7f7f7f`), the default of ggplot2.
- **Clusters with a NaN distance** are merged last, at the height of the merge before.

## Which results move

Only charts of data with NaN or infinities. 7,920 random charts of 33 kinds without them are the same files as before.

## Checks

- Seven tests in `tests/chart_nan.rs`. All fail on the old code. One draws 40 random data sets in 21 kinds of chart with and without broken
  rows, and compares the files.
- The program fuzzer, dplyr and Scholium were not rerun: nothing outside `cjc-vizor` changed.

Evidence: `bench_results/phase2_charts/`.

## Limits

- The axis still covers a row with one good and one missing value, as in ggplot2.
- Nothing tells the user that rows were left out. ggplot2 prints a warning.
- `vizor_corr_matrix` gives NaN for a pair of columns if one has a NaN. It does not use the pairs of good values.
- An annotation at a NaN position is still written as NaN.
- On a logarithmic axis, values of 0 and below are drawn far outside the chart, as before.
- One sort in `cjc-abng` still treats NaN as equal to every number.
