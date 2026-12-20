# 0022: `clamp`, `argmax`, running and sliding extrema let NaN through

- **Date:** 2026-12-19
- **Phase / step:** Phase 2, follow-up of decision T3 (journal 0020); audit finding A-03
- **Claims:** C-40
- **Owner decision (2026-12-19):** "Commit, then clamp etc."
- **Commit(s):** the commit that adds this file (on `95aeb26`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,703 passed, 0 failed, 125 ignored (357 binaries; 3 new tests)

## The problem

After journal 0020 `t.max()` showed a NaN that `argmax(t)` ignored. `clamp` turned NaN into the lower bound, and the result
of `window_max` depended on where in the window the NaN stood.

## What changed

The rule in `crates/cjc-runtime/src/extremum.rs` has three more functions, `clamp`, `above` and `below`. These use it:

- `clamp` in the runtime and in the gradient graph, and `clip_grad`, which is the same operation on a number
- `argmax` and `argmin`: the index of the first NaN, as NumPy does
- `cummax` and `cummin`: NaN from the first NaN on
- `window_max` and `window_min`: NaN if the window contains one
- data frames: `cummax`, `cummin`, `rolling_max`, `rolling_min`, and `Min` and `Max` in the older `DataFrame` aggregation

The data-frame versions of the running and rolling functions were not on the list in journal 0020. They are the same
functions under the same names.

## Which results move

Only results with NaN in the input, or with NaN as a bound of `clamp`. The gradient of `clamp` at NaN stays 0.

Measured on the printed results of 42,000 calls before and after: none of the 34,328 without NaN in the array changed,
6,993 of the 7,672 with NaN did.

## Checks

- Three more tests in `tests/nan_extremum.rs`. All three fail on the old code.
- New judge `oracles/extremum.py`: NumPy 2.2.6 on random arrays with NaN, infinities, zeros and ties. Old code: each of the
  seven functions differs in 250 to 400 of 2,000 arrays. New code: 0 of 42,000 calls (three seeds).
- 12,000 programs, 19,916 gradient graphs and 61,076 operations judged by NumPy and Julia: no finding.
- Scholium `sweep`: the same 138 of 141.

Evidence: `bench_results/phase2_nan/`.

## Limits

- **The streaming `Min` and `Max` of data frames still skip NaN, because their documentation says so** ("NaN never wins",
  `StreamingAgg` in `crates/cjc-data/src/lib.rs`). `summarise` returns NaN for the same data. `minmax_columns` for CSV files
  also skips it. Changing documented behaviour is a decision for the owner.
- `topk` sorts by `total_cmp`: a NaN with a positive sign comes first, one with a negative sign last. On x86 `0.0 / 0.0` gives
  the negative one.
- `argmax` of an empty tensor is still 0 (Scholium job 0006). Fixed in journal 0044: an error.
- NumPy does not judge the data-frame verbs, `clip_grad` and the gradient graph. Only the tests do.
- The speed was not measured.
