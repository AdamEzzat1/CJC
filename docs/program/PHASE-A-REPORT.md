# Phase A report: libraries with certificates

- **Branch:** `claude/dapp-phase6-evolution`. Steps A1 to A5 are `253e350`, `5139d79`, `7199814`, `64f9859` and `fc242b7`; step A6 comes with this report.
- **Date:** 2026-12-30
- **Format:** ecosystem prompt, "Reporting format". Design: `PHASE-A-DESIGN.md`. Decision record: ADR-0071.

## 1. What changed

1. **Bastion states what each of its 56 functions is worth**, in `lib/bastion/cjc.toml` (A1).
2. **Each function has a hash** of its code and of all that it calls (A2).
3. **Certificates tie evidence to code and runtime.** If one of them changes, the level drops by itself (A3).
4. **`cjcl pkg verify` runs the evidence again**, with Lean, Z3 and Scholium where a library uses them. A CI job does it for Bastion (A4).
5. **Dependencies, a trust policy and an audit** in Markdown and JSON (A5).
6. **`cjcl pkg selftest`** forges a library in 14 ways and expects 14 refusals (A6).

Between them, `194b8f7` fixed the permutation tests, which missed ties hidden by rounding. That changes p-values. Nothing else in Phase A changes a result of a CJC-Lang program.

## 2. Trust table

**All 56 functions are Tested, none is higher.** Each rests on the same three certificates: `certs/parity.toml` (`2896e91744d3`), `certs/replay.toml` (`b5d5feb40ac9`), `certs/tests.toml` (`51acd16272c9`). The numbers are the first 12 digits of the files' SHA-256. The code hash of each function is in the manifest.

"Tested" means: compared with numpy, scipy or statsmodels on small inputs, and equal bits in both executors. It says nothing about large inputs. The table is at the end.

**Six functions are Tested and have a known fault (BAS-2):** `rolling_var`, `rolling_std`, `rolling_zscore`, `rolling_cov`, `rolling_corr` and `rolling_beta` lose their digits when the values are large compared with their spread. The reference inputs do not show it. It stands in the assumptions, and the fix is yours to write. **Fixed 2026-12-31** (journal 0115).

## 3. Verification

- `cjcl pkg verify --no-cache lib/bastion`: 3 of 3 certificates pass, 56 functions, 0 worth less than declared.
- `cjcl pkg selftest`: 14 cases, 14 refused, with Lean 4.36.0 here.
- **Replay:** one certificate, Bastion's 147 printed lines, equal in 3 executors and with 1 and 8 threads. Essex and swarm are not in the repository yet, so there is no replay of a search library.
- **Audit findings of Phase 0:** the tests for BAS-1, BAS-3, SNAP-2, SNAP-3, RGX-1 and EFF-1 pass. **BAS-2 and SNAP-1 are open**; both are learning gates.
- **Planted mistakes:** 98 in Phase A, 91 noticed at first. Five of the other seven led to a missing test, one to a line that nothing needed, and one only changes a message.
- Full suite: 13274 passed, 0 failed, 125 ignored.
- **CI:** "Library Evidence" passed on its first run on GitHub (`64f9859`). On that commit three macOS jobs never got a machine.

**Not checked:** error bounds. FPTaylor and Gappa are not installed, so a certificate of the kind `bound` never counts. No library uses Lean, Z3 or Scholium yet; only tests exercise those paths.

## 4. Performance

No comparison with teachers: Phase A changes no numeric code apart from the permutation test. `verify` takes about 10 s for Bastion in a debug build, and 0.2 s from the cache (one run each).

## 5. Agent results

None. The agent is Phase D.

## 6. Journal and learning gate

- Journals 0100 to 0106, each with an interview version. Claims C-125 to C-131.
- **The learning gate of this phase was the rule for certificates that no longer count.** You asked for the answer, so I wrote it (`effective_trust` in `certificate.rs`, journal 0103). By your rule that you must be able to explain each change, that is the piece to study first.

## 7. Differences from the prompt

| Prompt | Now | Why |
|---|---|---|
| A function without valid evidence drops to Tested | drops to **Unverified** | old evidence does not even show "tested"; you approved it |
| Self-tests are cases of Scholium's `selftest` | in `cjcl pkg selftest` | Scholium does not know manifests or policies |
| `verify` runs on install | in CI and by hand | nothing installs packages yet |
| Replay contract with seed, data hash and configuration hash | a certificate `replay` with a result hash | Bastion has no data and no configuration; the rest comes with Essex and swarm |

## 8. Risks

- **Every change of a crate below the executors makes all certificates old**, and CI fails until `cjcl pkg verify --write lib/bastion`. If that becomes a habit and nobody reads the diff, the levels lose their value.
- **A level is only as good as its evidence.** Nobody checks by machine whether a theorem or a reference is about the right thing. BAS-2 shows it: the tests pass and the fault is there.
- `verify` runs programs of a library without a sandbox.

## 9. Decisions that wait for you

1. **Phase B:** start, and with which library? I propose `cjc-reduce`, because the others sum with it.
2. **BAS-2 and SNAP-1:** both are yours to write. BAS-2 comes before any higher level for `rolling`.
3. **p-values of 0** in the permutation tests: (count + 1) / (b + 1) avoids them.
4. **Pull request 23:** its description does not mention Phase A yet, and merging is your decision.

## Trust table: Bastion 0.1.0

| Function | Level | Scope | Assumptions |
|---|---|---|---|
| `descriptive.cummean` | Tested | Mean of the first i values, for every i. The sum is a plain running sum. | none |
| `descriptive.pct_change` | Tested | (x[i] - x[i-lag]) / x[i-lag] for i >= lag; NaN where x[i-lag] is 0. A fraction, not a percentage. | lag >= 0 |
| `descriptive.ecdf` | Tested | [sorted values, (i+1)/n]. Equal values keep one entry each. | none |
| `descriptive.quantile_bins` | Tested | Bin 1 to k by floor(rank * k / (n+1)) + 1. Equal values share an average rank, so bins can be unequal or empty. | k >= 1 |
| `dist.unif_pdf` | Tested | Density of the uniform distribution on [a, b], both ends included. | a < b |
| `dist.unif_cdf` | Tested | P(X <= x), uniform on [a, b]. | a < b |
| `dist.unif_ppf` | Tested | a + q (b - a). q outside [0, 1] is not refused. | a < b; 0 <= q <= 1 |
| `dist.exp_ppf` | Tested | Quantile of the exponential distribution; NaN for q < 0, infinity for q >= 1. | rate > 0 |
| `dist.norm_sf` | Tested | P(X > x), standard normal; keeps its digits in the upper tail as far as the builtin normal_cdf does in the lower. | none |
| `dist.norm_logpdf` | Tested | Log of the normal density. | sig > 0 |
| `dist.norm_logsf` | Tested | Log of P(X > x), normal. From z = 30 on a series with 4 terms. | sig > 0 |
| `dist.norm_cdf_param` | Tested | P(X <= x), normal with mean mu and standard deviation sig. | sig > 0 |
| `dist.norm_pdf_param` | Tested | Density, normal with mean mu and standard deviation sig. | sig > 0 |
| `dist.norm_ppf_param` | Tested | Quantile, normal with mean mu and standard deviation sig. | sig > 0; 0 < q < 1 |
| `dist.lognorm_pdf` | Tested | Density of exp(N(mu, sig)); 0 for x <= 0. | sig > 0 |
| `dist.lognorm_cdf` | Tested | P(X <= x) of exp(N(mu, sig)); 0 for x <= 0. | sig > 0 |
| `infer.hedges_g` | Tested | Cohen's d times the approximate correction 1 - 3/(4 df - 1); not the exact one with gamma functions. | Each sample has 2 values or more |
| `infer.mean_diff_ci` | Tested | [difference, lower, upper] with Welch's degrees of freedom. | Independent samples, means nearly normal; Each sample has 2 values or more, and they are not all equal |
| `infer.odds_ratio` | Tested | [a d / (b c), lower, upper]; always 95%, with 1.96 and the log method. No correction for a cell of 0, which gives NaN. | All four counts > 0 |
| `infer.rank_biserial` | Tested | (pairs with x > y minus pairs with x < y) / all pairs. Takes time n * m. | No sample is empty |
| `infer.cliffs_delta` | Tested | The same number as rank_biserial. | No sample is empty |
| `resampling.bootstrap_mean` | Tested | Mean of the means of b resamples. An estimate that depends on the seed. | b >= 1; Resample i uses seed + i, so runs with near seeds share draws |
| `resampling.bootstrap_ci` | Tested | [mean, lower, upper], percentile method, no bias correction. An estimate that depends on the seed. | b >= 1; Resample i uses seed + i, so runs with near seeds share draws |
| `resampling.bootstrap_se` | Tested | Standard deviation of the means of b resamples. An estimate that depends on the seed. | b >= 2; Resample i uses seed + i, so runs with near seeds share draws |
| `resampling.jackknife_mean` | Tested | [mean, bias, standard error] of the mean, leaving out one value at a time. For a mean the bias is 0 except for rounding. | 2 values or more |
| `resampling.jackknife_ci` | Tested | [mean, lower, upper] with the normal quantile, not Student's t. | 2 values or more; The mean is nearly normal |
| `resampling.permutation_test_mean` | Tested | [difference, share of b random orders with a difference at least as large]. Differences that are equal up to rounding count as equal. The share can be 0: the observed order is not counted. NaN if the difference is not finite. | b >= 1; Order i uses seed + i, so runs with near seeds share orders |
| `resampling.permutation_test_corr` | Tested | [correlation, share of b random orders with one at least as large]. Correlations that are equal up to rounding count as equal. The share can be 0: the observed order is not counted. NaN if the correlation is not finite. | b >= 1; Order i uses seed + i, so runs with near seeds share orders |
| `robust.trimmed_std` | Tested | Standard deviation (n-1) after floor(n * trim) values are cut from each end; 0 if nothing is left. Not corrected for the cut. | 0 <= trim < 0.5 |
| `robust.winsorized_mean` | Tested | Mean after the lowest floor(n * lo_frac) and highest floor(n * hi_frac) values are moved to the next one. | lo_frac + hi_frac < 1; Not empty |
| `robust.mad_std` | Tested | Median absolute deviation times 1.4826. | 1.4826 fits data that is normal except for outliers |
| `robust.biweight_midvariance` | Tested | Biweight midvariance with c = 9 and a scale of 1.4826 MAD. 0 if the MAD is 0, even when the values differ. | Not empty |
| `robust.huber_location` | Tested | Huber's estimate of location, starting at the median. Returns the last value after 50 steps without saying so. | c is in the units of the data, not in standard deviations; c > 0 |
| `rolling.rolling_var` | Tested | Variance (division by w) of each window of w values; an empty result if w > n. | **BAS-2** |
| `rolling.rolling_std` | Tested | Square root of rolling_var. | **BAS-2** |
| `rolling.rolling_zscore` | Tested | (last value of the window - its mean) / rolling_std; 0 where the deviation is 0. | **BAS-2** |
| `rolling.rolling_cov` | Tested | Covariance (division by w) of each window of w pairs. | xs and ys have the same length; **BAS-2** |
| `rolling.rolling_corr` | Tested | rolling_cov / (rolling_std of xs times that of ys); NaN where a deviation is 0. Can leave [-1, 1] by rounding. | xs and ys have the same length; **BAS-2** |
| `rolling.rolling_beta` | Tested | rolling_cov / rolling_var of xs; NaN where the variance is 0. | xs and ys have the same length; **BAS-2** |
| `transform.minmax_scale` | Tested | (x - min) / (max - min); all 0 if the values are equal. | Not empty |
| `transform.demean` | Tested | x - mean. The mean of the result is 0 except for rounding. | Not empty |
| `transform.standard_scale` | Tested | The builtin z_score: (x - mean) / standard deviation. | 2 values or more, not all equal |
| `transform.log_transform` | Tested | Natural logarithm; NaN for values <= 0. | none |
| `transform.rank_transform` | Tested | The builtin rank; equal values share their average rank. | none |
| `transform.boxcox` | Tested | (x^lambda - 1) / lambda, or log(x) for lambda = 0. Loses digits for a lambda near 0 that is not 0. | All values > 0 |
| `tsa.acovf` | Tested | Autocovariance for lags 0 to nlags, divided by n for every lag: the biased estimate, although the comment in the file says unbiased. 0 for a lag of n or more. | none |
| `tsa.pacf` | Tested | Partial autocorrelation by Levinson-Durbin from the builtin acf; the first entry is 1. If all values are equal, the others are 0. | nlags < n |
| `tsa.ccf` | Tested | Cross-correlation for lags -nlags to nlags. Divides by n but uses standard deviations with n-1, so a series with itself gives (n-1)/n at lag 0, not 1. | xs and ys have the same length |
| `tsa.acf_with_ci` | Tested | [acf, 1.96 / sqrt(n)]. The band is the 95% one for white noise, the same for every lag. | n is large |
| `tsa.durbin_watson` | Tested | Sum of squared steps / sum of squares; NaN for fewer than 2 values or all 0. Gives no p-value. | none |
| `tsa.spectral_entropy` | Tested | Entropy of psd / sum(psd), divided by log(n), so between 0 and 1. | psd has no negative values |
| `tsa.dominant_frequency` | Tested | The frequency of the largest psd value, the first one if several are equal. | freqs and psd have the same length, not 0 |
| `tsa.spectral_flatness` | Tested | Geometric mean / arithmetic mean; 0 if any value is <= 0. | psd has no negative values; Not empty |
| `tsa.band_power` | Tested | Plain sum of psd where f1 <= freq <= f2; not an integral over frequency. | freqs and psd have the same length |
| `tsa.rolling_autocorr` | Tested | Autocorrelation at lag k of each window of w values, by the builtin acf; 0 for a window of equal values. | 0 <= k < w |
| `tsa.fractional_diff` | Tested | (1-B)^d with weights cut at the first one below thresh; the result has n - (number of weights) + 1 values. | thresh > 0 |
