"""Reference values for lib/bastion, from numpy, scipy and statsmodels.

    python tests/refs/bastion.py > lib/bastion/certs/references.txt

One line per call: module ; call ; expected numbers ; tolerance. The numbers are the flat contents
of the result. The tolerance is absolute for numbers below 1 and relative above; "rel" makes it relative always. Where the result
depends on random draws, the reference is the exact value and the tolerance is wide.
"""
import itertools
import math
from fractions import Fraction

import numpy as np
from mpmath import mp
from scipy import special, stats
from statsmodels.tsa import stattools

X = [1.0, 2.5, 2.0, 4.0, 3.5, 7.0, 5.0, 8.0, 6.5, 30.0]
Y = [2.0, 1.0, 3.0, 2.5, 4.5, 5.0, 6.5, 6.0, 9.0, 8.5]
F = [0.0, 1.0, 2.0, 3.0, 4.0]
P = [0.5, 2.0, 4.0, 1.0, 0.25]
x, y, f, p = map(np.array, (X, Y, F, P))
n = len(x)


def row(module, call, value, tol=1e-12, rel=False):
    flat = np.ravel(np.concatenate([np.ravel(np.asarray(v, float)) for v in (value if isinstance(value, (list, tuple)) else [value])]))
    print(module, call, ",".join(repr(float(v)) for v in flat), repr(tol) + " rel" * rel, sep=" ; ")


def windows(a, w):
    return np.lib.stride_tricks.sliding_window_view(np.asarray(a), w)


# descriptive
row("descriptive", f"cummean({X})", np.cumsum(x) / np.arange(1, n + 1))
row("descriptive", f"pct_change({X}, 2)", x[2:] / x[:-2] - 1)
row("descriptive", "pct_change([0.0, 1.0], 1)", math.nan)
row("descriptive", f"ecdf({X})", [np.sort(x), np.arange(1, n + 1) / n])
row("descriptive", f"quantile_bins({X}, 4)", np.floor(stats.rankdata(x) * 4 / (n + 1)) + 1)

# rolling: population moments of each window
wx, wy = windows(x, 3), windows(y, 3)
cov = ((wx - wx.mean(1, keepdims=True)) * (wy - wy.mean(1, keepdims=True))).mean(1)
row("rolling", f"rolling_var({X}, 3)", wx.var(1), 1e-11)
row("rolling", f"rolling_std({X}, 3)", wx.std(1), 1e-11)
row("rolling", f"rolling_zscore({X}, 3)", (x[2:] - wx.mean(1)) / wx.std(1), 1e-11)
row("rolling", f"rolling_cov({X}, {Y}, 3)", cov, 1e-11)
row("rolling", f"rolling_corr({X}, {Y}, 3)", cov / wx.std(1) / wy.std(1), 1e-11)
row("rolling", f"rolling_beta({X}, {Y}, 3)", cov / wx.var(1), 1e-11)

# robust
row("robust", f"trimmed_std({X}, 0.2)", np.sort(x)[2:-2].std(ddof=1))
row("robust", f"winsorized_mean({X}, 0.1, 0.2)", stats.mstats.winsorize(x, limits=(0.1, 0.2)).mean())
mad = np.median(np.abs(x - np.median(x)))
row("robust", f"mad_std({X})", mad * 1.4826)
u = (x - np.median(x)) / (9 * mad * 1.4826)
k = np.abs(u) < 1
num = ((x - np.median(x))[k] ** 2 * (1 - u[k] ** 2) ** 4).sum()
row("robust", f"biweight_midvariance({X})", n * num / ((1 - u[k] ** 2) * (1 - 5 * u[k] ** 2)).sum() ** 2)
# The Huber location solves sum(clip(x - m, -c, c)) = 0.
lo, hi = x.min(), x.max()
for _ in range(200):
    m = (lo + hi) / 2
    lo, hi = (m, hi) if np.clip(x - m, -2, 2).sum() > 0 else (lo, m)
row("robust", f"huber_location({X}, 2.0, 0.000000000001)", lo, 1e-10)

# resampling
se = x.std() / math.sqrt(n)
row("resampling", f"bootstrap_mean({X}, 2000, 7)", x.mean(), 0.05)
row("resampling", f"bootstrap_se({X}, 2000, 7)", se, 0.05)
draws = np.random.default_rng(1).choice(x, (400_000, n)).mean(1)
row("resampling", f"bootstrap_ci({X}, 2000, 0.9, 7)", [x.mean(), np.quantile(draws, 0.05), np.quantile(draws, 0.95)], 0.05)
sem = x.std(ddof=1) / math.sqrt(n)
row("resampling", f"jackknife_mean({X})", [x.mean(), 0.0, sem], 1e-11)
z = stats.norm.ppf(0.95)
row("resampling", f"jackknife_ci({X}, 0.9)", [x.mean(), x.mean() - z * sem, x.mean() + z * sem], 1e-8)
A, B = [1.0, 2.0, 3.0, 4.5], [2.5, 5.0, 6.0, 7.0]
both, d = np.array(A + B), np.mean(A) - np.mean(B)
diffs = [both[list(c)].mean() - np.delete(both, list(c)).mean() for c in itertools.combinations(range(8), 4)]
row("resampling", f"permutation_test_mean({A}, {B}, 4000, 3)", [d, np.mean(np.abs(diffs) >= abs(d) - 1e-12)], 0.03)
C = [2.0, 1.0, 4.0, 3.0, 5.0]
r = np.corrcoef(F, C)[0, 1]
rs = [np.corrcoef(F, c)[0, 1] for c in itertools.permutations(C)]
row("resampling", f"permutation_test_corr({F}, {C}, 4000, 3)", [r, np.mean(np.abs(rs) >= abs(r) - 1e-12)], 0.03)

# tsa
row("tsa", f"acovf({X}, 4)", stattools.acovf(x, fft=False, nlag=4))
row("tsa", f"pacf({X}, 4)", stattools.pacf(x, nlags=4, method="ldb"))
row("tsa", f"acf_with_ci({X}, 3)", [stattools.acf(x, nlags=3, fft=False), 1.96 / math.sqrt(n)])
full = np.correlate(y - y.mean(), x - x.mean(), "full")[n - 1 - 2 : n + 2]
row("tsa", f"ccf({X}, {Y}, 2)", full / (n * x.std(ddof=1) * y.std(ddof=1)))
row("tsa", f"durbin_watson({X})", (np.diff(x) ** 2).sum() / (x**2).sum())
q = p / p.sum()
row("tsa", f"spectral_entropy({P})", stats.entropy(q) / math.log(5))
row("tsa", f"dominant_frequency({F}, {P})", f[p.argmax()])
row("tsa", f"spectral_flatness({P})", stats.gmean(p) / p.mean())
row("tsa", f"band_power({F}, {P}, 1.0, 3.0)", p[1:4].sum())
row("tsa", f"rolling_autocorr({X}, 5, 1)", [stattools.acf(w, nlags=1, fft=False)[1] for w in windows(x, 5)])
weights = (-1.0) ** np.arange(n) * special.binom(0.4, np.arange(n))
weights = weights[: np.argmax(np.abs(weights) < 0.05)]
row("tsa", f"fractional_diff({X}, 0.4, 0.05)", np.convolve(x, weights, "valid"))
row("tsa", f"fractional_diff({X}, 1.0, 0.0001)", np.diff(x))
row("tsa", f"fractional_diff({X}, 2.0, 0.0001)", np.diff(x, n=2))
row("tsa", f"fractional_diff({X}, 0.0, 0.0001)", x)
weights = (-1.0) ** np.arange(n) * special.binom(0.7, np.arange(n))
row("tsa", f"fractional_diff({X}, 0.7, 0.0)", np.dot(weights, x[::-1]))

# infer
sp = math.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
row("infer", f"hedges_g({X}, {Y})", (x.mean() - y.mean()) / sp * (1 - 3 / (4 * (2 * n - 2) - 1)))
ci = stats.ttest_ind(x, y, equal_var=False).confidence_interval(0.95)
row("infer", f"mean_diff_ci({X}, {Y}, 0.95)", [x.mean() - y.mean(), ci.low, ci.high], 1e-8)
w = 1.96 * math.sqrt(1 / 12 + 1 / 5 + 1 / 6 + 1 / 9)
o = 12 * 9 / (5 * 6)
row("infer", "odds_ratio(12.0, 5.0, 6.0, 9.0)", [o, o * math.exp(-w), o * math.exp(w)])
rb = 2 * stats.mannwhitneyu(x, y).statistic / (n * n) - 1
row("infer", f"rank_biserial({X}, {Y})", rb)
row("infer", f"cliffs_delta({X}, {Y})", rb)

# dist
row("dist", "unif_pdf(1.5, 1.0, 3.0)", 0.5)
row("dist", "unif_pdf(0.5, 1.0, 3.0)", 0.0)
row("dist", "unif_cdf(1.5, 1.0, 3.0)", 0.25)
row("dist", "unif_cdf(3.5, 1.0, 3.0)", 1.0)
row("dist", "unif_ppf(0.25, 1.0, 3.0)", 1.5)
row("dist", "exp_ppf(0.3, 2.0)", stats.expon.ppf(0.3, scale=0.5))
row("dist", "exp_ppf(1.0, 2.0)", math.inf)
row("dist", "norm_sf(1.3)", stats.norm.sf(1.3))
row("dist", "norm_logpdf(1.3, 0.5, 2.0)", stats.norm.logpdf(1.3, 0.5, 2.0))
row("dist", "norm_logsf(1.3, 0.5, 2.0)", stats.norm.logsf(1.3, 0.5, 2.0))
row("dist", "norm_cdf_param(1.3, 0.5, 2.0)", stats.norm.cdf(1.3, 0.5, 2.0))
row("dist", "norm_pdf_param(1.3, 0.5, 2.0)", stats.norm.pdf(1.3, 0.5, 2.0))
row("dist", "norm_ppf_param(0.8, 0.5, 2.0)", stats.norm.ppf(0.8, 0.5, 2.0), 1e-8)
row("dist", "lognorm_pdf(1.3, 0.5, 2.0)", stats.lognorm.pdf(1.3, 2.0, scale=math.exp(0.5)))
row("dist", "lognorm_cdf(1.3, 0.5, 2.0)", stats.lognorm.cdf(1.3, 2.0, scale=math.exp(0.5)))

# transform
row("transform", f"minmax_scale({X})", (x - x.min()) / (x.max() - x.min()))
row("transform", f"demean({X})", x - x.mean())
# values that are large compared with their spread (BAS-2): exact fractions of the same inputs


def moments(a, b, w):
    out = []
    for i in range(len(a) - w + 1):
        u, v = ([Fraction(t) for t in s[i:i + w]] for s in (a, b))
        mu, mv = sum(u) / w, sum(v) / w
        out.append((u[-1] - mu, *(sum((g - mg) * (h - mh) for g, h in zip(p, q)) / w
                                  for p, mg, q, mh in ((u, mu, u, mu), (v, mv, v, mv), (u, mu, v, mv)))))
    return out


for at, w in ((1e8, 3), (1e12, 4)):
    LX, LY = [at + v for v in X], [v - at for v in Y]
    last, vx, vy, cxy = zip(*moments(LX, LY, w))
    dx, dy = ([math.sqrt(t) for t in s] for s in (vx, vy))
    row("rolling", f"rolling_var({LX}, {w})", vx)
    row("rolling", f"rolling_std({LX}, {w})", dx)
    row("rolling", f"rolling_zscore({LX}, {w})", [float(a) / b for a, b in zip(last, dx)])
    row("rolling", f"rolling_cov({LX}, {LY}, {w})", cxy)
    row("rolling", f"rolling_corr({LX}, {LY}, {w})", [float(a) / b / c for a, b, c in zip(cxy, dx, dy)])
    row("rolling", f"rolling_beta({LX}, {LY}, {w})", [a / b for a, b in zip(cxy, vx)])

row("transform", f"standard_scale({X})", stats.zscore(x, ddof=1))
row("transform", f"log_transform([2.0, 0.0, 5.0])", [math.log(2), math.nan, math.log(5)])
row("transform", f"rank_transform({X})", stats.rankdata(x))
row("transform", f"boxcox({X}, 0.5)", special.boxcox(x, 0.5))
row("transform", f"boxcox({X}, 0.0)", np.log(x))

# special cases: constant data, limits, one element, and the largest value first
S = [2.0, 2.0, 2.0, 2.0]
R = [1.0, 2.0, 4.0, 3.0]
nan = math.nan
row("descriptive", "quantile_bins([1.0], 1)", 1.0)
row("rolling", f"rolling_var({S}, 2)", [0.0] * 3)
row("rolling", f"rolling_var([0.0, 0.1, 0.0], 2)", [0.0025] * 2)
row("rolling", f"rolling_zscore({S}, 2)", [0.0] * 3)
row("rolling", f"rolling_corr({S}, {R}, 2)", [nan] * 3)
row("rolling", f"rolling_beta({S}, {R}, 2)", [nan] * 3)
row("rolling", f"rolling_beta([0.0, 0.1, 0.0], [1.0, 2.0, 4.0], 2)", [10.0, -20.0], 1e-11)
row("robust", f"trimmed_std({R}, 0.5)", 0.0)
row("robust", f"biweight_midvariance({S})", 0.0)
row("robust", "winsorized_mean([3.0, 1.0, 2.0], 0.0, 0.0)", 2.0)
row("tsa", f"pacf({X}, 0)", 1.0)
row("tsa", f"pacf({X}, 1)", stattools.pacf(x, nlags=1, method="ldb"))
row("tsa", f"pacf({S}, 2)", [1.0, 0.0, 0.0])
row("tsa", "durbin_watson([1.0])", nan)
row("tsa", "durbin_watson([1.0, 2.0])", 0.2)
row("tsa", "durbin_watson([0.0, 0.0])", nan)
row("tsa", "spectral_entropy([0.0, 0.0])", 0.0)
row("tsa", "spectral_entropy([3.0])", 0.0)
row("tsa", "spectral_entropy([0.0, 1.0, 1.0])", math.log(2) / math.log(3))
row("tsa", "spectral_entropy([1.0, 3.0])", stats.entropy([1, 3]) / math.log(2))
row("tsa", "spectral_entropy([1.0, 999.0])", stats.entropy([1, 999]) / math.log(2))
row("tsa", f"dominant_frequency({R}, [5.0, 1.0, 5.0, 2.0])", 1.0)
row("tsa", f"dominant_frequency({R}, [1.0, 5.0, 2.0, 0.0])", 2.0)
row("tsa", f"spectral_flatness({R})", stats.gmean(R) / np.mean(R))
row("tsa", "spectral_flatness([0.001, 0.002])", stats.gmean([1, 2]) / 1.5)
row("tsa", "spectral_flatness([1.0, 0.0])", 0.0)
row("tsa", f"band_power({F}, {P}, 0.0, 1.0)", 2.5)
row("dist", "unif_pdf(1.0, 1.0, 3.0)", 0.5)
row("dist", "unif_pdf(3.0, 1.0, 3.0)", 0.5)
row("dist", "unif_cdf(0.5, 1.0, 3.0)", 0.0)
row("dist", "exp_ppf(-0.1, 2.0)", nan)
row("dist", "exp_ppf(0.0, 2.0)", 0.0)
row("dist", "exp_ppf(0.005, 2.0)", stats.expon.ppf(0.005, scale=0.5))
row("dist", "exp_ppf(1.5, 2.0)", math.inf)
row("dist", "norm_logsf(20.5, 0.5, 2.0)", stats.norm.logsf(10.0))
row("dist", "lognorm_pdf(-1.0, 0.5, 2.0)", 0.0)
row("dist", "lognorm_pdf(0.005, 0.5, 2.0)", stats.lognorm.pdf(0.005, 2.0, scale=math.exp(0.5)))
row("dist", "lognorm_cdf(-1.0, 0.5, 2.0)", 0.0)
row("dist", "lognorm_cdf(0.005, 0.5, 2.0)", stats.lognorm.cdf(0.005, 2.0, scale=math.exp(0.5)))
row("transform", f"minmax_scale({S})", [0.0] * 4)
row("transform", "minmax_scale([9.0, 1.0, 5.0])", [1.0, 0.0, 0.5])
row("transform", "minmax_scale([0.0, 0.005])", [0.0, 1.0])
row("transform", "log_transform([0.005])", math.log(0.005))

# far in the tails, where `1 - cdf` has no digits left (BAS-3); exact values from mpmath
mp.dps = 60


def sf(z):
    return mp.erfc(mp.mpf(z) / mp.sqrt(2)) / 2


for z in [-9.5, -1.0, 0.0, 3.0, 7.0, 10.0, 25.0, 37.0]:
    row("dist", f"norm_sf({z})", sf(z), 1e-12, rel=True)
for z in [-20.0, -9.5, -1.0, 0.0, 3.0, 7.0, 10.0, 29.9, 30.0, 38.0, 60.0, 1000.0]:
    exact = mp.log1p(-sf(-z)) if z < 0 else mp.log(sf(z))
    row("dist", f"norm_logsf({z}, 0.0, 1.0)", exact, 1e-13, rel=True)
    row("dist", f"norm_logsf({2 * z + 3}, 3.0, 2.0)", exact, 1e-13, rel=True)
for q in [1e-300, 1e-20, 1e-9, 0.25, 0.75, 1 - 1e-9]:
    row("dist", f"exp_ppf({q:.17g}, 1.0)", -mp.log1p(-mp.mpf(q)), 1e-15, rel=True)
