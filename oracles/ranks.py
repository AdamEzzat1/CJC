#!/usr/bin/env python3
"""Judge CJC's sorts, ranks, medians, rank correlations, rank tests and AUC against SciPy and
NumPy, on arrays with ties and both zeros.

  python oracles/ranks.py CJCL [--count N] [--seed N] [--nan]

With --nan the arrays also hold NaN of both signs. Sorts and ranks must treat NaN as the largest
value, and the other functions must give NaN where SciPy does. One exception: SciPy may trim the NaN
away in trim_mean, and CJC gives NaN, as R does.

The p-values are the normal and chi-squared approximations, corrected for ties, without
SciPy's default continuity correction.

Exit code: 0 all equal, 1 a difference.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
import scipy
from scipy import stats

POOL = [0.0, -0.0, 0.0, -0.0, 1.0, -2.5]


def literal(v):
    if np.isnan(v):
        return "minus" if np.signbit(v) else "plus"
    return f"({float(v)!r})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cjcl")
    ap.add_argument("--count", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--nan", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    pool = POOL + [np.nan, -np.nan] * args.nan
    lines, want = ["let one = 0.0 / 0.0; let other = -one;",
                   "let minus = one; let plus = other;"], []
    for k in range(args.count):
        n = int(rng.integers(2, 12))
        # A third without special values, a third with some, a third only from the pool.
        x, y = (np.where(rng.random(n) < [0.0, 0.4, 1.0][k % 3], rng.choice(pool, n), rng.normal(size=n).round(1) + 0.05)
                for _ in range(2))
        a, b = ("[" + ", ".join(map(literal, z)) + "]" for z in (x, y))
        lines.append(f"let a{k} = {a}; let b{k} = {b};")
        # SciPy gives NaN for ranks with NaN. As infinity, NaN is the largest value.
        z = np.where(np.isnan(x), np.inf, x)
        rank, order, groups, v = stats.rankdata(z), stats.rankdata(z, "ordinal"), int(rng.integers(1, 5)), float(x[0])
        q = float(rng.integers(0, 101)) / 100
        calls = [
            ("sort", f"sort(a{k})", np.sort(x)),
            ("argsort", f"argsort(Tensor.from_vec(a{k}, [{n}])).to_vec()", np.argsort(x, kind="stable")),
            ("median", f"median(a{k})", [np.median(x)]),
            ("median_fast", f"median_fast(a{k})", [np.median(x)]),
            ("quantile", f"quantile(a{k}, {q!r})", [np.quantile(x, q)]),
            ("quantile_fast", f"quantile_fast(a{k}, {q!r})", [np.quantile(x, q)]),
            ("iqr", f"iqr(a{k})", [stats.iqr(x)]),
            ("mad", f"mad(a{k})", [stats.median_abs_deviation(x)]),
            ("trimmed_mean", f"trimmed_mean(a{k}, 0.2)", [np.nan if np.isnan(x).any() else stats.trim_mean(x, 0.2)]),
            ("rank", f"rank(a{k})", rank),
            ("dense_rank", f"dense_rank(a{k})", stats.rankdata(z, "dense")),
            ("row_number", f"row_number(a{k})", order),
            ("ntile", f"ntile(a{k}, {groups})", (order - 1) * groups // n + 1),
            ("percent_rank", f"percent_rank(a{k})", (rank - 1) / (n - 1)),
            ("cume_dist", f"cume_dist(a{k})", stats.rankdata(z, "max") / n),
            ("percentile_rank", f"percentile_rank(a{k}, {literal(v)})", [stats.percentileofscore(x, v, "mean") / 100]),
            ("mode", f"mode(a{k})", [stats.mode(x).mode]),
            ("mann_whitney", f"mann_whitney(a{k}, b{k}).u_statistic",
             [min(u := stats.mannwhitneyu(x, y).statistic, n * n - u)]),
        ]
        zy = np.where(np.isnan(y), np.inf, y)
        if len({*z, *zy}) > 1:
            m = stats.mannwhitneyu(x, y, use_continuity=False, method="asymptotic")
            two, three = stats.kruskal(x, y), stats.kruskal(x, y, rank)
            calls += [("mann_whitney p", f"mann_whitney(a{k}, b{k}).p_value", [m.pvalue])]
            for args_, r in ((f"a{k}, b{k}", two), (f"a{k}, b{k}, rank(a{k})", three)):
                calls += [("kruskal_wallis", f"kruskal_wallis({args_}).h_statistic", [r.statistic]),
                          ("kruskal_wallis p", f"kruskal_wallis({args_}).p_value", [r.pvalue])]
        if len(set(z)) > 1 and len(set(zy)) > 1:
            calls += [("spearman_cor", f"spearman_cor(a{k}, b{k})", [stats.spearmanr(x, y).statistic]),
                      ("kendall_cor", f"kendall_cor(a{k}, b{k})", [stats.kendalltau(x, y).statistic])]
        if np.any(x != y):
            w = stats.wilcoxon(x, y, zero_method="wilcox", correction=False, method="asymptotic")
            calls += [("wilcoxon", f"wilcoxon_signed_rank(a{k}, b{k}).w_statistic", [w.statistic]),
                      ("wilcoxon p", f"wilcoxon_signed_rank(a{k}, b{k}).p_value", [w.pvalue])]
        labels = rng.integers(0, 2, n)
        if 0 < labels.sum() < n:
            # The share of pairs that the positive one wins, with a tie as half.
            u = stats.mannwhitneyu(x[labels == 1], x[labels == 0]).statistic
            calls.append(("auc_roc", f"auc_roc(a{k}, {labels.tolist()})", [u / (labels.sum() * (n - labels.sum()))]))
        for name, call, answer in calls:
            lines.append(f"print({call});")
            want.append((name, f"a = {a}, b = {b}: {call}", np.asarray(answer, dtype=float)))
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "cases.cjcl")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        out = subprocess.run([args.cjcl, "run", path], capture_output=True, text=True, encoding="utf-8")
    got = out.stdout.splitlines()
    if len(got) != len(want):
        sys.exit(f"{len(got)} lines for {len(want)} calls: {out.stderr[-500:]}")
    count, wrong, example = {}, {}, {}
    for line, (name, call, answer) in zip(got, want):
        mine = np.array([float(v) for v in re.findall(r"[^\s,\[\]]+", line)])
        count[name] = count.get(name, 0) + 1
        if mine.shape != answer.shape or not np.allclose(mine, answer, rtol=1e-12, atol=1e-12, equal_nan=True):
            wrong[name] = wrong.get(name, 0) + 1
            if name not in example or len(call) < len(example[name][0]):
                example[name] = (call, line, answer)
    print(f"SciPy {scipy.__version__}, NumPy {np.__version__}, seed {args.seed}: {sum(wrong.values())} of {len(want)} calls differ")
    for name in count:
        print(f"  {name}: {wrong.get(name, 0)} of {count[name]}")
    for call, line, answer in example.values():
        print(f"  {call}\n    CJC {line}\n    SciPy {answer}")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
