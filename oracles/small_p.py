"""Check the p-values of the tests for effects from none to huge, with tails in 50 digits.

    python oracles/small_p.py --cjcl target/release/cjcl

The exact p-value is computed from the statistic and the degrees of freedom that CJC prints, so only the step from the statistic to p is
judged. The Anderson-Darling statistic, which needs both tails of every point, is compared with SciPy's.
"""
import argparse
import os
import random
import re
import subprocess
import sys
import tempfile
import warnings

import mpmath as mp
import scipy
from scipy import stats as st

from quantiles import beta_area
import tukey


def area(a, b, x, y):
    """I_x(a, b) with y = 1 - x, from the side that converges fast."""
    return beta_area(a, b, x, y)[0] if x < 0.9 else 1 - beta_area(b, a, y, x)[0]


def t_tail(t, df):
    t, df = mp.mpf(t), mp.mpf(df)
    return area(df / 2, mp.mpf(1) / 2, df / (df + t * t), t * t / (df + t * t)) if t else mp.mpf(1)


def f_tail(f, d1, d2):
    f, d1, d2 = mp.mpf(f), mp.mpf(d1), mp.mpf(d2)
    return area(d2 / 2, d1 / 2, d2 / (d1 * f + d2), d1 * f / (d1 * f + d2)) if f else mp.mpf(1)


def f_both(f, d1, d2):
    return 2 * min(f_tail(f, d1, d2), f_tail(1 / mp.mpf(f), d2, d1))


def chi2_tail(x, df):
    return mp.gammainc(mp.mpf(df) / 2, mp.mpf(x) / 2, mp.inf, regularized=True)


def normal_tail(z):
    return mp.erfc(abs(mp.mpf(z)) / mp.sqrt(2))


def program(rng, count):
    """[(name, call, fields of the output, exact p-value from those fields)]"""
    text = lambda *gs: ", ".join("[" + ", ".join(map(repr, g)) + "]" for g in gs)
    calls = []
    for _ in range(count):
        shift = rng.choice([0, 10 ** rng.uniform(-1, 3)])
        spread = 10 ** rng.uniform(-3, 3)
        groups = [[rng.gauss(i * shift, 1) for _ in range(rng.randint(8, 50))] for i in range(rng.randint(2, 4))]
        a, b = groups[0], groups[1]
        k, n = len(groups), sum(map(len, groups))
        wide = [v * spread for v in b]
        pairs = [v + shift + rng.gauss(0, 1) for v in a]
        seen = [float(rng.randint(1, 20)) + (shift if i == 0 else 0) for i in range(6)]
        x = [rng.gauss(0, 1) for _ in range(len(a))]
        line = [shift * u + rng.gauss(0, 1) for u in x]
        zero_one = [float(rng.random() < 1 / (1 + mp.exp(-2 * u))) for u in (x * 10)[:80]]
        design = [u + rng.gauss(0, 0.5) for u in (x * 10)[:80]]
        calls += [
            ("t_test", text(b) + ", 0.0", ("t_statistic", "df"), t_tail),
            ("t_test_two_sample", text(a, b), ("t_statistic", "df"), t_tail),
            ("t_test_paired", text(a, pairs), ("t_statistic", "df"), t_tail),
            ("lm", f"{text(x, line)}, {len(x)}, 1", ("t_values",), lambda t, df=len(x) - 2: t_tail(t, df)),
            ("anova_oneway", text(*groups), ("f_statistic", "df_between", "df_within"), f_tail),
            ("levene_test", text(a, wide), ("statistic",), lambda f, d=len(a) + len(b) - 2: f_tail(f, 1, d)),
            ("f_test", text(a, wide), ("f_statistic",), lambda f, d1=len(a) - 1, d2=len(b) - 1: f_both(f, d1, d2)),
            ("chi_squared_test", text(seen, [sum(seen) / 6] * 6), ("chi2", "df"), chi2_tail),
            ("kruskal_wallis", text(*groups), ("h_statistic", "df"), chi2_tail),
            ("bartlett_test", text(a, wide), ("statistic",), lambda x: chi2_tail(x, 1)),
            ("mann_whitney", text(a, b), ("z_score",), normal_tail),
            ("wilcoxon_signed_rank", text(a, pairs), ("z_score",), normal_tail),
            ("logistic_regression", f"{text(design, zero_one)}, 80, 1", ("z_values",), normal_tail),
            ("tukey_hsd", text(*groups), ("q_statistic",), lambda q, k=k, df=n - k: tukey.judge(q, k, df)),
        ]
    for _ in range(count):
        data = [rng.gauss(0, 1) for _ in range(rng.randint(8, 150))]
        data[0] += rng.choice([0, 10 ** rng.uniform(0, 4)])
        calls.append(("anderson_darling", text(data), None, data))
    return calls


def values(line, field):
    """Every number of a field, also in arrays and lists of structs."""
    out = []
    for found in re.findall(rf"\b{field}: (\[[^\]]*\]|[^,\s}}\]]+)", line):
        out += [float(v) for v in found.strip("[]").split(", ")]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cjcl", required=True)
    ap.add_argument("--count", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--keep", help="also write the program to this file")
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    mp.mp.dps = 50
    calls = program(random.Random(args.seed), args.count)
    with tempfile.TemporaryDirectory() as d:
        path = args.keep or os.path.join(d, "cases.cjcl")
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(f"print({name}({call}));\n" for name, call, _, _ in calls)
        out = subprocess.run([args.cjcl, "run", path], capture_output=True, text=True, encoding="utf-8")
    lines = out.stdout.splitlines()
    if len(lines) != len(calls):
        sys.exit(f"{len(lines)} lines for {len(calls)} calls: {out.stderr[-300:]}")
    rows = {}
    for line, (name, call, fields, judge) in zip(lines, calls):
        row = rows.setdefault(name, {"n": 0, "bad": 0, "zero": 0, "worst": 0.0, "least": 1.0, "example": ""})
        if fields is None:
            n, got = len(judge), values(line, "statistic")[0]
            cases = [(got, mp.mpf(float(st.anderson(judge).statistic)) * (1 + 0.75 / n + 2.25 / n**2))]
        else:
            got = values(line, "p_values?")
            cases = list(zip(got, (judge(*v) for v in zip(*(values(line, f) for f in fields)))))
            if not got or len(cases) != len(got):
                sys.exit(f"cannot read: {line[:300]}")
        for got, want in cases:
            if want is None:
                row["skipped"] = row.get("skipped", 0) + 1
                continue
            row["n"] += 1
            row["least"] = min(row["least"], float(want))
            row["zero"] += got == 0 and want > 1e-300
            # Below 1e-300 a 64-bit number runs out of digits, then of range.
            error = float(abs(got - want) / want) if want > 1e-300 else float(got > 1.1e-300)
            row["worst"] = max(row["worst"], error)
            if not error <= 1e-9:
                row["bad"] += 1
                row["example"] = row["example"] or f"CJC {got}, exact {mp.nstr(want, 12)}: {line[:150]}"
    print(f"mpmath {mp.__version__}, SciPy {scipy.__version__}, seed {args.seed}. Wrong: relative error above 1e-9")
    print(f"{'test':22}{'values':>7}{'wrong':>7}{'0 for a tail':>14}{'largest error':>15}{'smallest exact':>16}")
    for name, r in rows.items():
        print(f"{name:22}{r['n']:7}{r['bad']:7}{r['zero']:14}{r['worst']:15.1e}{r['least']:16.1e}")
    for name, r in rows.items():
        if r.get("skipped"):
            print(f"  {name}: {r['skipped']} values not judged")
        if r["example"]:
            print(f"  {name}: {r['example']}")
    return 1 if any(r["bad"] for r in rows.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
