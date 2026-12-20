"""Check `t_ppf`, `chi2_ppf` and `f_ppf` with 50-digit tail probabilities, for p from 1e-300 to 1 - 1e-15.

    python oracles/quantiles.py --cjcl target/release/cjcl

The relative error of an answer x is found with one Newton step: (F(x) - p) / (x f(x)), where F is the exact cdf and f the density.
For p > 0.5 the upper tail is used, with 1 - p exact. 1e+09 in the table stands for anything worse.
"""
import argparse
import os
import random
import subprocess
import sys
import tempfile

import mpmath as mp
import scipy
from scipy import stats as st


def beta_area(a, b, x, y):
    """I_x(a, b) and its derivative times x (1 - x). `y` is 1 - x, which the caller knows better for x near 1."""
    log_front = a * mp.log(x) + b * mp.log(y) - (mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b))
    area = mp.exp(log_front) / a * mp.hyp2f1(a + b, 1, a + 1, x)
    return area, mp.exp(log_front)


def difference(name, row, x):
    """Exact probability of the smaller tail at x, minus the wanted one, and x times the density."""
    p, x = mp.mpf(row[0]), mp.mpf(x)
    upper = p > 0.5
    tail = 1 - p if upper else p
    if name == "t_ppf":
        df = mp.mpf(row[1])
        y, z = x * x / (df + x * x), df / (df + x * x)
        if abs(p - 0.5) < 0.25:
            area, slope = beta_area(mp.mpf(1) / 2, df / 2, y, z)
            return area - abs(2 * p - 1), slope * 2
        area, slope = beta_area(df / 2, mp.mpf(1) / 2, z, y)
        return area / 2 - tail, slope
    if name == "chi2_ppf":
        a, z = mp.mpf(row[1]) / 2, x / 2
        area = mp.gammainc(a, z, mp.inf, regularized=True) if upper else mp.gammainc(a, 0, z, regularized=True)
        return area - tail, mp.exp(a * mp.log(z) - z - mp.loggamma(a))
    a, b = mp.mpf(row[1]) / 2, mp.mpf(row[2]) / 2
    y, z = a * x / (a * x + b), b / (a * x + b)
    if upper:
        a, b, y, z = b, a, z, y
    area, slope = beta_area(a, b, y, z)
    return area - tail, slope


def relative_error(name, row, x):
    """0 if x is 0 or infinite, and the exact quantile is too small or too large for a 64-bit number."""
    p = row[0]
    if x != x:
        return mp.inf
    if name == "t_ppf" and p == 0.5:
        return abs(x)
    if name == "t_ppf" and (x > 0) != (p > 0.5):
        return mp.inf
    if x == 0:
        return 0 if p < 0.5 and difference(name, row, mp.mpf(2) ** -1075)[0] >= 0 else mp.inf
    if abs(x) == mp.inf:
        return 0 if difference(name, row, mp.mpf(2) ** 1024)[0] >= 0 else mp.inf
    error, slope = difference(name, row, x)
    # A number below 2e-308 has fewer digits.
    return max(0, abs(error / slope) - mp.mpf(2) ** -1074 / abs(mp.mpf(x)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cjcl", required=True)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    mp.mp.dps = 50
    rng = random.Random(args.seed)
    ps = {"1e-300": 1e-300, "1e-100": 1e-100, "1e-12": 1e-12, "1e-6": 1e-6, "0.001": 0.001, "0.3": 0.3, "0.499999": 0.499999,
          "0.5": 0.5, "0.5+1e-9": 0.5 + 1e-9, "0.505": 0.505, "0.975": 0.975, "0.999": 0.999, "1-1e-6": 1 - 1e-6,
          "1-1e-12": 1 - 1e-12, "1-1e-15": 1 - 1e-15}
    calls = []
    for label, p in ps.items():
        for i in range(24):
            # A third each: below 1, usual, and large degrees of freedom.
            df = lambda: round(rng.uniform(0.5, 1), 2) if i % 3 == 0 else float(rng.randint(1, 60)) if i % 3 == 1 else float(rng.randint(61, 5000))
            calls += [(label, "t_ppf", (p, df())), (label, "chi2_ppf", (p, df())), (label, "f_ppf", (p, df(), df()))]
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "cases.cjcl")
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(f"print({name}({', '.join(f'({v:.1100f})'.rstrip('0)') + '0)' for v in row)}));\n" for _, name, row in calls)
        out = subprocess.run([args.cjcl, "run", path], capture_output=True, text=True, encoding="utf-8")
    lines = out.stdout.split()
    if len(lines) != len(calls):
        sys.exit(f"{len(lines)} lines for {len(calls)} calls: {out.stderr[-300:]}")
    scipy_functions = {"t_ppf": st.t.ppf, "chi2_ppf": st.chi2.ppf, "f_ppf": st.f.ppf}
    worst, bad, example = {}, {n: 0 for n in scipy_functions}, {}
    for line, (label, name, row) in zip(lines, calls):
        theirs = float(scipy_functions[name](*row))
        errors = [float(min(relative_error(name, row, v), mp.mpf(10) ** 9)) for v in (float(line), theirs)]
        if not errors[0] <= 1e-9:
            bad[name] += 1
            if name not in example or errors[0] > example[name][0]:
                example[name] = errors[0], f"{name}{row} = {float(line)}, SciPy {theirs}"
        old = worst.get((label, name), (0, 0))
        worst[label, name] = max(old[0], errors[0]), max(old[1], errors[1])
    print(f"{len(calls)} calls, {sum(bad.values())} wrong by more than 1e-9: {bad}")
    print(f"largest relative error. mpmath {mp.__version__}, SciPy {scipy.__version__}, seed {args.seed}")
    print(f"{'p':>9}" + "".join(f"{name:>13}{'(SciPy)':>10}" for name in scipy_functions))
    for label in ps:
        print(f"{label:>9}" + "".join("{:13.1e}{:10.1e}".format(*worst.get((label, n), (0, 0))) for n in scipy_functions))
    for _, text in example.values():
        print("  " + text)
    return 1 if any(bad.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
