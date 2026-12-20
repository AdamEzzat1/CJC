"""Compare `chi2_cdf`, `t_cdf` and `f_cdf` for 3,000 to 1e12 degrees of freedom with integrals in 40 digits.

    python oracles/large_parameters.py --cjcl target/release/cjcl

SciPy is not the judge here: it is wrong itself for some of these, and its errors are printed for comparison.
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


def chi2_cdf(x, df):
    a, x = mp.mpf(df) / 2, mp.mpf(x) / 2
    density = lambda t: mp.exp((a - 1) * mp.log(t) - t - mp.loggamma(a))
    steps = [k * mp.sqrt(a) for k in (0, 0.5, 1, 2, 5, 10, 20, 40)]
    if x <= a:
        return mp.quad(density, [max(mp.mpf(0), x - s) for s in reversed(steps)])
    return 1 - mp.quad(density, [x + s for s in steps])


def t_cdf(t, df):
    t, df = mp.mpf(t), mp.mpf(df)
    c = mp.exp(mp.loggamma((df + 1) / 2) - mp.loggamma(df / 2)) / mp.sqrt(df * mp.pi)
    area = mp.quad(lambda u: c * (1 + u * u / df) ** (-(df + 1) / 2), [0, abs(t) / 4, abs(t) / 2, abs(t)])
    return mp.mpf(1) / 2 + mp.sign(t) * area


def f_cdf(x, df1, df2):
    a, b = mp.mpf(df1) / 2, mp.mpf(df2) / 2
    log_beta = mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b)
    # The density of y = df1 x. Its width is near sqrt(df1) times the width of F.
    density = lambda y: mp.exp((a - 1) * mp.log(y) - (a + b) * mp.log(1 + y / df2) - a * mp.log(df2) - log_beta)
    end = df1 * mp.mpf(x)
    width = df1 * mp.sqrt(2 / mp.mpf(df1) + 2 / mp.mpf(df2))
    if df1 < 10:
        return mp.quad(lambda r: 2 * r * density(r * r), [mp.sqrt(end) * k / 4 for k in range(5)])
    return mp.quad(density, sorted({max(mp.mpf(0), end - k * width) for k in (0, 0.5, 1, 2, 5, 10, 20, 40)}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cjcl", required=True)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    mp.mp.dps = 40
    rng = random.Random(args.seed)
    calls = []
    for exponent in (3.5, 4, 5, 6, 7, 8, 9, 10, 11, 12):
        draw = lambda: float(round(10**exponent * (1 + rng.random())))
        for z in (-4.5, -1.5, -0.3, 0.0, 0.4, 2.0, 4.0):
            df, other = draw(), draw()
            calls.append((exponent, "chi2_cdf", (float(round(df + z * (2 * df) ** 0.5, 3)), df)))
            calls.append((exponent, "t_cdf", (z or 1e-9, df)))
            calls.append((exponent, "f_cdf", (1 + z * (2 / df + 2 / other) ** 0.5, df, other)))
            calls.append((exponent, "f_cdf", (1.5 + abs(z), 3.0, df)))
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "cases.cjcl")
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(f"print({name}({', '.join(f'({v:.40f})' for v in row)}));\n" for _, name, row in calls)
        out = subprocess.run([args.cjcl, "run", path], capture_output=True, text=True, encoding="utf-8")
    lines = out.stdout.split()
    if len(lines) != len(calls):
        sys.exit(f"{len(lines)} lines for {len(calls)} calls: {out.stderr[-300:]}")
    scipy_functions = {"chi2_cdf": st.chi2.cdf, "t_cdf": st.t.cdf, "f_cdf": st.f.cdf}
    worst = {}
    for line, (exponent, name, row) in zip(lines, calls):
        want = {"chi2_cdf": chi2_cdf, "t_cdf": t_cdf, "f_cdf": f_cdf}[name](*row)
        errors = [float(abs(mp.mpf(float(v)) - want)) for v in (line, scipy_functions[name](*row))]
        old = worst.get((exponent, name), (0, 0))
        worst[exponent, name] = tuple(e if not e <= o else o for e, o in zip(errors, old))
    print(f"{len(calls)} calls, largest absolute error. mpmath {mp.__version__}, SciPy {scipy.__version__}, seed {args.seed}")
    print(f"{'df from':>8}" + "".join(f"{name:>13}{'(SciPy)':>10}" for name in scipy_functions))
    for exponent in sorted({e for e, _ in worst}):
        print(f"{10**exponent:8.0e}" + "".join("{:13.1e}{:10.1e}".format(*worst[exponent, n]) for n in scipy_functions))
    return 0 if all(e <= 1e-9 for e, _ in worst.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
