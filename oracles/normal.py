"""Compare `normal_cdf` and `normal_ppf` with 60-digit values, in both tails and near the middle.

    python oracles/normal.py --cjcl target/release/cjcl

The error of a quantile x is found with one Newton step from x: (F(x) - p) / (x f(x)), with the smaller tail for F.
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


def cdf_error(x, got):
    return abs(mp.mpf(got) / mp.ncdf(mp.mpf(x)) - 1)


def ppf_error(p, got):
    p, x = mp.mpf(p), mp.mpf(got)
    if p == 0.5:
        return abs(x)
    if x == 0 or (x > 0) != (p > 0.5):
        return mp.inf
    if abs(p - 0.5) < 0.25:
        error = mp.erf(x / mp.sqrt(2)) / 2 - (p - 0.5)
    else:
        error = mp.ncdf(-abs(x)) - min(p, 1 - p)
    return abs(error / (mp.npdf(x) * x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cjcl", required=True)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    mp.mp.dps = 60
    rng = random.Random(args.seed)
    n = 1000
    groups = {
        ("normal_cdf", "-37.5 to -8"): [rng.uniform(-37.5, -8) for _ in range(n)],
        ("normal_cdf", "-8 to 8"): [rng.uniform(-8, 8) for _ in range(n)],
        ("normal_ppf", "below 1e-307"): [10 ** rng.uniform(-320, -307.1) for _ in range(n)],
        ("normal_ppf", "1e-307 to 1e-10"): [10 ** rng.uniform(-307, -10) for _ in range(n)],
        ("normal_ppf", "1e-10 to 0.001"): [10 ** rng.uniform(-10, -3) for _ in range(n)],
        ("normal_ppf", "0.001 to 0.999"): [rng.uniform(0.001, 0.999) for _ in range(n)],
        ("normal_ppf", "0.5 -+ 1e-15..0.01"): [0.5 + rng.choice([-1, 1]) * 10 ** rng.uniform(-15, -2) for _ in range(n)],
        ("normal_ppf", "1 - (1e-16..0.001)"): [1 - 10 ** rng.uniform(-15.9, -3) for _ in range(n)],
        ("normal_ppf", "where pieces meet"): [0.02425, 0.25, 0.5, 0.75, 0.97575]
        + [c + s * 10.0 ** -k for c in (0.02425, 0.25, 0.75, 0.97575) for s in (-1, 1) for k in range(3, 17)],
    }
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "cases.cjcl")
        with open(path, "w", encoding="utf-8") as f:
            for (name, _), values in groups.items():
                f.writelines(f"print({name}({'(0.0 - ' if v < 0 else '('}{abs(v):.1100f})));\n" for v in values)
        out = subprocess.run([args.cjcl, "run", path], capture_output=True, text=True, encoding="utf-8")
    lines = iter(map(float, out.stdout.split()))
    print(f"largest relative error. mpmath {mp.__version__}, SciPy {scipy.__version__}, seed {args.seed}")
    failed = False
    for (name, label), values in groups.items():
        judge, theirs = (cdf_error, st.norm.cdf) if name == "normal_cdf" else (ppf_error, st.norm.ppf)
        ours = [judge(v, next(lines)) for v in values]
        other = max(judge(v, float(theirs(v))) for v in values)
        # Subnormal p: the approximation is all there is.
        limit = 2e-9 if label.startswith("below") else 1e-12 if name == "normal_cdf" else 4e-15
        bad = sum(not e <= limit for e in ours)
        failed |= bad > 0
        print(f"{name} {label:>20}: {float(max(ours)):8.1e}  SciPy {float(other):8.1e}  {bad} of {len(values)} above {limit:.0e}")
    if next(lines, None) is not None or out.returncode:
        sys.exit("output does not match the calls: " + out.stderr[-300:])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
