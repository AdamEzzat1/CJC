#!/usr/bin/env python3
"""Judge clamp, argmax, argmin, cummax, cummin, window_max and window_min against NumPy,
on arrays with NaN, infinities, both zeros and ties. The sign of a zero is not compared.

  python oracles/extremum.py CJCL [--count N] [--seed N]

Exit code: 0 all equal, 1 a difference.
"""
import argparse
import math
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as windows

POOL = [math.nan, math.inf, -math.inf, 0.0, -0.0, 1.0, 1.0, -2.5, 1e300, 5e-324]
NAMES = {"nan": "nan", "inf": "inf", "-inf": "ninf"}


def literal(x):
    return NAMES.get(repr(x)) or f"({x!r})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cjcl")
    ap.add_argument("--count", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--keep", help="also write the CJC program to this file")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    lines = ["let nan = 0.0 / 0.0;", "let inf = 1.0 / 0.0;", "let ninf = -1.0 / 0.0;"]
    want = []
    for k in range(args.count):
        n = int(rng.integers(1, 12))
        # A third without NaN, a third with a few, a third drawn from the whole pool.
        x = rng.normal(size=n).round(1)
        special = rng.random(n) < [0.0, 0.2, 1.0][k % 3]
        x = np.where(special, rng.choice(POOL, n), x)
        lo, hi = sorted(rng.normal(size=2).round(1).tolist())
        w = int(rng.integers(1, n + 1))
        a = "[" + ", ".join(literal(float(v)) for v in x) + "]"
        lines.append(f"let a{k} = {a}; let t{k} = Tensor.from_vec(a{k}, [{n}]);")
        for name, call, answer in [
            ("clamp", f"clamp(t{k}, {literal(lo)}, {literal(hi)})", np.clip(x, lo, hi)),
            ("argmax", f"argmax(t{k})", [np.argmax(x)]), ("argmin", f"argmin(t{k})", [np.argmin(x)]),
            ("cummax", f"cummax(a{k})", np.maximum.accumulate(x)),
            ("cummin", f"cummin(a{k})", np.minimum.accumulate(x)),
            ("window_max", f"window_max(a{k}, {w})", windows(x, w).max(axis=1)),
            ("window_min", f"window_min(a{k}, {w})", windows(x, w).min(axis=1)),
        ]:
            lines.append(f"print({call});")
            want.append((name, f"{a} {call}", np.asarray(answer, dtype=float)))
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "cases.cjcl")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        out = subprocess.run([args.cjcl, "run", path], capture_output=True, text=True, encoding="utf-8")
    if args.keep:
        with open(args.keep, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    got = out.stdout.splitlines()
    if len(got) != len(want):
        sys.exit(f"{len(got)} lines for {len(want)} calls: {out.stderr[-500:]}")
    count, wrong, example = {}, {}, {}
    for line, (name, call, answer) in zip(got, want):
        text = re.sub(r"^Tensor\(shape=\[\d+\], data=", "", line)
        mine = np.array([float(v) for v in re.findall(r"[^\s,\[\]()]+", text)])
        count[name] = count.get(name, 0) + 1
        if not np.array_equal(mine, answer, equal_nan=True):
            wrong[name] = wrong.get(name, 0) + 1
            if len(call) < len(example.get(name, call + " ")):
                example[name] = call + f"\n    CJC {mine}, NumPy {answer}"
    print(f"NumPy {np.__version__}, seed {args.seed}")
    for name in count:
        print(f"{name}: {wrong.get(name, 0)} of {count[name]} differ")
    for e in example.values():
        print("  " + e)
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
