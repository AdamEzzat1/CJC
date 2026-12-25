#!/usr/bin/env python3
"""Reference points for the formula search (tools/cjc-formula, DAPP Phase 6 step 2).

  python oracles/formula_refs.py --seed 1 --count 64 --out tools/cjc-formula/refs/search.txt
  python oracles/formula_refs.py --seed-text HASH --count 512 --out heldout.txt

--seed-text turns any text into a seed. For held-out points it is the hash of the frozen
finalists, so nobody can know the points while the search runs.

One line per point: target, region, bits of x, bits of the reference as hi and lo (their sum
is the reference), condition number |x f'(x) / f(x)|. mpmath at 60 digits, doubled until the
result settles.
"""
import argparse
import hashlib
import math
import random
import struct

import mpmath as mp

Q = "0.044715"


def gelu(x):
    k = mp.sqrt(2 / mp.pi) * (x + mp.mpf(Q) * x**3)
    return x / (1 + mp.exp(-2 * k))


def gelu_slope(x):
    c = mp.sqrt(2 / mp.pi)
    k = c * (x + mp.mpf(Q) * x**3)
    # x s with s = 1 / (1 + exp(-2k)) has the slope s (1 + 2 x k' (1 - s)); 1 - s = 1 / (1 + exp(2k)).
    return (1 + 2 * x * c * (1 + 3 * mp.mpf(Q) * x**2) / (1 + mp.exp(2 * k))) / (1 + mp.exp(-2 * k))


def silu_slope(x):
    s = 1 / (1 + mp.exp(-x))
    return s * (1 + x / (1 + mp.exp(x)))


def mish(x):
    return x * mp.tanh(mp.log1p(mp.exp(x)))


# The last region of every target: where exp overflows or underflows, and far beyond.
EXTREME = (700, 1e300, "both")

# Regions: (low, high), uniform; or the same with "log", for |x| uniform in its exponent.
TARGETS = {
    # Below -20 GELU leaves the normal numbers.
    "gelu": (gelu, [(-20, -8), (-8, -4), (-4, -1), (-1, -1e-2), (-1e-2, -1e-250, "log"), (1e-250, 1e-2, "log"), (1e-2, 1), (1, 6), (6, 700, "log"), EXTREME]),
    "silu_slope": (silu_slope, [(-690, -40), (-40, -4), (-4, -1), (-1, -1e-2), (-1e-2, -1e-250, "log"), (1e-250, 1e-2, "log"), (1e-2, 1), (1, 6), (6, 40), (40, 690), EXTREME]),
    "mish": (mish, [(-690, -40), (-40, -4), (-4, -1), (-1, -1e-2), (-1e-2, -1e-250, "log"), (1e-250, 1e-2, "log"), (1e-2, 1), (1, 6), (6, 40), (40, 700, "log"), EXTREME]),
    # New targets go last: the points of the others then stay the same.
    "gelu_slope": (gelu_slope, [(-20, -8), (-8, -4), (-4, -1), (-1, -1e-2), (-1e-2, -1e-250, "log"), (1e-250, 1e-2, "log"), (1e-2, 1), (1, 6), (6, 700, "log"), EXTREME]),
}


def bits(x):
    return struct.pack(">d", x).hex()


def settled(f, x):
    """(hi, lo, condition number), the same at two precisions."""
    dps, last = 60, None
    while True:
        with mp.workdps(dps):
            X = mp.mpf(x)
            y = f(X)
            hi = float(y)
            lo = float(y - hi)
            h = abs(X) * mp.mpf(10) ** (-dps // 3)
            slope = (f(X + h) - f(X - h)) / (2 * h)
            now = (hi, lo)
            if now == last:
                return hi, lo, float(abs(X * slope / y))
            last, dps = now, dps * 2


def draw(r, region):
    a, b = region[0], region[1]
    if region[-1] == "both":
        # Half of the points near the limits of exp, half anywhere.
        x = r.uniform(700, 760) if r.random() < 0.5 else math.exp(r.uniform(math.log(a), math.log(b)))
        return r.choice((-1, 1)) * x
    if len(region) == 3:
        sign = -1 if a < 0 else 1
        lo, hi = sorted((math.log(abs(a)), math.log(abs(b))))
        return sign * math.exp(r.uniform(lo, hi))
    return r.uniform(a, b)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--seed-text")
    ap.add_argument("--count", type=int, default=64, help="points per region")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    seed = args.seed if args.seed is not None else int.from_bytes(hashlib.sha256(args.seed_text.encode()).digest()[:8], "big")
    r = random.Random(seed)
    lines = [f"# oracles/formula_refs.py, mpmath {mp.__version__}, seed {seed}, {args.count} points per region"]
    for name, (f, regions) in TARGETS.items():
        for k, region in enumerate(regions):
            for x in sorted(draw(r, region) for _ in range(args.count)):
                hi, lo, cond = settled(f, x)
                lines.append(f"{name} {k} {bits(x)} {bits(hi)} {bits(lo)} {cond:.6g}")
    with open(args.out, "w", encoding="utf-8", newline="\n") as out:
        out.write("\n".join(lines) + "\n")
    print(f"{len(lines) - 1} points, seed {seed}")


if __name__ == "__main__":
    main()
