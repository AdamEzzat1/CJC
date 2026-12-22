#!/usr/bin/env python3
"""Judge the slopes of sigmoid and tanh against mpmath (Scholium job 0001, journal 0047).

  actdump > dump.txt          # lines: x, new sigmoid', old sigmoid', new tanh', old tanh' as f64 bits in hex
  python oracles/act_grad.py dump.txt

The reference is the exact slope at the f64 input, at 50 digits:
sigmoid'(x) = e^-|x| / (1 + e^-|x|)^2 and tanh'(x) = sech(x)^2.
Errors are in units in the last place of the reference (ulp), so a slope that
underflows to 0 where the reference is a normal number counts as a huge error.
"""
import struct
import sys

import mpmath

mpmath.mp.dps = 50


def f(h):
    return struct.unpack(">d", bytes.fromhex(h))[0]


def ulp(r):
    """The spacing of f64 at |r| (the subnormal spacing below 2^-1022)."""
    r = abs(r)
    if r < mpmath.mpf(2) ** -1022:
        return mpmath.mpf(2) ** -1074
    e = int(mpmath.floor(mpmath.log(r, 2)))
    return mpmath.mpf(2) ** (e - 52)


def err(got, ref):
    if got != got:
        return float("inf")
    return float(abs(mpmath.mpf(got) - ref) / ulp(ref))


def main():
    rows = [line.split() for line in open(sys.argv[1]) if line.strip()]
    worst = {k: (0.0, None) for k in ("sigmoid new", "sigmoid old", "tanh new", "tanh old")}
    over = {k: 0 for k in worst}
    for x_h, sn, so, tn, to in rows:
        x = mpmath.mpf(f(x_h))
        if not mpmath.isfinite(x):
            continue
        e = mpmath.exp(-abs(x))
        sig = e / (1 + e) ** 2
        th = mpmath.sech(x) ** 2
        for key, got, ref in (
            ("sigmoid new", f(sn), sig), ("sigmoid old", f(so), sig),
            ("tanh new", f(tn), th), ("tanh old", f(to), th),
        ):
            # Below the smallest subnormal the reference is 0 in f64.
            if ref < mpmath.mpf(2) ** -1075:
                ref_err = float(abs(mpmath.mpf(got))) / 2.0 ** -1074
            else:
                ref_err = err(got, ref)
            if ref_err > worst[key][0]:
                worst[key] = (ref_err, float(x))
            over[key] += ref_err > 4
    print(f"{len(rows)} inputs; error in ulp of the 50-digit slope")
    print("| Slope | Largest error | At x | Inputs over 4 ulp |")
    print("|---|---|---|---|")
    for k, (e, x) in worst.items():
        print(f"| {k} | {e:.3g} | {x!r} | {over[k]} |")


if __name__ == "__main__":
    main()
