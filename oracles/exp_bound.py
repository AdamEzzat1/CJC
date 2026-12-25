#!/usr/bin/env python3
"""A proved error bound for `cjc_repro::dmath::exp`, in ulp of the exact value.

    python oracles/exp_bound.py [crates/cjc-repro/src/dmath.rs [slices]]

`dmath::exp` writes x = k ln2 + r, computes y = 1 + ((q - lo) + hi) with hi = x - k LN2_HI (exact),
lo = k LN2_LO, v = hi - lo and q = v c / (2 - c), c = v - z P(z), z = v^2, and returns 2^k y.

With E(t) = e^t - 1 - t, the exact value is 2^k (1 + r + E(r)). The error of q splits into
  (1) rounding: q as computed, against the exact F(v) = v c(v) / (2 - c(v));
  (2) truncation: F(v) - E(v), bounded with exact polynomials;
  (3) reduction: E(v) - E(r), at most |v - r| max |e^t - 1|.
The range of r is cut into slices; on each, every rounding is at most half an ulp of the largest magnitude
its result can have. All arithmetic here is outward: fractions, or mpmath intervals.
"""
import re
import struct
import sys
from fractions import Fraction as Fr
from math import factorial

from mpmath import iv, mp

iv.prec = mp.prec = 160
SOURCE = sys.argv[1] if len(sys.argv) > 1 else "crates/cjc-repro/src/dmath.rs"
SLICES = 1000 if len(sys.argv) < 3 else int(sys.argv[2])


def constants(path):
    text = open(path, encoding="utf-8").read()
    get = lambda n: Fr(float(re.search(r"const " + n + r": f64 = ([-\d.e+]+);", text)[1]))
    return [get(f"P{i}") for i in range(1, 6)], get("LN2_HI"), get("LN2_LO")


P, HI, LO = constants(SOURCE)


def up(x):
    """An upper bound of an interval as a fraction."""
    m = mp.mpf(x.b)
    return Fr(int(m.man) * (-1 if m < 0 else 1)) * Fr(2) ** int(m.exp) if m else Fr(0)


def low(x):
    return -up(-x)


def interval(x):
    return iv.mpf(x.numerator) / x.denominator


LN2 = (low(iv.log(2)), up(iv.log(2)))


def half_ulp(m):
    """Half the gap between doubles of magnitude at most `m`: the largest error of a rounding whose
    exact result is at most `m` (a result that rounds up to the next power of two is closer)."""
    if m == 0:
        return Fr(0)
    e = m.numerator.bit_length() - m.denominator.bit_length()
    if Fr(2) ** e > m:
        e -= 1
    return Fr(2) ** (e - 53)


def shift(p, m):
    """Coefficients of p(m + h) in h."""
    p = list(p)
    for i in range(len(p)):
        for j in range(len(p) - 2, i - 1, -1):
            p[j] += m * p[j + 1]
    return p


def largest(p, m, h):
    """An upper bound of |p| on [m - h, m + h]."""
    return sum(abs(c) * h**i for i, c in enumerate(shift(p, m)))


# c(v) as a polynomial, and N(v) = v c - E(v) (2 - c), so that F - E = N / (2 - c).
C = [Fr(0), Fr(1)] + [Fr(0)] * 9
for i, coefficient in enumerate(P):
    C[2 * i + 2] -= coefficient
TERMS = 20
E = [Fr(0), Fr(0)] + [Fr(1, factorial(i)) for i in range(2, TERMS)]
N = [Fr(0)] * (len(C) + len(E))
for i, c in enumerate(C):
    N[i + 1] += c
    for j, e in enumerate(E):
        N[i + j] += c * e
for j, e in enumerate(E):
    N[j] -= 2 * e


def slice_bound(a, b, kmax):
    """The largest error of y for r in [a, b], in ulp of e^r. `kmax` = 0: no reduction."""
    m, h = (a + b) / 2, (b - a) / 2
    c_at_m = shift(C, m)
    # Reduction. hi is exact (checked below), lo is one rounding of k LN2_LO.
    if kmax:
        lo = kmax * LO
        e_lo = half_ulp(lo) + kmax * max(abs(HI + LO - LN2[0]), abs(HI + LO - LN2[1]))
        e_v = half_ulp(max(abs(a), abs(b)) + e_lo) + e_lo
    else:
        lo = e_lo = e_v = Fr(0)
    H = h + e_v
    V = abs(m) + H
    slope = max(up(iv.exp(interval(m + H)) - 1), up(1 - iv.exp(interval(m - H))))

    # (1) Rounding of q, for the v that the code has.
    z = V * V
    e_z = half_ulp(z)
    p, e_p = abs(P[4]), Fr(0)
    for coefficient in reversed(P[:4]):
        e_t = z * e_p + (p + e_p) * e_z
        e_t += half_ulp(z * p + e_t)
        # The exact partial polynomial is bounded by the sum of its terms.
        p = abs(coefficient) + z * p
        e_p = e_t + half_ulp(p + e_t)
    e_t = z * e_p + (p + e_p) * e_z
    e_t += half_ulp(z * p + e_t)
    c = largest(C, m, H)
    e_c = e_t + half_ulp(c + e_t)
    d = 2 - (c_at_m[0] + sum(abs(x) * H**i for i, x in enumerate(c_at_m) if i))  # smallest 2 - c
    d_max = 2 - (c_at_m[0] - sum(abs(x) * H**i for i, x in enumerate(c_at_m) if i))
    e_d = half_ulp(d_max + e_c)  # rounding of 2 - c alone; e_c enters q through n and d together
    n = V * c
    e_n = half_ulp(n + V * e_c)
    d_low = d - e_c - e_d
    q = largest([Fr(0)] + C[:], m, H) / d
    # |d/dc (v c / (2 - c))| = 2 v / (2 - c)^2
    e_q = 2 * V * e_c / (d - e_c) ** 2 + e_n / d_low + (q + V * e_c) * e_d / d_low
    e_q += half_ulp(q + e_q)

    # (2) Truncation; the terms of E left out are below 2 V^TERMS / TERMS!, times 2 - c <= 3.
    truncation = (largest(N, m, H) + 6 * V**TERMS / factorial(TERMS)) / d
    # (3) Reduction.
    e_q += truncation + slope * e_v

    e_w = e_q + e_lo + (half_ulp(q + lo + e_q + e_lo) if kmax else 0)
    t = max(up(iv.exp(interval(b)) - 1), up(1 - iv.exp(interval(a))))
    e_t = e_w + half_ulp(t + e_w)
    top = up(iv.exp(interval(b)))
    if b <= 0 and top + e_t >= 1:
        # A computed t <= 0 gives 1 + t <= 1, where a rounding is at most 2^-54. A computed t > 0 is
        # at most e_t, below 2^-53, and is lost: 1 + t rounds to 1.
        assert e_t < Fr(1, 2**53)
        e_y = e_t + max(Fr(1, 2**54), e_t)
    else:
        e_y = e_t + half_ulp(top + e_t)
    return e_y / (2 * half_ulp(low(iv.exp(interval(a)))))


def check_reduction_is_exact():
    """hi = x - k LN2_HI has no rounding error for |k| <= 1075."""
    unit = Fr(1, HI.denominator)  # LN2_HI is a multiple of this power of two
    assert 1075 * HI / unit < 2**53, "k LN2_HI is exact"
    # x >= 1/4, so x and k LN2_HI are multiples of 2^-54, and so is hi; |hi| < 1/2 then needs 53 bits.
    assert unit >= Fr(1, 2**54) and LN2[1] / 2 + 1075 * LO + Fr(1, 2**28) < Fr(1, 2)


def check_range(half):
    """|r| <= half in every branch. The code compares the high words of |x|."""
    word = lambda high: Fr(struct.unpack(">d", struct.pack(">Q", high << 32))[0])
    # No reduction up to the largest double with high word 0x3fd62e42; k = +-1 from there.
    assert word(0x3FD62E43) <= half and LN2[1] - word(0x3FD62E43) <= half
    # k = +-1 below the first double with high word 0x3ff0a2b2; k is rounded from x / ln2 above.
    assert word(0x3FF0A2B2) - LN2[0] <= half
    # INVLN2 x + 0.5 has at most 11 integer bits: its two roundings and the constant's error are below 2^-41.
    inverse = Fr(float(re.search(r"const INVLN2: f64 = ([-\d.e+]+);", open(SOURCE, encoding="utf-8").read())[1]))
    error = 746 * max(abs(inverse - 1 / LN2[0]), abs(inverse - 1 / LN2[1])) + 2 * Fr(2) ** (10 - 53)
    assert error < Fr(1, 2**41)


def slices(lo, hi, count):
    """Slices that cover [lo, hi], also cut at 0, where the ulp of e^r changes. Short fractions are fast."""
    cut = lambda x: Fr(round(x * 2**32), 2**32)
    inner = {cut(lo + (hi - lo) * i / count) for i in range(1, count)}
    cuts = sorted(inner | {Fr(0), cut(lo) - Fr(1, 2**32), cut(hi) + Fr(1, 2**32)})
    return list(zip(cuts, cuts[1:]))


def main():
    check_reduction_is_exact()
    # |r| can exceed ln2 / 2, because the branches look at the high word only.
    half = LN2[1] / 2 + Fr(1, 2**29)
    check_range(half)
    worst = {}
    for name, kmax in (("no reduction, |x| <= ln2 / 2", 0), ("with reduction", 1075)):
        found = [(slice_bound(a, b, kmax), a, b) for a, b in slices(-half, half, SLICES)]
        value, a, b = worst[name] = max(found)
        print(f"{name}: {float(value):.4f} ulp, for r in [{float(a):.4f}, {float(b):.4f}]")
        below = [s for s in found if s[0] >= 1]
        if below:
            print(f"  below 1 ulp except for r in [{float(below[0][1]):.4f}, {float(below[-1][2]):.4f}] ({len(below)} slices)")
        for s in found[:: SLICES // 10]:
            print(f"    r from {float(s[1]):7.4f}: {float(s[0]):.4f}")
    # Normal results are 2^k y exactly. A subnormal result is rounded once more, in units that are at
    # least twice the ulp of the bound above.
    top = max(v[0] for v in worst.values())
    print(f"normal results: {float(top):.4f} ulp; subnormal results: {float(top / 2 + Fr(1, 2)):.4f} ulp")
    # |x| <= 2^-28: the code returns 1 + x; e^x - 1 - x < x^2 (0.5 + 2^-28), the ulp below 1 is 2^-53.
    print(f"|x| <= 2^-28: {float(Fr(1, 2) + Fr(1, 2**57) * (1 + Fr(1, 2**27)) * 2**53):.4f} ulp")


if __name__ == "__main__":
    main()
