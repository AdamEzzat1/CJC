#!/usr/bin/env python3
"""Judge CJC's derivative rules at edge inputs (Phase 3 step 4).

  cjc-difffuzz rules --out rules.jsonl
  python oracles/rules.py rules.jsonl [--report FILE]

Each case is one op at one input: the value y, the first derivative d and the
second derivative h (H e_0 for the vector ops). Three judges:

- a 60-digit reference from the closed forms of f, f' and f'' (mpmath), for every
  finite input where f is smooth. CJC is "off" when an element is more than TOL
  ulp from it (rounded to f64), or of another kind (NaN, an infinity, a signed
  zero, finite).
- ChainRules (Julia, `oracles/julia/rules.jl`), for the ops it has a rule for;
  its second derivative is ForwardDiff through the rule's pullback.
- JAX, `grad` and `jvp` of `grad` (`oracles/py/rules_jax.py`).

Where there is no reference (infinities, NaN, kinks, the boundary of the
domain), only the kinds are compared: CJC against the teachers. Those are
conventions, reported for the spec (step 6), not counted as errors.

Exit code: 0 CJC is off the reference only where KNOWN says so, 1 elsewhere too,
2 a teacher did not run or its version is not the pinned one.
"""
import argparse
import json
import math
import os
import struct
import subprocess
import sys
from collections import defaultdict

import mpmath as mp

HERE = os.path.dirname(os.path.abspath(__file__))

# Accepted, documented differences: op -> (applies to input x, where it is recorded).
KNOWN = {
    "gelu": (lambda x: abs(x) >= 20, "the rounding of k moves e^2k at x = -20; second derivative at 1e300 (journal 0075)"),
    "sigmoid": (lambda x: x <= -745, "underflow below x = -745, as JAX (journal 0049, spec)"),
    "silu": (lambda x: x <= -745, "underflow below x = -745, as JAX (journal 0049, spec)"),
}
mp.mp.dps = 60
TOL = {"y": 4, "d": 8, "h": 32}
SELU_L = mp.mpf("1.0507009873554804934193349852946")
SELU_A = mp.mpf("1.6732632423543772848170429916717")
GC = mp.mpf("0.044715")


def f64(h):
    return struct.unpack("<d", struct.pack("<Q", int(h, 16)))[0]


def kind(x):
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "+inf" if x > 0 else "-inf"
    if x == 0:
        return "-0" if math.copysign(1, x) < 0 else "+0"
    return "finite"


def ulps(a, r):
    """|a - r| in units of the last place of r (an mpf), at f64."""
    if r == 0:
        return 0.0 if a == 0 else math.inf
    e = max(int(mp.floor(mp.log(abs(r), 2))) - 52, -1074)
    return float(abs(mp.mpf(a) - r) / mp.mpf(2) ** e)


def sig(x):
    return 1 / (1 + mp.exp(-x))


# The reference uses forms that do not cancel even at 60 digits: 1 - σ(x) and
# 1 - tanh² underflow to 0 there once |x| is a few hundred.
def dsig(x):
    e = mp.exp(-abs(x))
    return e / (1 + e) ** 2


def sech2(x):
    return 1 / mp.cosh(x) ** 2


def gelu_parts(x):
    c = mp.sqrt(2 / mp.pi)
    k = c * (x + GC * x ** 3)
    th = mp.tanh(k)
    one_th = 2 * sig(2 * k)  # 1 + tanh(k)
    dk = c * (1 + 3 * GC * x ** 2)
    ddk = c * 6 * GC * x
    s2 = sech2(k)
    y = x / 2 * one_th
    d = one_th / 2 + x / 2 * s2 * dk
    h = s2 * dk + x / 2 * (-2 * th * s2 * dk ** 2 + s2 * ddk)
    return y, d, h


def unary_ref(op, x, a):
    """(f, f', f'') at the finite mpf x, or None where f is not smooth there."""
    if op == "exp":
        e = mp.exp(x)
        return e, e, e
    if op in ("ln", "log2"):
        if x <= 0:
            return None
        s = 1 if op == "ln" else 1 / mp.log(2)
        return mp.log(x) * s, s / x, -s / x ** 2
    if op == "sin":
        return mp.sin(x), mp.cos(x), -mp.sin(x)
    if op == "cos":
        return mp.cos(x), -mp.sin(x), -mp.cos(x)
    if op == "sqrt":
        if x <= 0:
            return None
        r = mp.sqrt(x)
        return r, 1 / (2 * r), -1 / (4 * r ** 3)
    if op == "abs":
        return None if x == 0 else (abs(x), mp.sign(x), mp.mpf(0))
    if op == "neg":
        return -x, mp.mpf(-1), mp.mpf(0)
    if op == "sigmoid":
        return sig(x), dsig(x), -dsig(x) * mp.tanh(x / 2)
    if op == "relu":
        return None if x == 0 else ((x, 1, 0) if x > 0 else (0, 0, 0))
    if op == "tanh":
        t = mp.tanh(x)
        return t, sech2(x), -2 * t * sech2(x)
    if op == "gelu":
        return gelu_parts(x)
    if op == "silu":
        s = sig(x)
        return x * s, s * (1 + x * sig(-x)), dsig(x) * (2 - x * mp.tanh(x / 2))
    if op in ("elu", "selu"):
        if x == 0:
            return None
        lam, al = (SELU_L, SELU_A) if op == "selu" else (1, 1)
        return (lam * x, lam, 0) if x > 0 else (lam * al * mp.expm1(x), lam * al * mp.exp(x), lam * al * mp.exp(x))
    if op == "clamp":
        if abs(x) == 1:
            return None
        return (x, 1, 0) if abs(x) < 1 else (mp.sign(x), 0, 0)
    if op == "scalar_mul":
        return 2 * x, 2, 0
    if op == "square":
        return x * x, 2 * x, 2
    if op == "recip":
        return None if x == 0 else (1 / x, -1 / x ** 2, 2 / x ** 3)
    if op == "pow":
        n = mp.mpf(a)
        if x < 0 and n != int(n) or x == 0 and n != int(n) and n < 2 or x == 0 and n < 0:
            return None
        if n == 0:
            return 1, 0, 0
        return x ** n, n * x ** (n - 1), n * (n - 1) * x ** (n - 2) if n != 1 else 0
    if op == "div_num":
        b = mp.mpf(a)
        return None if b == 0 or mp.isinf(b) else (x / b, 1 / b, 0)
    raise KeyError(op)


def vector_ref(op, z):
    """softmax and cross-entropy at a finite vector: (y, d, H e_0)."""
    m = max(z)
    e = [mp.exp(v - m) for v in z]
    s = mp.fsum(e)
    p = [v / s for v in e]
    if op == "softmax":
        # d/dz Σ softmax = 0, and so is its derivative.
        return p, [mp.mpf(0)] * 3, [mp.mpf(0)] * 3
    t = [mp.mpf(0), mp.mpf(1), mp.mpf(0)] if op.endswith("onehot") else [mp.mpf("0.2"), mp.mpf("0.5"), mp.mpf("0.3")]
    t = [mp.mpf(float(v)) for v in t]  # the f64 targets CJC sees
    st = mp.fsum(t)
    lse = m + mp.log(s)
    y = -mp.fsum(ti * (zi - lse) for ti, zi in zip(t, z))
    d = [pi * st - ti for pi, ti in zip(p, t)]
    h = [st * ((p[0] if j == 0 else 0) - p[j] * p[0]) for j in range(3)]
    return [y], d, h


def reference(c):
    xs = [f64(h) for h in c["x"]]
    if not all(math.isfinite(v) for v in xs):
        return None
    z = [mp.mpf(v) for v in xs]
    if c["op"] in ("softmax", "cross_entropy", "cross_entropy_onehot"):
        return vector_ref(c["op"], z)
    r = unary_ref(c["op"], z[0], f64(c["arg"]) if c["arg"] else 0.0)
    return None if r is None else tuple([mp.mpf(q)] for q in r)


def run_teacher(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if p.returncode != 0:
        print(" ".join(cmd), "failed:", p.stderr[-600:], file=sys.stderr)
        return None, {}
    lines = p.stdout.splitlines()
    out = {}
    for line in lines[1:]:
        r = json.loads(line)
        if "op" in r and "x" in r:
            out[r["op"], r.get("arg"), tuple(r["x"])] = r
    return json.loads(lines[0]), out


def describe(vals):
    return "[" + ", ".join(repr(v) for v in vals) + "]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases")
    ap.add_argument("--report")
    args = ap.parse_args()
    jl_ver, jl = run_teacher(["julia", "--project=" + os.path.join(HERE, "julia"), os.path.join(HERE, "julia", "rules.jl"),
                              args.cases])
    jx_ver, jx = run_teacher([sys.executable, os.path.join(HERE, "py", "rules_jax.py"), args.cases])
    if jl_ver is None or jx_ver is None:
        return 2
    lock = json.load(open(os.path.join(HERE, "teachers.lock.json"), encoding="utf-8"))
    for name, seen in (("julia_rules", jl_ver), ("jax", jx_ver)):
        for k, want in lock[name].items():
            if seen.get(k) != want:
                print(f"{name}: {k} is {seen.get(k)}, teachers.lock.json says {want}", file=sys.stderr)
                return 2
    off = defaultdict(list)          # (op, q) -> examples where CJC is off the reference
    convention = defaultdict(list)   # (op, q, cjc kind, teacher kinds) -> inputs
    worst = defaultdict(lambda: defaultdict(float))  # op -> who/q -> largest ulp
    n = 0
    for line in open(args.cases, encoding="utf-8"):
        c = json.loads(line)
        if "error" in c:
            off[c["op"], "error"].append((c["x"], c["error"]))
            continue
        n += 1
        key = (c["op"], c.get("arg"), tuple(c["x"]))
        name = c["op"] + (f"({f64(c['arg'])!r})" if c["arg"] else "")
        ref = reference(c)
        teachers = {"ChainRules": jl.get(key), "JAX": jx.get(key)}
        teachers = {t: r for t, r in teachers.items() if r and "y" in r}
        for qi, q in enumerate("ydh"):
            mine = [f64(h) for h in c[q]]
            theirs = {}
            for t, r in teachers.items():
                vals = r[q]
                if any(isinstance(h, str) and h.startswith("error") for h in vals):
                    continue
                theirs[t] = [f64(h) for h in vals]
            if ref is not None:
                exact = ref[qi]
                for who, vals in [("CJC", mine), *theirs.items()]:
                    e = 0.0
                    for v, r in zip(vals, exact):
                        rf = float(r) if abs(r) < mp.mpf("1.8e308") else math.copysign(math.inf, r)
                        e = max(e, ulps(v, r) if kind(v) == kind(rf) == "finite" else (0.0 if v == rf else math.inf))
                    worst[name][who + " " + q] = max(worst[name][who + " " + q], e)
                    if who == "CJC" and e > TOL[q]:
                        their = {t: describe(v) for t, v in theirs.items()}
                        off[name, q].append((describe([f64(h) for h in c["x"]]), describe(mine),
                                             describe([float(r) for r in exact]), e, their))
            else:
                ks = tuple(kind(v) for v in mine)
                tk = {t: tuple(kind(v) for v in vals) for t, vals in theirs.items()}
                if any(k != ks for k in tk.values()):
                    label = ", ".join(f"{t} {'/'.join(k)}" for t, k in sorted(tk.items()))
                    convention[name, q, "/".join(ks), label].append(describe([f64(h) for h in c["x"]]))
    text = [f"{n} cases. Versions: {json.dumps(jl_ver)}, {json.dumps(jx_ver)}. Tolerance (ulp): {TOL}.", "",
            "## Largest error against the 60-digit reference (ulp; inf = another kind)", "",
            "| Op | CJC y | CJC d | CJC h | ChainRules d | ChainRules h | JAX d | JAX h |", "|---|---|---|---|---|---|---|---|"]
    fmt = lambda v: "" if v is None else ("inf" if v == math.inf else f"{v:.3g}")
    for op, w in sorted(worst.items()):
        cells = [w.get(k) for k in ("CJC y", "CJC d", "CJC h", "ChainRules d", "ChainRules h", "JAX d", "JAX h")]
        text.append(f"| `{op}` | " + " | ".join(fmt(v) for v in cells) + " |")
    def known(op, case):
        k = KNOWN.get(op)
        return k and k[0](float(case[0].strip("[]").split(",")[0])) and k[1]
    new = sum(1 for (op, q), cases in off.items() for c in cases if q == "error" or not known(op, c))
    text += ["", f"## CJC off the reference: {sum(len(v) for v in off.values())} cases, {new} not known", ""]
    for (op, q), cases in sorted(off.items()):
        why = {known(op, c) for c in cases} if q != "error" else {None}
        text.append(f"### `{op}` {q}: {len(cases)}" + (f" (known: {why.pop()})" if len(why) == 1 and None not in why and False not in why else ""))
        for case in cases[:4]:
            text.append(f"- {case}")
        text.append("")
    text += ["## Conventions: no reference, CJC's kind differs from a teacher's", "",
             "| Op | Quantity | CJC | Teachers | Inputs |", "|---|---|---|---|---|"]
    for (op, q, mine, theirs), xs in sorted(convention.items()):
        text.append(f"| `{op}` | {q} | {mine} | {theirs} | {', '.join(xs[:6])}{' …' if len(xs) > 6 else ''} |")
    text = "\n".join(text) + "\n"
    if args.report:
        open(args.report, "w", encoding="utf-8", newline="\n").write(text)
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    return 1 if new else 0


if __name__ == "__main__":
    sys.exit(main())
