#!/usr/bin/env python3
"""Judge fuzz cases: CJC against NumPy, Julia, R and a high-precision reference.

  cjc-difffuzz cases --profile teacher --count 2000 --out cases.jsonl
  python oracles/fuzz.py cases.jsonl [--report FILE]

CJC is held to its own contract (CONTRACT below), a teacher to the textbook bound:
  - operations that are rounded once or copy data: the teachers screen them, and
    where one differs from CJC the exact result decides (Fractions, mpmath);
  - inexact operations: every case is compared with the exact result.
NaN, infinity and overflow have no "more precise" answer, so a difference there is
reported as `semantics`, for the owner to decide.

Exit code: 0 nothing new, 1 a finding that is not in KNOWN, 2 a broken teacher.
"""
import argparse
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from collections import defaultdict
from fractions import Fraction

import mpmath

from run import JULIA, LOCK, PINNED_KEYS, RSCRIPT

HERE = os.path.dirname(os.path.abspath(__file__))
TEACHERS = {
    "numpy": [sys.executable, os.path.join(HERE, "py", "batch.py")],
    "julia": [JULIA, "--startup-file=no", "--project=" + os.path.join(HERE, "julia"),
              os.path.join(HERE, "julia", "batch.jl")],
    "r": [RSCRIPT, "--vanilla", os.path.join(HERE, "r", "batch.R")],
}

# Accepted or undecided differences: (kernel or "*", verdict) -> where it is recorded.
KNOWN = {}

U = Fraction(1, 2 ** 53)
TINY = Fraction(1, 2 ** 1074)
MAX = Fraction(sys.float_info.max)
mpmath.mp.dps = 60


def f64(h):
    return struct.unpack("<d", struct.pack("<Q", int(h, 16)))[0]


def nums(v):
    """Values as Python numbers (f64 -> float, i64 -> int)."""
    if v["dtype"] == "f64":
        return [f64(h) for h in v["bits"]]
    return [int(x) for x in v["values"]] if v["dtype"] == "i64" else v["values"]


def gamma(n):
    return n * U / (1 - n * U)


def frac(x):
    """An mpmath number as a Fraction. Beyond 2^+-3000, far outside f64, only the
    sign and the direction are kept: exp(1e300) has an exponent of 300 digits."""
    m, e = mpmath.frexp(x)
    e = max(-3000, min(3000, int(e)))
    scaled = int(mpmath.nint(m * mpmath.mpf(2) ** 190))
    return Fraction(scaled) * Fraction(2) ** (e - 190)


def mp(x):
    x = Fraction(x)
    return mpmath.mpf(x.numerator) / x.denominator


def strides(shape):
    out, n = [0] * len(shape), 1
    for d in range(len(shape) - 1, -1, -1):
        out[d], n = n, n * shape[d]
    return out


def spread(v, out):
    """Elements of `v` broadcast to the shape `out`, row by row."""
    s, xs = v["shape"], nums(v)
    if not out:
        return xs
    pad = [1] * (len(out) - len(s)) + list(s)
    step = [0 if n == 1 else t for n, t in zip(pad, strides(pad))]
    result = []
    for i in range(math.prod(out)):
        at = 0
        for d in range(len(out) - 1, -1, -1):
            at += (i % out[d]) * step[d]
            i //= out[d]
        result.append(xs[at])
    return result


# ------------------------------------------------- operations that round once

def once(case):
    """Exact results where CJC must return the nearest f64."""
    op, ins = case["op"], case["inputs"]
    out = case["cjc"]["shape"]
    a = [Fraction(x) for x in spread(ins["a"], out)]
    if op == "sqrt":
        return [frac(mpmath.sqrt(mp(x))) for x in a]
    if op in ("neg", "abs", "floor", "float"):
        return [{"neg": -x, "abs": abs(x), "floor": Fraction(math.floor(x)), "float": x}[op] for x in a]
    if op not in ("+", "-", "*", "/", "%"):
        return None
    b = [Fraction(x) for x in spread(ins["b"], out)]
    if op in "/%" and 0 in b:
        return None
    rem = lambda x, y: x - y * math.trunc(x / y)
    f = {"+": lambda x, y: x + y, "-": lambda x, y: x - y, "*": lambda x, y: x * y,
         "/": lambda x, y: x / y, "%": rem}[op]
    return [f(x, y) for x, y in zip(a, b)]


def nearest(x):
    """Fraction to f64. Python's division rounds once, to even, also below 2^-1022."""
    try:
        return x.numerator / x.denominator
    except OverflowError:
        return math.inf if x > 0 else -math.inf


# ----------------------------------------------------------- inexact operations

# What CJC promises, next to the exact value. Teachers get `textbook` instead.
CONTRACT = {
    "sum": "correctly rounded (C-03)", "sum_axis": "correctly rounded (C-03)",
    "mean": "2 roundings", "mean_axis": "2 roundings",
    "exp": "1 ulp (C-04)", "tanh": "2 ulp (C-04)",
    "var": "naive two-pass bound", "std": "naive two-pass bound",
    "matmul": "Higham's bound (C-19)", "gelu": "error analysis below", "softmax": "error analysis below",
}


def groups(case):
    """The inputs of a reduction, one list per output element."""
    v = case["inputs"]["a"]
    xs, s = nums(v), v["shape"]
    if not case["op"].endswith("_axis"):
        return [xs]
    ax, st = case["params"]["axis"], strides(s)
    out = case["cjc"]["shape"]
    starts = [sum(i * t for i, t in zip(at, st)) for at in indices(out)]
    return [[xs[b + k * st[ax]] for k in range(s[ax])] for b in starts]


def indices(shape):
    st = strides(shape)
    return [[i // t % n for t, n in zip(st, shape)] for i in range(math.prod(shape))]


def ulp(x):
    y = abs(nearest(x))
    return Fraction(math.ulp(y)) if math.isfinite(y) else Fraction(2) ** 971


def reference(case):
    """(exact value, CJC's error bound, a teacher's error bound) per element, or None
    where an input is NaN or infinite."""
    op = case["op"]
    out = []
    if op in ("sum", "sum_axis", "mean", "mean_axis", "var", "std"):
        for g in groups(case):
            if not all(map(math.isfinite, g)):
                out.append(None)
                continue
            xs = [Fraction(x) for x in g]
            n, total, size = len(xs), sum(xs), sum(abs(Fraction(x)) for x in g)
            if op.startswith("sum"):
                out.append((total, ulp(total) / 2, gamma(n) * size))
            elif op.startswith("mean"):
                y = total / n
                out.append((y, 2 * U * abs(y) + TINY, gamma(n + 1) * size / n + TINY))
            else:
                mean = total / n
                v = sum((x - mean) ** 2 for x in xs) / n
                shift = gamma(n + 1) * size / n + TINY
                b = shift ** 2 + gamma(n + 5) * (v + shift ** 2) + n * TINY
                if op == "std":
                    s = frac(mpmath.sqrt(mp(v)))
                    root = frac(mpmath.sqrt(mp(b)))
                    b = (min(root, b / s) if s else root) * (1 + 2 * U) + 2 * U * s
                    v = s
                out.append((v, b, b))
    elif op in ("exp", "tanh", "gelu"):
        for x in nums(case["inputs"]["a"]):
            if not math.isfinite(x):
                out.append(None)
                continue
            m = mpmath.mpf(x)
            if op == "gelu":
                inner = mpmath.sqrt(2 / mpmath.pi) * (m + mpmath.mpf(0.044715) * m ** 3)
                # 1 + tanh(inner), without cancelling when inner is very negative.
                y = frac(m / (1 + mpmath.exp(-2 * inner)))
                slope = frac(abs(inner) * mpmath.sech(inner) ** 2) if abs(inner) < 1000 else 0
                b = abs(Fraction(x)) * (4 + 8 * slope) * U / 2 + 4 * U * abs(y) + TINY
                out.append((y, b, b))
            else:
                y = frac(mpmath.exp(m) if op == "exp" else mpmath.tanh(m))
                b = (1 if op == "exp" else 2) * ulp(y)
                out.append((y, b, 2 * ulp(y)))
    elif op == "softmax":
        v = case["inputs"]["a"]
        xs, n = nums(v), v["shape"][-1]
        for r in range(0, len(xs), n):
            row = xs[r:r + n]
            top = max(row)
            if any(map(math.isnan, row)) or math.isinf(top):
                out += [None] * n
                continue
            # A -inf beside a finite maximum is exact: its share is 0.
            z = [Fraction(x) - Fraction(top) if x != -math.inf else Fraction(-2000) for x in row]
            e = [frac(mpmath.exp(mp(t))) if t > -2000 else Fraction(0) for t in z]
            total = sum(e)
            # Rounding z moves exp(z) by a relative u*|z|.
            own = [abs(t) * U + 2 * U for t in z]
            below = sum(a * b for a, b in zip(e, own)) / total
            for t, w in zip(e, own):
                b = t / total * (w + below + gamma(n + 3)) + 4 * TINY
                out.append((t / total, b, b))
    elif op == "matmul":
        a, b = case["inputs"]["a"], case["inputs"]["b"]
        xs, ys = nums(a), nums(b)
        *_, m, k = a["shape"]
        n = b["shape"][-1]
        for t in range(len(xs) // (m * k)):
            for i in range(m):
                for j in range(n):
                    pairs = [(xs[(t * m + i) * k + p], ys[(t * k + p) * n + j]) for p in range(k)]
                    plain = 0.0
                    for x, y in pairs:
                        plain += x * y
                    if not math.isfinite(plain):
                        # An overflow decides the result. Up to 64 products the contract is
                        # the plain sum (ADR-0059); BLAS uses FMA and may miss the overflow.
                        out.append(plain)
                        continue
                    ps = [Fraction(x) * Fraction(y) for x, y in pairs]
                    bound = gamma(k) * sum(map(abs, ps)) + k * TINY
                    out.append((sum(ps), bound, bound))
    else:
        return None
    return out


# -------------------------------------------------------------------- judging

ORDER_FREE_ZERO = {"max", "min", "max_axis", "min_axis", "relu"}


def same(x, y, op):
    """Equal as results: any NaN is any NaN; -0.0 differs from 0.0 where IEEE says which."""
    if isinstance(x, float) and isinstance(y, float):
        if math.isnan(x) or math.isnan(y):
            return math.isnan(x) and math.isnan(y)
        return x == y and (op in ORDER_FREE_ZERO or x != 0 or math.copysign(1, x) == math.copysign(1, y))
    return type(x) is type(y) and x == y


def within(got, exact, bound):
    """|got - exact| over the bound; infinity is right when the exact value overflows."""
    if math.isnan(got):
        return math.inf
    if math.isinf(got):
        edge = (MAX + ulp(MAX) / 2) * (1 if got > 0 else -1)
        return 0.0 if abs(exact) + bound >= abs(edge) and (exact > 0) == (got > 0) else math.inf
    err = abs(Fraction(got) - exact)
    return 0.0 if err == 0 else math.inf if bound == 0 else float(err / bound)


class Judge:
    def __init__(self):
        self.ops = defaultdict(lambda: defaultdict(float))
        self.found = {}
        self.teacher_errors = {}
        self.text_keys = 0

    def find(self, case, verdict, detail):
        key = (case["kernel"] if case["op"] != "tidy" else "data frames", verdict)
        size = len(json.dumps(case["inputs"]))
        n, old, *_ = self.found.get(key, (0, math.inf))
        self.found[key] = (n + 1, *((size, case, detail) if size < old else self.found[key][1:]))

    def case(self, case, answers):
        if case["op"] == "tidy":
            return self.tidy(case, answers)
        row = self.ops[case["kernel"]]
        row["cases"] += 1
        op, got = case["op"], nums(case["cjc"])
        usable = {}
        for t, y in answers.items():
            if y.get("dtype") != case["cjc"]["dtype"] or y["shape"] != case["cjc"]["shape"]:
                self.find(case, "type or shape", f"{t}: {y.get('dtype')} {y['shape']}, "
                                                 f"CJC: {case['cjc']['dtype']} {case['cjc']['shape']}")
            else:
                usable[t] = nums(y)
        inputs = [x for v in case["inputs"].values() for x in nums(v)]
        finite = all(math.isfinite(x) for x in inputs if isinstance(x, float))
        if op in CONTRACT:
            row["judged exactly"] += 1
            for i, r in enumerate(reference(case)):
                others = ", ".join(f"{t} {y[i]!r}" for t, y in usable.items())
                if r is None or isinstance(r, float):
                    want = [y[i] for y in usable.values()] if r is None else [r]
                    if want and not any(same(got[i], w, op) for w in want):
                        return self.find(case, "semantics", f"CJC {got[i]!r}, {others}")
                    continue
                exact, bound, loose = r
                mine = within(got[i], exact, bound)
                theirs = {t: within(y[i], exact, loose) for t, y in usable.items()}
                if math.isfinite(mine):
                    row["cjc"] = max(row["cjc"], mine)
                for t, e in theirs.items():
                    if math.isfinite(e):
                        row[t] = max(row[t], e)
                if mine > 1:
                    shared = not math.isfinite(got[i]) and any(same(got[i], y[i], op) for y in usable.values())
                    return self.find(case, "overflow shared with a teacher" if shared else "CJC wrong",
                                     f"CJC {got[i]!r}, exact {nearest(exact)!r}, {mine:.3g} x its bound; {others}")
                if theirs and all(r > 1 for r in theirs.values()) and len(theirs) > 1 and len(
                        {y[i] for y in usable.values()}) == 1 and math.isfinite(next(iter(usable.values()))[i]):
                    return self.find(case, "check the reference", f"all teachers {usable}, exact {nearest(exact)!r}")
            return
        for t, y in usable.items():
            bad = next((i for i in range(len(got)) if not same(got[i], y[i], op)), None)
            if bad is None:
                continue
            special = any(isinstance(v, float) and not math.isfinite(v) for v in (got[bad], y[bad]))
            exact = once(case) if finite and isinstance(got[bad], float) else None
            if op == "**" and isinstance(got[bad], int):
                power = inputs[0] ** inputs[1]
                verdict = "CJC wrong" if abs(power) < 2 ** 63 else "semantics"
                return self.find(case, verdict, f"CJC {got[bad]}, exact {power}, {t} {y[bad]}")
            if exact is not None:
                right = nearest(exact[bad])
                if same(got[bad], right, op) or (right == 0 == got[bad]):
                    self.ops[case["kernel"]][t + " wrong"] += 1
                    continue
                verdict = "CJC wrong"
                detail = f"CJC {got[bad]!r}, exact {right!r}, {t} {y[bad]!r}"
            else:
                verdict = "semantics" if special or not finite else "CJC differs"
                others = ", ".join(f"{u} {z[bad]!r}" for u, z in usable.items())
                detail = f"CJC {got[bad]!r}, {others}"
            return self.find(case, verdict, detail)

    def tidy(self, case, answers):
        self.ops["data frames"]["cases"] += 1
        want = answers.get("r")
        if want is None:
            return
        verbs = case["kernel"].replace(" | ", "+")
        got = case["cjc"]
        if [c["name"] for c in got] != [c["name"] for c in want]:
            return self.find(case, "CJC differs", f"{verbs}: columns {[c['name'] for c in want]} in R")
        # Sums and means add up to 54 products of input cells.
        cells = [abs(x) for f in case["inputs"].values() for c in f for x in nums(c) if not isinstance(x, str)]
        slack = 60 * max(1.0, max(cells)) ** 2 * 60 * 2.0 ** -53
        for c, w in zip(got, want):
            xs, ys = [nums(x)[0] for x in c["cells"]], nums(w)
            if len(xs) != len(ys):
                return self.find(case, "CJC differs", f"{verbs}: {len(xs)} rows, R {len(ys)}")
            for r, (x, y) in enumerate(zip(xs, ys)):
                # `summarise` writes a Float key as text. It must read as R's number.
                if isinstance(x, str) and isinstance(y, float) and "summarise" in verbs:
                    self.text_keys += r == 0
                    try:
                        x = float(x)
                    except ValueError:
                        pass
                    if x == y or (x != x and y != y):
                        continue
                if (x != y) if isinstance(x, str) else not (abs(x - y) <= slack or (x != x and y != y)):
                    return self.find(case, "CJC differs", f"{verbs}: column {c['name']}, row {r}: CJC {x!r}, R {y!r}")


def show(v):
    """An input as CJC source."""
    if v["dtype"] == "str":
        return json.dumps(v["values"][0], ensure_ascii=False)
    xs = [str(x).lower() if isinstance(x, bool) else repr(x) for x in nums(v)]
    return xs[0] if not v["shape"] else f"Tensor.from_vec([{', '.join(xs)}], {v['shape']})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases")
    ap.add_argument("--report")
    args = ap.parse_args()
    lock = json.load(open(LOCK, encoding="utf-8"))
    tmp = tempfile.mkdtemp(prefix="cjc-oracle-")
    running = {}
    for t, cmd in TEACHERS.items():
        out = open(os.path.join(tmp, t), "w+b")
        err = open(os.path.join(tmp, t + ".err"), "w+b")
        running[t] = (subprocess.Popen(cmd + [args.cases], stdout=out, stderr=err), out, err)
    answers, judge, broken = defaultdict(dict), Judge(), False
    for t, (p, out, err) in running.items():
        p.wait()
        out.seek(0)
        lines = out.read().decode("utf-8").splitlines()
        if p.returncode != 0 or not lines:
            err.seek(0)
            print(f"{t} failed:\n{err.read().decode('utf-8', 'replace')[-800:]}", file=sys.stderr)
            return 2
        versions = json.loads(lines[0])
        for k in PINNED_KEYS[t]:
            if versions.get(k) != lock[t][k]:
                print(f"{t}: {k} is {versions.get(k)}, the lock says {lock[t][k]}", file=sys.stderr)
                return 2
        for line in lines[1:]:
            r = json.loads(line)
            if "error" in r:
                broken = True
                judge.teacher_errors.setdefault((t, r["error"][:90]), r["id"])
            else:
                answers[r["id"]][t] = r["y"]
    silent = defaultdict(int)
    for line in open(args.cases, encoding="utf-8"):
        case = json.loads(line)
        if not answers[case["id"]]:
            silent[case["kernel"]] += 1
        judge.case(case, answers[case["id"]])

    text = [f"{sum(int(r['cases']) for r in judge.ops.values())} cases. Error columns: largest error "
            "over the bound (above 1 breaks it). The teachers' bound is looser.", "",
            "| Operation | Cases | Judged exactly | CJC | NumPy | Julia |", "|---|---|---|---|---|---|"]
    for k, r in sorted(judge.ops.items()):
        cell = lambda t: f"{r[t]:.3g}" if t in r else ""
        wrong = lambda t: f" ({int(r[t + ' wrong'])} wrong)" if r.get(t + " wrong") else ""
        text.append(f"| `{k}` | {int(r['cases'])} | {int(r['judged exactly']) or ''} | {cell('cjc')} | "
                    f"{cell('numpy')}{wrong('numpy')} | {cell('julia')}{wrong('julia')} |")
    if judge.text_keys:
        text += ["", f"In {judge.text_keys} cases `summarise` wrote a Float key as text (a CJC rule)."]
    new = 0
    for (kernel, verdict), (n, _, case, detail) in sorted(judge.found.items()):
        known = KNOWN.get((kernel, verdict)) or KNOWN.get(("*", verdict))
        new += not known
        text += ["", f"## {verdict}: `{kernel}`, {n} cases{f' (known: {known})' if known else ''}", "", detail, ""]
        if case["op"] == "tidy":
            text += ["```", case["expr"].rstrip(), "```"]
        else:
            text += [f"`{case['expr']}` with " + ", ".join(f"{k} = `{show(v)}`" for k, v in case["inputs"].items())]
    for (t, e), i in judge.teacher_errors.items():
        text += ["", f"## {t} failed, first on case {i}", "", e]
    if silent:
        text += ["", "No teacher answered: " + ", ".join(f"`{k}` {n}" for k, n in sorted(silent.items()))]
    text = "\n".join(text) + "\n"
    if args.report:
        open(args.report, "w", encoding="utf-8", newline="\n").write(text)
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    return 2 if broken else 1 if new else 0


if __name__ == "__main__":
    sys.exit(main())
