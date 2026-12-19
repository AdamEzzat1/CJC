#!/usr/bin/env python3
"""Judge CJC's gradients: against PyTorch, JAX and a high-precision reference.

  cjc-difffuzz grad --count 2000 --out graphs.jsonl
  python oracles/grad.py graphs.jsonl [--report FILE]

The reference contains no derivative formula. It evaluates the forward
definitions below at 80 digits and takes central differences with step 1e-25, so
it cannot share a wrong formula with CJC or a teacher.

A gradient element passes if its error is below the rounding that its own terms
explain, plus what small changes in the intermediate values explain. Otherwise the
verdict says whether a teacher loses the same accuracy.

Exit code: 0 nothing new, 1 a finding that is not in KNOWN, 2 a broken teacher.
"""
import argparse
import itertools
import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
from collections import defaultdict
from multiprocessing import Pool

import mpmath

from run import LOCK, PINNED_KEYS

HERE = os.path.dirname(os.path.abspath(__file__))
mpmath.mp.dps = 80
M = mpmath.mpf
H = M(10) ** -25
U = M(2) ** -53
EPS = M(1e-5)
# As CJC, PyTorch and JAX have them: the f64 nearest to the published digits.
LAMBDA, ALPHA = M(1.0507009873554804934193349852946), M(1.6732632423543772848170429916717)

# Accepted or undecided differences: (kernel, verdict) -> where it is recorded.
KNOWN = {
    ("batch_norm", "CJC wrong"): "normalises the whole tensor, not each feature, DETERMINISM-HAZARDS.md",
    ("cross_entropy", "CJC wrong"): "targets that do not sum to 1, journal 0013",
    ("*", "accuracy lost, as in a teacher"): "journal 0013",
    ("*", "NaN from pow(x, 0) at 0"): "0 * 0^-1, journal 0013",
    ("*", "accuracy lost in a tail"): "Scholium job 0001, journal 0013",
    ("batch_norm", "wrong value"): "normalises the whole tensor, not each feature, DETERMINISM-HAZARDS.md",
}


def f64(h):
    return struct.unpack("<d", struct.pack("<Q", int(h, 16)))[0]


def product(xs):
    return math.prod(xs)


def index(shape):
    return list(itertools.product(*map(range, shape)))


# ------------------------------------------------------- forward definitions

KINK = {"relu": 0, "elu": 0, "selu": 0, "abs": 0}


def relu(x):
    return x if x > 0 else M(0)


def gelu(x):
    return x * (1 + mpmath.tanh(mpmath.sqrt(2 / mpmath.pi) * (x + M(0.044715) * x ** 3))) / 2


SCALAR = {
    "neg": lambda x: -x, "exp": mpmath.exp, "ln": mpmath.log, "log2": lambda x: mpmath.log(x) / mpmath.log(2),
    "sin": mpmath.sin, "cos": mpmath.cos, "sqrt": mpmath.sqrt, "abs": abs, "relu": relu, "gelu": gelu,
    "sigmoid": lambda x: 1 / (1 + mpmath.exp(-x)), "tanh": mpmath.tanh, "silu": lambda x: x / (1 + mpmath.exp(-x)),
    "elu": lambda x: x if x > 0 else mpmath.expm1(x), "none": lambda x: x,
    "selu": lambda x: LAMBDA * (x if x > 0 else ALPHA * mpmath.expm1(x)),
}
BINARY = {"add": lambda x, y: x + y, "sub": lambda x, y: x - y, "mul": lambda x, y: x * y, "div": lambda x, y: x / y}


def at(shape, i, j):
    """Row-major position of multi-index `i`, broadcast to `shape`."""
    k = 0
    for d, n in zip(range(len(shape)), shape):
        k = k * n + (i[len(i) - len(shape) + d] if n != 1 else 0)
    return k


def matmul(a, sa, b, sb):
    m, k, n = sa[0], sa[1], sb[1]
    return [mpmath.fsum(a[i * k + p] * b[p * n + j] for p in range(k)) for i in range(m) for j in range(n)], [m, n]


def normalise(x):
    mean = mpmath.fsum(x) / len(x)
    sd = mpmath.sqrt(mpmath.fsum((v - mean) ** 2 for v in x) / len(x) + EPS)
    return [(v - mean) / sd for v in x]


def softmax(x):
    top = max(x)
    e = [mpmath.exp(v - top) for v in x]
    total = mpmath.fsum(e)
    return [v / total for v in e]


def rows(x, n, f):
    return [y for r in range(0, len(x), n) for y in f(x[r:r + n])]


def forward(n, xs, near):
    """(values, shape) of one operation; calls near(x, kink) where the slope jumps."""
    op, nums, (a, sa) = n["op"], n["nums"], xs[0]

    def each(name, v):
        if name in KINK:
            for x in v:
                near(x, M(KINK[name]))
        return [SCALAR[name](x) for x in v]

    if op in SCALAR:
        return each(op, a), sa
    if op in BINARY:
        b, sb = xs[1]
        s = [max(p, q) for p, q in itertools.zip_longest(reversed(sa), reversed(sb), fillvalue=1)][::-1]
        return [BINARY[op](a[at(sa, i, 0)], b[at(sb, i, 0)]) for i in index(s)], s
    if op == "scalar_mul":
        return [x * M(nums[0]) for x in a], sa
    if op == "pow":
        return [x ** (int(nums[0]) if nums[0] == int(nums[0]) else M(nums[0])) for x in a], sa
    if op == "clamp":
        lo, hi = map(M, nums)
        for x in a:
            near(x, lo), near(x, hi)
        return [min(max(x, lo), hi) for x in a], sa
    if op == "sum":
        return [mpmath.fsum(a)], [1]
    if op == "mean":
        return [mpmath.fsum(a) / len(a)], [1]
    if op == "matmul":
        return matmul(a, sa, *xs[1])
    if op in ("softmax", "layer_norm"):
        return rows(a, sa[-1], softmax if op == "softmax" else normalise), sa
    if op == "cross_entropy":
        t, k = xs[1][0], sa[-1]
        # log(softmax(x)) as x - log(sum(exp(x))).
        logs = rows(a, k, lambda r: [v - mpmath.log(mpmath.fsum(mpmath.exp(w) for w in r)) for v in r])
        return [-mpmath.fsum(p * q for p, q in zip(t, logs))], [1]
    if op == "batch_norm":
        k = product(sa[1:])
        cols = [normalise(a[c::k]) for c in range(k)]
        return [cols[c][r] for r in range(sa[0]) for c in range(k)], sa
    if op == "where":
        return [p if c != 0 else q for c, p, q in zip(a, xs[1][0], xs[2][0])], xs[1][1]
    if op == "reshape":
        return a, n["dims"]
    if op == "transpose":
        return [a[i * sa[1] + j] for j in range(sa[1]) for i in range(sa[0])], sa[::-1]
    if op == "cat":
        axis = int(nums[0])
        inner = product(sa[axis + 1:])
        out = [v for o in range(product(sa[:axis])) for x, s in xs
               for v in x[o * s[axis] * inner:(o + 1) * s[axis] * inner]]
        return out, sa[:axis] + [sum(s[axis] for _, s in xs)] + sa[axis + 1:]
    if op == "gather":
        axis = int(nums[0])
        s = sa[:axis] + [len(n["dims"])] + sa[axis + 1:]
        return [a[at(sa, i[:axis] + (n["dims"][i[axis]],) + i[axis + 1:], 0)] for i in index(s)], s
    if op in ("struct_field", "map_lookup"):
        size = len(a) // int(nums[1])
        return a[int(nums[0]) * size:(int(nums[0]) + 1) * size], [size]
    if op in ("mlp_layer", "mlp_layer_matmul"):
        (w, sw), (b, _) = xs[1], xs[2]
        wt = [w[i * sw[1] + j] for j in range(sw[1]) for i in range(sw[0])]
        z, s = matmul(a, sa, wt, sw[::-1])
        h = each(n["act"], [v + b[i % s[1]] for i, v in enumerate(z)]) if n["act"] != "sin" else [
            mpmath.sin(v + b[i % s[1]]) for i, v in enumerate(z)]
        return matmul(h, s, *xs[3]) if op == "mlp_layer_matmul" else (h, s)
    raise ValueError(op)


class Graph:
    """Evaluates a case, with optional relative noise on every argument of every operation."""

    def __init__(self, case, noise=None):
        self.nodes = [dict(n, nums=[f64(h) for h in n["nums"]]) for n in case["nodes"]]
        self.leaves = [([M(f64(h)) for h in v["bits"]], v["shape"]) for v in case["leaves"]]
        self.noise = noise
        self.factors = {}
        self.kinks = False
        self.base = self.leaves + [None] * len(self.nodes)
        self.run(self.base, range(len(self.nodes)))

    def near(self, x, kink):
        if abs(x - kink) <= M(1e-12) * (1 + abs(kink)):
            self.kinks = True

    def run(self, values, todo):
        for k in todo:
            n = self.nodes[k]
            xs = [values[i] for i in n["args"]]
            if self.noise:
                # Per argument, so that x / x loses its cancellation too.
                # The value and the slope are disturbed separately: x / x stays constant
                # under a factor on x, but its two rounded gradients need not cancel.
                for p, (x, s) in enumerate(xs):
                    if (k, p) not in self.factors:
                        f = lambda: 4 * U * M(self.noise.uniform(-1, 1))
                        self.factors[k, p] = [(v, f(), f()) for v in x]
                    xs[p] = [v + v * a + (v - v0) * b for v, (v0, a, b) in zip(x, self.factors[k, p])], s
            values[len(self.leaves) + k] = forward(n, xs, self.near)

    def jacobian(self, leaf):
        """Rows: elements of the leaf; columns: elements of the output."""
        dirty, todo = {leaf}, []
        for k, n in enumerate(self.nodes):
            if dirty & set(n["args"]):
                dirty.add(len(self.leaves) + k)
                todo.append(k)
        data, shape = self.leaves[leaf]
        if len(self.leaves) + len(self.nodes) - 1 not in dirty:
            return [[M(0)] * len(self.base[-1][0])] * len(data)
        out = []
        for j in range(len(data)):
            ends = []
            for h in (H, -H):
                values = list(self.base)
                values[leaf] = (data[:j] + [data[j] + h] + data[j + 1:], shape)
                self.run(values, todo)
                ends.append(values[-1][0])
            out.append([(p - q) / (2 * H) for p, q in zip(*ends)])
        return out


# ------------------------------------------------------------------ judging


def near_enough(got, exact, tol):
    return math.isfinite(got) and abs(M(got) - exact) <= tol


def judge(job):
    """[(verdict, detail)] and the largest errors over the tolerance, for one case."""
    case, answers = job
    g = Graph(case)
    seed = [M(f64(h)) for h in case["seed"]]
    size = max(len(x) for x, _ in g.base)
    worst = defaultdict(float)
    noisy = [None] * 3
    largest = max(map(abs, seed), default=M(0))
    for t, y in answers.items():
        if y["value"]["shape"] != case["value"]["shape"]:
            return case["kernel"], "shape", f"CJC {case['value']['shape']}, {t} {y['value']['shape']}", {}
    values = [f64(h) for h in case["value"]["bits"]]
    sens = [M(0)] * len(seed)  # |x| * |slope|: how far rounded inputs move each output
    for leaf, v in enumerate(case["leaves"]):
        jac = g.jacobian(leaf)
        for x, row in zip(g.leaves[leaf][0], jac):
            for k, d in enumerate(row):
                sens[k] += abs(x * d)
        if not v["param"]:
            continue
        got = [f64(h) for h in case["grads"][leaf]["bits"]]
        theirs = {t: [f64(h) for h in y["grads"][leaf]["bits"]] for t, y in answers.items()}
        for j, row in enumerate(jac):
            terms = [s * d for s, d in zip(seed, row)]
            exact = mpmath.fsum(terms)
            tol = (32 + size) * U * mpmath.fsum(map(abs, terms)) + M(10) ** -40 + 64 * M(2) ** -1074
            if not near_enough(got[j], exact, tol):
                for i in range(3):
                    if noisy[i] is None:
                        noisy[i] = Graph(case, random.Random(i)), {}
                    h, jacs = noisy[i]
                    if leaf not in jacs:
                        jacs[leaf] = h.jacobian(leaf)
                    tol += 8 * abs(mpmath.fsum(s * d for s, d in zip(seed, jacs[leaf][j])) - exact)
            error = lambda x: float(abs(M(x) - exact) / tol) if math.isfinite(x) else math.inf
            mine = error(got[j])
            other = {t: error(x[j]) for t, x in theirs.items()}
            if mine > 1:
                said = ", ".join(f"{t} {x[j]!r}" for t, x in theirs.items())
                detail = f"leaf {leaf}, element {j}: CJC {got[j]!r}, exact {float(exact)!r}, {said}"
                if math.isnan(got[j]) and any(
                        n["op"] == "pow" and n["nums"][0] == 0 and 0 in g.base[n["args"][0]][0] for n in g.nodes):
                    return case["kernel"], "NaN from pow(x, 0) at 0", detail, worst
                if g.kinks:
                    # The slope jumps here, so the two-sided difference is not the answer.
                    if any(abs(x[j] - got[j]) <= 1e-9 * (1 + abs(got[j])) for x in theirs.values()):
                        continue
                    return case["kernel"], "differs at a kink", detail, worst
                shared = [t for t, e in other.items() if e > 1 and (mine == e or mine <= 16 * e)]
                if math.isfinite(got[j]) and abs(M(got[j]) - exact) <= 64 * U * largest:
                    # Right to the last digit of the incoming gradient, but the result is far
                    # smaller: a difference such as 1 - tanh^2 lost its leading digits.
                    verdict = "accuracy lost in a tail"
                else:
                    verdict = "accuracy lost, as in a teacher" if shared else "CJC wrong"
                return case["kernel"], verdict, detail + f"; {mine:.3g} x the tolerance", worst
            if not g.kinks:
                worst["cjc"] = max(worst["cjc"], mine)
                for t, e in other.items():
                    if e < math.inf:
                        worst[t] = max(worst[t], e)
    if len(g.nodes) == 1:
        for k, (x, (exact)) in enumerate(zip(values, g.base[-1][0])):
            tol = (32 + size) * U * (abs(exact) + sens[k]) + M(10) ** -40
            # ELU, SELU and GELU subtract from 1, so their error is relative to 1.
            if not near_enough(x, exact, tol + 8 * U):
                return case["kernel"], "wrong value", f"element {k}: CJC {x!r}, exact {float(exact)!r}", worst
    return case["kernel"], None, "", worst


def show(case):
    out = [f"n{i} = {'param' if v['param'] else 'input'} {[f64(h) for h in v['bits']]} {v['shape']}"
           for i, v in enumerate(case["leaves"])]
    for k, n in enumerate(case["nodes"]):
        extra = [f64(h) for h in n["nums"]] + ([n["dims"]] if n["dims"] else []) + ([n["act"]] if n["act"] else [])
        out.append(f"n{len(case['leaves']) + k} = {n['op']}({', '.join([f'n{a}' for a in n['args']] + [str(e) for e in extra])})")
    return out + [f"seed {[f64(h) for h in case['seed']]}"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases")
    ap.add_argument("--report")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    lock = json.load(open(LOCK, encoding="utf-8"))
    tmp = tempfile.mkdtemp(prefix="cjc-grad-")
    running = {}
    for t in ("torch", "jax"):
        out, err = open(os.path.join(tmp, t), "w+b"), open(os.path.join(tmp, t + ".err"), "w+b")
        cmd = [sys.executable, os.path.join(HERE, "py", "grad_batch.py"), t, args.cases]
        running[t] = subprocess.Popen(cmd, stdout=out, stderr=err), out, err
    answers, failed = defaultdict(dict), {}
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
                failed.setdefault((t, r["error"][:90]), r["id"])
            else:
                answers[r["id"]][t] = r
    cases = [json.loads(line) for line in open(args.cases, encoding="utf-8")]
    table, found = defaultdict(lambda: defaultdict(float)), {}
    with Pool(args.jobs) as pool:
        for case, (kernel, verdict, detail, worst) in zip(
                cases, pool.imap(judge, [(c, answers[c["id"]]) for c in cases], chunksize=16)):
            row = table[kernel]
            row["n"] += 1
            for t, e in worst.items():
                row[t] = max(row[t], e)
            if verdict:
                size = len(json.dumps(case["leaves"])) + 400 * len(case["nodes"])
                n, old, *_ = found.get((kernel, verdict), (0, math.inf))
                found[kernel, verdict] = (n + 1, size, case, detail) if size < old else (n + 1, *found[kernel, verdict][1:])
    text = [f"{len(cases)} graphs. Error columns: largest error over the tolerance, among the elements that pass "
            "for CJC.", "", "| Operation | Graphs | CJC | PyTorch | JAX |", "|---|---|---|---|---|"]
    for k, r in sorted(table.items()):
        text.append(f"| `{k}` | {int(r['n'])} | {r['cjc']:.2g} | {r['torch']:.2g} | {r['jax']:.2g} |")
    new = 0
    for (kernel, verdict), (n, _, case, detail) in sorted(found.items()):
        known = KNOWN.get((kernel, verdict)) or KNOWN.get(("*", verdict))
        new += not known
        text += ["", f"## {verdict}: `{kernel}`, {n} graphs{f' (known: {known})' if known else ''}", "",
                 f"Seed {case['id']}. {detail}", "", "```", *show(case), "```"]
    for (t, e), i in failed.items():
        text += ["", f"## {t} failed, first on seed {i}", "", e]
    text = "\n".join(text) + "\n"
    if args.report:
        open(args.report, "w", encoding="utf-8", newline="\n").write(text)
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    return 2 if failed else 1 if new else 0


if __name__ == "__main__":
    sys.exit(main())
