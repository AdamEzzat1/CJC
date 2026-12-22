#!/usr/bin/env python3
"""Judge CJC's Hessian-vector products: against JAX, PyTorch and a high-precision reference.

  cjc-difffuzz grad --count 2000 --out graphs.jsonl
  python oracles/hvp.py graphs.jsonl [--report FILE]

Each case carries, per parameter, a direction v and CJC's H v for the loss
sum(output * seed) (journal 0048). The reference contains no derivative formula:
the gradient of `grad.py` (central differences with step 1e-25), here at 120
digits, is differenced again along v with step 1e-20.

The tolerance is condition-aware, as in `grad.py`: (32 + size) ulp of the
reference, plus 8 times how far the reference moves when every operation's
arguments are disturbed by 4 ulp (three disturbances). A graph that comes within
1e-12 of a kink (relu, abs, clamp, elu, selu) is judged only against the
teachers, since the reference is not the one-sided derivative there.

JAX takes H v forward-over-reverse, as CJC does; PyTorch reverse-over-reverse.

Exit code: 0 nothing new, 1 a finding that is not in KNOWN, 2 a broken teacher.
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from collections import defaultdict
from multiprocessing import Pool

import mpmath

from grad import HERE, M, U, Graph, f64, show
from run import LOCK, PINNED_KEYS

# grad.py's 80 digits, differenced twice, leave about 1e-35 of noise; 120 leave
# about 1e-75.
mpmath.mp.dps = 120
T = M(10) ** -20

# Accepted differences: (kernel, verdict) -> where it is recorded.
KNOWN = {
    # Second-order rounding that the disturbances above do not model; CJC's
    # error is within a few times the better teacher's, or below it.
    ("*", "accuracy lost, as in a teacher"): "journal 0048",
}


def gradient(g, leaf, seed, shift):
    """The 80-digit gradient of sum(output * seed) for `leaf`, with `shift` added to it."""
    data, shape = g.leaves[leaf]
    saved_leaf, saved_base = g.leaves[leaf], g.base
    g.leaves[leaf] = ([x + d for x, d in zip(data, shift)], shape)
    values = list(g.leaves) + [None] * len(g.nodes)
    g.run(values, range(len(g.nodes)))
    g.base = values
    jac = g.jacobian(leaf)
    g.leaves[leaf], g.base = saved_leaf, saved_base
    return [mpmath.fsum(s * d for s, d in zip(seed, row)) for row in jac]


def reference(g, leaf, seed, v):
    up = gradient(g, leaf, seed, [T * x for x in v])
    down = gradient(g, leaf, seed, [-T * x for x in v])
    return [(p - q) / (2 * T) for p, q in zip(up, down)]


def judge(job):
    """(kernel, verdict, detail, worst errors over the tolerance) for one case."""
    case, answers = job
    g = Graph(case)
    seed = [M(f64(h)) for h in case["seed"]]
    size = max(len(x) for x, _ in g.base)
    worst = defaultdict(float)
    for leaf, (v, d) in enumerate(zip(case["leaves"], case["dirs"])):
        mine_all = case["hvps"][leaf]
        if not v["param"] or mine_all is None:
            continue
        theirs = {t: y["hvps"][leaf] for t, y in answers.items() if y.get("hvps") and y["hvps"][leaf]}
        direction = [M(f64(h)) for h in d]
        exact = reference(g, leaf, seed, direction)
        got = [f64(h) for h in mine_all["bits"]]
        other = {t: [f64(h) for h in y["bits"]] for t, y in theirs.items()}
        tol = [(32 + size) * U * abs(e) + M(10) ** -40 + 64 * M(2) ** -1074 for e in exact]
        noisy = None
        for j, e in enumerate(exact):
            ok = math.isfinite(got[j]) and abs(M(got[j]) - e) <= tol[j]
            if not ok and noisy is None:
                noisy = [reference(Graph(case, random.Random(i)), leaf, seed, direction) for i in range(3)]
                for k in range(len(exact)):
                    tol[k] += 8 * max(abs(n[k] - exact[k]) for n in noisy)
            error = lambda x: float(abs(M(x) - e) / tol[j]) if math.isfinite(x) else math.inf
            mine = error(got[j])
            errs = {t: error(x[j]) for t, x in other.items()}
            if mine > 1:
                said = ", ".join(f"{t} {x[j]!r}" for t, x in other.items())
                detail = f"leaf {leaf}, element {j}: CJC {got[j]!r}, exact {float(e)!r}, {said}"
                if g.kinks:
                    if any(abs(x[j] - got[j]) <= 1e-9 * (1 + abs(got[j])) for x in other.values()):
                        continue
                    return case["kernel"], "differs at a kink", detail, worst
                shared = [t for t, x in errs.items() if x > 1 and mine <= 16 * x]
                verdict = "accuracy lost, as in a teacher" if shared else "CJC wrong"
                return case["kernel"], verdict, detail + f"; {mine:.3g} x the tolerance", worst
            if not g.kinks:
                worst["cjc"] = max(worst["cjc"], mine)
                for t, x in errs.items():
                    if x < math.inf:
                        worst[t] = max(worst[t], x)
    return case["kernel"], None, "", worst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases")
    ap.add_argument("--report")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    lock = json.load(open(LOCK, encoding="utf-8"))
    tmp = tempfile.mkdtemp(prefix="cjc-hvp-")
    running = {}
    for t in ("torch", "jax"):
        out, err = open(os.path.join(tmp, t), "w+b"), open(os.path.join(tmp, t + ".err"), "w+b")
        cmd = [sys.executable, os.path.join(HERE, "py", "grad_batch.py"), t, args.cases, "--hvp"]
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
    cases = [c for c in cases if any(h is not None for h in c.get("hvps", []))]
    table, found = defaultdict(lambda: defaultdict(float)), {}
    with Pool(args.jobs) as pool:
        for case, (kernel, verdict, detail, worst) in zip(
                cases, pool.imap(judge, [(c, answers[c["id"]]) for c in cases], chunksize=8)):
            row = table[kernel]
            row["n"] += 1
            for t, e in worst.items():
                row[t] = max(row[t], e)
            if verdict:
                size = len(json.dumps(case["leaves"])) + 400 * len(case["nodes"])
                n, old, *_ = found.get((kernel, verdict), (0, math.inf))
                found[kernel, verdict] = (n + 1, size, case, detail) if size < old else (n + 1, *found[kernel, verdict][1:])
    text = [f"{len(cases)} graphs with a Hessian-vector product. Error columns: largest error over the tolerance, "
            "among the elements that pass for CJC.", "", "| Operation | Graphs | CJC | PyTorch | JAX |",
            "|---|---|---|---|---|"]
    for k, r in sorted(table.items()):
        text.append(f"| `{k}` | {int(r['n'])} | {r['cjc']:.2g} | {r['torch']:.2g} | {r['jax']:.2g} |")
    new = 0
    for (kernel, verdict), (n, _, case, detail) in sorted(found.items()):
        known = KNOWN.get((kernel, verdict)) or KNOWN.get(("*", verdict))
        new += not known
        text += ["", f"## {verdict}: `{kernel}`, {n} graphs{f' (known: {known})' if known else ''}", "",
                 f"Seed {case['id']}. {detail}", "", "```", *show(case),
                 *[f"dir {i} {[f64(h) for h in d]}" for i, d in enumerate(case["dirs"]) if d], "```"]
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
