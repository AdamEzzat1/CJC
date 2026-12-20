"""Compare `fdr_bh` and `bonferroni` with R's `p.adjust` on random p-values, some of them NaN.

    python oracles/p_adjust.py --cjcl target/release/cjcl --count 20000 --seed 1
"""
import argparse
import math
import os
import random
import re
import subprocess
import sys
import tempfile

from run import RSCRIPT


def numbers(line):
    return [math.nan if v in ("NA", "NaN") else float(v) for v in re.findall(r"[^\s,\[\]]+", line)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cjcl", required=True)
    ap.add_argument("--count", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    cases = []
    for _ in range(args.count):
        share = rng.choice([0, 0.2, 0.2, 0.9])
        # Few distinct values, so that many are tied.
        draw = rng.choice([rng.random, lambda: rng.randrange(6) / 5, lambda: 10 ** rng.uniform(-12, 0)])
        cases.append([math.nan if rng.random() < share else draw() for _ in range(rng.randint(1, 12))])
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "cases.cjcl")
        with open(path, "w", encoding="utf-8") as f:
            f.write("let n = 0.0 / 0.0;\n")
            for c in cases:
                text = "[" + ", ".join("n" if math.isnan(v) else f"{v:.17f}" for v in c) + "]"
                f.write(f"print(fdr_bh({text}));\nprint(bonferroni({text}));\n")
        mine = subprocess.run([args.cjcl, "run", path], capture_output=True, text=True, encoding="utf-8")
        rows = os.path.join(d, "cases.txt")
        with open(rows, "w", encoding="utf-8") as f:
            f.writelines(" ".join("NaN" if math.isnan(v) else f"{v:.17f}" for v in c) + "\n" for c in cases)
        code = ('for (l in readLines(commandArgs(TRUE)[1])) { p <- as.numeric(strsplit(l, " ")[[1]])\n'
                'for (m in c("BH", "bonferroni")) cat(sprintf("%.17g", p.adjust(p, m)), "\\n") }')
        script = os.path.join(d, "p_adjust.R")
        with open(script, "w", encoding="utf-8") as f:
            f.write(code)
        theirs = subprocess.run([RSCRIPT, "--vanilla", script, rows], capture_output=True, text=True)
    a, b = mine.stdout.splitlines(), theirs.stdout.splitlines()
    if not len(a) == len(b) == 2 * len(cases):
        sys.exit(f"{len(a)} and {len(b)} lines for {2 * len(cases)} calls: {mine.stderr[-300:]}{theirs.stderr[-300:]}")
    total = {}
    for i, (x, y) in enumerate(zip(a, b)):
        c = cases[i // 2]
        key = ("fdr_bh", "bonferroni")[i % 2], "with NaN" if any(map(math.isnan, c)) else "without NaN"
        x, y = numbers(x), numbers(y)
        same = len(x) == len(y) and all(
            math.isnan(p) and math.isnan(q) or math.isclose(p, q, rel_tol=1e-12, abs_tol=0) for p, q in zip(x, y))
        n, wrong = total.get(key, (0, 0))
        total[key] = n + 1, wrong + (not same)
    for (name, kind), (n, wrong) in sorted(total.items()):
        print(f"{name}, {kind}: {wrong} of {n} differ from R")
    return 1 if any(w for _, w in total.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
