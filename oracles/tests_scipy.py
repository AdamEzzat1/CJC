"""Compare tests and effect sizes with SciPy on random groups.

    python oracles/tests_scipy.py --cjcl target/release/cjcl --count 2000 --seed 1

An absolute error of 1e-10 is accepted. Small p-values are judged by `small_p.py`.
"""
import argparse
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import warnings

import numpy as np
import scipy
from scipy import stats as st


def pooled(a, b):
    return math.sqrt(((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / (len(a) + len(b) - 2))


def eta(*groups):
    everything = np.concatenate(groups)
    between = sum(len(g) * (np.mean(g) - everything.mean()) ** 2 for g in groups)
    return between / ((everything - everything.mean()) ** 2).sum()


def normal_distance(a):
    return st.kstest((np.array(a) - np.mean(a)) / np.std(a, ddof=1), "norm").statistic


def f_test(a, b):
    f = np.var(a, ddof=1) / np.var(b, ddof=1)
    one = st.f.sf(f, len(a) - 1, len(b) - 1)
    return f, 2 * min(one, 1 - one)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cjcl", required=True)
    ap.add_argument("--count", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    rng = random.Random(args.seed)
    calls = []
    for _ in range(args.count):
        sizes = [rng.randint(8, 25) for _ in range(rng.randint(2, 4))]
        groups = [[rng.gauss(rng.choice([0, 1]), rng.choice([1, 1, 3])) for _ in range(n)] for n in sizes]
        a, b = groups[:2]
        c = [rng.gauss(v, 1) for v in a]
        table = [float(rng.randint(1, 20)) for _ in range(12)]
        text = lambda *gs: ", ".join("[" + ", ".join(map(repr, g)) + "]" for g in gs)
        pair = lambda r: (r.statistic, r.pvalue)
        for name, call, fields, want in [
            ("bartlett_test", text(*groups), ("statistic", "p_value"), pair(st.bartlett(*groups))),
            ("levene_test", text(*groups), ("statistic", "p_value"), pair(st.levene(*groups))),
            ("anova_oneway", text(*groups), ("f_statistic", "p_value"), pair(st.f_oneway(*groups))),
            ("t_test", text(a) + ", 0.5", ("t_statistic", "p_value"), pair(st.ttest_1samp(a, 0.5))),
            ("t_test_two_sample", text(a, b), ("t_statistic", "p_value"), pair(st.ttest_ind(a, b, equal_var=False))),
            ("t_test_paired", text(a, c), ("t_statistic", "p_value"), pair(st.ttest_rel(a, c))),
            ("f_test", text(a, b), ("f_statistic", "p_value"), f_test(a, b)),
            ("f_test", text(a[:3], b), ("f_statistic", "p_value"), f_test(a[:3], b)),
            ("jarque_bera", text(a), ("statistic", "p_value"), pair(st.jarque_bera(a))),
            ("ks_test", text(a), ("statistic",), (normal_distance(a),)),
            ("chi_squared_test", text(table[:6], [sum(table[:6]) / 6] * 6), ("chi2", "p_value"), pair(st.chisquare(table[:6]))),
            ("cramers_v", text(table) + ", 3, 4", (), (st.contingency.association(np.reshape(table, (3, 4)).astype(int)),)),
            ("cohens_d", text(a, b), (), ((np.mean(a) - np.mean(b)) / pooled(a, b),)),
            ("eta_squared", text(*groups), (), (eta(*groups),)),
        ]:
            calls.append((name, f"{name}({call})", fields, want))
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "cases.cjcl")
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(f"print({call});\n" for _, call, _, _ in calls)
        out = subprocess.run([args.cjcl, "run", path], capture_output=True, text=True, encoding="utf-8")
    lines = out.stdout.splitlines()
    if len(lines) != len(calls):
        sys.exit(f"{len(lines)} lines for {len(calls)} calls: {out.stderr[-300:]}")
    total, wrong, example = {}, {}, {}
    for line, (name, call, fields, want) in zip(lines, calls):
        got = [float(re.search(rf"\b{f}: ([^,\s}}]+)", line).group(1)) for f in fields] or [float(line)]
        total[name] = total.get(name, 0) + 1
        for field, g, w in zip(fields or ("value",), got, want):
            if not abs(g - w) <= 1e-10 * max(1, abs(w)):
                wrong[name, field] = wrong.get((name, field), 0) + 1
                example.setdefault((name, field), f"CJC {g}, SciPy {w}: {call[:150]}")
    print(f"SciPy {scipy.__version__}, seed {args.seed}")
    for name, n in total.items():
        bad = ", ".join(f"{field} {k}" for (of, field), k in wrong.items() if of == name)
        print(f"  {name}: {n} calls, " + (f"wrong: {bad}" if bad else "all agree"))
    for text in example.values():
        print("    " + text)
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
