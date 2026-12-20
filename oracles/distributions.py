"""Compare densities, cdfs and quantiles with SciPy: at the edges, for usual values and for large parameters.

    python oracles/distributions.py --cjcl target/release/cjcl

An answer agrees if it is NaN or infinite exactly where SciPy's is, and its error is below 1e-9 (relative for quantiles).
"""
import argparse
import math
import os
import random
import subprocess
import sys
import tempfile
import warnings

import scipy
from scipy import stats as st

INF, NAN = math.inf, math.nan
# name, SciPy's function, the kinds of its arguments
FUNCTIONS = [
    ("normal_cdf", st.norm.cdf, "x"),
    ("normal_pdf", st.norm.pdf, "x"),
    ("t_cdf", st.t.cdf, "xd"),
    ("chi2_cdf", st.chi2.cdf, "xd"),
    ("f_cdf", st.f.cdf, "xdd"),
    ("beta_cdf", st.beta.cdf, "xss"),
    ("beta_pdf", st.beta.pdf, "xss"),
    ("gamma_cdf", lambda x, k, s: st.gamma.cdf(x, k, scale=s), "xss"),
    ("gamma_pdf", lambda x, k, s: st.gamma.pdf(x, k, scale=s), "xss"),
    ("exp_cdf", lambda x, r: st.expon.cdf(x, scale=1 / r), "xs"),
    ("exp_pdf", lambda x, r: st.expon.pdf(x, scale=1 / r), "xs"),
    ("weibull_cdf", lambda x, k, s: st.weibull_min.cdf(x, k, scale=s), "xss"),
    ("weibull_pdf", lambda x, k, s: st.weibull_min.pdf(x, k, scale=s), "xss"),
    ("binomial_pmf", st.binom.pmf, "knp"),
    ("binomial_cdf", st.binom.cdf, "knp"),
    ("poisson_pmf", st.poisson.pmf, "kr"),
    ("poisson_cdf", st.poisson.cdf, "kr"),
    ("normal_ppf", st.norm.ppf, "q"),
    ("t_ppf", st.t.ppf, "qd"),
    ("chi2_ppf", st.chi2.ppf, "qd"),
    ("f_ppf", st.f.ppf, "qdd"),
]
VALUES = {
    "edge": {"x": [-INF, -1e300, -1.0, 0.0, 1.0, 1e300, INF, NAN], "d": [1.0, 2.0, 5.0], "s": [0.5, 1.0, 3.0],
             "k": [0, 3, 10, 12], "n": [10], "p": [0.0, 1.0, NAN], "r": [0.0, NAN, 2.0], "q": [NAN]},
    "usual": {"x": lambda r: r.gauss(0, 2) if r.random() < 0.3 else r.expovariate(0.5), "d": lambda r: float(r.randint(1, 60)),
              "s": lambda r: r.uniform(0.3, 8), "k": lambda r: r.randint(0, 25), "n": lambda r: r.randint(1, 40),
              "p": lambda r: r.random(), "r": lambda r: r.uniform(0.1, 30), "q": lambda r: r.uniform(0.001, 0.999)},
    "far quantile": {"q": lambda r: r.choice([1e-12, 1e-6, 1e-4, 1 - 1e-4, 1 - 1e-6]), "d": lambda r: float(r.randint(1, 6))},
    "large": {"d": lambda r: float(r.choice([500, 5000, 100000, 1000000])), "n": lambda r: 2000,
              "s": lambda r: r.choice([300.0, 5000.0, 200000.0]), "q": lambda r: r.uniform(0.01, 0.99), "r": lambda r: r.uniform(300, 2000)},
}


def cases(kind, rng, count):
    """Yield (name, arguments, answer)."""
    for name, scipy_function, kinds in FUNCTIONS:
        values = VALUES[kind]
        if kind == "edge":
            rows = [()]
            for k in kinds:
                rows = [row + (v,) for row in rows for v in values[k]]
        elif kind == "far quantile":
            rows = [tuple(values[k](rng) for k in kinds) for _ in range(count)] if kinds[0] == "q" and len(kinds) > 1 else []
        elif kind == "usual":
            rows = [tuple(values[k](rng) for k in kinds) for _ in range(count)]
        elif name in ("t_cdf", "chi2_cdf", "f_cdf", "gamma_cdf", "beta_cdf"):
            # Near the middle of the distribution, where the work is.
            law = {"t_cdf": st.t, "chi2_cdf": st.chi2, "f_cdf": st.f, "gamma_cdf": st.gamma, "beta_cdf": st.beta}[name]
            rows = []
            for _ in range(count // 10):
                shapes = [values[k](rng) for k in kinds[1:]]
                if name == "gamma_cdf":
                    shapes[1] = 1.0
                rows.append((float(law.ppf(rng.uniform(0.01, 0.99), *(shapes[:1] if name == "gamma_cdf" else shapes))), *shapes))
        elif kinds[0] == "q" and len(kinds) > 1:
            rows = [tuple(values[k](rng) for k in kinds) for _ in range(count // 10)]
        else:
            rows = []
        for row in rows:
            want = float(scipy_function(*row))
            if math.isnan(want) and not any(map(math.isnan, row)):
                # SciPy has no answer at some infinite or huge values, where the limit is known.
                want = float(name.endswith("cdf") and row[0] > 0)
            yield name, row, want


def text(v):
    if isinstance(v, int):
        return str(v)
    return "nan" if math.isnan(v) else "inf" if v == INF else "(0.0 - inf)" if v == -INF else f"({v:.400f})".rstrip("0)") + "0)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cjcl", required=True)
    ap.add_argument("--count", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    warnings.simplefilter("ignore")
    failed = False
    print(f"SciPy {scipy.__version__}, seed {args.seed}")
    for kind in VALUES:
        rows = list(cases(kind, random.Random(args.seed), args.count))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "cases.cjcl")
            with open(path, "w", encoding="utf-8") as f:
                f.write("let inf = 1.0 / 0.0;\nlet nan = 0.0 / 0.0;\n")
                f.writelines(f"print({name}({', '.join(map(text, row))}));\n" for name, row, _ in rows)
            out = subprocess.run([args.cjcl, "run", path], capture_output=True, text=True, encoding="utf-8")
        lines = out.stdout.splitlines()
        if len(lines) != len(rows):
            sys.exit(f"{kind}: {len(lines)} lines for {len(rows)} calls, stopped at {rows[len(lines)][:2]}: {out.stderr[-300:]}")
        total, wrong, worst = {}, {}, {}
        for line, (name, row, want) in zip(lines, rows):
            got = float(line)
            scale = max(abs(want), 1e-300) if name.endswith("ppf") else max(1, abs(want))
            error = 0 if got == want or math.isnan(got) and math.isnan(want) else abs(got - want) / scale
            total[name] = total.get(name, 0) + 1
            if not error <= 1e-9:
                wrong[name] = wrong.get(name, 0) + 1
                if name not in worst or not error <= worst[name][0]:
                    worst[name] = error, f"{name}{row} = {got}, SciPy {want}"
        failed |= bool(wrong)
        print(f"{kind}: {sum(wrong.values())} of {len(rows)} calls differ")
        for name in total:
            if name in wrong:
                print(f"  {name}: {wrong[name]} of {total[name]}, for example {worst[name][1]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
