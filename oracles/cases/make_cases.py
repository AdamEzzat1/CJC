#!/usr/bin/env python3
"""Regenerate the v1 oracle cases (oracles/cases/*.json) deterministically.

Random inputs come from SplitMix64 with fixed seeds (same generator as cjc-repro), so the
files are reproducible byte for byte: `python make_cases.py && git diff --exit-code`.
"""
import json
import os
import struct

HERE = os.path.dirname(os.path.abspath(__file__))
M64 = (1 << 64) - 1


def splitmix64(seed):
    s = seed & M64
    while True:
        s = (s + 0x9E3779B97F4A7C15) & M64
        z = s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
        yield z ^ (z >> 31)


def uniform(seed, n, lo, hi):
    g = splitmix64(seed)
    return [lo + (hi - lo) * ((next(g) >> 11) * 2.0 ** -53) for _ in range(n)]


def hx(x):
    return "%016x" % struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def f64(xs, shape=None):
    return {"dtype": "f64", "shape": shape if shape is not None else [len(xs)], "bits": [hx(x) for x in xs]}


FLOAT_TEACHERS = ["julia", "numpy", "torch", "jax"]
SUM_WHY = ("CJC claims an exact, order-invariant sum (ADR-0049), i.e. the correctly rounded "
           "value: |err| <= 0.5 ulp of the exact sum. Teachers using pairwise or naive "
           "summation are only bound by Higham gamma_(n-1) * sum|x_i|, so they may exceed it.")
ELEM_WHY = ("dmath claims <= 1 ulp for exp/log1p/expm1/sin (2 for tanh) per "
            "docs/julia_comparison/ACCURACY_HARNESS_PLAN.md section 5; teachers' libm is "
            "typically <= 1 ulp. Reported, not gated.")

CASES = [
    dict(id="sum-cancel-001", area="numerics.reduction", op="sum",
         inputs={"x": f64([1e16, 1.0, -1e16, 1.0])},
         teachers=FLOAT_TEACHERS + ["r"],
         tolerance={"metric": "ulp", "max": 0.5, "why": SUM_WHY},
         notes="Catastrophic cancellation; exact sum is 2.0. Program Phase 1 step 1."),
    dict(id="sum-scholium-job0004", area="numerics.reduction", op="sum",
         inputs={"x": f64([1.0, 1.0 + 2.0 ** -52, 1.0 + 2.0 ** -52])},
         teachers=FLOAT_TEACHERS + ["r"],
         tolerance={"metric": "ulp", "max": 0.5, "why": SUM_WHY},
         notes="Scholium job 0004 counterexample; exact sum 3 + 2^-51 = 3.0000000000000004."),
    dict(id="sum-uniform-1000", area="numerics.reduction", op="sum",
         inputs={"x": f64(uniform(0x5EED0001, 1000, -1.0, 1.0))},
         teachers=FLOAT_TEACHERS + ["r"],
         tolerance={"metric": "ulp", "max": 0.5, "why": SUM_WHY},
         notes="1000 SplitMix64 uniforms in [-1, 1), seed 0x5EED0001."),
    dict(id="dot-illcond-001", area="numerics.reduction", op="dot",
         inputs={"a": f64([1e8, 1.0, -1e8, 1e-8]), "b": f64([1e8, 1.0, 1e8, 1e8])},
         teachers=FLOAT_TEACHERS,
         tolerance={"metric": "higham",
                    "why": "Scored as |err| / (gamma_n sum|a_i b_i|) (Higham 3.5). Exact value 2.0; products 1e16 are exact in f64, so an exact accumulator gives 0 ulp. Naive bound gamma_n sum|a_i b_i| ~ 1e16 * eps."},
         notes="Ill-conditioned dot product (condition number ~1e16)."),
    dict(id="matmul-8x40x16", area="numerics.linalg", op="matmul",
         inputs={"a": f64(uniform(0x5EED0002, 8 * 40, -1.0, 1.0), [8, 40]),
                 "b": f64(uniform(0x5EED0003, 40 * 16, -1.0, 1.0), [40, 16])},
         teachers=FLOAT_TEACHERS,
         tolerance={"metric": "higham",
                    "why": "Scored per entry as |err| / (gamma_K sum_p |a_ip b_pj|) (Higham 3.5); ulps reported alongside. CJC's small-matmul path (all dims < 64) uses Kahan per entry (tensor.rs:961-975; the comment at :956 saying 'binned' is stale): error <= 2u|c| + O(k u^2) sum|a b|, i.e. about 1 ulp when the entry is not cancellation-dominated. Teachers are bound by gamma_K |A||B| entrywise (Higham 3.5). Reported, not gated."},
         notes="Below CJC's 64 tiling threshold (Scholium job 0005 batch invariance lives above it)."),
    dict(id="exp-edge", area="numerics.elementary", op="exp",
         inputs={"x": f64([0.0, 1e-300, 0.5, 1.0, 20.0, 700.0, 709.7, -708.0, -745.0])},
         teachers=FLOAT_TEACHERS, tolerance={"metric": "ulp", "max": 1.0, "why": ELEM_WHY}),
    dict(id="log1p-edge", area="numerics.elementary", op="log1p",
         inputs={"x": f64([1e-300, 1e-17, 1e-8, 0.5, -0.5, -0.9999999999, 1e300])},
         teachers=FLOAT_TEACHERS, tolerance={"metric": "ulp", "max": 1.0, "why": ELEM_WHY}),
    dict(id="expm1-edge", area="numerics.elementary", op="expm1",
         inputs={"x": f64([1e-300, 1e-17, 1e-8, 0.5, -0.5, -40.0, 700.0])},
         teachers=FLOAT_TEACHERS, tolerance={"metric": "ulp", "max": 1.0, "why": ELEM_WHY}),
    dict(id="sin-argreduction", area="numerics.elementary", op="sin",
         inputs={"x": f64([1e-8, 1.0, 3.141592653589793, 1e5, 1e15, 1e22])},
         teachers=FLOAT_TEACHERS, tolerance={"metric": "ulp", "max": 1.0, "why": ELEM_WHY},
         notes="Large arguments need Payne-Hanek-class argument reduction; 1e22 is the classic test."),
    dict(id="tanh-edge", area="numerics.elementary", op="tanh",
         inputs={"x": f64([1e-300, 1e-8, 0.5, -1.0, 5.0, 19.0, -20.0])},
         teachers=FLOAT_TEACHERS, tolerance={"metric": "ulp", "max": 2.0, "why": ELEM_WHY}),
    dict(id="sigmoid-grad-tail", area="autodiff", op="sigmoid_grad",
         inputs={"x": f64([-40.0, -20.0, 0.0, 1.0, 20.0, 40.0])},
         teachers=["julia", "torch", "jax"],
         tolerance={"metric": "ulp", "max": 4.0,
                    "why": "sigma'(x) = sigma(x) sigma(-x) evaluated from x is well conditioned (|x sigma''/sigma'| <= |x|); a few ulps is achievable. s(1-s) from the output cancels for x >~ 18 (Scholium job 0001)."},
         notes="Scholium job 0001 (open): CJC expected to be BEHIND at x = 20, 40."),
    dict(id="tanh-grad-tail", area="autodiff", op="tanh_grad",
         inputs={"x": f64([-20.0, -1.0, 0.0, 1.0, 20.0])},
         teachers=["julia", "torch", "jax"],
         tolerance={"metric": "ulp", "max": 4.0,
                    "why": "sech^2(x) from x is well conditioned; 1 - t^2 from the output cancels for |x| >~ 19 (Scholium job 0001)."},
         notes="Scholium job 0001 (open)."),
    dict(id="broadcast-3x1-1x4", area="broadcasting", op="add_broadcast",
         inputs={"a": f64([1.0, 2.0, 3.0], [3, 1]), "b": f64([10.0, 20.0, 30.0, 40.0], [1, 4])},
         teachers=["julia", "numpy", "torch", "jax"], spec_teacher="numpy",
         tolerance={"metric": "exact-vs-spec",
                    "why": "Each output is one correctly rounded IEEE add, so any correct broadcast gives identical bits; NumPy is the spec for the shape."},
         notes="NumPy broadcasting (trailing-dimension alignment) -> shape [3, 4]."),
    dict(id="broadcast-rank-1-1x3", area="broadcasting", op="add_broadcast",
         inputs={"a": f64([1.0, 2.0, 3.0], [3]), "b": f64([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], [2, 3])},
         teachers=["julia", "numpy", "torch", "jax"], spec_teacher="numpy",
         tolerance={"metric": "exact-vs-spec", "why": "As above: rank promotion by prepending 1s."},
         notes="Rank promotion: [3] + [2,3] -> [2,3]."),
    dict(id="broadcast-incompatible", area="broadcasting", op="add_broadcast",
         inputs={"a": f64([1.0, 2.0, 3.0], [3]), "b": f64([1.0, 2.0, 3.0, 4.0], [4])},
         teachers=["julia", "numpy", "torch", "jax"], spec_teacher="numpy",
         tolerance={"metric": "exact-vs-spec",
                    "why": "NumPy raises; the correct CJC behaviour is an error (R would silently recycle, which CJC must not copy)."},
         notes="Expected: error in every teacher and in CJC."),
    dict(id="mean-skipna-001", area="data.na", op="mean_skipna",
         inputs={"x": {"dtype": "f64", "shape": [4], "values": [1.0, None, 3.0, 8.0]}},
         teachers=["r", "numpy", "julia"],
         tolerance={"metric": "ulp", "max": 0.5, "why": "Exact mean is 4.0; any sane algorithm is exact here."},
         notes="NA handling: R mean(na.rm=TRUE), NumPy nanmean. CJC TidyView NA path not wired into the oracle yet."),
    dict(id="str-len-unicode", area="strings.unicode", op="str_len",
         inputs={"s": {"dtype": "str", "shape": [6],
                       "values": ["abc", "é", "é", "\U0001F44D", "日本", ""]}},
         teachers=["r", "numpy", "julia"], spec_teacher="r",
         tolerance={"metric": "exact-vs-spec",
                    "why": "Integer result; R/stringr counts code points. Which unit CJC's len() counts (bytes, code points, graphemes) must be a decided spec item."},
         notes="precomposed e-acute, e + combining acute, thumbs-up (4 UTF-8 bytes), two CJK chars, empty."),
]


def main():
    for c in CASES:
        c = {"schema": "cjc-oracle-case/1", **c, "reference": c.get("reference", "mpmath"),
             "params": {}, "outputs": ["y"]}
        c.setdefault("notes", "")
        with open(os.path.join(HERE, c["id"] + ".json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump(c, f, indent=1, ensure_ascii=False)
            f.write("\n")
    print(f"wrote {len(CASES)} cases")


if __name__ == "__main__":
    main()
