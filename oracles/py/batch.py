#!/usr/bin/env python3
"""NumPy on a batch of fuzz cases. Usage: batch.py CASES.jsonl > RESULTS.jsonl

First line: versions. Then one line per case: id, and "y" or "error". See
"Fuzz batches" in oracles/README.md. Formulas, not library calls, where NumPy has
no function (gelu, softmax, relu).
"""
import json
import platform
import sys

import numpy as np


def load(v):
    if v["dtype"] == "f64":
        raw = np.array([int(h, 16) for h in v["bits"]], dtype=np.uint64)
        return raw.view(np.float64).reshape(v["shape"])
    kind = {"i64": np.int64, "bool": np.bool_, "str": object}[v["dtype"]]
    xs = [int(x) for x in v["values"]] if kind is np.int64 else v["values"]
    return np.array(xs, dtype=kind).reshape(v["shape"])


def dump(y):
    y = np.asarray(y)
    if y.dtype == np.float64:
        bits = np.ascontiguousarray(y).reshape(-1).view(np.uint64)
        return {"dtype": "f64", "shape": list(y.shape), "bits": ["%016x" % b for b in bits.tolist()]}
    kind = {"i": "i64", "b": "bool"}.get(y.dtype.kind, "str")
    xs = y.reshape(-1).tolist()
    return {"dtype": kind, "shape": list(y.shape), "values": [str(x) for x in xs] if kind == "i64" else xs}


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def axis(f):
    return lambda p, a, _: f(a, axis=p["axis"], keepdims=True)


def put(p, a, b):
    a = a.copy()
    a[tuple(p["at"])] = b
    return a


def integers(*xs):
    return all(x.dtype == np.int64 for x in xs)


def divide(p, a, b):
    # NumPy's `/` on integers gives floats, so it says nothing about CJC's.
    return NotImplemented if integers(a, b) else a / b


OPS = {
    "+": lambda p, a, b: a + b, "-": lambda p, a, b: a - b, "*": lambda p, a, b: a * b, "/": divide,
    "%": lambda p, a, b: np.fmod(a, b), "**": lambda p, a, b: a ** b,
    "<": lambda p, a, b: a < b, "<=": lambda p, a, b: a <= b, ">": lambda p, a, b: a > b,
    ">=": lambda p, a, b: a >= b, "==": lambda p, a, b: a == b, "!=": lambda p, a, b: a != b,
    "neg": lambda p, a: -a, "abs": lambda p, a: np.abs(a), "floor": lambda p, a: np.floor(a),
    "sqrt": lambda p, a: np.sqrt(a), "exp": lambda p, a: np.exp(a), "tanh": lambda p, a: np.tanh(a),
    "float": lambda p, a: a.astype(np.float64), "relu": lambda p, a: np.maximum(a, 0.0),
    "gelu": lambda p, a: gelu(a), "softmax": lambda p, a: softmax(a),
    "sum": lambda p, a: a.sum(), "mean": lambda p, a: a.mean(), "max": lambda p, a: a.max(),
    "min": lambda p, a: a.min(), "var": lambda p, a: a.var(), "std": lambda p, a: a.std(),
    "sum_axis": axis(np.sum), "mean_axis": axis(np.mean), "max_axis": axis(np.max),
    "min_axis": axis(np.min), "matmul": lambda p, a, b: a @ b,
    "transpose": lambda p, a: np.swapaxes(a, -1, -2),
    "reshape": lambda p, a: a.reshape(p["shape"]), "get": lambda p, a: a[tuple(p["at"])], "set": put,
    "slice": lambda p, a: a[tuple(slice(s, s + n) for s, n in zip(p["at"], p["shape"]))],
}


def main():
    print(json.dumps({"python": platform.python_version(), "numpy": np.__version__}))
    np.seterr(all="ignore")
    for line in open(sys.argv[1], encoding="utf-8"):
        case = json.loads(line)
        if case["op"] not in OPS:
            continue
        # Reshape and slice need the result's shape, which CJC's type fixes.
        p = dict(case["params"], shape=case["cjc"]["shape"])
        try:
            y = OPS[case["op"]](p, *[load(v) for v in case["inputs"].values()])
            if y is NotImplemented:
                continue
            out = {"id": case["id"], "y": dump(y)}
        except Exception as e:  # report, never crash the batch
            out = {"id": case["id"], "error": f"{type(e).__name__}: {e}"}
        print(json.dumps(out))


main()
