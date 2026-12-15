#!/usr/bin/env python3
"""Python teacher oracles: numpy, torch, jax, and the mpmath reference.

Usage: oracle.py TEACHER CASE.json      (TEACHER in numpy | torch | jax | mpmath)
Prints one cjc-oracle-result/1 JSON object on stdout. See oracles/README.md.

Teachers run at their default settings on purpose: the oracle measures what a user of that
teacher gets. Where a default is a known determinism weakness (e.g. pairwise summation whose
blocking depends on memory layout), it is recorded, never copied.
"""
import json
import struct
import sys
import platform


def f64_from_hex(h):
    return struct.unpack("<d", struct.pack("<Q", int(h, 16)))[0]


def hex_from_f64(x):
    return "%016x" % struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def decode(inp):
    """f64 inputs carry exact "bits"; inputs with missing values (NA) carry "values" with null."""
    if inp["dtype"] == "f64" and "bits" in inp:
        return [f64_from_hex(h) for h in inp["bits"]], inp["shape"]
    return inp["values"], inp["shape"]


def f64_out(vals, shape, lo=None):
    out = {"dtype": "f64", "shape": shape, "bits": [hex_from_f64(v) for v in vals]}
    if lo is not None:
        out["lo_bits"] = [hex_from_f64(v) for v in lo]
    return out


def result(case, teacher, versions, status="ok", message="", outputs=None):
    return {
        "schema": "cjc-oracle-result/1",
        "case": case["id"],
        "teacher": teacher,
        "versions": versions,
        "status": status,
        "message": message,
        "outputs": outputs or {},
    }


ELEMENTWISE = {"exp", "log1p", "expm1", "sin", "tanh", "sigmoid", "sigmoid_grad", "tanh_grad"}


# ---------------------------------------------------------------- numpy

def run_numpy(case):
    import numpy as np
    v = {"python": platform.python_version(), "numpy": np.__version__}
    op = case["op"]
    ins = {k: decode(x) for k, x in case["inputs"].items()}
    arr = lambda k: np.array(ins[k][0], dtype=np.float64).reshape(ins[k][1])
    if op == "sum":
        y = np.sum(arr("x"))
        return result(case, "numpy", v, outputs={"y": f64_out([y], [])})
    if op == "dot":
        y = np.dot(arr("a"), arr("b"))
        return result(case, "numpy", v, outputs={"y": f64_out([y], [])})
    if op == "matmul":
        y = arr("a") @ arr("b")
        return result(case, "numpy", v, outputs={"y": f64_out(y.ravel(), list(y.shape))})
    if op == "add_broadcast":
        try:
            y = arr("a") + arr("b")
        except ValueError as e:
            return result(case, "numpy", v, status="error", message=str(e))
        return result(case, "numpy", v, outputs={"y": f64_out(y.ravel(), list(y.shape))})
    if op in ("exp", "log1p", "expm1", "sin", "tanh"):
        y = getattr(np, op)(arr("x"))
        return result(case, "numpy", v, outputs={"y": f64_out(y.ravel(), list(y.shape))})
    if op == "mean_skipna":
        x = np.array([np.nan if e is None else e for e in ins["x"][0]], dtype=np.float64)
        y = np.nanmean(x)
        return result(case, "numpy", v, outputs={"y": f64_out([y], [])})
    if op == "str_len":
        s = np.array(ins["s"][0], dtype=np.str_)
        y = np.char.str_len(s)
        return result(case, "numpy", v, outputs={"y": {"dtype": "i64", "shape": list(y.shape), "values": [int(t) for t in y]}})
    return result(case, "numpy", v, status="unsupported", message=f"op {op}")


# ---------------------------------------------------------------- torch

def run_torch(case):
    import torch
    torch.set_default_dtype(torch.float64)
    v = {"python": platform.python_version(), "torch": torch.__version__,
         "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}
    op = case["op"]
    ins = {k: decode(x) for k, x in case["inputs"].items()}
    ten = lambda k, rg=False: torch.tensor(ins[k][0], dtype=torch.float64, requires_grad=rg).reshape(ins[k][1])
    if op == "sum":
        return result(case, "torch", v, outputs={"y": f64_out([ten("x").sum().item()], [])})
    if op == "dot":
        return result(case, "torch", v, outputs={"y": f64_out([torch.dot(ten("a"), ten("b")).item()], [])})
    if op == "matmul":
        y = ten("a") @ ten("b")
        return result(case, "torch", v, outputs={"y": f64_out(y.flatten().tolist(), list(y.shape))})
    if op == "add_broadcast":
        try:
            y = ten("a") + ten("b")
        except RuntimeError as e:
            return result(case, "torch", v, status="error", message=str(e))
        return result(case, "torch", v, outputs={"y": f64_out(y.flatten().tolist(), list(y.shape))})
    if op in ("exp", "log1p", "expm1", "sin", "tanh", "sigmoid"):
        y = getattr(torch, op)(ten("x"))
        return result(case, "torch", v, outputs={"y": f64_out(y.flatten().tolist(), list(y.shape))})
    if op in ("sigmoid_grad", "tanh_grad"):
        x = ten("x", rg=True)
        f = torch.sigmoid if op == "sigmoid_grad" else torch.tanh
        (g,) = torch.autograd.grad(f(x).sum(), x)
        return result(case, "torch", v, outputs={"y": f64_out(g.flatten().tolist(), list(g.shape))})
    return result(case, "torch", v, status="unsupported", message=f"op {op}")


# ---------------------------------------------------------------- jax

def run_jax(case):
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    v = {"python": platform.python_version(), "jax": jax.__version__,
         "backend": jax.default_backend()}
    op = case["op"]
    ins = {k: decode(x) for k, x in case["inputs"].items()}
    arr = lambda k: jnp.array(ins[k][0], dtype=jnp.float64).reshape(ins[k][1])
    tolist = lambda y: [float(t) for t in jnp.ravel(y).tolist()]
    if op == "sum":
        return result(case, "jax", v, outputs={"y": f64_out([float(jnp.sum(arr("x")))], [])})
    if op == "dot":
        return result(case, "jax", v, outputs={"y": f64_out([float(jnp.dot(arr("a"), arr("b")))], [])})
    if op == "matmul":
        y = arr("a") @ arr("b")
        return result(case, "jax", v, outputs={"y": f64_out(tolist(y), list(y.shape))})
    if op == "add_broadcast":
        try:
            y = arr("a") + arr("b")
        except (ValueError, TypeError) as e:
            return result(case, "jax", v, status="error", message=str(e))
        return result(case, "jax", v, outputs={"y": f64_out(tolist(y), list(y.shape))})
    if op in ("exp", "log1p", "expm1", "sin", "tanh"):
        y = getattr(jnp, op)(arr("x"))
        return result(case, "jax", v, outputs={"y": f64_out(tolist(y), list(y.shape))})
    if op == "sigmoid":
        y = jax.nn.sigmoid(arr("x"))
        return result(case, "jax", v, outputs={"y": f64_out(tolist(y), list(y.shape))})
    if op in ("sigmoid_grad", "tanh_grad"):
        f = jax.nn.sigmoid if op == "sigmoid_grad" else jnp.tanh
        g = jax.vmap(jax.grad(f))(arr("x"))
        return result(case, "jax", v, outputs={"y": f64_out(tolist(g), list(g.shape))})
    return result(case, "jax", v, status="unsupported", message=f"op {op}")


# ---------------------------------------------------------------- mpmath reference

MAX_DPS = 3200


def settle(fn):
    """Evaluate fn() raising precision until the f64 rounding and the double-double low
    part stop changing (same scheme as Scholium tools/cas/mp_reference.py). Returns (hi, lo)."""
    import mpmath
    dps, prev = 50, None
    while True:
        with mpmath.workdps(dps):
            val = mpmath.mpf(fn())
            hi = float(val)
            lo = float(val - mpmath.mpf(hi)) if mpmath.isfinite(val) else 0.0
        key = (hex_from_f64(hi), hex_from_f64(lo))
        if prev == key and (val != 0 or dps >= MAX_DPS):
            return hi, lo
        if dps >= MAX_DPS:
            if val == 0:
                return hi, lo
            raise RuntimeError("reference did not settle by %d digits" % MAX_DPS)
        prev = key
        dps *= 2


def run_mpmath(case):
    import mpmath
    v = {"python": platform.python_version(), "mpmath": mpmath.__version__}
    op = case["op"]
    ins = {k: decode(x) for k, x in case["inputs"].items()}
    mp = mpmath.mpf
    fns = {
        "exp": lambda x: mpmath.exp(mp(x)),
        "log1p": lambda x: mpmath.log1p(mp(x)),
        "expm1": lambda x: mpmath.expm1(mp(x)),
        "sin": lambda x: mpmath.sin(mp(x)),
        "tanh": lambda x: mpmath.tanh(mp(x)),
        "sigmoid": lambda x: 1 / (1 + mpmath.exp(-mp(x))),
        # derivative formulas evaluated from the input x, not from the rounded output
        "sigmoid_grad": lambda x: 1 / ((1 + mpmath.exp(-mp(x))) * (1 + mpmath.exp(mp(x)))),
        "tanh_grad": lambda x: mpmath.sech(mp(x)) ** 2,
    }
    if op in fns:
        xs, shape = ins["x"]
        his, los = zip(*[settle(lambda x=x: fns[op](x)) for x in xs]) if xs else ((), ())
        return result(case, "mpmath", v, outputs={"y": f64_out(his, shape, los)})
    if op == "sum":
        xs, _ = ins["x"]
        hi, lo = settle(lambda: mpmath.fsum([mp(x) for x in xs]))
        return result(case, "mpmath", v, outputs={"y": f64_out([hi], [], [lo])})
    if op == "dot":
        a, _ = ins["a"]; b, _ = ins["b"]
        hi, lo = settle(lambda: mpmath.fsum([mp(x) * mp(y) for x, y in zip(a, b)]))
        return result(case, "mpmath", v, outputs={"y": f64_out([hi], [], [lo])})
    if op == "matmul":
        (a, (m, k)), (b, (k2, n)) = ins["a"], ins["b"]
        his, los = [], []
        for i in range(m):
            for j in range(n):
                hi, lo = settle(lambda i=i, j=j: mpmath.fsum(
                    [mp(a[i * k + t]) * mp(b[t * n + j]) for t in range(k)]))
                his.append(hi); los.append(lo)
        return result(case, "mpmath", v, outputs={"y": f64_out(his, [m, n], los)})
    if op == "mean_skipna":
        xs = [x for x in ins["x"][0] if x is not None]
        hi, lo = settle(lambda: mpmath.fsum([mp(x) for x in xs]) / len(xs))
        return result(case, "mpmath", v, outputs={"y": f64_out([hi], [], [lo])})
    return result(case, "mpmath", v, status="unsupported", message=f"op {op}")


RUNNERS = {"numpy": run_numpy, "torch": run_torch, "jax": run_jax, "mpmath": run_mpmath}


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in RUNNERS:
        sys.exit(__doc__)
    case = json.load(open(sys.argv[2], encoding="utf-8"))
    try:
        out = RUNNERS[sys.argv[1]](case)
    except Exception as e:  # report, never crash the driver
        out = result(case, sys.argv[1], {"python": platform.python_version()},
                     status="error", message=f"{type(e).__name__}: {e}")
    json.dump(out, sys.stdout)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
