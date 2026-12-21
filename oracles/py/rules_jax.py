#!/usr/bin/env python3
"""JAX on the edge cases of `cjc-difffuzz rules`. Usage: rules_jax.py RULES.jsonl > OUT.jsonl

First line: versions. Then per case "y", "d" (grad of the sum) and "h" (jvp of grad
along the case's direction: forward-over-reverse, as CJC), as hex bits.
"""
import json
import struct
import sys

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

SELU_LAMBDA = 1.0507009873554804934193349852946
SELU_ALPHA = 1.6732632423543772848170429916717


def f64(h):
    return struct.unpack("<d", struct.pack("<Q", int(h, 16)))[0]


def hx(x):
    return format(struct.unpack("<Q", struct.pack("<d", float(x)))[0], "016x")


def op_fn(op, a):
    unary = {
        "exp": jnp.exp, "ln": jnp.log, "log2": jnp.log2, "sin": jnp.sin, "cos": jnp.cos, "sqrt": jnp.sqrt,
        "abs": jnp.abs, "neg": jnp.negative, "sigmoid": jax.nn.sigmoid, "relu": jax.nn.relu, "tanh": jnp.tanh,
        "gelu": lambda x: jax.nn.gelu(x, approximate=True), "silu": jax.nn.silu, "elu": jax.nn.elu,
        # CJC's constants; jax.nn.selu's agree to the last digit.
        "selu": lambda x: SELU_LAMBDA * jnp.where(x > 0, x, SELU_ALPHA * jnp.expm1(jnp.minimum(x, 0.0))),
        "clamp": lambda x: jnp.clip(x, -1.0, 1.0), "scalar_mul": lambda x: x * 2.0, "square": lambda x: x * x,
        "recip": lambda x: 1.0 / x, "pow": lambda x: x ** a, "div_num": lambda x: x / a,
        "softmax": jax.nn.softmax,
    }
    if op in unary:
        return lambda x: jnp.sum(unary[op](x))
    if op.startswith("cross_entropy"):
        t = jnp.array([0.0, 1.0, 0.0] if op.endswith("onehot") else [0.2, 0.5, 0.3])
        return lambda z: -jnp.sum(t * jax.nn.log_softmax(z))
    raise KeyError(op)


def main():
    print(json.dumps({"jax": jax.__version__, "python": sys.version.split()[0]}))
    for line in open(sys.argv[1], encoding="utf-8"):
        c = json.loads(line)
        if "error" in c:
            continue
        key = {"op": c["op"], "arg": c["arg"], "x": c["x"]}
        a = f64(c["arg"]) if c["arg"] else 0.0
        x = jnp.array([f64(h) for h in c["x"]])
        v = jnp.zeros_like(x).at[0].set(1.0)
        try:
            f = op_fn(c["op"], a)
            # The op's own outputs (softmax's three), not their sum.
            ys = list(jax.nn.softmax(x)) if c["op"] == "softmax" else [f(x)]
            d = jax.grad(f)(x)
            h = jax.jvp(jax.grad(f), (x,), (v,))[1]
            print(json.dumps({**key, "y": [hx(t) for t in ys], "d": [hx(t) for t in d], "h": [hx(t) for t in h]}))
        except Exception as e:  # noqa: BLE001
            print(json.dumps({**key, "error": str(e)[:120]}))


if __name__ == "__main__":
    main()
