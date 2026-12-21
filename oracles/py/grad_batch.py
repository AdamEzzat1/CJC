#!/usr/bin/env python3
"""PyTorch or JAX on gradient graphs. Usage: grad_batch.py torch|jax CASES.jsonl [--hvp]

First line: versions. Then one line per graph: id, and "value" and "grads" or
"error". See "Gradients" in oracles/README.md. Uses the library's own operation
wherever it has one, since the point is its derivative.

With --hvp, a case with "dirs" (journal 0048) also gets "hvps": per parameter, the
Hessian-vector product of sum(output * seed) along that parameter's direction.
JAX takes it forward-over-reverse (jvp of grad), as CJC does; PyTorch
reverse-over-reverse (double backward), a different method.
"""
import json
import platform
import sys

import numpy as np

EPS = 1e-5  # layer_norm and batch_norm


def load(v):
    return np.array([int(h, 16) for h in v["bits"]], dtype=np.uint64).view(np.float64).reshape(v["shape"])


def dump(x):
    x = np.ascontiguousarray(np.asarray(x, dtype=np.float64))
    return {"shape": list(x.shape), "bits": ["%016x" % b for b in x.reshape(-1).view(np.uint64).tolist()]}


def torch_lib():
    import torch
    import torch.nn.functional as F

    acts = {"tanh": torch.tanh, "sigmoid": torch.sigmoid, "relu": F.relu, "none": lambda x: x,
            "gelu": lambda x: F.gelu(x, approximate="tanh"), "silu": F.silu, "elu": F.elu, "selu": F.selu,
            "sin": torch.sin}
    ops = {
        "log2": torch.log2, "exp": torch.exp, "ln": torch.log, "cos": torch.cos, "sqrt": torch.sqrt,
        "abs": torch.abs, "clamp": torch.clamp, "pow": torch.pow,
        "sum": lambda x: x.sum().reshape(1), "mean": lambda x: x.mean().reshape(1),
        "softmax": lambda x: F.softmax(x, dim=-1),
        "cross_entropy": lambda x, t: -(t * F.log_softmax(x, dim=-1)).sum().reshape(1),
        "layer_norm": lambda x: F.layer_norm(x, x.shape[-1:], eps=EPS),
        "batch_norm": lambda x: (x - x.mean(0)) / torch.sqrt(x.var(0, unbiased=False) + EPS),
        "where": lambda c, a, b: torch.where(c != 0, a, b),
        "cat": lambda xs, axis: torch.cat(xs, dim=axis),
        "gather": lambda x, at, axis: torch.index_select(x, axis, torch.tensor(at)),
    }

    def differentiate(leaves, wanted, f, seed):
        xs = [torch.tensor(x, requires_grad=w) for x, w in zip(leaves, wanted)]
        y = f(xs)
        if y.requires_grad:
            y.backward(gradient=torch.tensor(seed).reshape(y.shape))
        return y.detach().numpy(), [
            (np.zeros_like(x) if t.grad is None else t.grad.numpy()) if w else None
            for x, t, w in zip(leaves, xs, wanted)]

    def hvp(leaves, i, f, seed, v):
        xs = [torch.tensor(x, requires_grad=(k == i)) for k, x in enumerate(leaves)]
        y = f(xs)
        if not y.requires_grad:
            return np.zeros_like(leaves[i])
        loss = (y * torch.tensor(seed).reshape(y.shape)).sum()
        g, = torch.autograd.grad(loss, xs[i], create_graph=True)
        if not g.requires_grad:
            return np.zeros_like(leaves[i])
        hv, = torch.autograd.grad(g, xs[i], grad_outputs=torch.tensor(v).reshape(g.shape), allow_unused=True)
        return np.zeros_like(leaves[i]) if hv is None else hv.detach().numpy()

    return torch.__version__, acts, ops, differentiate, hvp


def jax_lib():
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_platforms", "cpu")
    nn = jax.nn
    acts = {"tanh": jnp.tanh, "sigmoid": nn.sigmoid, "relu": nn.relu, "none": lambda x: x,
            "gelu": lambda x: nn.gelu(x, approximate=True), "silu": nn.silu, "elu": nn.elu, "selu": nn.selu,
            "sin": jnp.sin}
    ops = {
        "log2": jnp.log2, "exp": jnp.exp, "ln": jnp.log, "cos": jnp.cos, "sqrt": jnp.sqrt,
        "abs": jnp.abs, "clamp": jnp.clip, "pow": jnp.power,
        "sum": lambda x: x.sum().reshape(1), "mean": lambda x: x.mean().reshape(1),
        "softmax": lambda x: nn.softmax(x, axis=-1),
        "cross_entropy": lambda x, t: -(t * nn.log_softmax(x, axis=-1)).sum().reshape(1),
        "layer_norm": lambda x: (x - x.mean(-1, keepdims=True)) / jnp.sqrt(x.var(-1, keepdims=True) + EPS),
        "batch_norm": lambda x: (x - x.mean(0)) / jnp.sqrt(x.var(0) + EPS),
        "where": lambda c, a, b: jnp.where(c != 0, a, b),
        "cat": lambda xs, axis: jnp.concatenate(xs, axis=axis),
        "gather": lambda x, at, axis: jnp.take(x, np.array(at), axis=axis),
    }

    def differentiate(leaves, wanted, f, seed):
        y, back = jax.vjp(lambda xs: f(xs), [jnp.asarray(x) for x in leaves])
        grads, = back(jnp.asarray(seed).reshape(y.shape))
        return np.asarray(y), [np.asarray(g) if w else None for g, w in zip(grads, wanted)]

    def hvp(leaves, i, f, seed, v):
        others = [jnp.asarray(x) for x in leaves]

        def loss(x):
            xs = others[:i] + [x] + others[i + 1:]
            y = f(xs)
            return (y * jnp.asarray(seed).reshape(y.shape)).sum()

        _, hv = jax.jvp(jax.grad(loss), (others[i],), (jnp.asarray(v).reshape(others[i].shape),))
        return np.asarray(hv)

    return jax.__version__, acts, ops, differentiate, hvp


def step(op, acts, ops, xs, n):
    nums = [float(x) for x in np.array([int(h, 16) for h in n["nums"]], dtype=np.uint64).view(np.float64)]
    a = xs[0]
    if op in ("tanh", "sigmoid", "relu", "gelu", "silu", "elu", "selu", "sin"):
        return acts[op](a)
    if op == "add":
        return a + xs[1]
    if op == "sub":
        return a - xs[1]
    if op == "mul":
        return a * xs[1]
    if op == "div":
        return a / xs[1]
    if op == "matmul":
        return a @ xs[1]
    if op == "neg":
        return -a
    if op == "scalar_mul":
        return a * nums[0]
    if op in ("pow", "clamp"):
        return ops[op](a, *nums)
    if op == "reshape":
        return a.reshape(n["dims"])
    if op == "transpose":
        return a.T
    if op == "cat":
        return ops[op](list(xs), int(nums[0]))
    if op == "gather":
        return ops[op](a, n["dims"], int(nums[0]))
    if op in ("struct_field", "map_lookup"):
        size = a.shape[0] // int(nums[1])
        return a[int(nums[0]) * size:(int(nums[0]) + 1) * size]
    if op.startswith("mlp_layer"):
        h = acts[n["act"]](a @ xs[1].T + xs[2])
        return h @ xs[3] if op == "mlp_layer_matmul" else h
    return ops[op](*xs)


def main():
    name = sys.argv[1]
    version, acts, ops, differentiate, hvp = {"torch": torch_lib, "jax": jax_lib}[name]()
    print(json.dumps({"python": platform.python_version(), name: version}))
    for line in open(sys.argv[2], encoding="utf-8"):
        case = json.loads(line)

        def f(leaves):
            values = list(leaves)
            for n in case["nodes"]:
                values.append(step(n["op"], acts, ops, [values[i] for i in n["args"]], n))
            return values[-1]

        leaves = [load(v) for v in case["leaves"]]
        seed = load({"shape": case["value"]["shape"], "bits": case["seed"]})
        try:
            y, grads = differentiate(leaves, [v["param"] for v in case["leaves"]], f, seed)
            out = {"id": case["id"], "value": dump(y), "grads": [g if g is None else dump(g) for g in grads]}
            if "--hvp" in sys.argv[3:] and "dirs" in case:
                out["hvps"] = [
                    dump(hvp(leaves, i, f, seed, load({"shape": v["shape"], "bits": d}))) if v["param"] else None
                    for i, (v, d) in enumerate(zip(case["leaves"], case["dirs"]))]
        except Exception as e:  # report, never crash the batch
            out = {"id": case["id"], "error": f"{type(e).__name__}: {str(e).splitlines()[0]}"}
        print(json.dumps(out))


main()
