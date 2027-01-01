"""Independent oracle for the tensor-contraction engine (ADR-0056, phase C0).

Writes tests/refs/einsum_oracle.txt, read by tests/test_einsum_engine.rs.

Two kinds of case:

* ``value`` cases give exact expected bits. Each pairwise step is computed
  with ``fractions.Fraction``: every product ``a*b`` is rounded to f64 (as
  IEEE multiplication does), the products are summed exactly, and the sum is
  rounded once to the nearest f64 (``float(Fraction)`` rounds to nearest,
  ties to even). That is the engine's documented rounding contract, computed
  without any of its code. The path is pinned (taken from opt_einsum), so
  cases with three or more operands are bit-exact too. Results are also
  checked against ``numpy.einsum`` to 1e-12 here, as a sanity check of the
  oracle itself.
* ``path`` cases give a reference cost from ``opt_einsum``: the ``dp``
  optimiser (exact, minimise FLOPs) for up to 12 operands, ``greedy`` above.
  The cost is re-evaluated in the engine's model (multiply-adds = product of
  the sizes of every label in a step), so the Rust test can require
  ``engine <= reference`` (exact search) or ``engine <= 2 * reference``
  (greedy).

Input data: operand ``k`` element ``i`` (row-major) is
``((i * 2654435761 + k * 40503 + 12345) % 2001 - 1000) / 997``,
computed in integers and divided once, so Rust reproduces it bit for bit.

Run:  python tests/refs/einsum_oracle.py   (numpy 2.x, opt_einsum 3.x)
"""

import itertools
import os
import random
import struct
from fractions import Fraction

import numpy as np
import opt_einsum as oe

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "einsum_oracle.txt")


def gen(k, n):
    return [((i * 2654435761 + k * 40503 + 12345) % 2001 - 1000) / 997 for i in range(n)]


def hexbits(x):
    return struct.pack(">d", x).hex()


def size_of(labels, sizes):
    p = 1
    for l in labels:
        p *= sizes[l]
    return p


# ---------------------------------------------------------------------------
# Exact pairwise contraction (Fraction), the engine's rounding contract
# ---------------------------------------------------------------------------

def contract_pair(a, la, b, lb, lout, sizes):
    """a, b: dicts {index tuple: float}; la, lb: label strings (may repeat)."""
    all_labels = []
    for c in la + lb:
        if c not in all_labels:
            all_labels.append(c)
    summed = [c for c in all_labels if c not in lout]
    out = {}
    for oidx in itertools.product(*[range(sizes[c]) for c in lout]):
        assign = dict(zip(lout, oidx))
        acc = Fraction(0)
        for sidx in itertools.product(*[range(sizes[c]) for c in summed]):
            assign.update(zip(summed, sidx))
            x = a[tuple(assign[c] for c in la)]
            y = b[tuple(assign[c] for c in lb)]
            acc += Fraction(x * y)  # product rounded once, as in IEEE
        out[oidx] = float(acc)  # one rounding, nearest-even
    return out


def to_dict(flat, labels, sizes):
    idxs = itertools.product(*[range(sizes[c]) for c in labels])
    return {t: v for t, v in zip(idxs, flat)}


def run_path(specs, out_spec, datas, sizes, path):
    ops = [(to_dict(d, s, sizes), s) for d, s in zip(datas, specs)]
    for step in path:
        last = len(ops) == len(step)
        chosen = [ops[p] for p in step]
        rest = [o for i, o in enumerate(ops) if i not in step]
        if last:
            keep = out_spec
        else:
            keep = ""
            for _, s in chosen:
                for c in s:
                    needed = c in out_spec or any(c in r[1] for r in rest)
                    if needed and c not in keep:
                        keep += c
        if len(step) == 2:
            r = contract_pair(chosen[0][0], chosen[0][1], chosen[1][0], chosen[1][1], keep, sizes)
        else:
            r = contract_pair(chosen[0][0], chosen[0][1], {(): 1.0}, "", keep, sizes)
        for p in sorted(step, reverse=True):
            ops.pop(p)
        ops.append((r, keep))
    (r, s), = ops
    assert s == out_spec
    return [r[t] for t in itertools.product(*[range(sizes[c]) for c in out_spec])]


def engine_macs(specs, out_spec, sizes, path):
    ops = [set(s) for s in specs]
    total = 0
    for step in path:
        last = len(ops) == len(step)
        union = set().union(*[ops[p] for p in step])
        rest = [o for i, o in enumerate(ops) if i not in step]
        total += size_of(union, sizes)
        keep = set(out_spec) if last else {c for c in union if c in out_spec or any(c in r for r in rest)}
        for p in sorted(step, reverse=True):
            ops.pop(p)
        ops.append(keep)
    return total


def oe_path(specs, out_spec, sizes, optimize):
    shapes = [tuple(sizes[c] for c in s) for s in specs]
    eq = ",".join(specs) + "->" + out_spec
    path, _ = oe.contract_path(eq, *shapes, shapes=True, optimize=optimize)
    return [list(p) for p in path]


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------

VALUE_CASES = [
    # name, notation, shapes
    ("matmul", "ij,jk->ik", [(3, 4), (4, 5)]),
    ("matmul_out_transposed", "ij,jk->ki", [(3, 4), (4, 5)]),
    ("matvec", "ij,j->i", [(4, 6), (6,)]),
    ("dot", "i,i->", [(7,), (7,)]),
    ("outer", "i,j->ij", [(3,), (4,)]),
    ("batched", "bij,bjk->bik", [(2, 3, 4), (2, 4, 2)]),
    ("attention_scores", "bhqd,bhkd->bhqk", [(1, 2, 3, 4), (1, 2, 3, 4)]),
    ("trace", "ii->", [(5, 5)]),
    ("diag", "ii->i", [(4, 4)]),
    ("transpose", "ij->ji", [(3, 5)]),
    ("row_sum", "ij->i", [(4, 6)]),
    ("total_sum", "ijk->", [(2, 3, 4)]),
    ("one_sided_both", "ij,kl->jl", [(3, 2), (4, 2)]),
    ("one_sided_a", "ij,jk->k", [(3, 4), (4, 2)]),
    ("hadamard", "ij,ij->ij", [(3, 4), (3, 4)]),
    ("bilinear", "bi,ij,bj->b", [(2, 3), (3, 4), (2, 4)]),
    ("chain3", "ij,jk,kl->il", [(3, 4), (4, 5), (5, 2)]),
    ("chain4", "ab,bc,cd,de->ae", [(2, 3), (3, 4), (4, 3), (3, 2)]),
    ("star", "ai,bi,ci,i->abc", [(2, 3), (2, 3), (3, 3), (3,)]),
    ("mps_ladder", "ia,ajb,bk,ic,cjd,dk->", [(2, 3), (3, 2, 3), (3, 2), (2, 3), (3, 2, 3), (3, 2)]),
    ("tt_layer", "xa,aib,bjc,ckd->xijk", [(2, 1), (1, 2, 2), (2, 2, 2), (2, 2, 1)]),
    ("diag_in_network", "ii,ij,jk->k", [(3, 3), (3, 4), (4, 2)]),
]


def random_network(rng, n_ops, n_labels, max_rank, size_choices, out_frac):
    letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    labels = letters[:n_labels]
    sizes = {c: rng.choice(size_choices) for c in labels}
    specs = []
    for _ in range(n_ops):
        r = rng.randint(1, max_rank)
        specs.append("".join(rng.sample(labels, r)))
    used = sorted(set("".join(specs)))
    out = "".join(c for c in used if rng.random() < out_frac and "".join(specs).count(c) == 1)
    return specs, out, sizes


def path_cases():
    cases = []
    # Chains of matrices with varied sizes.
    rng = random.Random(20261203)
    for n in (3, 5, 8, 11):
        letters = "abcdefghijklmnop"
        dims = [rng.choice([2, 3, 5, 8, 13, 21]) for _ in range(n + 1)]
        specs = [letters[i] + letters[i + 1] for i in range(n)]
        sizes = {letters[i]: dims[i] for i in range(n + 1)}
        cases.append((f"chain{n}", specs, letters[0] + letters[n], sizes))
    # Random networks, exact-search range.
    for t in range(10):
        n_ops = rng.randint(3, 12)
        specs, out, sizes = random_network(rng, n_ops, rng.randint(4, 14), 3, [2, 3, 4, 5, 7], 0.3)
        cases.append((f"rand{t}", specs, out, sizes))
    # Greedy range: random networks and a brickwork circuit.
    for t in range(4):
        n_ops = rng.randint(14, 30)
        specs, out, sizes = random_network(rng, n_ops, 40, 3, [2, 3, 4], 0.0)
        cases.append((f"big{t}", specs, out, sizes))
    return cases


def main():
    lines = ["# Generated by tests/refs/einsum_oracle.py. Do not edit by hand."]
    for name, notation, shapes in VALUE_CASES:
        lhs, out_spec = notation.split("->")
        specs = lhs.split(",")
        sizes = {}
        for s, sh in zip(specs, shapes):
            for c, n in zip(s, sh):
                assert sizes.setdefault(c, n) == n
        datas = [gen(k, int(np.prod(sh)) if sh else 1) for k, sh in enumerate(shapes)]
        if len(specs) == 1:
            path = [[0]]
        elif len(specs) == 2:
            path = [[0, 1]]
        else:
            path = oe_path(specs, out_spec, sizes, "optimal")
        vals = run_path(specs, out_spec, datas, sizes, path)
        ref = np.einsum(notation, *[np.array(d).reshape(sh) for d, sh in zip(datas, shapes)])
        np.testing.assert_allclose(np.array(vals).reshape(np.shape(ref)), ref, rtol=1e-12, atol=1e-12)
        out_shape = [sizes[c] for c in out_spec]
        lines.append(f"value {name}")
        lines.append(f"notation {notation}")
        lines.append("shapes " + ";".join("x".join(map(str, sh)) for sh in shapes))
        lines.append("path " + "|".join(",".join(map(str, p)) for p in path))
        lines.append("out_shape " + "x".join(map(str, out_shape)))
        lines.append("out " + " ".join(hexbits(v) for v in vals))
        lines.append("end")
    for name, specs, out_spec, sizes in path_cases():
        n = len(specs)
        method = "dp" if n <= 12 else "greedy"
        opt = oe.paths.DynamicProgramming(minimize="flops", search_outer=True) if method == "dp" else "greedy"
        path = oe_path(specs, out_spec, sizes, opt)
        macs = engine_macs(specs, out_spec, sizes, path)
        lines.append(f"pathcase {name}")
        lines.append(f"notation {','.join(specs)}->{out_spec}")
        lines.append("shapes " + ";".join("x".join(str(sizes[c]) for c in s) for s in specs))
        lines.append(f"ref {method} {macs}")
        lines.append("end")
    with open(OUT, "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
