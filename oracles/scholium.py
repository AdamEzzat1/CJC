#!/usr/bin/env python3
"""Run `scholium check` on the operations and shapes of generated gradient graphs.

  python oracles/scholium.py graphs.jsonl --scholium PATH/TO/scholium[.exe] [--max N]

Scholium must be built against the cjc-ad under test; it is only called, never
changed. It picks its own inputs, and checks finite differences, the adjoint
identity, repeatability, and that both backward passes agree.

Exit code: 0 every check passed, 1 a check failed, 2 Scholium did not run.
"""
import argparse
import itertools
import json
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

# As `parse_op` in scholium-cli names them. It has no cat, gather, where, reshape,
# cross_entropy, batch_norm, struct_field, map_lookup or fused layers.
OPS = {"exp", "ln", "log2", "sin", "cos", "sqrt", "pow", "neg", "scalar_mul", "abs", "sigmoid", "relu", "tanh",
       "gelu", "silu", "elu", "selu", "clamp", "sum", "mean", "softmax", "layer_norm", "transpose", "add", "sub",
       "mul", "div", "matmul"}


def f64(h):
    return struct.unpack("<d", struct.pack("<Q", int(h, 16)))[0]


def shapes(case):
    """The shape of every node, as far as the operations above need them."""
    if len(case["nodes"]) == 1:
        yield case["nodes"][0], [case["leaves"][i]["shape"] for i in case["nodes"][0]["args"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases")
    ap.add_argument("--scholium", required=True)
    ap.add_argument("--max", type=int, default=400)
    args = ap.parse_args()
    wanted = {}
    for line in open(args.cases, encoding="utf-8"):
        for n, ss in shapes(json.loads(line)):
            if n["op"] in OPS:
                name = ":".join([n["op"]] + [repr(f64(h)) for h in n["nums"]])
                # One constant per operation and shape is enough.
                wanted.setdefault((n["op"], ",".join("x".join(map(str, s)) for s in ss)), name)
    by_op = {}
    for (op, s), name in sorted(wanted.items()):
        by_op.setdefault(op, []).append((name, s))
    # One shape of every operation, then a second one, ..., so that --max drops no operation.
    turns = [c for turn in itertools.zip_longest(*by_op.values()) for c in turn if c]
    jobs = [(name, s, b) for name, s in turns[:args.max] for b in ("main", "seeded")]

    def check(job):
        name, s, b = job
        r = subprocess.run([args.scholium, "check", "--op", name, "--shapes", s, "--backward", b],
                           capture_output=True, text=True, encoding="utf-8")
        return job, r.returncode, r.stderr

    failed, broken = {}, 0
    with ThreadPoolExecutor(4) as pool:
        for (name, s, b), code, text in pool.map(check, jobs):
            if code == 2:
                broken += 1
                print(f"did not run: {name} {s}: {text.strip().splitlines()[-1] if text.strip() else ''}")
            elif code:
                bad = [line for line in text.splitlines() if "Fail" in line]
                failed.setdefault((name.split(":")[0], b), []).append((name, s, bad))
    ops = sorted({name.split(":")[0] for name, _, _ in jobs})
    print(f"{len(jobs)} checks on {len(ops)} operations, {sum(map(len, failed.values()))} failed")
    for (op, b), items in sorted(failed.items()):
        name, s, bad = min(items, key=lambda i: len(i[1]))
        print(f"\n## {op}, {b} backward: {len(items)} failed, e.g. {name} on {s}")
        print("\n".join(bad))
    return 2 if broken or not jobs else 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
