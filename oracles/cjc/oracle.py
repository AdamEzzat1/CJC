#!/usr/bin/env python3
"""CJC as an oracle participant: turns a cjc-oracle-case/1 into a .cjcl program and runs it
through BOTH executors.

Usage: oracle.py CASE.json
Env:   CJCL=path to cjcl binary (default: <repo>/target/release/cjcl[.exe])

Executors:
  eval  = `cjcl run FILE`                                  (cjc-eval, tree-walk)
  mir   = `cjcl run --mir-opt --no-thermal-aware FILE`     (cjc-mir-exec, optimised MIR)
If the two executors print different bits the result status is "executor-mismatch", which
run.py reports as a blocking failure before any accuracy number.

Floats are passed into the program as shortest round-trip decimals (Python repr), which
Rust's `str::parse::<f64>` (used by the CJC lexer) reads back exactly. Output is read from
`print(f64)`, which uses Rust's `{}` Display: also shortest round-trip, so exact.
"""
import json
import os
import platform
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXE = ".exe" if os.name == "nt" else ""
CJCL = os.environ.get("CJCL", os.path.join(ROOT, "target", "release", "cjcl" + EXE))

DUMP = """
fn dump(t: Any) {
    let v = t.to_vec();
    let i = 0;
    while i < len(v) {
        print(v[i]);
        i = i + 1;
    }
}
"""


def f64_from_hex(h):
    return struct.unpack("<d", struct.pack("<Q", int(h, 16)))[0]


def hex_from_f64(x):
    return "%016x" % struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def lit(x):
    """A CJC float literal that parses to exactly x."""
    if x != x or x in (float("inf"), float("-inf")):
        raise ValueError("non-finite inputs are not expressible as CJC literals")
    # repr is shortest round-trip, e.g. 0.1, 1e-05, -2.5, 5e-324. Negative values become
    # unary minus applied to a positive literal; -0.0 therefore also probes that CJC's
    # negation flips the sign bit (IEEE negate) rather than computing 0 - x.
    r = repr(float(x))
    if "e" not in r and "." not in r and "inf" not in r:
        r += ".0"
    return r


def vec(xs):
    return "[" + ", ".join(lit(x) for x in xs) + "]"


def tensor(name, ins):
    xs, shape = ins[name]
    return f"Tensor.from_vec({vec(xs)}, [{', '.join(str(d) for d in shape)}])"


def program(case):
    """Return (source, output_kind) or raise NotImplementedError."""
    op = case["op"]
    ins = {k: (([f64_from_hex(h) for h in v["bits"]] if "bits" in v else v["values"]), v["shape"])
           for k, v in case["inputs"].items()}
    body = None
    if op == "sum":
        body = f"    let x = {tensor('x', ins)};\n    print(x.sum());"
    elif op == "dot":
        body = f"    let a = {tensor('a', ins)};\n    let b = {tensor('b', ins)};\n    print(dot(a, b));"
    elif op == "matmul":
        body = f"    let a = {tensor('a', ins)};\n    let b = {tensor('b', ins)};\n    dump(matmul(a, b));"
    elif op == "add_broadcast":
        body = f"    let a = {tensor('a', ins)};\n    let b = {tensor('b', ins)};\n    dump(a + b);"
    elif op in ("exp", "log1p", "expm1", "sin", "tanh"):
        xs, _ = ins["x"]
        body = "\n".join(f"    print({op}({lit(x)}));" for x in xs)
    elif op in ("sigmoid", "sigmoid_grad", "tanh_grad"):
        fn = "sigmoid" if op.startswith("sigmoid") else "tanh"
        body = (f"    let g = GradGraph.new();\n"
                f"    let p = g.parameter({tensor('x', ins)});\n"
                f"    let y = g.{fn}(p);\n")
        if op == "sigmoid":
            body += "    dump(g.value(y));"
        else:
            body += "    let loss = g.sum(y);\n    g.backward(loss);\n    dump(g.grad(p));"
    elif op == "str_len":
        ss, _ = ins["s"]
        body = "\n".join("    print(len(" + json.dumps(s, ensure_ascii=False) + "));" for s in ss)
    if body is None:
        raise NotImplementedError(op)
    # the CLI calls main() itself; an explicit call would run the body twice
    return DUMP + "\nfn main() {\n" + body + "\n}\n"


def run_one(args, src):
    with tempfile.NamedTemporaryFile("w", suffix=".cjcl", delete=False, encoding="utf-8") as f:
        f.write(src)
        path = f.name
    try:
        p = subprocess.run([CJCL, "run", *args, path], capture_output=True, text=True,
                           encoding="utf-8", timeout=600)
    finally:
        os.unlink(path)
    if p.returncode != 0:
        raise RuntimeError((p.stderr or p.stdout).strip()[:600])
    return [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]


def to_output(case, lines):
    out_dtype = "i64" if case["op"] == "str_len" else "f64"
    if out_dtype == "i64":
        return {"dtype": "i64", "shape": case["inputs"]["s"]["shape"], "values": [int(t) for t in lines]}
    vals = [float(t) for t in lines]
    shape = [] if case["op"] in ("sum", "dot") else None
    if shape is None:
        if case["op"] == "matmul":
            shape = [case["inputs"]["a"]["shape"][0], case["inputs"]["b"]["shape"][1]]
        elif case["op"] == "add_broadcast":
            shape = None  # filled by run.py from the reference/teacher shape
        else:
            shape = case["inputs"]["x"]["shape"]
    return {"dtype": "f64", "shape": shape, "bits": [hex_from_f64(v) for v in vals]}


def version():
    try:
        p = subprocess.run([CJCL, "--version"], capture_output=True, text=True, timeout=30)
        v = p.stdout.strip() or p.stderr.strip()
    except OSError as e:
        v = f"unavailable: {e}"
    try:
        sha = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "crates"],
                               capture_output=True, text=True).stdout.strip() != ""
    except OSError:
        sha, dirty = "?", True
    return {"cjcl": v, "commit": sha, "crates_dirty": dirty, "cjcl_path": CJCL,
            "python": platform.python_version()}


def main():
    case = json.load(open(sys.argv[1], encoding="utf-8"))
    out = {"schema": "cjc-oracle-result/1", "case": case["id"], "teacher": "cjc",
           "versions": version(), "status": "ok", "message": "", "outputs": {}}
    try:
        src = program(case)
        ev = run_one([], src)
        mir = run_one(["--mir-opt", "--no-thermal-aware"], src)
        out["outputs"]["y"] = to_output(case, ev)
        out["executors"] = {"eval": ev, "mir": mir}
        if ev != mir:
            out["status"] = "executor-mismatch"
            out["message"] = "cjc-eval and cjc-mir-exec printed different values"
    except NotImplementedError as e:
        out["status"], out["message"] = "unsupported", f"op {e}"
    except Exception as e:
        out["status"], out["message"] = "error", f"{type(e).__name__}: {e}"
    json.dump(out, sys.stdout, ensure_ascii=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
