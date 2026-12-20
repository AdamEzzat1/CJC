#!/usr/bin/env python3
"""Run oracle cases through the reference, the teachers and CJC; score; report.

  python oracles/run.py [--case ID ...] [--out DIR] [--pin] [--allow-version-drift]
                        [--export-scholium DIR]

Scoring (see oracles/README.md):
  metric "ulp"           max over elements of |v - (hi + lo)| / ulp(hi), computed exactly
                         with Fractions against the mpmath double-double reference.
  metric "exact-vs-spec" outputs (or the error status) must match the case's spec teacher.
Executor mismatches inside CJC are reported first and are blocking.
"""
import argparse
import datetime
import glob
import json
import math
import os
import platform
import struct
import subprocess
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LOCK = os.path.join(HERE, "teachers.lock.json")

JULIA = os.environ.get("JULIA", "julia")
RSCRIPT = os.environ.get("RSCRIPT", r"C:\Program Files\R\R-4.4.0\bin\Rscript.exe"
                         if os.name == "nt" else "Rscript")
PY = sys.executable

CMDS = {
    "mpmath": lambda c: [PY, os.path.join(HERE, "py", "oracle.py"), "mpmath", c],
    "numpy": lambda c: [PY, os.path.join(HERE, "py", "oracle.py"), "numpy", c],
    "torch": lambda c: [PY, os.path.join(HERE, "py", "oracle.py"), "torch", c],
    "jax": lambda c: [PY, os.path.join(HERE, "py", "oracle.py"), "jax", c],
    "julia": lambda c: [JULIA, "--startup-file=no", "--project=" + os.path.join(HERE, "julia"),
                        os.path.join(HERE, "julia", "oracle.jl"), c],
    "r": lambda c: [RSCRIPT, "--vanilla", os.path.join(HERE, "r", "oracle.R"), c],
    "cjc": lambda c: [PY, os.path.join(HERE, "cjc", "oracle.py"), c],
}
# keys of each result's "versions" that are pinned (others, e.g. thread counts, are recorded only)
PINNED_KEYS = {
    "mpmath": ["python", "mpmath"], "numpy": ["python", "numpy"], "torch": ["python", "torch"],
    "jax": ["python", "jax"], "julia": ["julia", "JSON3", "ForwardDiff"],
    "r": ["R", "dplyr", "stringr", "jsonlite"],
}


def f64(h):
    return struct.unpack("<d", struct.pack("<Q", int(h, 16)))[0]


def invoke(teacher, case_path):
    try:
        p = subprocess.run(CMDS[teacher](case_path), capture_output=True, text=True,
                           encoding="utf-8", timeout=900)
        line = [ln for ln in p.stdout.splitlines() if ln.strip().startswith("{")]
        if not line:
            return {"teacher": teacher, "status": "error",
                    "message": (p.stderr or p.stdout).strip()[-600:], "outputs": {}, "versions": {}}
        return json.loads(line[-1])
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"teacher": teacher, "status": "error", "message": str(e), "outputs": {}, "versions": {}}


def ulp_errors(out, ref):
    """Per-element ulp error of out against the double-double reference."""
    errs = []
    for h, rh, rl in zip(out["bits"], ref["bits"], ref["lo_bits"]):
        v, hi, lo = f64(h), f64(rh), f64(rl)
        if math.isnan(v) or math.isnan(hi):
            errs.append(0.0 if math.isnan(v) and math.isnan(hi) else math.inf)
            continue
        if math.isinf(v) or math.isinf(hi):
            errs.append(0.0 if v == hi else math.inf)
            continue
        exact = Fraction(hi) + Fraction(lo)
        u = Fraction(math.ulp(hi)) if hi != 0 else Fraction(5e-324)
        errs.append(float(abs(Fraction(v) - exact) / u))
    return errs


U = 2.0 ** -53  # unit roundoff for f64


def dot_bounds(case):
    """Per-output-entry (k, sum_p |a_p * b_p|) for dot / matmul cases, computed exactly."""
    a = [f64(h) for h in case["inputs"]["a"]["bits"]]
    b = [f64(h) for h in case["inputs"]["b"]["bits"]]
    if case["op"] == "dot":
        return [(len(a), sum(abs(Fraction(x) * Fraction(y)) for x, y in zip(a, b)))]
    m, k = case["inputs"]["a"]["shape"]
    n = case["inputs"]["b"]["shape"][1]
    return [(k, sum(abs(Fraction(a[i * k + p]) * Fraction(b[p * n + j])) for p in range(k)))
            for i in range(m) for j in range(n)]


def higham_ratios(case, out, ref):
    """|computed - exact| / (gamma_k * sum|a||b|) per entry (Higham, Accuracy and Stability,
    eq. 3.5). 1.0 means the error sits exactly at the textbook worst-case bound for recursive
    summation of the k products, so any correct implementation, naive included, is <= 1."""
    ratios = []
    for h, rh, rl, (k, s) in zip(out["bits"], ref["bits"], ref["lo_bits"], dot_bounds(case)):
        exact = Fraction(f64(rh)) + Fraction(f64(rl))
        gamma = Fraction(k) * Fraction(U) / (1 - Fraction(k) * Fraction(U))
        bound = gamma * s
        err = abs(Fraction(f64(h)) - exact)
        ratios.append(0.0 if err == 0 else (math.inf if bound == 0 else float(err / bound)))
    return ratios


def higham_pass_line(participant, case):
    """The bound ratio at or below which `participant` passes a `higham` case.

    TODO(Adam): decide CJC's bar. Teachers are judged against the textbook bound (1.0).
    For "cjc" you can either use the same 1.0 (apples-to-apples), or a tighter line that
    turns CJC's accumulator claims into a gate: e.g. Kahan's bound is ~2u|c| + O(k u^2)
    sum|a b|, i.e. a ratio of about 2/k for entries without heavy cancellation, and an exact
    accumulator should give ~0.5 ulp of the result. Return a float.
    """
    raise NotImplementedError("higham_pass_line: Adam's decision, see docstring")


def score(case, res, ref, spec):
    tol = case["tolerance"]
    if res.get("status") == "unsupported":
        return {"verdict": "not-measured", "detail": res.get("message", "")}
    if tol["metric"] == "higham" and res.get("status") in ("ok", "executor-mismatch") \
            and ref is not None and ref.get("status") == "ok":
        out, r = res["outputs"]["y"], ref["outputs"]["y"]
        ratios = higham_ratios(case, out, r)
        ulps = ulp_errors(out, r)
        try:
            line = higham_pass_line(res.get("teacher"), case)
        except NotImplementedError:
            line = 1.0  # until decided: textbook bound for everyone, flagged in the report
        mx = max(ratios) if ratios else 0.0
        return {"verdict": "within" if mx <= line else "OUTSIDE", "max_ulp": max(ulps),
                "max_bound_ratio": mx, "tol": f"higham<= {line}",
                "ulps": [round(e, 3) for e in ulps]}
    if tol["metric"] == "exact-vs-spec":
        if spec is None:
            return {"verdict": "no-spec", "detail": ""}
        s_err, r_err = spec.get("status") == "error", res.get("status") == "error"
        if s_err or r_err:
            ok = s_err and r_err
            return {"verdict": "agree" if ok else "DISAGREE",
                    "detail": f"spec {'errors' if s_err else 'succeeds'}, this {'errors' if r_err else 'succeeds'}: "
                              + (res.get("message", "")[:160] if r_err else "")}
        a, b = res["outputs"].get("y", {}), spec["outputs"].get("y", {})
        key = "bits" if "bits" in b else "values"
        same = a.get(key) == b.get(key) and (a.get("shape") in (None, b.get("shape")))
        return {"verdict": "agree" if same else "DISAGREE",
                "detail": "" if same else f"got {a.get(key)} shape {a.get('shape')}, spec {b.get(key)} shape {b.get('shape')}"}
    if res.get("status") not in ("ok", "executor-mismatch"):
        return {"verdict": "error", "detail": res.get("message", "")[:300]}
    if ref is None or ref.get("status") != "ok":
        return {"verdict": "no-reference", "detail": ""}
    out, r = res["outputs"]["y"], ref["outputs"]["y"]
    if len(out["bits"]) != len(r["bits"]):
        return {"verdict": "error", "detail": f"length {len(out['bits'])} vs reference {len(r['bits'])}"}
    errs = ulp_errors(out, r)
    mx = max(errs) if errs else 0.0
    return {"verdict": "within" if mx <= tol["max"] else "OUTSIDE", "max_ulp": mx,
            "ulps": [round(e, 3) for e in errs], "tol": tol["max"]}


def check_lock(seen, pin):
    pinned = {t: {k: seen[t].get(k) for k in keys} for t, keys in PINNED_KEYS.items() if t in seen}
    if pin or not os.path.exists(LOCK):
        old = json.load(open(LOCK)) if os.path.exists(LOCK) else {}
        old.update({"_comment": "Teacher versions pinned for oracles/. Regenerate with run.py --pin.",
                    "_pinned_on": datetime.date.today().isoformat(), **pinned})
        json.dump(old, open(LOCK, "w", newline="\n"), indent=1, sort_keys=True)
        return []
    lock = json.load(open(LOCK))
    drift = []
    for t, vers in pinned.items():
        for k, v in vers.items():
            if t in lock and lock[t].get(k) != v:
                drift.append(f"{t}.{k}: locked {lock[t].get(k)}, found {v}")
    return drift


def export_scholium(case, ref, outdir):
    """Single-input elementwise reference -> Scholium ReferencePoint list."""
    if case["op"] not in ("exp", "log1p", "expm1", "sin", "tanh", "sigmoid", "sigmoid_grad", "tanh_grad"):
        return
    xs = [f64(h) for h in case["inputs"]["x"]["bits"]]
    pts = [{"inputs": [[x]], "reference": [f64(h)], "condition": [0.0],
            "label": f"x={x!r} (oracles/{case['id']}, mpmath double-double hi)"}
           for x, h in zip(xs, ref["outputs"]["y"]["bits"])]
    os.makedirs(outdir, exist_ok=True)
    json.dump(pts, open(os.path.join(outdir, case["id"] + ".json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", action="append")
    ap.add_argument("--out")
    ap.add_argument("--pin", action="store_true")
    ap.add_argument("--allow-version-drift", action="store_true")
    ap.add_argument("--export-scholium")
    a = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(HERE, "cases", "*.json")))
    cases = [(p, json.load(open(p, encoding="utf-8"))) for p in paths]
    if a.case:
        cases = [(p, c) for p, c in cases if c["id"] in a.case]
    out = a.out or os.path.join(ROOT, "bench_results", "oracles",
                                datetime.date.today().isoformat() + "_" + platform.node())
    os.makedirs(out, exist_ok=True)

    rows, seen = [], {}
    for path, case in cases:
        ref = invoke("mpmath", path) if case.get("reference") == "mpmath" else None
        parts = {t: invoke(t, path) for t in case["teachers"] + ["cjc"]}
        spec = parts.get(case.get("spec_teacher")) if case.get("spec_teacher") else None
        for t, res in list(parts.items()) + ([("mpmath", ref)] if ref else []):
            if res.get("versions") and t in PINNED_KEYS and res.get("status") != "error":
                seen.setdefault(t, res["versions"])
        row = {"case": case["id"], "area": case["area"], "op": case["op"],
               "reference": ref, "results": parts,
               "scores": {t: score(case, r, ref, spec) for t, r in parts.items()}}
        rows.append(row)
        print(case["id"], {t: s["verdict"] for t, s in row["scores"].items()}, file=sys.stderr)

    drift = check_lock(seen, a.pin)
    if drift and not a.allow_version_drift:
        print("version drift against teachers.lock.json:\n  " + "\n  ".join(drift)
              + "\nre-run with --allow-version-drift (reported) or --pin (re-lock)", file=sys.stderr)
        sys.exit(1)

    with open(os.path.join(out, "results.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    write_report(rows, seen, drift, out)
    if a.export_scholium:
        for (_, case), r in zip(cases, rows):
            if r["reference"] and r["reference"].get("status") == "ok":
                export_scholium(case, r["reference"], a.export_scholium)
    print("wrote", out, file=sys.stderr)


def write_report(rows, seen, drift, out):
    cjc_ver = next((r["results"]["cjc"].get("versions") for r in rows if "cjc" in r["results"]), {})
    L = [f"# Oracle report, {datetime.date.today().isoformat()}", "",
         f"Machine: `{platform.node()}`, {platform.platform()}, {platform.processor()}", "",
         f"CJC: `{json.dumps(cjc_ver)}`", "", "Teacher versions seen:", ""]
    L += [f"- **{t}**: `{json.dumps(v, sort_keys=True)}`" for t, v in sorted(seen.items())]
    if drift:
        L += ["", "**VERSION DRIFT against teachers.lock.json (run with --allow-version-drift):**", ""]
        L += [f"- {d}" for d in drift]
    mism = [r["case"] for r in rows if r["results"].get("cjc", {}).get("status") == "executor-mismatch"]
    if any(r["case"] and any("higham<=" in str(sc.get("tol", "")) for sc in r["scores"].values()) for r in rows):
        try:
            higham_pass_line("cjc", None)
        except NotImplementedError:
            L += ["", "**Note:** `higham_pass_line` is undecided; every participant is judged against the textbook bound (1.0)."]
        except Exception:
            pass
    L += ["", "## Executor parity (blocking)", "",
          ("**MISMATCH** in: " + ", ".join(mism)) if mism else "cjc-eval and cjc-mir-exec agree on every case that ran."]
    L += ["", "## Results", "",
          "Max ulp error against the mpmath double-double reference (lower is better), or agreement with the spec teacher.", "",
          "| case | tol | " + " | ".join(["cjc", "julia", "numpy", "torch", "jax", "r"]) + " |",
          "|---|---|" + "---|" * 6]
    for r in rows:
        cells = []
        for t in ["cjc", "julia", "numpy", "torch", "jax", "r"]:
            s = r["scores"].get(t)
            if s is None:
                cells.append("")
            elif "max_bound_ratio" in s:
                cells.append(("**%s** " % s["verdict"] if s["verdict"] != "within" else "") +
                             "%.3g ulp / %.2g bnd" % (s["max_ulp"], s["max_bound_ratio"]))
            elif "max_ulp" in s:
                m = s["max_ulp"]
                cells.append(("**%s** " % s["verdict"] if s["verdict"] != "within" else "") +
                             ("inf" if m == math.inf else "%.3g" % m))
            else:
                cells.append(s["verdict"])
        tol = next((sc["tol"] for sc in r["scores"].values() if "tol" in sc), "spec")
        L.append(f"| {r['case']} | {tol} | " + " | ".join(cells) + " |")
    L += ["", "## Details", ""]
    for r in rows:
        for t, s in r["scores"].items():
            if s["verdict"] not in ("within", "agree"):
                L.append(f"- `{r['case']}` / {t}: {s['verdict']} {s.get('detail', '')} {s.get('ulps', '')}")
    open(os.path.join(out, "report.md"), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
