#!/usr/bin/env python3
"""Which part of each crate the fuzzer reaches.

  python fuzz/difffuzz/coverage.py --target DIR --out report.md [--programs N] [--seed N]

Builds cjc-difffuzz with coverage counters into DIR, runs every profile, and
reports lines per crate and per profile. Needs llvm-profdata and llvm-cov of the
LLVM version that rustc uses: the `llvm-tools` component of any toolchain, or
--llvm DIR.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# (name, arguments, share of --programs)
RUNS = [
    ("mixed", ["run", "--profile", "mixed"], 1),
    ("scalar", ["run", "--profile", "scalar"], 1),
    ("tensor", ["run", "--profile", "tensor"], 1),
    ("parallel", ["run", "--profile", "parallel"], 0.05),
    ("stats", ["run", "--profile", "stats"], 1),
    ("teacher", ["cases", "--profile", "teacher", "--out", os.devnull], 1),
    ("tidy", ["cases", "--profile", "tidy", "--out", os.devnull], 1),
    ("grad", ["grad", "--out", os.devnull], 1),
]


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", **kw)
    return r


def llvm_tools(given):
    major = re.search(r"LLVM version: (\d+)", run(["rustc", "-vV"]).stdout).group(1)
    home = os.environ.get("RUSTUP_HOME") or os.path.join(os.path.expanduser("~"), ".rustup")
    for d in [given] if given else sorted(glob.glob(os.path.join(home, "toolchains", "*", "lib", "rustlib", "*", "bin"))):
        for ext in ("", ".exe"):
            cov = os.path.join(d, "llvm-cov" + ext)
            if os.path.exists(cov) and re.search(rf"LLVM version {major}\.", run([cov, "--version"]).stdout):
                return cov, os.path.join(d, "llvm-profdata" + ext)
    sys.exit(f"no llvm-cov for LLVM {major}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--programs", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--llvm")
    args = ap.parse_args()
    cov, profdata = llvm_tools(args.llvm)
    target = os.path.abspath(args.target)
    env = dict(os.environ, CARGO_TARGET_DIR=target, RUSTFLAGS="-Cinstrument-coverage")
    host = re.search(r"host: (\S+)", run(["rustc", "-vV"]).stdout).group(1)
    # --target keeps the counters out of build scripts.
    built = run(["cargo", "build", "--release", "--target", host, "-p", "cjc-difffuzz"], env=env, cwd=ROOT)
    if built.returncode:
        sys.exit(built.stderr[-2000:])
    exe = os.path.join(target, host, "release", "cjc-difffuzz" + (".exe" if os.name == "nt" else ""))

    def one(job):
        name, cmd, share = job
        raw = os.path.join(target, f"{name}.profraw")
        count = max(1, int(args.programs * share))
        r = run([exe, *cmd, "--seed", str(args.seed), "--count", str(count)], env=dict(os.environ, LLVM_PROFILE_FILE=raw))
        if r.returncode:
            return name, count, None, (r.stdout + r.stderr)[:500]
        merged = raw[:-3] + "data"
        for cmd in ([profdata, "merge", "-sparse", raw, "-o", merged],):
            m = run(cmd)
            if m.returncode:
                return name, count, None, m.stderr[:500]
        return name, count, merged, ""

    def lines(profiles):
        merged = os.path.join(target, "merged.profdata")
        run([profdata, "merge", "-sparse", *profiles, "-o", merged], check=True)
        r = run([cov, "export", "--summary-only", f"--instr-profile={merged}", exe], check=True)
        out = {}
        for f in json.loads(r.stdout)["data"][0]["files"]:
            m = re.search(r"[\\/]crates[\\/]([^\\/]+)[\\/]src[\\/](.+)$", f["filename"])
            if m:
                s = f["summary"]
                out[m.group(1), m.group(2).replace("\\", "/")] = (
                    s["lines"]["count"], s["lines"]["covered"], s["functions"]["count"], s["functions"]["covered"])
        return out

    with ThreadPoolExecutor(args.jobs) as pool:
        runs = list(pool.map(one, RUNS))
    for name, _, data, why in runs:
        if data is None:
            sys.exit(f"{name} failed: {why}")
    total = lines([d for _, _, d, _ in runs])
    each = {name: lines([d]) for name, _, d, _ in runs}

    def crates(files):
        t = defaultdict(lambda: [0] * 4)
        for (c, _), v in files.items():
            t[c] = [a + b for a, b in zip(t[c], v)]
        return t

    pct = lambda a, b: f"{100 * a / b:.0f}%" if b else "-"
    by = {name: crates(f) for name, f in each.items()}
    names = [r[0] for r in runs]
    text = [f"Seeds from {args.seed}: " + ", ".join(f"{n} {c}" for n, c, _, _ in runs) + " programs.", "",
            "Only crates that are linked into the fuzzer appear. Unit tests are not counted.", "",
            "| Crate | Lines | Reached | Functions reached | " + " | ".join(names) + " |",
            "|---|---|---|---|" + "---|" * len(names)]
    for c, v in sorted(crates(total).items()):
        text.append(f"| `{c}` | {v[0]} | {pct(v[1], v[0])} | {pct(v[3], v[2])} | "
                    + " | ".join(pct(by[n][c][1], by[n][c][0]) for n in names) + " |")
    text += ["", "## Files with the most lines never reached", "", "| File | Lines | Reached | Never reached |", "|---|---|---|---|"]
    for (c, f), v in sorted(total.items(), key=lambda i: i[1][1] - i[1][0])[:25]:
        text.append(f"| `{c}/src/{f}` | {v[0]} | {pct(v[1], v[0])} | {v[0] - v[1]} |")
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(text) + "\n")
    print("\n".join(text))


main()
