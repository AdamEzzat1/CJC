"""Phase 1 step 6 mutation checks (docs/program/PHASE1-STEP6-DESIGN.md, D4).

Each mutation plants a schedule-dependence bug. It must make the property suite
(`tests/prop_tests/determinism_props.rs`) or `cjc-detcheck` fail. Every file is
restored from a byte copy afterwards and checked against git.

Run from the worktree root:  python -I bench_results/phase1_step6/mutations.py <target-dir>
"""

import json
import os
import re
import subprocess
import sys

TARGET = sys.argv[1]
ENV = dict(os.environ, CARGO_TARGET_DIR=TARGET)

SCHED = "crates/cjc-runtime/src/schedule.rs"
TREE = "crates/cjc-runtime/src/fixed_tree.rs"
ACC = "crates/cjc-runtime/src/accumulator.rs"
PHILOX = "crates/cjc-repro/src/philox.rs"

MUTATIONS = [
    (
        "M1 reduce_units collects in completion order (rayon path)",
        SCHED,
        "(0..n).into_par_iter().map(&map).collect()",
        "{ let v = std::sync::Mutex::new(Vec::new()); (0..n).into_par_iter().for_each(|u| { let r = map(u); v.lock().unwrap().push(r); }); v.into_inner().unwrap() }",
    ),
    (
        "M2 reduce_units left-folds when more than one thread may run",
        SCHED,
        "    // 2. The tree, not the threads, decides the parentheses.\n",
        "    if max_concurrency() > 1 { let mut it = values.iter(); let first = it.next()?.clone(); return Some(it.fold(first, |a, b| combine(&a, b))); }\n",
    ),
    (
        # Run 1 crashed (out-of-bounds SIMD read); this version keeps the wrong
        # unit in range and the same length, so it fails an assertion instead.
        "M3 for_each_unit numbers units in start order (rayon path)",
        SCHED,
        "                .for_each(|(unit, slice)| body(unit, slice));",
        "                .for_each(|(unit, slice)| { let u2 = started.fetch_add(1, std::sync::atomic::Ordering::SeqCst) % p.units(); let u = if p.range(u2).len() == slice.len() { u2 } else { unit }; body(u, slice) });",
    ),
    (
        # Same in-bounds rule as M3, inside the matmul kernel body.
        "M4 matmul band offset from start order (kernel body)",
        TREE,
        "                matmul_band(a, b, band, bi * BAND, rows, n, k, isa);",
        "                let b2 = started.fetch_add(1, std::sync::atomic::Ordering::SeqCst) % bands.units(); let bi = if bands.range(b2).len() == band.len() { b2 } else { bi };\n                matmul_band(a, b, band, bi * BAND, rows, n, k, isa);",
    ),
    (
        "M5 binned merge rounds the other side first",
        ACC,
        "    pub fn merge(&mut self, other: &BinnedAccumulatorF64) {\n",
        "    pub fn merge(&mut self, other: &BinnedAccumulatorF64) {\n        { let v = other.finalize(); let s = self.finalize(); *self = BinnedAccumulatorF64::new(); self.add(s + v); return; }\n",
    ),
    (
        "M6 Philox fill ignores its start offset",
        PHILOX,
        "*x = self.uniform_at(start + i as u64);",
        "*x = self.uniform_at(i as u64);",
    ),
]

# Statics some mutations need, appended to the mutated file.
# Second edits some mutations need (old, new) in the same file.
SECOND = {
    "M3": ("            out.par_chunks_mut(p.unit_len())",
           "            let started = std::sync::atomic::AtomicUsize::new(0);\n            out.par_chunks_mut(p.unit_len())"),
    "M4": ("            crate::schedule::for_each_unit(&bands, &mut c, |bi, band| {",
           "            let started = std::sync::atomic::AtomicUsize::new(0);\n            crate::schedule::for_each_unit(&bands, &mut c, |bi, band| {"),
}

EXTRA = {
    "M3": None,
    "M4": None,
}


def run(cmd):
    p = subprocess.run(cmd, env=ENV, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return p.returncode, p.stdout + p.stderr


def props():
    code, out = run(["cargo", "test", "--release", "--test", "prop_tests", "determinism_props"])
    if "error[" in out or "error:" in out and "could not compile" in out:
        return "DID NOT COMPILE: " + next((l for l in out.splitlines() if l.startswith("error")), "?")
    failed = sorted(set(re.findall(r"determinism_props::(\w+)", "\n".join(l for l in out.splitlines() if "FAILED" in l or "panicked" in l))))
    summary = next((l for l in out.splitlines() if l.startswith("test result")), "no result")
    return f"{summary.split(';')[0]}; {summary.split(';')[1].strip() if ';' in summary else ''} -> failing: {', '.join(failed) or 'none'}"


def detcheck():
    code, out = run(["cargo", "run", "-q", "--release", "-p", "cjc-detcheck", "--", "--cases", "4", "--json"])
    verdicts = []
    for line in out.splitlines():
        if line.startswith("{"):
            d = json.loads(line)
            f = d["evidence"].get("first_failure")
            verdicts.append(f"{d['check'].split('.')[1]}={d['verdict']}" + (f"({f['kernel']})" if f else ""))
    return f"exit {code}: " + " ".join(verdicts)


def main():
    results = []
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    for label, path, old, new in MUTATIONS:
        if only and label.split()[0] not in only:
            continue
        original = open(path, "rb").read()
        text = original.decode("utf-8")
        if "\r\n" in text:
            old, new = old.replace("\n", "\r\n"), new.replace("\n", "\r\n")
        if text.count(old) != 1:
            print(f"{label} -> MUTATION DID NOT APPLY ({text.count(old)} matches)", flush=True)
            continue
        text = text.replace(old, new)
        key = label.split()[0]
        if SECOND.get(key):
            o2, n2 = SECOND[key]
            assert text.count(o2) == 1, (key, text.count(o2))
            text = text.replace(o2, n2)
        if EXTRA.get(key):
            xpath, xtext = EXTRA[key]
            assert xpath == path
            text += xtext
        try:
            open(path, "wb").write(text.encode("utf-8"))
            line = f"{label}\n    props:    {props()}\n    detcheck: {detcheck()}"
        finally:
            open(path, "wb").write(original)
        print(line, flush=True)
        results.append(line)
    # schedule.rs carries this step's own (uncommitted) hook, so compare bytes, not git.
    print("restored (accumulator, fixed_tree, philox clean vs git):",
          subprocess.run(["git", "diff", "--quiet", "--", TREE, ACC, PHILOX]).returncode == 0, flush=True)


main()
