#!/usr/bin/env python3
"""Phase 0 baseline benchmark driver (jestyr-readiness methodology + cjc-ab-bench).

  python bench/baseline/run.py [--rounds 7] [--quick] [--out DIR]

1. Records the environment: CPU, cores, OS, rustc, Julia, CJC commit and dirty state, machine
   load (competing rustc/cargo/julia processes), CPU clock (current vs max, a throttling proxy),
   the power plan, a thermal-zone reading if Windows exposes one without admin rights (usually
   it does not, and that is recorded), and CJC's own thread/thermal policy for the run.
2. A/A test: the same binary and case as both A and B, interleaved. The spread of the A/B
   ratio is the harness noise floor. A pair comparison is reported as a difference only if
   its ratio interval excludes 1 +/- noise floor.
3. Pairs: CJC vs idiomatic Rust (same rustc/LLVM, same release profile) and CJC vs Julia,
   interleaved process by process with alternating order, median of paired ratios and its
   range (cjc-ab-bench), plus a bootstrap 95% interval of the median ratio.
4. Re-runs the A/A test at the end (drift check).

Output: bench_results/baseline/<date>_<machine>/{results.json, report.md}
"""
import argparse
import datetime
import json
import os
import platform
import random
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
EXE = os.path.join(ROOT, "target", "release", "baseline" + (".exe" if os.name == "nt" else ""))
JULIA = os.environ.get("JULIA", "julia")
JL = os.path.join(HERE, "julia", "kernels.jl")

# (family, n, cjc case, [(teacher label, teacher case)], same_algorithm_as_rust)
PAIRS = [
    ("sum", 1_000_000, "sum_cjc", [("rust", "sum_rust"), ("julia", "sum_julia")], False),
    ("sum", 1_000, "sum_cjc", [("rust", "sum_rust"), ("julia", "sum_julia")], False),
    ("dot", 1_000_000, "dot_cjc", [("rust", "dot_rust"), ("julia", "dot_julia")], False),
    ("matmul", 32, "matmul_cjc", [("rust", "matmul_rust"), ("julia", "matmul_julia")], False),
    ("matmul", 64, "matmul_cjc", [("rust", "matmul_rust"), ("julia", "matmul_julia")], True),
    ("matmul", 128, "matmul_cjc", [("rust", "matmul_rust"), ("julia", "matmul_julia")], True),
    ("matmul", 256, "matmul_cjc", [("rust", "matmul_rust"), ("julia", "matmul_julia")], False),
    ("exp", 1_000_000, "exp_cjc", [("rust", "exp_rust"), ("julia", "exp_julia")], False),
    ("loop", 100_000, "loop_lang_mir", [("rust", "loop_rust"), ("julia", "loop_julia")], True),
    ("loop", 100_000, "loop_lang_eval", [("rust", "loop_rust")], True),
]
AA_CASES = [("sum_rust", 1_000_000), ("matmul_cjc", 128)]


def sh(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, shell=isinstance(cmd, str))
        return (p.stdout or p.stderr).strip()
    except Exception as e:  # environment probes must never stop the benchmark
        return f"unavailable: {e}"


def ps(cmd):
    return sh(["powershell", "-NoProfile", "-Command", cmd]) if os.name == "nt" else "n/a"


def environment():
    load = ps("(Get-Process | Where-Object { $_.ProcessName -match '^(rustc|cargo|julia|cjc|cjcl)$' } "
              "| Group-Object ProcessName | ForEach-Object { $_.Name + '=' + $_.Count }) -join ','")
    return {
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "machine": platform.node(),
        "os": platform.platform(),
        "cpu": ps("(Get-CimInstance Win32_Processor).Name"),
        "cores_logical": os.cpu_count(),
        "cpu_clock_mhz_current_max": ps("$p = Get-CimInstance Win32_Processor; \"$($p.CurrentClockSpeed)/$($p.MaxClockSpeed)\""),
        "cpu_load_pct": ps("(Get-CimInstance Win32_Processor).LoadPercentage"),
        "power_plan": sh("powercfg /getactivescheme") if os.name == "nt" else "n/a",
        "thermal_zone": ps("try { (Get-CimInstance -Namespace root/wmi -ClassName MSAcpi_ThermalZoneTemperature "
                           "-ErrorAction Stop | ForEach-Object { ($_.CurrentTemperature / 10 - 273.15).ToString('0.0') + 'C' }) -join ',' } "
                           "catch { 'unavailable without admin: ' + $_.Exception.Message.Split([char]10)[0] }"),
        "competing_processes": load or "none",
        "rustc": sh(["rustc", "-V"]),
        "julia": sh([JULIA, "--version"]),
        "cjc_commit": sh(["git", "-C", ROOT, "rev-parse", "HEAD"]),
        "cjc_crates_dirty": sh(["git", "-C", ROOT, "status", "--porcelain", "crates"]) != "",
        "cjc_thread_policy": "default RuntimePolicy (ThermalMode::Balanced = cores/2); no --threads flag. "
                             "All sizes here except matmul 256 (parallel feature, Kahan row-parallel path) run single-threaded.",
        "build_profile": "release, lto = true, codegen-units = 1 (same as root Cargo.toml:158-160); target x86_64 baseline (no target-cpu)",
    }


def run_case(case, n):
    if case.endswith("_julia"):
        cmd = [JULIA, "--startup-file=no", JL, case, str(n)]
    else:
        cmd = [EXE, case, str(n)]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=900).stdout.strip().splitlines()[-1]
    secs, h, allocs = out.split()
    return float(secs), h, allocs


def interleave(a, b, n, rounds):
    """Alternating order per round; returns per-round (a_secs, b_secs, ratio a/b) and hashes."""
    rows, hashes = [], set()
    for r in range(rounds):
        order = [("a", a), ("b", b)] if r % 2 == 0 else [("b", b), ("a", a)]
        got = {}
        for tag, case in order:
            s, h, al = run_case(case, n)
            got[tag] = (s, h, al)
        rows.append((got["a"][0], got["b"][0], got["a"][0] / got["b"][0]))
        hashes.add((got["a"][1], got["b"][1]))
    return rows, hashes, got["a"][2], got["b"][2]


def boot_ci(ratios, reps=2000):
    rnd = random.Random(20261213)
    meds = sorted(statistics.median(rnd.choices(ratios, k=len(ratios))) for _ in range(reps))
    return meds[int(0.025 * reps)], meds[int(0.975 * reps) - 1]


def aa(rounds):
    res = {}
    for case, n in AA_CASES:
        rows, hashes, _, _ = interleave(case, case, n, rounds)
        ratios = [r[2] for r in rows]
        res[f"{case}@{n}"] = {"median_ratio": statistics.median(ratios), "min": min(ratios),
                              "max": max(ratios), "ci95": boot_ci(ratios),
                              "deterministic_output": len({h for pair in hashes for h in pair}) == 1}
    # noise floor = worst half-width of the A/A ratio range, as a fraction
    floor = max(max(abs(v["max"] - 1), abs(v["min"] - 1)) for v in res.values())
    return res, floor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--quick", action="store_true", help="3 rounds, smaller pair list (harness check only)")
    ap.add_argument("--out")
    a = ap.parse_args()
    rounds = 3 if a.quick else a.rounds
    pairs = PAIRS[:3] if a.quick else PAIRS
    out = a.out or os.path.join(ROOT, "bench_results", "baseline",
                                datetime.date.today().isoformat() + "_" + platform.node())
    os.makedirs(out, exist_ok=True)

    env_before = environment()
    print("A/A (start)...", file=sys.stderr)
    aa_start, floor_start = aa(rounds)
    results = []
    for fam, n, cjc, teachers, same_alg in pairs:
        for label, tcase in teachers:
            print(f"{fam} n={n}: {cjc} vs {tcase}", file=sys.stderr)
            rows, hashes, a_allocs, b_allocs = interleave(cjc, tcase, n, rounds)
            ratios = [r[2] for r in rows]
            lo, hi = boot_ci(ratios)
            results.append({
                "family": fam, "n": n, "cjc_case": cjc, "teacher": label, "teacher_case": tcase,
                "cjc_med_s": statistics.median(r[0] for r in rows),
                "teacher_med_s": statistics.median(r[1] for r in rows),
                "ratio_med": statistics.median(ratios), "ratio_min": min(ratios), "ratio_max": max(ratios),
                "ratio_ci95": [lo, hi], "cjc_allocs_per_call": a_allocs, "teacher_allocs_per_call": b_allocs,
                "cjc_output_stable": len({h[0] for h in hashes}) == 1,
                "bits_equal_teacher": (len(hashes) == 1 and next(iter(hashes))[0] == next(iter(hashes))[1]),
                "same_algorithm": same_alg and label == "rust",
            })
    print("A/A (end)...", file=sys.stderr)
    aa_end, floor_end = aa(rounds)
    floor = max(floor_start, floor_end)
    for r in results:
        lo, hi = r["ratio_ci95"]
        r["verdict"] = ("within noise" if (lo <= 1 + floor and hi >= 1 - floor)
                        else ("CJC slower" if lo > 1 else "CJC faster"))
    doc = {"env_start": env_before, "env_end": environment(), "rounds": rounds,
           "aa_start": aa_start, "aa_end": aa_end, "noise_floor": floor, "results": results}
    json.dump(doc, open(os.path.join(out, "results.json"), "w"), indent=1)
    write_report(doc, out)
    print("wrote", out, file=sys.stderr)


def write_report(d, out):
    e = d["env_start"]
    L = [f"# Baseline benchmark, {e['date']}", "",
         "Method: `bench/baseline/run.py` (jestyr-readiness A/A noise floor + cjc-ab-bench interleaved paired ratios). "
         f"{d['rounds']} interleaved rounds per pair, alternating order; each sample is the in-process median of 9 batches (~50 ms each).", "",
         "## Environment (start of run)", ""]
    L += [f"- **{k}**: `{v}`" for k, v in e.items()]
    L += ["", f"- **competing processes at end**: `{d['env_end']['competing_processes']}`, "
              f"CPU clock at end `{d['env_end']['cpu_clock_mhz_current_max']}`", "",
          "## Noise floor (A/A)", "",
          "| case | when | median A/B | range | 95% CI of median | output bit-stable |", "|---|---|---|---|---|---|"]
    for when, block in (("start", d["aa_start"]), ("end", d["aa_end"])):
        for k, v in block.items():
            L.append(f"| {k} | {when} | {v['median_ratio']:.3f} | {v['min']:.3f}-{v['max']:.3f} | "
                     f"{v['ci95'][0]:.3f}-{v['ci95'][1]:.3f} | {v['deterministic_output']} |")
    L += ["", f"**Noise floor: ±{100 * d['noise_floor']:.1f}%** (worst A/A deviation from 1.0). "
              "A ratio counts as a difference only if its whole 95% interval lies outside 1 ± floor.", "",
          "## CJC vs teachers (ratio = CJC time / teacher time; > 1 means CJC is slower)", "",
          "| family | n | CJC case | teacher | CJC median | teacher median | ratio median [range] | 95% CI | verdict | CJC allocs/call | bits = rust |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in d["results"]:
        be = ("yes" if r["bits_equal_teacher"] else "no") if r["teacher"] == "rust" else "n/a"
        L.append(f"| {r['family']} | {r['n']} | {r['cjc_case']} | {r['teacher']} | {r['cjc_med_s']:.3e} s | "
                 f"{r['teacher_med_s']:.3e} s | {r['ratio_med']:.2f} [{r['ratio_min']:.2f}-{r['ratio_max']:.2f}] | "
                 f"{r['ratio_ci95'][0]:.2f}-{r['ratio_ci95'][1]:.2f} | {r['verdict']} | {r['cjc_allocs_per_call']} | {be} |")
    L += ["", "## Known limits", "",
          "- One Windows machine, one session; no CPU pinning (Windows has no `taskset` equivalent used here); turbo and SMT not controlled.",
          "- No hardware temperature sensor is readable without admin rights; CPU clock current/max is recorded as a throttling proxy.",
          "- Julia `dot` and `matmul` call OpenBLAS (1 thread); Julia `sum` is pairwise SIMD. Those are different algorithms from CJC's exact/Kahan paths: the ratio measures the determinism tax plus implementation quality, not one alone.",
          "- Rust teacher kernels are naive but idiomatic (what rustc/LLVM does with straightforward code under strict IEEE semantics); they are not BLAS.",
          "- `sum_rust` and `dot_rust` are not order-invariant; CJC's are (sum) or partly (dot). Correctness differences are measured in `oracles/`, not here."]
    open(os.path.join(out, "report.md"), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
