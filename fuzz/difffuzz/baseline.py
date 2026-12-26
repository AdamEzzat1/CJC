#!/usr/bin/env python3
"""How many programs the fuzzer needs until it finds a known fault.

  python fuzz/difffuzz/baseline.py EXE --faults a,b,c --out report.md
  python fuzz/difffuzz/baseline.py EXE --faults a,b,c --guide rare --out report.md    the same for `evolve`
  python fuzz/difffuzz/baseline.py EXE --cost 20000 --out report.md    what a program costs; run it alone

EXE is a cjc-difffuzz with switchable faults (env MUTANT). Every fault is searched
from several starts that share no program. The count depends only on the seeds, not
on the machine or its load, so another search can be compared with it.
"""
import argparse
import ctypes
import os
import re
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("exe")
ap.add_argument("--faults", default="")
ap.add_argument("--cost", type=int, default=0, metavar="PROGRAMS")
ap.add_argument("--out", required=True)
ap.add_argument("--profile", default="all")
ap.add_argument("--guide", choices=["rare", "any", "none"], help="run `evolve` with this guide, not `run`")
ap.add_argument("--seed", type=int, default=200_000_000)
ap.add_argument("--starts", type=int, default=20)
ap.add_argument("--cap", type=int, default=4000, help="programs per start")
ap.add_argument("--jobs", type=int, default=4)
args = ap.parse_args()


def cpu_seconds(proc):
    """User and kernel time of a finished process, all threads (Windows)."""
    t = [ctypes.c_uint64() for _ in range(4)]
    if not ctypes.windll.kernel32.GetProcessTimes(ctypes.c_void_p(int(proc._handle)), *map(ctypes.byref, t)):
        raise ctypes.WinError()
    return (t[2].value + t[3].value) / 1e7


def cost():
    grad = args.out + ".graphs"
    runs = [("run", p, n) for p, n in [("mixed", args.cost), ("scalar", args.cost), ("tensor", args.cost),
                                       ("parallel", max(args.cost // 50, 1)), ("all", args.cost)]]
    rows = ["| Search | Programs | CPU s | Wall s | Programs per CPU-hour | Kinds of disagreement |", "|---|---|---|---|---|---|"]
    for cmd, name, n in runs + [("grad", "gradients", args.cost)]:
        how = ["--profile", name, "--no-shrink"] if cmd == "run" else ["--out", grad]
        start = time.perf_counter()
        p = subprocess.Popen([args.exe, cmd, *how, "--seed", str(args.seed), "--count", str(n)],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
        out = p.communicate()[0]
        wall, cpu = time.perf_counter() - start, cpu_seconds(p)
        kinds = re.search(r"(\d+) (?:distinct disagreements|new kinds of disagreement)", out)
        if not kinds:
            raise SystemExit(f"{name}: exit code {p.returncode}\n{out[-800:]}")
        rows.append(f"| {name} | {n} | {cpu:.1f} | {wall:.1f} | {n / cpu * 3600:.0f} | {kinds[1]} |")
        print(rows[-1], flush=True)
    if os.path.exists(grad):
        os.remove(grad)
    return [f"Seeds from {args.seed}, one process at a time.", ""] + rows


def search(job):
    fault, k = job
    start = args.seed + k * args.cap
    how = ["evolve", "--guide", args.guide] if args.guide else ["run", "--profile", args.profile]
    r = subprocess.run([args.exe, *how, "--first", "--seed", str(start), "--count", str(args.cap)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", env=dict(os.environ, MUTANT=fault))
    # `evolve` counts programs from 0, `run` names the seed.
    hit = re.search(r"^(?:#0 .* first seed|@found) (\d+)", r.stdout, re.M)
    if r.returncode != (1 if hit else 0):
        raise SystemExit(f"{fault}, start {start}: exit code {r.returncode}\n{r.stdout[-500:]}{r.stderr[-500:]}")
    return fault, int(hit[1]) - (0 if args.guide else start) + 1 if hit else None


def faults():
    names = ["none"] + args.faults.split(",")
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(search, [(f, k) for f in names for k in range(args.starts)]))
    text = [f"{f'Search `evolve --guide {args.guide}`' if args.guide else f'Profile `{args.profile}`'}, {args.starts} starts of at most {args.cap} programs, seeds from {args.seed}.",
            "Median and range are programs until the first disagreement. A start without one counts as over the cap.", "",
            "| Fault | Found | Median | Range |", "|---|---|---|---|"]
    for f in names:
        n = [x for g, x in results if g == f]
        found = [x for x in n if x]
        all_ = sorted(x or float("inf") for x in n)
        show = lambda x: f"{x:g}" if x < float("inf") else f"over {args.cap}"
        text.append(f"| `{f}` | {len(found)} of {len(n)} | {show(statistics.median_low(all_))} | {show(all_[0])} to {show(all_[-1])} |")
    return text


text = cost() if args.cost else faults()
with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(text) + "\n")
print("\n".join(text))
