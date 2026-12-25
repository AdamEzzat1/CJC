"""Old (dc7ef1c) against new builds, interleaved: python ab.py <dir with old/new/cli_old/cli_new.exe> [rounds]
Prints new/old time ratios (median, range), bytes per call, and whether the output bits agree."""
import os, statistics, subprocess, sys, time
D, R = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 9
ENV = dict(os.environ, CJC_BENCH_THREADS="1")
def bench(exe, case, n):
    o = subprocess.run([f"{D}/{exe}.exe", case, str(n)], capture_output=True, text=True, env=ENV).stdout.split()
    return float(o[0]), o[1], o[3]
def cli(exe, prog, _):
    t = time.perf_counter()
    o = subprocess.run([f"{D}/cli_{exe}.exe", "run", prog, "--mir-opt"], capture_output=True, text=True).stdout
    return time.perf_counter() - t, o, "-"
rows = [(bench, c, n, "old", "new") for c, n in [
    ("arrw_lang_mir", 4000), ("arrw_lang_eval", 4000), ("tset_lang_mir", 4000), ("tset_lang_eval", 4000),
    ("dot_cjc", 1000), ("dot_cjc", 1000000), ("loop_lang_mir", 100000), ("loop_lang_eval", 100000),
    ("fib_lang_mir", 18), ("fib_lang_eval", 18)]]
rows += [(bench, "loop_lang_mir", 100000, "old", "old"), (bench, "dot_cjc", 1000000, "old", "old")]
rows += [(cli, "map_scalar.cjcl", "600k", "old", "new"), (cli, "map_nested.cjcl", "300k", "old", "new"),
         (cli, "map_scalar.cjcl", "600k", "old", "old")]
print("| case | n | builds | old | new | new/old [range] | bytes old | bytes new | same output |\n|---|---|---|---|---|---|---|---|---|")
for f, c, n, a, b in rows:
    xs = []
    for r in range(R):
        if r % 2: y = f(b, c, n); x = f(a, c, n)
        else: x = f(a, c, n); y = f(b, c, n)
        xs.append((x, y))
    q = [y[0] / x[0] for x, y in xs]
    med = lambda k: statistics.median(p[k][0] for p in xs)
    print(f"| {c} | {n} | {a}, {b} | {med(0):.3e} s | {med(1):.3e} s | {statistics.median(q):.4g} [{min(q):.4g}-{max(q):.4g}] "
          f"| {xs[0][0][2]} | {xs[0][1][2]} | {all(x[1] == y[1] and x[1] for x, y in xs)} |", flush=True)
