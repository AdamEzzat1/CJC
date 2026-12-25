"""Step 2 before and after the array_push order fix, interleaved: python push.py <dir with cli_new/cli_fix.exe> [rounds]"""
import statistics, subprocess, sys, time
D, R = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 11
def run(exe, flags):
    t = time.perf_counter()
    o = subprocess.run([f"{D}/cli_{exe}.exe", "run", "push.cjcl", *flags], capture_output=True, text=True).stdout
    return time.perf_counter() - t, o
print("| mode | builds | before | after | after/before [range] | same output |\n|---|---|---|---|---|---|")
for mode, flags, a, b in [("MIR", ["--mir-opt"], "new", "fix"), ("eval", [], "new", "fix"), ("MIR", ["--mir-opt"], "new", "new"), ("eval", [], "new", "new")]:
    xs = []
    for r in range(R):
        if r % 2: y = run(b, flags); x = run(a, flags)
        else: x = run(a, flags); y = run(b, flags)
        xs.append((x, y))
    q = [y[0] / x[0] for x, y in xs]
    print(f"| {mode} | {a}, {b} | {statistics.median(x[0] for x, _ in xs):.3f} s | {statistics.median(y[0] for _, y in xs):.3f} s | "
          f"{statistics.median(q):.3f} [{min(q):.3f}-{max(q):.3f}] | {all(x[1] == y[1] == '1000000' + chr(10) for x, y in xs)} |", flush=True)
