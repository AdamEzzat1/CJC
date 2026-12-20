"""Trace real disagreements to the commit that fixed them.

trace_fixes.py DIR COUNT SEED: DIR holds h_<commit>.exe, today's fuzzer built on the crates of each
commit, oldest first in COMMITS. A program belongs to the last fix before it passes for good."""
import re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
COMMITS = "ce35d09 cc85285 0ac30d0 fc6c6c0 ed3b84a 8ce3663 ede8bc6 87359bb".split()
d, count, seed0 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])

def failing(job):
    """Every failing seed: restart after each first hit."""
    commit, lo, hi = job
    out, s = set(), lo
    while s < hi:
        r = subprocess.run([f"{d}/h_{commit}.exe", "run", "--first", "--profile", "all", "--seed", str(s), "--count", str(hi - s)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        m = re.search(r"^#0 .* first seed (\d+)", r.stdout, re.M)
        if r.returncode != (1 if m else 0):
            raise SystemExit(f"{commit} at {s}: exit code {r.returncode} {r.stderr[-300:]}")
        if not m:
            break
        out.add(int(m[1])); s = int(m[1]) + 1
    return commit, out

step = 500
jobs = [(c, s, min(s + step, seed0 + count)) for c in COMMITS for s in range(seed0, seed0 + count, step)]
bad = {c: set() for c in COMMITS}
with ThreadPoolExecutor(3) as pool:
    for c, s in pool.map(failing, jobs):
        bad[c] |= s
print(f"Profile `all`, {count} programs from seed {seed0}, the same programs on the code of every commit.\n")
print("| Code at | Programs that disagree |\n|---|---|")
for c in COMMITS:
    print(f"| `{c}` | {len(bad[c])} |")
print("\n| Fixed by | Programs | First after (programs) |\n|---|---|---|")
for before, after in zip(COMMITS, COMMITS[1:]):
    i = COMMITS.index(after)
    later = set().union(*(bad[c] for c in COMMITS[i:]))
    mine = bad[before] - later
    print(f"| `{after}` | {len(mine)} | {min(mine) - seed0 + 1 if mine else '-'} |")
print(f"\nStill failing at the last commit: {sorted(bad[COMMITS[-1]])[:10]}")
