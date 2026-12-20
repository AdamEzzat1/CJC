"""Judge grouped medians, quantiles and IQRs with NumPy (docs/journal/0031).

  MEDIAN_OUT=cases.txt MEDIAN_CASES=100000 cargo test --release --test group_median
  python oracles/medians.py cases.txt
"""

import math
import re
import sys

import numpy as np


def same(a, b):
    return (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)


total = wrong = panics = 0
first = None
for line in open(sys.argv[1]):
    cells, p, got = line.rstrip("\n").split("|")
    values = [float(x) for x in cells.strip("[]").split(",")]
    q = [float(x) for x in np.quantile(values, [0.5, float(p), 0.25, 0.75])]
    want = [float(np.median(values)), q[1], q[3] - q[2], float(np.median(values)), q[1]]
    total += 1
    if got == "None":
        panics += 1
        continue
    got = [float(x) for x in re.findall(r"-?[\d.]+(?:e-?\d+)?|NaN", got)]
    if len(got) != 5:
        sys.exit(f"cannot read {line!r}")
    if not all(map(same, got, want)):
        wrong += 1
        first = first or f"{values} p={p}: cjc {got}, numpy {want}"
print(f"{total} groups, NumPy {np.__version__}: {wrong} differ, {panics} panic")
if first:
    print(first)
sys.exit(bool(wrong or panics))
