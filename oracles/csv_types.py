#!/usr/bin/env python3
"""Judge the CSV reader's column types and values against pandas.

  python oracles/csv_types.py CJCL [--count N] [--seed N]

One CJC rule differs from pandas by design and is applied here: a boolean column with
a missing cell becomes 1, 0 and NaN, where pandas keeps objects. Integers that need
more than 53 bits are left to tests/missing_cells.rs.

Exit code: 0 all equal, 1 a difference.
"""
import argparse
import io
import math
import os
import random
import subprocess
import sys
import tempfile

import pandas as pd

CELLS = {
    "small": lambda r: str(r.choice([0, 1])),
    "int": lambda r: str(r.randint(-50, 50)),
    "float": lambda r: repr(round(r.uniform(-9, 9), r.randint(1, 12))),
    "exp": lambda r: repr(r.uniform(1, 9) * 10.0 ** r.randint(-30, 30)),
    "bool": lambda r: r.choice(["true", "false"]),
    "text": lambda r: r.choice(["ant", "b c", "Dog", "x1", "-"]),
}


def column(r, rows):
    kinds = r.sample(sorted(CELLS), r.choice([1, 1, 1, 2]))
    blank = r.choice([0, 0, 0.3])
    return ["" if r.random() < blank else CELLS[r.choice(kinds)](r) for _ in range(rows)]




def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cjcl")
    ap.add_argument("--count", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    r = random.Random(args.seed)
    src, want = [], []
    for i in range(args.count):
        rows = r.randint(1, 6)
        cells = column(r, rows)
        text = "k,v\n" + "".join(f"k,{c}\n" for c in cells)
        s = pd.read_csv(io.StringIO(text), keep_default_na=False, na_values={"v": [""]}, float_precision="round_trip")["v"]
        if s.isna().all():
            kind, values = "Str", [""] * rows
        elif s.dtype == bool:
            kind, values = "Bool", [str(x).lower() for x in s]
        elif s.dtype.kind == "i":
            kind, values = "Int", [float(x) for x in s]
        elif s.dtype.kind == "f":
            kind, values = "Float", list(s)
        elif {c for c in cells if c} <= {"true", "false"}:
            kind, values = "Float", [{"true": 1.0, "false": 0.0}.get(c, math.nan) for c in cells]
        else:
            kind, values = "Str", cells
        src.append(f'let d{i} = Csv.parse("{text}").view(); let c{i} = d{i}.column("v");'.replace("\n", "\\n"))
        src.append(f'print(d{i}.dtypes().v); ' + " ".join(f"print(c{i}[{j}]);" for j in range(rows)))
        want.append((cells, kind, values))
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "cases.cjcl")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(src) + "\n")
        out = subprocess.run([args.cjcl, "run", path], capture_output=True, text=True, encoding="utf-8")
    got = iter(out.stdout.split("\n"))
    wrong, example = 0, None
    for cells, kind, values in want:
        mine_kind, mine = next(got, "?"), [next(got, "?") for _ in cells]
        number = kind in ("Int", "Float")
        same = mine_kind == kind and all(
            (m.lower() == "nan" if math.isnan(v) else m.lower() != "nan" and float(m) == v) if number else m == v
            for m, v in zip(mine, values))
        if not same:
            wrong += 1
            if example is None or len(cells) < len(example[0]):
                example = (cells, mine_kind, mine, kind, values)
    print(f"pandas {pd.__version__}, seed {args.seed}: {wrong} of {args.count} columns differ")
    if example:
        print("  cells {}\n    CJC {} {}\n    pandas {} {}".format(*example))
    if out.returncode:
        print(out.stderr[-400:])
    return 1 if wrong or out.returncode else 0


if __name__ == "__main__":
    sys.exit(main())
