"""The reference for `lib/blas` (docs/program/BLAS-DESIGN.md, section 7). Writes blas.txt beside it,
and a shorter list into lib/blas/certs/references.txt.

An own version of the kernels in plain Python floats, written from the description, not from the Rust
code. Before a line is written, its error is compared with the proved bound in exact fractions.

Lines, all numbers as 16 hex digits:
  dot K | x | y | vdot entry      entry: what gemm and gemv must give for this row and column
  axpy | a | x | y | result
  csr KIND COLS | values | columns | starts | x | result      columns and starts are whole numbers
  roundings k m                   m: counted in the sum itself, not computed by a formula
"""
import math, random, struct
from fractions import Fraction as F
from pathlib import Path

U, TINY = F(1, 2**53), F(1, 2**1075)
hexa = lambda v: struct.pack(">d", v).hex()
row = lambda l: " ".join(map(hexa, l))


def tree(items, add):
    if len(items) == 1:
        return items[0]
    left = 1
    while left * 2 < len(items):
        left *= 2
    return add(tree(items[:left], add), tree(items[left:], add))


def entry(products, zero, add):
    if not products:
        return zero
    sums = []
    for i in range(0, len(products), 64):
        s = zero
        for p in products[i:i + 64]:
            s = add(s, p)
        sums.append(s)
    return tree(sums, add)


def roundings(k):
    """Follow every product through the sum. 0.0 + p is exact, so it counts for nothing."""
    def add(a, b):
        return b if a is None else max(a, b) + 1
    return entry([1] * k, None, add) or 0


def check_entry(x, y, r):
    z = [F(a) * F(b) for a, b in zip(x, y)]
    grow = (1 + U) ** roundings(len(z))
    err, bound = abs(F(r) - sum(z)), (grow - 1) * sum(map(abs, z)) + grow * len(z) * TINY
    assert err <= bound, (len(x), float(err), float(bound))
    return err / bound if bound else F(0)


def check_vdot(x, y, r):
    z = [F(a) * F(b) for a, b in zip(x, y)]
    exact = sum(z)
    assert abs(F(r) - exact) <= U * abs(exact) + U * (1 + U) * (sum(map(abs, z)) + len(z) * F(1, 2**1022))


def check_axpy(a, x, y, r):
    assert abs(F(r) - (F(a) * F(x) + F(y))) <= U * (2 + U) * abs(F(a) * F(x)) + U * abs(F(y)) + (1 + U) * TINY


def sparse(rng, value, kind, sizes, cols):
    """Rows with so many entries. Columns are not in order, and occur twice where a row has more than `cols`."""
    x, values, columns, starts, r = [value(kind) for _ in range(cols)], [], [], [0], []
    for n in sizes:
        v, c = [value(kind) for _ in range(n)], [rng.randrange(cols) for _ in range(n)]
        r.append(entry([a * x[j] for a, j in zip(v, c)], 0.0, lambda a, b: a + b))
        check_entry(v, [x[j] for j in c], r[-1])
        values, columns, starts = values + v, columns + c, starts + [len(columns) + n]
    return values, columns, starts, x, r


def references(rng, value):
    """Small calls for `cjcl pkg verify`, all numbers in decimal digits; the tolerance is 0."""
    out = []
    add = lambda a, b: a + b
    vec = lambda l: f"Tensor.from_vec({l}, [{len(l)}])"
    mat = lambda l, m, n: f"Tensor.from_vec({l}, [{m}, {n}])"
    line = lambda call, want: out.append(f"mod ; {call} ; {', '.join(map(repr, want))} ; 0")
    for kind, k in [("near", 1), ("near", 5), ("wide", 9), ("tiny", 6), ("near", 64), ("near", 65), ("wide", 130)]:
        x, y = [value(kind) for _ in range(k)], [value(kind) for _ in range(k)]
        p = [a * b for a, b in zip(x, y)]
        check_vdot(x, y, math.fsum(p))
        line(f"vdot({vec(x)}, {vec(y)})", [math.fsum(p)])
    for kind, n in [("near", 1), ("near", 7), ("wide", 7), ("tiny", 7)]:
        a, x, y = value(kind), [value(kind) for _ in range(n)], [value(kind) for _ in range(n)]
        r = [a * p + q for p, q in zip(x, y)]
        for p, q, s in zip(x, y, r):
            check_axpy(a, p, q, s)
        line(f"axpy({a!r}, {vec(x)}, {vec(y)}).to_vec()", r)
    for kind, m, k, n in [("near", 1, 1, 1), ("near", 2, 3, 4), ("wide", 3, 5, 2), ("tiny", 2, 4, 2), ("near", 2, 66, 2),
                          ("near", 1, 130, 1)]:
        a, b = [value(kind) for _ in range(m * k)], [value(kind) for _ in range(k * n)]
        rows, cols = [a[i * k:][:k] for i in range(m)], [b[j::n] for j in range(n)]
        r = [[entry([p * q for p, q in zip(x, y)], 0.0, add) for y in cols] for x in rows]
        for x, got in zip(rows, r):
            for y, g in zip(cols, got):
                check_entry(x, y, g)
        line(f"gemm({mat(a, m, k)}, {mat(b, k, n)}).to_vec()", sum(r, []))
        line(f"gemv({mat(a, m, k)}, {vec(cols[0])}).to_vec()", [got[0] for got in r])
    for kind, sizes, cols in [("near", [2, 1], 3), ("near", [0, 70, 0, 3], 11), ("wide", [5, 4, 0], 6), ("tiny", [3, 3], 4)]:
        v, c, s, x, r = sparse(rng, value, kind, sizes, cols)
        line(f"spmv(Csr {{ values: {vec(v)}, columns: {c}, starts: {s}, cols: {cols} }}, {vec(x)}).to_vec()", r)
        line(f"spmv(compact(Csr {{ values: {vec(v)}, columns: {c}, starts: {s}, cols: {cols} }}), {vec(x)}).to_vec()", r)
        line(f"compact(Csr {{ values: {vec(v)}, columns: {c}, starts: {s}, cols: {cols} }}).columns.to_vec()", [float(i) for i in c])
    for k in [0, 1, 2, 63, 64, 65, 128, 129, 256, 257, 4096, 4097, 100000]:
        line(f"roundings({k})", [roundings(k)])
    path = Path(__file__).parents[2] / "lib/blas/certs/references.txt"
    path.write_bytes(("\n".join(out) + "\n").encode())


def main():
    rng = random.Random(20270101)

    def value(kind):
        m = rng.uniform(1, 2) * rng.choice([-1, 1])
        return math.ldexp(m, {"near": rng.randint(-8, 8), "wide": rng.randint(-150, 150),
                              "tiny": rng.randint(-540, -530)}[kind])

    lines, worst = [], F(0)
    lengths = [0, 1, 2, 3, 7, 63, 64, 65, 127, 128, 129, 191, 193, 320, 449, 1000]
    for kind in ["near", "wide", "tiny"]:
        for k in lengths + ([4095, 4096, 4097] if kind == "near" else []):
            x, y = [value(kind) for _ in range(k)], [value(kind) for _ in range(k)]
            products = [a * b for a, b in zip(x, y)]
            e, v = entry(products, 0.0, lambda a, b: a + b), math.fsum(products)
            worst = max(worst, check_entry(x, y, e))
            check_vdot(x, y, v)
            lines.append(f"dot {k} | {row(x)} | {row(y)} | {hexa(v)} {hexa(e)}")
    for kind in ["near", "wide", "tiny"]:
        for n in [0, 1, 5, 200]:
            a, x, y = value(kind), [value(kind) for _ in range(n)], [value(kind) for _ in range(n)]
            r = [a * p + q for p, q in zip(x, y)]
            for p, q, s in zip(x, y, r):
                check_axpy(a, p, q, s)
            lines.append(f"axpy | {hexa(a)} | {row(x)} | {row(y)} | {row(r)}")
    for kind in ["near", "wide", "tiny"]:
        values, columns, starts, x, r = sparse(rng, value, kind, [3, 0, 1, 64, 0, 65, 129, 200, 7, 0], 90)
        lines.append(f"csr {kind} 90 | {row(values)} | {' '.join(map(str, columns))} | {' '.join(map(str, starts))} | "
                     f"{row(x)} | {row(r)}")
    for k in [*range(0, 400), 1000, *range(1250, 4200, 37), 4095, 4096, 4097, 8192, 8193, 100000]:
        lines.append(f"roundings {k} {roundings(k)}")
    Path(__file__).with_suffix(".txt").write_bytes(("\n".join(lines) + "\n").encode())
    print(len(lines), "lines; the largest error of an entry is", float(worst), "of its bound")

    references(rng, value)

    # A plain loop leaves the bound: 2^53 + 1 + 1 + ... never moves.
    big = [2.0**53] + [1.0] * 4095
    loop = 0.0
    for p in big:
        loop += p
    grow = (1 + U) ** roundings(4096)
    bound = (grow - 1) * sum(map(F, big))
    print("k = 4096: loop", abs(F(loop) - sum(map(F, big))) / bound > 1,
          "our sum", float(check_entry(big, [1.0] * 4096, entry(big, 0.0, lambda a, b: a + b))))


main()
