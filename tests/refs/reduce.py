"""Expected results for `lib/reduce`, bit for bit. Python 3.11, no other package.

- sum_exact and mean_exact: `math.fsum`, which rounds once.
- reduce_tree: the shapes that Lean printed (lean_tree_shapes.txt), evaluated here.
- sum_tree: the same shapes over sums of 64 values. `matmul` is compared in
  tests/test_reduce_library.rs.

Run: python tests/refs/reduce.py > lib/reduce/certs/references.txt
"""
import math
import pathlib
import random
import re

SHAPES = dict(
    line.split(" ", 1) for line in (pathlib.Path(__file__).parent / "lean_tree_shapes.txt").read_text().splitlines()
)


def tree(xs, f):
    """Evaluates Lean's shape from the inside out; no rule for where to split is written here."""
    text, values = SHAPES[str(len(xs))], []
    text = re.sub(r"\d+", lambda m: values.append(xs[int(m[0])]) or f"#{len(values) - 1}", text)
    while (m := re.search(r"\(#(\d+) #(\d+)\)", text)):
        values.append(f(values[int(m[1])], values[int(m[2])]))
        text = f"{text[:m.start()]}#{len(values) - 1}{text[m.end():]}"
    return values[int(text[1:])]


def sum_tree(xs):
    sums = []
    for i in range(0, len(xs), 64):
        total = 0.0
        for x in xs[i : i + 64]:
            total += x
        sums.append(total)
    return tree(sums, lambda a, b: a + b)


def fsum(xs):
    try:
        return math.fsum(xs)
    except OverflowError:  # fsum refuses some sums that fit; none may be in the list
        raise SystemExit(f"no reference for {xs}")


def line(call, want):
    print(f"mod ; {call} ; {want!r} ; 0")


rng = random.Random(1230)
lists = [[1.0, 1e100, 1.0, -1e100], [0.1] * 10, [5e-324, 5e-324, -1e-323], [-0.0, -0.0], [1.0, 2.0**-53, 2.0**-106],
         [1.0, 2.0**-53], [1.0 + 2.0**-52, 2.0**-53], [2.0**53, -1.0, 2.0**-60]]
for k in range(12):
    xs = [rng.uniform(-1, 1) * 10.0 ** rng.randint(-20, 20) for _ in range(rng.randint(3, 12))]
    lists.append(xs + [-x for x in xs[1:]] if k % 2 else xs)
for xs in lists:
    line(f"sum_exact({xs})", fsum(xs))
    line(f"mean_exact({xs})", fsum(xs) / len(xs))
line("sum_exact([])", 0.0)
line("mean_exact([])", math.nan)
line("sum_exact([1, 2.5, 3])", 6.5)
line("sum_exact([9223372036854775807, 9223372036854775807])", 2.0**64)
line("mean_exact([1, 2])", 1.5)

for n in (1, 2, 3, 5, 6, 7, 8, 9, 13, 16, 17):
    xs = [round(rng.uniform(-9, 9), 3) for _ in range(n)]
    line(f"reduce_tree({xs}, |a: f64, b: f64| a - b)", tree(xs, lambda a, b: a - b))
    line(f"reduce_tree({xs}, |a: f64, b: f64| a + 0.5 * b)", tree(xs, lambda a, b: a + 0.5 * b))

line("sum_tree([])", 0.0)
line("sum_tree([-0.0])", 0.0)
line("sum_tree([1, 2, 3.5])", 6.5)
for n in (10, 63, 64, 65, 129, 200, 330):
    xs = [round(rng.uniform(-1, 1) * 10.0 ** rng.randint(0, 4), 3) for _ in range(n)]
    line(f"sum_tree({xs})", sum_tree(xs))
