"""References for the exact sum and the mean of an array: Python's math.fsum, which rounds once.

Each line: the bits of the sum, the bits of sum / n, then the bits of the values.
Run: python tests/refs/exact_mean.py > tests/refs/exact_mean.txt
"""
import math
import random
import struct


def bits(x):
    return struct.pack(">d", x).hex()


rng = random.Random(20261230)
for k in range(200):
    n = rng.randint(1, 14)
    spread = rng.choice([3, 40, 300])
    xs = [rng.uniform(-1, 1) * 10.0 ** rng.randint(-spread, spread) for _ in range(n)]
    if n > 3 and k % 2:  # two values cancel, and one lies at half a unit of another
        xs[0], xs[2] = -xs[1], xs[3] * 2.0**-53
    if n > 1 and k % 5 == 0:  # all but one value cancel
        xs += [-x for x in xs[1:]]
    if k % 7 == 0:  # subnormal numbers
        xs += [rng.randint(1, 2**40) * 5e-324 for _ in range(3)]
    rng.shuffle(xs)
    total = math.fsum(xs)
    print(bits(total), bits(total / len(xs)), *map(bits, xs))
