"""Design probe: how many exact one-variable rewrites does enumeration propose?

Terms over x and small literals, grouped by their results on test points: 64-bit
wrapping Int, and f64 compared by bits (all NaNs equal). A group is a set of
candidate rules, not proofs.
"""
import math, struct, itertools, time
M = (1 << 64) - 1
wrap = lambda n: ((n & M) ^ (1 << 63)) - (1 << 63)
I = [0, 1, -1, 2, -2, 3, 7, 10, 255, 2**31, 2**62, 2**63 - 1, -2**63, 2**53 + 1]
F = [0.0, -0.0, 1.0, -1.0, 0.5, 2.0, 3.0, 0.1, -0.1, 1e308, -1e308, 5e-324, -5e-324, 2.2250738585072014e-308,
     1e16, 0.3, 1 / 3, float("inf"), float("-inf"), float("nan"), 1.7976931348623157e308, 1 + 2**-52]
def fb(v): return "nan" if v != v else struct.pack("<d", v)
OPS = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b}
def run(kind, pts, lits, norm, key, depth_nodes):
    lvl = {1: [("x", tuple(pts))] + [(str(l), tuple([l] * len(pts))) for l in lits]}
    lvl[2] = [(f"(-{s})", tuple(norm(-a) for a in v)) for s, v in lvl[1]]
    for n in range(3, depth_nodes + 1):
        out = [(f"(-{s})", tuple(norm(-a) for a in v)) for s, v in lvl[n - 1]]
        for i in range(1, n - 1):
            for (s, v), (t, w) in itertools.product(lvl[i], lvl[n - 1 - i]):
                for o, f in OPS.items():
                    out.append((f"({s}{o}{t})", tuple(norm(f(a, b)) for a, b in zip(v, w))))
        lvl[n] = out
    t0 = time.time(); terms = [t for l in lvl.values() for t in l]
    g = {}
    for s, v in terms: g.setdefault(tuple(key(a) for a in v), []).append(s)
    pairs = sum(len(v) - 1 for v in g.values())
    withx = [(min(v, key=len), sorted(v, key=len)[1:]) for v in g.values() if any("x" in s for s in v) and len(v) > 1]
    x = next(v for v in g.values() if "x" in v)
    print(f"{kind}: {len(terms)} terms up to {depth_nodes} nodes, {len(g)} distinct behaviours, {pairs} candidate rules")
    print("  equal to x (3-node):", [s for s in x if s != "x" and len(s) <= 7][:16])
t = time.time()
run("Int", I, [0, 1, 2], wrap, lambda a: a, 5)
run("Float", F, [0.0, 1.0, 2.0], lambda a: a, fb, 5)
print(f"{time.time() - t:.1f} s")
