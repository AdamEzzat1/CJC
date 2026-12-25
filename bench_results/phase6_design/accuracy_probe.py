"""Design probe: are there accuracy gaps an evolved formula could close?

Python's math.exp/tanh stand in for CJC's det_exp/det_tanh, so the numbers are
indicative, not CJC's own. Error: ulps of the 60-digit reference.
"""
import math, random, struct
import mpmath as mp
mp.mp.dps = 60
C = math.sqrt(2 / math.pi); Q = 0.044715
CM = mp.sqrt(2 / mp.pi); QM = mp.mpf("0.044715")
exp, tanh = math.exp, math.tanh

def ulps(got, ref):
    if got != got or math.isinf(got): return float("inf")
    f = float(ref)
    return float(abs(mp.mpf(got) - ref) / mp.mpf(math.ulp(f) if f else 5e-324))

def silu_now(x):
    s = 1 / (1 + exp(-x)); return s * (1 + x * (1 - s))
def silu_hand(x):                      # 1 - s written as sigmoid(-x)
    s = 1 / (1 + exp(-x)); t = 1 / (1 + exp(x)); return s * (1 + x * t)
def silu_ref(x):
    x = mp.mpf(x); s = 1 / (1 + mp.exp(-x)); return s * (1 + x / (1 + mp.exp(x)))
def gelu_now(x):
    return 0.5 * x * (1 + tanh(C * (x + Q * x * x * x)))
def gelu_hand(x):                      # Scholium specs/proposed/gelu_stable.json
    return x / (1 + exp(-2 * (C * (x + Q * x * x * x))))
def gelu_ref(x):
    x = mp.mpf(x); return x / (1 + mp.exp(-2 * CM * (x + QM * x**3)))

def mish_now(x):
    return x * tanh(math.log(1 + exp(x)))
def mish_hand(x):                      # 1 + e^x rounds to 1 for very negative x
    return x * tanh(math.log1p(exp(x)))
def mish_ref(x):
    x = mp.mpf(x); return x * mp.tanh(mp.log1p(mp.exp(x)))

r = random.Random(6)
for name, lo, hi, ref, cands in [
    ("SiLU slope", -30, 40, silu_ref, [("today", silu_now), ("1-s as sigmoid(-x)", silu_hand)]),
    ("GELU value", -6, 6, gelu_ref, [("today", gelu_now), ("x*sigmoid(2k)", gelu_hand)]),
    ("mish value", -40, 40, mish_ref, [("today", mish_now), ("log1p(e^x)", mish_hand)]),
]:
    xs = [r.uniform(lo, hi) for _ in range(4000)]
    refs = [ref(x) for x in xs]
    for cname, f in cands:
        e = sorted((ulps(f(x), y), x) for x, y in zip(xs, refs))
        print(f"{name} [{lo},{hi}] {cname:20} median {e[2000][0]:8.2f}  p99 {e[3960][0]:12.4g}  worst {e[-1][0]:12.4g} at x={e[-1][1]:.4f}")

x = -1.2712
print(f"SiLU slope at x={x}: condition number |x f'(x) / f(x)| = {float(abs(x * mp.diff(silu_ref, x) / silu_ref(x))):.0f}; the slope's root is at {float(mp.findroot(silu_ref, -1.28)):.4f}")
