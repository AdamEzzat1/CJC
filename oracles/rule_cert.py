#!/usr/bin/env python3
"""Proves or refutes the rules that `tools/cjc-rules` finds (DAPP Phase 6 step 4), with Z3.

  python oracles/rule_cert.py rules.txt --out certified.txt [--jobs N] [--seconds N]

One rule per line: `LHS -> RHS` or `LHS -> RHS | pure VARS`. Variables end in their kind: xi yf xb.
Z3 looks for inputs on which the two sides differ. None (`unsat`) proves the rule. The model is that
of Scholium's `tools/smt/rewrite_cert.py`, which follows `binop_int`, `binop_float` and `eval_unary`
in `crates/cjc-mir-exec/src/lib.rs`, with these additions:

- all Int, Float and Bool operators except `**`, two variables of each kind;
- `/ 0`, `% 0` and a whole number that does not fit are different errors, as their messages differ;
- each side also has the list of operands it evaluated, in order, without those named `pure`. The
  lists must be equal, so an operand that prints or fails does the same on both sides.

There is one NaN, as in Scholium's model (CJC claim C-70: no program can tell NaNs apart).

Writes a line per rule: `proved`, `refuted` with the inputs, or `unknown`; an unknown is no proof.
Exit code: 0 all proved (with `--expect refuted`: all refuted), 1 otherwise.
"""
import argparse
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import z3

F64, RNE = z3.Float64(), z3.RNE()
TOKEN = re.compile(r"\s*(<<|>>|&&|\|\||[=!<>]=|\d+\.\d+|\d+|[a-z]+|[-+*/%<>&|^!~()])")
COMPARE = {"==": 0, "!=": 1, "<": 2, "<=": 3, ">": 4, ">=": 5}


def parse(text):
    toks, at = [], 0
    text = text.strip()
    while at < len(text):
        m = TOKEN.match(text, at)
        if not m:
            raise ValueError(f"cannot read {text[at:]!r}")
        toks.append(m[1])
        at = m.end()
    pos = 0

    def go():
        nonlocal pos
        t = toks[pos]
        pos += 1
        if t != "(":
            return t
        if toks[pos] in "-!~":
            op = toks[pos]
            pos += 1
            out = (op, go())
        else:
            left = go()
            op = toks[pos]
            pos += 1
            out = (op, left, go())
        if toks[pos] != ")":
            raise ValueError(f"no `)` in {text!r}")
        pos += 1
        return out

    tree = go()
    if pos != len(toks):
        raise ValueError(f"trailing text in {text!r}")
    return tree


# A side is a list of cases (guard, operands evaluated, kind, term). The guards exclude each other and
# cover everything. An error has the kind "div", "mod" or "over" and no term.
MIN = z3.BitVecVal(-(2**63), 64)


def overflows(op, a, b):
    """Whether `a op b` on whole numbers does not fit, for the operators where that is an error."""
    if op == "+":
        return z3.Not(z3.And(z3.BVAddNoOverflow(a, b, True), z3.BVAddNoUnderflow(a, b)))
    if op == "-":
        return z3.Not(z3.And(z3.BVSubNoOverflow(a, b), z3.BVSubNoUnderflow(a, b, True)))
    if op == "*":
        # `a * b` fits whenever `b * a` does; in one order Z3 need not find that out.
        a, b = sorted((a, b), key=str)
        return z3.Not(z3.And(z3.BVMulNoOverflow(a, b, True), z3.BVMulNoUnderflow(a, b)))
    return z3.And(a == MIN, b == -1) if op == "/" else None


def evaluate(tree, pure):
    if isinstance(tree, str):
        if tree in ("true", "false"):
            return [(z3.BoolVal(True), (), "b", z3.BoolVal(tree == "true"))]
        if tree[0].isdigit():
            v = z3.FPVal(float(tree), F64) if "." in tree else z3.BitVecVal(int(tree), 64)
            return [(z3.BoolVal(True), (), "f" if "." in tree else "i", v)]
        kind = tree[-1]
        v = {"i": lambda: z3.BitVec(tree, 64), "f": lambda: z3.FP(tree, F64), "b": lambda: z3.Bool(tree)}[kind]()
        return [(z3.BoolVal(True), () if tree in pure else (tree,), kind, v)]
    if len(tree) == 2:
        op, a = tree
        out = []
        for g, tr, k, t in evaluate(a, pure):
            if op + k == "-i" and t is not None:
                out.append((z3.And(g, t == MIN), tr, "over", None))
                g = z3.And(g, t != MIN)
            if t is not None:
                t = {"-i": lambda: -t, "-f": lambda: z3.fpNeg(t), "!b": lambda: z3.Not(t), "~i": lambda: ~t}[op + k]()
            out.append((g, tr, k, t))
        return out
    op, a, b = tree
    left, right, out = evaluate(a, pure), evaluate(b, pure), []
    for ga, ra, ka, ta in left:
        if ta is None:
            out.append((ga, ra, ka, None))
            continue
        if op in ("&&", "||"):
            decided = ta if op == "||" else z3.Not(ta)
            out.append((z3.And(ga, decided), ra, "b", z3.BoolVal(op == "||")))
            ga = z3.And(ga, z3.Not(decided))
        for gb, rb, kb, tb in right:
            g, reads = z3.And(ga, gb), ra + rb
            if tb is None:
                out.append((g, reads, kb, None))
            elif op in ("&&", "||"):
                out.append((g, reads, "b", tb))
            elif ka == kb == "b":
                out.append((g, reads, "b", (ta == tb) if op == "==" else (ta != tb)))
            elif ka == kb == "i":
                if op in "/%":
                    out.append((z3.And(g, tb == 0), reads, "div" if op == "/" else "mod", None))
                    g = z3.And(g, tb != 0)
                over = overflows(op, ta, tb)
                if over is not None:
                    out.append((z3.And(g, over), reads, "over", None))
                    g = z3.And(g, z3.Not(over))
                # A shift takes the low 6 bits, `wrapping_shl`.
                n = tb & 63
                k = "b" if op in COMPARE else "i"
                out.append((g, reads, k, {
                    "+": lambda: ta + tb, "-": lambda: ta - tb, "*": lambda: ta * tb, "/": lambda: ta / tb,
                    "%": lambda: z3.SRem(ta, tb), "&": lambda: ta & tb, "|": lambda: ta | tb, "^": lambda: ta ^ tb,
                    "<<": lambda: ta << n, ">>": lambda: ta >> n, "==": lambda: ta == tb, "!=": lambda: ta != tb,
                    "<": lambda: ta < tb, "<=": lambda: ta <= tb, ">": lambda: ta > tb, ">=": lambda: ta >= tb,
                }[op]()))
            else:
                fa, fb = (t if k == "f" else z3.fpSignedToFP(RNE, t, F64) for k, t in ((ka, ta), (kb, tb)))
                k = "b" if op in COMPARE else "f"
                out.append((g, reads, k, {
                    "+": lambda: z3.fpAdd(RNE, fa, fb), "-": lambda: z3.fpSub(RNE, fa, fb),
                    "*": lambda: z3.fpMul(RNE, fa, fb), "/": lambda: z3.fpDiv(RNE, fa, fb), "%": lambda: fmod(fa, fb),
                    "==": lambda: z3.fpEQ(fa, fb), "!=": lambda: z3.Not(z3.fpEQ(fa, fb)), "<": lambda: z3.fpLT(fa, fb),
                    "<=": lambda: z3.fpLEQ(fa, fb), ">": lambda: z3.fpGT(fa, fb), ">=": lambda: z3.fpGEQ(fa, fb),
                }[op]()))
    return out


# Z3's fpRem rounds the quotient to nearest and CJC's `%` truncates it. So `%` on floats is an
# unknown function here: what is proved holds for any function, and this cannot refute anything.
FMOD = z3.Function("fmod", F64, F64, F64)


def fmod(a, b):
    return FMOD(a, b)


def same(left, right):
    out = []
    for gl, rl, kl, tl in left:
        for gr, rr, kr, tr in right:
            # For floats `==` is structural: one NaN, and -0.0 is not 0.0.
            eq = rl == rr and kl == kr and (z3.BoolVal(True) if tl is None else tl == tr)
            if eq is not False:
                out.append(z3.And(gl, gr, eq))
    return z3.Or(out)


def show(v):
    if z3.is_bool(v):
        return str(v).lower()
    if z3.is_bv_value(v):
        return str(v.as_signed_long())
    return "0x%016x" % z3.simplify(z3.fpToIEEEBV(v)).as_long() if not v.isNaN() else "nan"


def certify(job):
    line, seconds = job
    try:
        body, _, cond = line.partition(" | pure ")
        lhs, rhs = body.split(" -> ")
        pure = set(cond.split())
        left, right = parse(lhs), parse(rhs)
        s = z3.Solver()
        s.set("timeout", seconds * 1000)
        s.add(z3.Not(same(evaluate(left, pure), evaluate(right, pure))))
        res = s.check()
        if res == z3.unsat:
            return f"proved | {line}"
        if res == z3.unknown or re.search(r"\d\.\d.* % |% [^)]*\d\.\d|f[^-]* % |% [^)]*f", body):
            return f"unknown | {line}"
        m = s.model()
        inputs = " ".join(f"{d.name()}={show(m[d])}" for d in sorted(m.decls(), key=lambda d: d.name()) if d.arity() == 0)
        return f"refuted | {line} | {inputs}"
    except Exception as e:  # a broken line must not end the pool
        return f"unknown | {line} | {type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rules")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--seconds", type=int, default=20)
    ap.add_argument("--expect", choices=("proved", "refuted"), default="proved")
    a = ap.parse_args()
    lines = [x.strip() for x in open(a.rules, encoding="utf-8") if x.strip() and not x.startswith("#")]
    with ProcessPoolExecutor(a.jobs) as pool:
        got = list(pool.map(certify, [(x, a.seconds) for x in lines]))
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# z3 {z3.get_version_string()}, {a.seconds} s per rule\n" + "".join(g + "\n" for g in got))
    n = {k: sum(g.startswith(k) for g in got) for k in ("proved", "refuted", "unknown")}
    print(n)
    print("\n".join(g for g in got if not g.startswith("proved")))
    return 0 if got and n[a.expect] == len(got) else 1


if __name__ == "__main__":
    sys.exit(main())
