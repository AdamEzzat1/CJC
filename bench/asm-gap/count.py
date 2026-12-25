"""Count instruction classes per #[no_mangle] function in the emitted .s file.

Usage: python bench/asm-gap/count.py target/release/deps/cjc_asm_gap-*.s
Counts are static (instructions in the function body), not dynamic.
"""
import re, sys, json, collections

FUNCS = ["cjc_binned_sum", "cjc_binned_add_one", "teacher_sum", "cjc_kahan_sum",
         "cjc_dot", "cjc_dot_now", "fused_dot_binned", "teacher_dot",
         "cjc_matmul_tiled", "cjc_axpy", "teacher_matmul_ikj",
         "cjc_exp_map", "teacher_exp_map",
         "cjc_chain", "teacher_chain"]

def classify(op, args):
    o = op.lower()
    if o.startswith("call"):
        return "call:" + args.strip()
    if re.fullmatch(r"v?(add|sub|mul|div|sqrt|min|max)p[sd]", o): return "fp_packed"
    if re.fullmatch(r"v?(add|sub|mul|div|sqrt|min|max)s[sd]", o): return "fp_scalar"
    if re.fullmatch(r"vfn?m(add|sub)\w+", o): return "FMA"
    if o.startswith("j") and o != "jmp": return "cond_branch"
    if o == "jmp": return "jmp"
    if re.fullmatch(r"(add|sub|adc|sbb|shl|shr|sar|shld|shrd|and|or|xor|imul|lea|inc|dec|neg)[bwlq]?", o): return "int_alu"
    if o.startswith("ymm") or "ymm" in args: return "avx_other"
    return None

def main(path):
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    out = {}
    for f in FUNCS:
        try:
            start = next(i for i, l in enumerate(lines) if l.strip() == f + ":")
        except StopIteration:
            out[f] = "not found"; continue
        c = collections.Counter(); calls = collections.Counter(); n = 0; uses_ymm = False
        for l in lines[start + 1:]:
            s = l.strip()
            # Function ends at the next symbol definition or text section (leaf
            # functions on Windows have no .seh_endproc).
            if s.startswith((".def", ".section")) or s == ".cfi_endproc":
                break
            if not s or s.startswith((".", "#")) or s.endswith(":"):
                continue
            op, _, args = s.partition("\t") if "\t" in s else s.partition(" ")
            n += 1
            uses_ymm = uses_ymm or "ymm" in s
            k = classify(op, args)
            if k is None: continue
            if k.startswith("call:"):
                calls[k[5:]] += 1
            else:
                c[k] += 1
        out[f] = {"instructions": n, **dict(c),
                  "calls": dict(calls),
                  "uses_ymm": uses_ymm}
    print(json.dumps(out, indent=1))

main(sys.argv[1])
