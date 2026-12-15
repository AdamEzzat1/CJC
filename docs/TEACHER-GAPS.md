# Teacher gap report (Phase 0, step 6b)

2026-12-13, CJC master `ebe9cf7`, machine `datawolf` (Intel i7-11390H, Windows 11).
For each area in the program's teacher table: where CJC is **behind**, **ahead**, **on par**,
or **not yet measured**, with the evidence. "Ahead" and "behind" are judged against the
mpmath double-double reference for accuracy (never against the teacher's bits), and against
the measured noise floor for speed.

Teacher versions are pinned in `oracles/teachers.lock.json`: Julia 1.10.13 (ForwardDiff 1.5.0,
JSON3 1.14.4), Python 3.11.3 with NumPy 2.2.6, PyTorch 2.9.1+cpu, JAX 0.4.35 (CPU, x64),
mpmath 1.3.0; R 4.4.0 with dplyr 1.2.1, stringr 1.6.0; rustc 1.97.1 (LLVM 22.1.6).

Evidence:
- accuracy: `bench_results/oracles/2026-12-13_datawolf/{report.md,results.jsonl}` (17 cases,
  `oracles/cases/`);
- speed: `bench_results/baseline/2026-12-13_datawolf/{report.md,results.json}`
  (`bench/baseline/run.py`);
- codegen: `docs/ASM-GAP-ANALYSIS.md`;
- determinism: `docs/DETERMINISM-HAZARDS.md`; audit: `docs/audit/PHASE0-AUDIT.md`.

## Summary

| Area (teacher) | Behind | Ahead | On par | Not yet measured |
| --- | --- | --- | --- | --- |
| Numerics: reductions (Julia, NumPy) | speed (see §Speed) | **accuracy**: sums correctly rounded (0 / 0 / 0.5 ulp) where Julia/NumPy/PyTorch err up to 2.25e15 ulp; matmul worst entry 0.0094 of Higham's bound vs 0.034-0.044 | | long-vector dot accuracy with inexact products |
| Numerics: elementary functions (Julia) | not correctly rounded (`exp` 0.674 ulp vs 0.326 for every teacher) | **D3 portability** by construction (dmath, not platform libm) | all ≤ 0.674 ulp on 36 edge points, incl. `sin(1e22)` | full-range sweeps (planned slice S1 of `bench/julia_compare/`) |
| Autodiff rules (Julia ChainRules / ForwardDiff) | **sigmoid/tanh tails**: `sigmoid'(40) = 0`, `sigmoid'(20)` 1.8e8 ulp; Julia ForwardDiff ≤ 1.21 ulp (Scholium job 0001) | | ties PyTorch and JAX (they fail identically) | rule-by-rule ChainRules.jl comparison (ChainRules not installed; Phase 3) |
| Kernel speed / codegen (rustc/LLVM, Julia) | exact sum 5.5× naive Rust; `dot` 9.6× (allocation, G-3); Julia BLAS/SIMD 3-32× faster (§Speed) | tiled matmul at n = 128 faster than naive rustc i-k-j **and bit-identical to it** | | AVX2/`target-cpu` builds of the Rust teacher |
| Language-level speed (Julia, rustc) | **interpreted scalar loops ~270× (MIR) / ~470× (eval) slower than compiled code**; no backend exists | | | |
| Broadcasting (NumPy) | | | agrees on 3 cases incl. the incompatible-shape error | views/strides, type promotion (NEP 50) |
| Data: NA, grouping (R dplyr) | | | | CJC side not wired into the oracle (`mean-skipna` is "not measured" for CJC); `group_by` ordering, joins, empty groups |
| Strings (R stringr) | **`len` counts UTF-8 bytes**, every teacher counts code points (`[3,2,3,4,6,0]` vs `[3,1,2,1,2,0]`) — a spec decision, not yet a bug | | | graphemes, case mapping, regex on Unicode |
| Determinism hazards (PyTorch) | | **no thread-count-dependent float reduction exists**; PyTorch's default is non-deterministic (`deterministic_algorithms: false` recorded) | | the `use_deterministic_algorithms` checklist op by op (Phase 1 step 4) |
| Gradient checking (PyTorch gradcheck) | | Scholium already does adjoint dot-product tests and condition-aware stability probes | | `gradgradcheck`-style second-order checks (Scholium job 0002) |
| Autodiff design, RNG, batching (JAX) | no splittable RNG keys; matmul not batch-invariant (Scholium job 0005); AD is a runtime tape | | | `vmap` semantics |
| Memory (Zig, vLLM, Koka/Perceus, Lean 4) | `dot` allocates 3n doubles per call; `cjc-eval` allocates 3 times per loop iteration (MIR: none per iteration) | | | everything else: blocked on Adam's confirmation of `docs/MEMORY-MOSAIC.md` |
| Type system (OCaml/Haskell, Dex) | | | | match exhaustiveness, ADT suite, typed indices (Phase 4) |
| Parallel kernels / scheduling (Futhark, Halide) | | | | Phase 5 |
| Stats autodiff (Stan) | | | | log-density rules (Phase 3) |
| Backend (Cranelift) | no backend at all | | | Phase 5 |

## Accuracy detail (max ulp vs mpmath double-double; lower is better)

| case | CJC | Julia | NumPy | PyTorch | JAX | R |
| --- | --- | --- | --- | --- | --- | --- |
| sum-cancel-001 | **0** | 2.25e15 | 2.25e15 | 2.25e15 | 0 | 0 |
| sum-scholium-job0004 | **0** | 1 | 1 | 1 | 1 | 0 |
| sum-uniform-1000 | **0.5** | 4.5 | 1.5 | 2.5 | 2.5 | 0.5 |
| dot-illcond-001 (bound ratio) | 2.4e-18 | 0.11 | 0.11 | 2.4e-18 | 0.11 | |
| matmul-8x40x16 (bound ratio) | **0.0094** | 0.034 | 0.034 | 0.034 | 0.044 | |
| exp-edge | 0.674 | 0.326 | 0.326 | 0.326 | 0.326 | |
| expm1-edge | 0.426 | 0.426 | 0.988 | 0.426 | 0.591 | |
| log1p-edge | 0.289 | 0.289 | 0.289 | 0.289 | 0.289 | |
| sin-argreduction | 0.222 | 0.222 | 0.222 | 0.222 | 0.222 | |
| tanh-edge | 0.435 | 0.435 | 0.565 | 0.605 | 0.435 | |
| sigmoid-grad-tail | 5.5e15 | **0.945** | | 5.5e15 | 5.5e15 | |
| tanh-grad-tail | 5.5e15 | **1.21** | | 5.5e15 | 5.5e15 | |

Reading it: on reductions CJC's determinism machinery (exact accumulator) also buys
accuracy; this is where CJC is designed to beat its teachers, so per the program the teacher
is not the target there. On autodiff tails CJC shares PyTorch's and JAX's weakness (derivative
computed from the rounded output), and Julia's ForwardDiff, which differentiates the formula
from the input, is the teacher to learn from (without copying its platform `exp`).

## Speed

Ratio = CJC time / teacher time, median of 9 interleaved rounds, 95% CI; noise floor
±52.2% (a ratio counts only if its whole CI is outside 0.478-1.522). Details: C-21..C-26 in
`docs/CLAIMS.md`; the codegen behind each row: `docs/ASM-GAP-ANALYSIS.md`.

| kernel | vs naive Rust (rustc/LLVM) | vs Julia 1.10 | CJC allocs/call | verdict |
| --- | --- | --- | --- | --- |
| sum n=1e6 (exact) | 5.46 (4.75-6.49) | 31.8 (25.9-34.6) | 1 | behind; the price of exactness + G-1/G-2 |
| dot n=1e6 | 9.59 (8.76-10.66) | 13.9 (12.7-16.3) | 6 | behind; mostly allocation (G-3), fixable without changing bits |
| matmul 32 (Kahan) | 2.25 (2.13-2.61) | 8.08 | 10 | behind |
| matmul 64 / 128 (tiled, AVX2) | **0.33 / 0.31** | 2.69 / 3.88 | 10 | **ahead of rustc's naive code, bit-identical to it**; behind BLAS |
| matmul 256 (row-parallel) | 0.44 (0.42-0.53) | 7.72 | 111 | within noise vs Rust; behind BLAS |
| exp 1e6 (dmath vs libm) | 1.83 (1.52-1.96) | 1.50 (1.16-1.71) | 1 | on par (within noise), and portable |
| scalar loop 1e5 | 268 (MIR), 511 (eval) | 266 (MIR) | 148 / 300 090 | far behind: interpreter, no backend |

## Gaps that become tasks

| Gap | Phase | Teacher | Do not copy |
| --- | --- | --- | --- |
| sigmoid/tanh gradient tails | 3 (Scholium job 0001) | ChainRules.jl / ForwardDiff | platform `exp` |
| exact second order | 3 (job 0002) | JAX `jacfwd(jacrev(f))` | XLA float reordering |
| matmul batch invariance | 1 (job 0005) | JAX `vmap`, vLLM batch-invariant mode | batch-size-dependent defaults |
| `len` unit | spec decision (audit A-04) | R stringr | silent recycling, loose NA coercion |
| elementary functions not correctly rounded | 1 step 5 / later | CORE-MATH / CRlibm-style (MPFR as reference) | platform libm |
| interpreted loops ~270× slower than compiled | 5 | rustc/LLVM asm, Cranelift, Julia specialisation | LLVM as a dependency, fast-math |
| `dot` allocations | 5 | Zig explicit allocators | n/a |
| NA / group_by / joins not oracle-tested on the CJC side | 2 (fuzzer) | R dplyr | silent recycling |
