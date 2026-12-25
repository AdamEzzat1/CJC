# Assembly gap analysis, Phase 0 (step 6b)

2026-12-13, CJC master `ebe9cf7`, rustc 1.97.1 (LLVM 22.1.6), `x86_64-pc-windows-msvc`,
release profile as the shipped binary (`lto = true`, `codegen-units = 1`, no `target-cpu`, so
the x86-64 baseline: SSE2 only unless a function enables more with `#[target_feature]`).

**Method.** `bench/asm-gap/` is one standalone crate holding `#[no_mangle] #[inline(never)]`
wrappers around five CJC kernels, next to the idiomatic Rust a programmer would write for
the same job (`teacher_*`). One crate, one set of flags: differences come from the source,
not the build. Kernels that live in `cjc-runtime` / `cjc-repro` and are not inlined were read
from those crates' own `--emit=asm` output.

```powershell
cd bench/asm-gap; $env:CARGO_TARGET_DIR="../../target"
cargo rustc --release --lib -- --emit=asm
cargo rustc --release -p cjc-runtime --lib -- --emit=asm
cargo rustc --release -p cjc-repro --lib -- --emit=asm
python count.py ../../target/release/deps/cjc_asm_gap-*.s   # -> counts.json
```

Static counts (`bench/asm-gap/counts.json`) plus a hand reading of each hot loop. The speed
numbers are from `bench_results/baseline/2026-12-13_datawolf/report.md` (noise floor ±52%).
Labels as in the audit: **Confirmed** (read in the asm), **Suspected**, **Question**.

## Status, 2026-12-23 (Phase 5 step 1)

Rebuilt at `dc7ef1c` with the same compiler and flags; counts in `counts.json`, times in `bench_results/baseline/2026-12-23_datawolf/`
(floor 17.9%). The sections below are Phase 0's text, kept as written.

| Item | Status | Evidence |
| --- | --- | --- |
| G-1 counters in memory | **Closed** (Phase 1, journal 0001) | both counters are in registers in `cjc_binned_sum` and `cjc_dot_now` |
| G-2 sign branch | **Closed** (Phase 1) | sign mask with `xorq` and `addq`; no sign branch for finite values |
| G-3 `dot` allocations | **Closed** (Phase 5 step 2) | the kernel allocated nothing since Phase 1; the builtin copied both inputs until step 2, 16 MB for 1e6 elements. Now 24 bytes and 0.58x the time |
| G-4 Kahan zero test | **Declined** | the statement below that the skip changes no result is **wrong**: without it 138 of 200,000 random 8-term sums differ in the last bit |
| G-5 tiled matmul calls | **Superseded** | `Tensor::matmul` uses `fixed_tree`; only tests call `TiledMatmul`. `matmul` is 0.07-0.12x naive Rust and 0.28-1.59x Julia |
| G-6 no backend | **Reduced; machine code declined** 2026-12-24 | loop 317x to 19x, calls 537x to 42x compiled Rust in MIR, with register code (ADR-0065). `docs/program/PHASE5-STEP4-DECISION.md`. The AST executor is unchanged |
| G-7 element writes copy everything | **Closed** (Phase 5 step 2, ADR-0063) | n writes allocated n x n x 72 bytes (arrays) or x 8 (tensors); now nothing when unshared |
| G-8 element-wise chains | **Reduced, fusion open** 2026-12-24 | in the language one buffer serves the chain (ADR-0066), still 3 passes. The Rust API still makes 3 buffers: 3.05x Rust at 1e6, unchanged |
| G-9 exact `sum` | **New, not planned** | 3.25x a naive loop. The sum is exact and rounded once, so another exact algorithm would give the same bits; Neal's large superaccumulator (2015) is the one to study. Hypothesis: no gain was measured |
| G-10 `exp` | **New, not planned** | 1.42x Rust's platform `exp`, now outside the noise. Its bits are pinned by dmath, so only the same operations in SIMD would do |
| `matmul` at n >= 256 against Julia | **Declined** | 1.49-1.59x on 1 thread. OpenBLAS uses FMA, which CJC rules out; that FMA explains all of it is a hypothesis (C-22) |

## Summary

| kernel | CJC hot loop (per element) | teacher hot loop | measured ratio (CJC / Rust) | the gap is |
| --- | --- | --- | --- | --- |
| sum, `binned_sum_f64` | ~45 integer instructions, 3 loads + 3 stores to stack limbs, 2 counters kept **in memory**, a sign branch | 4 instructions: `addsd`, `incq`, `cmpq`, `jne` (scalar, not vectorized) | 5.46× | algorithmic (exactness), plus G-1 and G-2 |
| Kahan (matmul n < 64, 256) | 4 dependent FP ops + a zero-test branch | 1 `addsd` | 2.25× (matmul 32) | algorithmic (compensation chain latency) |
| dot builtin | 3 heap allocations, 2 `memcpy`, a 3rd pass, then the binned loop | 5 instructions: `movsd`, `mulsd`, `addsd`, … (scalar) | 9.59× | **implementation** (G-3): allocation and extra passes, not exactness |
| tiled matmul | AVX2 4-wide `vmulpd` + `vaddpd`, separate (no FMA), 1 call per (i, p) row segment | **scalar** `mulsd` + `addsd`: LLVM did not vectorize the i-k-j loop | 0.31-0.33× (CJC faster) | CJC ahead: runtime-detected AVX2 |
| `exp` | `dmath::exp`: 110 instructions, 17 branches, scalar SSE2, no FMA, inlinable | call into the platform CRT `exp` (opaque, not D3) | 1.83× (within noise) | none measurable |
| scalar loop in the language | interpreter dispatch per MIR instruction | 4-5 instructions per iteration | 268× (MIR), 511× (eval) | **language-level**: no backend (G-6) |

Neither side vectorizes a floating-point reduction: under strict IEEE semantics LLVM may not
reassociate `a + b + c`, so the Rust `sum` and `dot` teachers are one scalar `addsd` chain
(latency-bound, ~4 cycles per element). Julia's `sum` is 6× faster than the Rust teacher
because its definition is pairwise and SIMD (it reassociates); that is a semantic choice CJC
has ruled out (program hard rule: no reassociation), so Julia's reduction speed is **not** a
target. The reduction gap vs LLVM is algorithmic; the dot gap is not.

## Findings (each is a tracked task)

### G-1 Binned accumulator keeps `total_count` and `pending` in memory (Confirmed)
In `cjc_binned_sum` the per-element path does `incq 576(%rsp)` (total_count) and a
`movl 584(%rsp)` / `incl` / `movl` round trip (pending) every element, because the limb
stores `movq %rax, 32(%rsp,%r11,8)` use a data-dependent index into the same struct and LLVM
cannot prove they do not overlap the counters. Source: `accumulator.rs:203-251`.
**Task:** in `add_slice`, hold `pending` in a local and add `values.len()` to `total_count`
once; must be bit-identical (it is integer bookkeeping only). Measure with cjc-ab-bench.
Expected small (two memory read-modify-writes out of ~45 instructions), so it must clear the
noise floor with alloc-free thread-CPU timing before it counts.

### G-2 Sign is a data-dependent branch (Confirmed)
`testq %r10,%r10; js .LBB5_19` chooses add vs subtract of the three limb parts per element.
On mixed-sign data this branch is unpredictable. **Task:** branchless form (negate `d0..d2`
by a sign mask, always add). Integer arithmetic, so results stay exact; verify with the
Scholium order-invariance sweep and the oracle `sum-*` cases.

### G-3 `dot` allocates 3n doubles and makes three extra passes (Confirmed; audit A-15)
`cjc_dot` has 3 `__rust_alloc`, 2 `memcpy`, 3 `__rust_dealloc`: `a.to_vec()`, `b.to_vec()`,
then a `collect` of products, then the binned pass (`builtins.rs:1194-1197`). The fused form
in this crate (`fused_dot_binned`: products fed straight to the accumulator) has **zero**
allocations and the same instructions per element as `binned_sum`, and gives the same bits
(same products, same exact accumulator, finalize rounds once). **Task:** Phase 5 or earlier
as a quick win; gate on bit-identity across the oracle `dot-*` cases and both executors.
This is the only gap in this table that is pure implementation cost.

### G-4 Kahan zero-skip branch and latency chain (Confirmed)
`KahanAccumulatorF64::add` (`cjc-repro/src/kahan.rs:85-95`) tests `value == 0.0` first; the
loop is `ucomisd` + 2 conditional jumps + 4 dependent `subsd`/`addsd`. The 4-op dependency
chain is inherent to Kahan. **Question:** why skip zeros? With `sum` starting at `+0.0` the
skip changes no result (`+0.0 + -0.0 = +0.0` anyway), so it costs a branch for nothing. Related
signed-zero fact seen in the asm: Rust's `Iterator::sum` starts from `-0.0`
(`movsd __real@8000000000000000` in `teacher_sum`), so an all-`-0.0` input sums to `-0.0` in
Rust and `+0.0` in CJC. Record the intended signed-zero semantics of `sum` before touching it.

### G-5 Tiled matmul: one non-inlinable call per row segment (Confirmed, low impact)
`avx2_axpy` carries `#[target_feature(enable = "avx2")]`, so it cannot be inlined into the
baseline-target `TiledMatmul::matmul`; each (i, p) pair costs a call, the
`std_detect` cache check, and slice bounds checks (2 `panic_bounds_check`, 2
`slice_index_fail` sites). With tile size ≥ 16 the 4-wide body dominates. CJC already beats
the naive Rust teacher 3× here, bit-identically (both accumulate each `c[j]` in ascending
`p`, and AVX2 mul-then-add equals scalar mul-then-add). OpenBLAS is still 2.7-7.7× faster
(register blocking, packing). **Task (Phase 5):** a register-blocked micro-kernel that keeps
the per-`c[j]` order (so the bits do not change), compared against the current hash.

### G-6 No native backend (Confirmed; ARCHITECTURE-NOTES §2)
The 268× gap on a scalar loop is interpretation: per-iteration dispatch in `cjc-mir-exec`
(148 allocations total) and 3 allocations per iteration in `cjc-eval`. No kernel-level fix
touches it. **Task:** Phase 5 backend decision (Cranelift-style, an own backend, or none);
the teachers are rustc/LLVM output for the loop and Julia's specialised code.

## Not measured here
- `target-cpu=native` builds of the Rust teacher (LLVM would likely vectorize the i-k-j loop
  with AVX2; it would still not vectorize the reductions).
- Dynamic counts (perf counters): needs admin or a Linux machine.
- Why LLVM left `teacher_matmul_ikj` scalar at the SSE2 baseline (**Question**; the loop has
  no aliasing: `c` is a fresh `Vec`).
- Zig, Cranelift: not installed (asking before installing any toolchain).
