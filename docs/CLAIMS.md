# Claim ledger

Every performance, accuracy and determinism claim about CJC-Lang, with its evidence and
verdict. Started 2026-12-13 (DAPP Phase 0) on master `ebe9cf7`.

Verdicts (from the `jestyr-readiness` methodology): **VERIFIED** (reproduced under the stated
conditions, data on disk), **QUALIFIED** (true, but narrower than stated: the conditions are
part of the verdict), **UNSUPPORTED** (no evidence either way), **REFUTED** (tested and false),
**UNTESTABLE** (cannot be operationalised as stated), **UNTESTED** (in scope, not examined yet).
Enforcement: **ENFORCED** (a running gate fails if it regresses) vs **CHECKED** (verified once,
by hand) vs **CLAIMED** (asserted only).

Evidence paths are relative to the repo root. Scholium ledger tips refer to
`C:\Users\adame\scholium` runs against `ebe9cf7` (see `docs/program/PHASE0-STATUS.md`).

## Determinism

### C-02 "BinnedAccumulatorF64 gives bit-identical results regardless of addition order, thread count, chunk size" (`crates/cjc-runtime/src/accumulator.rs` docs, ADR-0049)
- **Verdict:** VERIFIED · CHECKED (Scholium tensor-sweep; not a CJC CI gate)
- **As tested:** Scholium's order-invariance (permutations, chunk + merge) checks pass on
  `ebe9cf7` (tensor-sweep ledger tip `9e5061a1737550c4277f4c8b193ed3164cbf9b8432e7d2df95ff962951ba8836`);
  Scholium job 0004's counterexample now gives the exact `3.0000000000000004` in both executors
  (`bench_results/oracles/*/results.jsonl`, case `sum-scholium-job0004`).
- **History:** REFUTED on `31058a8` (Scholium job 0004); fixed by `170f5ed`.
- **Scope note:** `BinnedAccumulatorF32` is not covered by this claim and is not exact.

### C-05 "Same seed = bit-identical output" (CLAUDE.md, README)
- **Verdict:** QUALIFIED
- **As tested:** D1 only (same binary, same Windows machine): the A/A runs of
  `bench/baseline` produced one output hash per case across all runs, and the 17 oracle cases
  are stable. Not tested across machines, OSes or thread counts here.
- **Suggested wording:** "Same seed, same build and same machine give bit-identical output;
  cross-thread-count and cross-platform identity are being gated (see `docs/DETERMINISM-HAZARDS.md`)."

### C-06 "Both executors agree" (CLAUDE.md prime directive 7)
- **Verdict:** VERIFIED · ENFORCED (parity tests in CI) — with a stated blind spot
- **As tested:** eval and MIR printed identical values on all 17 oracle cases
  (`bench_results/oracles/*/report.md`, "Executor parity") and all 5 audit repros.
- **Limit:** parity cannot detect bugs in the shared front end or shared builtins; both A-01
  and A-02 (`docs/audit/PHASE0-AUDIT.md`) pass parity with wrong values.

### C-07 "Thermal awareness is invisible to numerical results" (program goal 5)
- **Verdict:** QUALIFIED · CLAIMED (true by code inspection; no test)
- **As tested:** code trace only (`docs/ARCHITECTURE-NOTES.md` §6): thermal state changes the
  thread count, matmul band size and whether `loop_unroll` runs; none changes a reduction
  order today. `cjcl run --mir-opt` (thermal-aware) and `--no-thermal-aware` gave identical
  output on 19 edge expressions (`docs/audit/repros/fold_vs_runtime.cjcl`). No test varies
  threads, thermal mode or the throttle.
- **Next:** Phase 1 step 3 (type/API boundary) and step 6 (property tests).
- **Update 2026-12-16 (Phase 1 step 4, journal 0004):** the step 3 guard lets thermal pressure
  toggle only "Universal" passes, which includes `loop_unroll`. Unrolling was float-exact but
  not scope-exact: its copies leaked top-level `let`s (H-15, M3), so toggling it could change a
  top-level program's output. Fixed; the claim now holds for the cases tested in
  `tests/mir_opt_miscompile.rs`.

### C-08 "Tiled matmul is bit-identical regardless of how rows are banded" (`crates/cjc-runtime/src/tensor.rs:1015-1019` comment)
- **Verdict:** QUALIFIED
- **As tested:** at n = 128 (single thread), CJC's tiled AVX2 matmul and a naive i-k-j Rust
  loop produce the same output hash (`bench_results/baseline/*/report.md`, "bits = rust"):
  both sum each entry over k in ascending order with separate multiply and add. Not tested
  across thread counts at n ≥ 512, where banding actually varies.

### C-09 "Constant folding agrees with runtime evaluation"
- **Verdict:** VERIFIED (19 edge expressions) · CHECKED
- **Since C-141** an overflow is an error and is not folded; the script stops at its first line.
- **As tested:** integer wrap, `i64::MIN / -1`, `%` on negatives, shifts ≥ 64, float `%`, NaN,
  ±inf, `0.1 + 0.2`, `**`: identical in `cjcl run`, `--mir-opt --no-thermal-aware` and
  `--mir-opt` (`docs/audit/repros/fold_vs_runtime.cjcl`).

### C-10 "Thermal predictions don't change PassPlans today" (`crates/cjc-cli/src/lib.rs:1087-1092`)
- **Verdict:** REFUTED (premise) — effect UNTESTED
- **Why:** the comment's reason ("current passes are not in `THERMALLY_AGGRESSIVE_PASSES`") is
  false: `loop_unroll` is in both `DEFAULT_PASS_SEQUENCE` (`crates/cjc-mir/src/optimize.rs:39`)
  and `THERMALLY_AGGRESSIVE_PASSES` (`crates/cjc-cana/src/thermal_cost_model.rs:58`). No program
  was found where the plan actually changes. Harmless to results today (unrolling is exact).
- **Suggested wording:** "Thermal predictions can only change whether float-exact passes such
  as `loop_unroll` run."
- **Update 2026-12-16 (Phase 1 step 4):** "unrolling is exact" was true for float order and
  false for scoping (H-15, M3); fixed in journal 0004.

### C-11 "cjc-cronos-gan output is byte-identical across Linux, Windows and macOS" (`.github/workflows/cjc-cronos-gan-determinism.yml:107-111`)
- **Verdict:** UNSUPPORTED · CLAIMED
- **Why:** the jobs run on three OSes but each compares two runs on its own OS; nothing uploads
  or compares hashes across jobs (audit A-12).

### C-12 "No FMA anywhere" (CLAUDE.md determinism rules)
- **Verdict:** VERIFIED · CHECKED (not enforced)
- **As tested:** no `mul_add`, `fmadd`, `target_feature = "fma"` or rustflags in shipped code
  (`docs/DETERMINISM-HAZARDS.md` H-7). No lint gate.

### C-13 "All workspace math goes through dmath" (project memory; ADR-0046)
- **Verdict:** VERIFIED for shipped code · CHECKED (not enforced)
- **As tested:** zero platform-libm calls outside `#[cfg(test)]` (H-6). Test code still uses
  platform functions in places; no `disallowed_methods` gate.

### C-14 Scholium baseline on `ebe9cf7`
- **Verdict:** VERIFIED
- **Evidence:** `scholium sweep` 136/141 pass (ledger tip
  `4a46b93b541d45a12817a723a3952295a8cd6c54200876e21359438bedc01d7b`); `scholium tensor-sweep`
  360/409 (tip `9e5061a1737550c4277f4c8b193ed3164cbf9b8432e7d2df95ff962951ba8836`);
  `scholium ledger verify` intact on all four committed ledgers.
- **Update 2026-12-18 (end of Phase 1, `ba93fd5`, `docs/program/PHASE1-REPORT.md` §2):** `sweep`
  136/141 (tip `7cd3d259e80a1fb15202f3b8b6951a55645a6e708b9fbd8c0fba1f304520faa5`);
  `tensor-sweep` **408/409** (tip `6b81462a1cf12fddc25225b824ccecc306666b6800f5e26d8b268d2f2c0f4fc3`):
  +46 view and view-reduction checks, no regressions; only `argmax` of an empty tensor still fails
  (job 0006). Scratch Scholium clone built against this branch; evidence in
  `bench_results/phase1_report/`.

### C-15 "Matmul is deterministic" / batch invariance (Scholium job 0005)
- **Verdict:** QUALIFIED — D1 yes, D2 no
- **As tested:** run-to-run identical; but the same row changes bits when the batch crosses 64
  rows (Scholium tensor-sweep: 2 failing batch-invariance checks, tip `9e5061a1…`). Audit A-05
  adds build-feature and bmm-vs-matmul divergence (code-traced).
- **Update 2026-12-15 (Phase 1 step 2, journal 0002, committed `e047d64`, branch `claude/dapp-phase1-determinism`):** matmul, `bmm` and
  the fused matmul kernels now share one reduction structure (ADR-0059: 64-product plain
  chunks, power-of-two-split tree). Scholium tensor-sweep built against the working tree:
  both batch-invariance checks pass, 362/409 overall, no check regressed. Tests:
  `tests/test_phase1_matmul_tree.rs` (row bits identical for m ∈ {1, 8, 63, 64, 65, 256,
  1000}; identical across thread counts, `ThermalMode` and with/without `parallel`, golden
  hash `0x1f74_89ba_5f5d_518b`). Verdict for D2 batch invariance on the branch: VERIFIED;
  `kernel_bridge::matmul_raw` remains dispatch-dependent (A-06).

## Accuracy

### C-03 "`sum` is exact / correctly rounded" (ADR-0049)
- **Verdict:** VERIFIED on 3 oracle cases · CHECKED
- **As tested:** max error 0, 0 and 0.5 ulp of the mpmath double-double reference on
  `sum-cancel-001` (exact 2.0 under catastrophic cancellation), `sum-scholium-job0004`,
  `sum-uniform-1000`. Julia, NumPy and PyTorch are off by up to 2.25e15 ulp on the first;
  R (long-double accumulator) and JAX were also exact there
  (`bench_results/oracles/*/report.md`). Since 2026-12-19 also 3,310 generated `sum`, `binned_sum` and
  `sum_axis` cases, all within 0.5 ulp of the exact sum (journal 0011).

### C-04 "dmath: ≤ 1 ulp for exp/log1p/expm1/sin, ≤ 2 for tanh" (`docs/julia_comparison/ACCURACY_HARNESS_PLAN.md` §5)
- **Verdict:** QUALIFIED (36 edge points)
- **As tested:** max 0.674 ulp (`exp`), 0.426 (`expm1`), 0.289 (`log1p`), 0.222 (`sin`, incl.
  `sin(1e22)`), 0.435 (`tanh`) against mpmath double-double. Not correctly rounded (`exp` 0.674
  where the teachers give 0.326). Only edge grids, not a sweep. Generated programs (journal 0011): `exp` 0.81 ulp over
  569 cases, `tanh` 1.58 ulp over 571.
- **Update 2026-12-24:** for `exp`, 1.0216 ulp is proved and 0.895 ulp is the largest error found, so "≤ 1 ulp" is likely but not proved
  (C-88). The other functions have measurements only.

### C-16 "`dot` is exact"
- **Verdict:** QUALIFIED
- **Why:** the `dot` builtin sums *rounded* products exactly (`crates/cjc-runtime/src/builtins.rs:1196-1197`):
  each product is rounded first, so it is not a correctly rounded dot product. The ill-conditioned
  oracle case passes (0.047 ulp) only because its products are exact in f64.
- **Suggested wording:** "`dot` returns the correctly rounded sum of the f64-rounded products."
- **Update 2026-12-24:** its bound against the exact products is in C-88.

### C-17 Documented literal syntax (`docs/SYNTAX.md:134-147`: `100i64`, `3.14f64`, … are valid)
- **Verdict:** SUPPORTED since 2026-12-31 (journal 0113, C-137); before, REFUTED
- **As tested before:** every suffixed literal evaluated to 0 in both executors; `cjcl check` reported
  OK (`docs/audit/repros/a01_literals.cjcl`, `a01_int_suffix.cjcl`; audit A-01).

### C-18 Broadcasting follows NumPy semantics
- **Verdict:** QUALIFIED (3 cases) · CHECKED
- **As tested:** `[3,1] + [1,4]`, `[3] + [2,3]` and the incompatible `[3] + [4]` (error) agree
  with NumPy, Julia, PyTorch and JAX (oracle cases `broadcast-*`).

### C-19 Matmul accuracy within Higham's bound
- **Verdict:** VERIFIED on 1 case (8×40×16) · CHECKED
- **As tested:** worst entry at 0.0094 of γ_K·Σ|a||b| (CJC Kahan path) vs 0.034-0.044 for
  Julia, NumPy, PyTorch, JAX (oracle case `matmul-8x40x16`). Scholium's tensor-sweep checks the
  same bound on more shapes.
- **Update 2026-12-24:** `matmul` has used the fixed tree since Phase 1; the bound for it, tested on 80 hard inputs, is in C-88.

### C-20 "Gradients are accurate" (sigmoid/tanh tails; Scholium job 0001)
- **Verdict:** REFUTED in the tails
- **As tested:** `sigmoid'(20)` is off by 1.8e8 ulp and `sigmoid'(40)` returns 0 (true value
  4.25e-18); `tanh'(±20)` returns 0. PyTorch and JAX fail identically; Julia ForwardDiff is
  within 1.21 ulp (oracle cases `*-grad-tail`).

## Dependencies

### C-01 "Zero external runtime dependencies" (program text; README)
- **Verdict:** QUALIFIED
- **As tested:** reading each shipped crate's `[dependencies]`: the default build pulls `rayon`
  (`crates/cjc-runtime/Cargo.toml:14-20`, `default = ["parallel"]`) and `memmap2`
  (`crates/cjc-abng`); `cjc-analyzer` (LSP tool) pulls `lsp-server`, `lsp-types`, `serde`,
  `serde_json`; `png`/`flate2`/`zstd`/`backtrace` are behind off-by-default features.
  `cargo tree -p cjc-cli -e normal` (2026-12-13): the shipped CLI links exactly 7 external
  crates: `rayon`, `rayon-core`, `crossbeam-deque`, `crossbeam-epoch`, `crossbeam-utils`,
  `either` (all via `rayon`) and `memmap2`. `horus` and `polytrace` are in-repo path crates.
  `--no-default-features` on `cjc-cli` does not remove `rayon`: `cjc-abng` depends on
  `cjc-runtime` with its default `parallel` feature. The whole workspace (benches, demos,
  analyzer) adds `serde*`, `lsp-*`, `flate2`, `zstd*`, `tempfile`, `getrandom` and others.
- **Update (2026-12-27, journal 0090):** the README names these crates now. On Linux and macOS `libc` is
  the eighth.
- **Suggested wording:** "No external dependencies beyond `rayon` (parallel feature, on by
  default) and `memmap2` (ABNG); everything else is opt-in."

## Performance

Run: `bench_results/baseline/2026-12-13_datawolf/{report.md,results.json}`, method
`bench/baseline/run.py` (A/A noise floor at start and end, 9 interleaved rounds per pair,
each sample the in-process median of 9 ~50 ms batches, 95% bootstrap CI of the median ratio).
Machine: i7-11390H, Windows 11, Balanced power plan, clock 3418/3418 MHz at start and end,
CPU load 7% at start, no competing processes recorded at start or end. Temperature not
readable without admin. **Noise floor ±52.2%**: a ratio counts as a difference only when its
whole 95% CI lies outside 1 ± 0.522. Hygiene note: during this run I also executed five
sub-second `cjc` repro scripts (audit A-01..A-03); any affected samples sit inside that floor.
Ratios are CJC time / teacher time (> 1 = CJC slower). Rust teacher = naive idiomatic code,
same release profile (lto, codegen-units = 1, no `target-cpu`); Julia 1.10.13, OpenBLAS 1 thread.

### C-21 "CJC builtins run at native (Rust) speed" (implied by "speed comes from Rust builtins"; `docs/ARCHITECTURE-NOTES.md` §1)
- **Verdict:** QUALIFIED
- **As tested:** exact `sum` n = 1e6 is 5.46× slower than a naive Rust loop (CI 4.75-6.49);
  n = 1e3 5.01×; `dot` n = 1e6 9.59× (CI 8.76-10.66) with 6 allocations per call (A-15);
  `exp` over 1e6 (dmath `det_exp` vs platform `f64::exp`) 1.83×, within noise. Against Julia:
  `sum` 31.8×, `dot` 13.9×, `exp` 1.50× (within noise), matmul 2.7-8.1× (BLAS).
- **Why:** the reductions pay for exactness (68-limb Kulisch accumulator) and order
  invariance; the Rust and Julia teachers are not order-invariant (and are less accurate:
  C-03, oracle `sum-*`). The ratio is the determinism tax plus implementation quality, not
  one alone; `docs/ASM-GAP-ANALYSIS.md` separates them (G-1..G-3).
- **Suggested wording:** "Builtins are compiled Rust; exact reductions cost ~5× a naive
  Rust loop and ~30× Julia's SIMD `sum` on this machine."
- **Update 2026-12-14 (Phase 1 step 1, journal 0001, uncommitted):** interleaved A/B against
  `560452b`: exact `sum` n = 1e6 0.67× of its Phase 0 time (range 0.63-0.72), `dot` n = 1e6
  0.70× (0.62-0.72), `dot` n = 1e3 unchanged (0.74-1.14); output bits identical in all
  cases; `dot` allocations 6 → 5. The ratios against Rust/Julia above were **not** re-measured;
  dividing them by these A/B ratios is an estimate, not a measurement.
- **Update 2026-12-23 (Phase 5 step 1, journal 0059, `bench_results/baseline/2026-12-23_datawolf/`, floor 17.9%):** measured again against the
  teachers. CJC / Rust: `sum` n = 1e6 **3.25x** (CI 3.08-3.92), n = 1e3 3.96x; `dot` 1e6 **7.32x** (7.01-7.37), 1e3
  4.62x; `exp` **1.42x** (1.40-1.55). CJC / Julia: `sum` 13.4x, `dot` 11.6x, `exp` 1.48x. The `dot` builtin still copies
  both inputs (16 MB for 1e6 elements). The suggested wording above is out of date: use "about 3x" and "about 13x".

### C-22 Tiled matmul vs naive Rust (no prior claim; recorded as a baseline)
- **Verdict:** VERIFIED (n = 64, 128) · CHECKED
- **As tested:** n = 64: 0.33× (CI 0.28-0.37), n = 128: 0.31× (CI 0.29-0.35), i.e. CJC about
  3× faster than a naive i-k-j Rust loop, **and bit-identical to it** (FNV hash of output
  bits equal). n = 32 (Kahan path, < 64) is 2.25× slower and not bit-identical; n = 256
  (row-parallel Kahan path, `parallel` feature) is 0.44×, inside the noise floor, 111 allocs.
  Julia OpenBLAS is 2.7-7.7× faster than CJC at every size.
- **Consequence:** the bits of `matmul` depend on which of the four paths the shape selects
  (hazard H-3, audit A-05, Scholium job 0005); the benchmark shows it directly.
- **Update 2026-12-15 (Phase 1 step 2, journal 0002, committed `e047d64`, branch `claude/dapp-phase1-determinism`):** the four paths are
  gone (ADR-0059), so "bit-identical to a naive i-k-j loop" **no longer holds** for k > 64
  (and for the old < 64 Kahan sizes it now does, since one chunk is a plain k-ascending sum;
  not re-measured against Rust). Interleaved A/B against the old CJC matmul, new ÷ old:
  n = 32 0.16× (0.10-0.22), 64 1.18× (0.92-1.74; 15-round rerun 1.28×, 0.93-1.97), 128
  0.80× (0.61-0.89), 256 0.24× (0.23-0.31), 512 0.89× (0.68-1.12). The ratios against
  naive Rust and Julia above were **not** re-measured.
- **Update 2026-12-15, kernel speed-up (same bits; commit after `e047d64`; ADR-0059 "Kernel speed-up"):**
  `Tensor::matmul` vs `e047d64`, bits equal: n = 32 0.10×, 64 0.40×, 128 0.66×, 256 0.45×,
  512 0.47×. Julia re-measured interleaved (OpenBLAS): CJC ÷ Julia single thread 0.26× (n =
  32), 0.54× (64), 1.17× (128), 1.35× (256), 1.61× (512); 8 threads each 1.26× (256), 1.01×
  (512). So the "Julia 2.7-7.7× faster" above is stale; naive Rust was not re-measured.
- **Update 2026-12-15, masked edges (same bits; uncommitted; ADR-0059 "Evolution round"):**
  kernel level vs the previous kernel, paired rounds with an A/A control, 1000×20×150:
  0.63× (CI 0.50-0.74) and 0.59× (0.53-0.75); 333×129×250 0.82× (0.71-0.88) in 1 of 2 runs;
  square sizes 32-512 and 8 other rectangular shapes noise. **Hypothesis, not verified:**
  the single-thread gap to Julia at n ≥ 128 is all FMA. Support: `mmevo peak` measures the
  no-FMA 4×16 loop at 26.8-29.7 GFLOP/s and the kernel at 27-30, but OpenBLAS's own FMA
  rate was not measured.
- **Update 2026-12-16, block-resident path for 65 ≤ k ≤ 256 (same bits; uncommitted; ADR-0059):**
  `Tensor::matmul` vs `5d90c7c`, 101 rounds, A/A control 0.99-1.04: n = 128 **0.867×**
  (CI 0.831-0.890), VERIFIED; n = 256 at 8 threads 0.954× (CI 0.878-1.026), **not
  significant** (kernel-level 0.88× in five runs). The API's input copies cost 1.5-1.7×
  the kernel time at n = 64-256 (probe, `bench_results/matmul_evo/runs/probe_api_copies.txt`).
  Julia ratios were not re-measured for this change.
- **Update 2026-12-16, input copies removed (same bits; commit `e090d00`):** `Tensor::matmul`
  now reads contiguous inputs in place. vs the previous build, 101 rounds, A/A 0.96-0.98:
  n = 32 0.865×, 64 **0.592×**, 128 0.704×, 256 0.669×, 512 0.756× (every CI < 1), VERIFIED;
  2 fewer allocations per call. Julia re-measured through the API (`Tensor::matmul` vs
  `A * B`, both with an output copy, 15 rounds, `runs/julia_vs_nocopy_api_15.txt`), CJC ÷
  Julia at 1 / 4 / 8 threads: n = 32 0.30 / 0.27 / 0.33; 64 0.84 (CI 0.73-1.07) / 0.80 /
  0.88; 128 1.13 / 1.07 / 0.91 (CI 0.78-1.08); 256 1.34 / 1.17 / 1.11; 512 1.49 / 1.09
  (CI 0.93-1.17) / 1.03 (CI 0.87-1.27). The earlier 4- and 8-thread Julia ratios were taken
  with a harness that threaded every size; the library threads only from m·n·k ≥ 2²⁴.
- **Update 2026-12-23 (journal 0059, `bench_results/baseline/2026-12-23_datawolf/`):** 1 thread on both sides. CJC / naive Rust: 0.06x (n = 32), 0.12x
  (64), 0.10x (128), 0.07x (256); bits equal to Rust at 32 and 64 only. CJC / Julia: 0.28x (32), 0.71x (64, noise),
  1.05x (128, noise), 1.49x (256), 1.59x (512); 1.11x at 512 with 4 threads (noise).

### C-23 "MIR executor is faster than the tree-walk interpreter" (`docs/T0_INTERPRETER_PERF_HANDOFF.md`, memory notes)
- **Verdict:** VERIFIED · CHECKED
- **As tested:** a 1e5-iteration scalar loop: MIR 38.8 ms, 148 allocations total; eval
  70.9 ms, 300 090 allocations (3 per iteration). Same output hash in both and in Rust/Julia.
- **Language-level gap:** MIR is 268× slower than compiled Rust (CI 241-295) and 266× slower
  than Julia; eval 511× slower than Rust. There is no native backend (ARCHITECTURE-NOTES §2).
- **Update 2026-12-23 (journal 0059, `bench_results/baseline/2026-12-23_datawolf/`):** loop: MIR 317x Rust (CI 310-338) and 301x Julia; eval 638x Rust.
  Recursive `fib(18)`: MIR 537x Rust and 208x Julia; eval 4,081x Rust. MIR stays faster than eval, 2x on the loop
  and about 8x on calls. The loop ratios are above Phase 0's; the cause was not investigated.
- **Update 2026-12-24 (end of Phase 5, `bench_results/baseline/2026-12-24_datawolf/`, floor 44.6%):** with register code (C-84) MIR takes 19x Rust on the loop (CI 19-21) and 42x on
  `fib(18)` (CI 37-58). eval is unchanged within noise: 562x and 3,878x.

### C-24 ADR-0049 measured cost: "binned_sum n=1e6 3.06× slower, Tensor::mean 3.33×, dot 1.65×, n=8 0.11×" (`CJC-Lang_Obsidian_Vault/13_ADRs/ADR-0049*.md`)
- **Verdict:** UNTESTED as stated
- **Why:** those ratios compare the new exact accumulator with the old CJC one. This run
  compares CJC with naive Rust and Julia (C-21) and does not rebuild the pre-ADR-0049 code.
  Consistent in direction (the exact sum is several times slower than a plain loop) but not
  a reproduction.

### C-25 README: "Arena-based GradGraph with fused MLP layers (2.76× backward pass speedup)", "4.3× filter speedup", "expression-to-kernel gap of 1.71×", "up to 5,000× compression" (`README.md:69-83`)
- **Verdict:** UNTESTED (Phase 0 did not benchmark AD or TidyView)
- **Note:** no conditions (size, machine, baseline, noise floor) are stated next to these
  numbers; under this program's rules they need a reproducing benchmark or a qualifier.

### C-26 "Benchmarks on this machine are reproducible to a few percent"
- **Verdict:** REFUTED (for wall-clock on this laptop)
- **As tested:** A/A ratios (same binary vs itself) ranged 0.82-1.52 at the start and
  0.87-1.22 at the end; floor ±52.2%. Output bits were stable in every A/A pair. Speed claims
  below ~1.5× on this machine need allocation counts, thread CPU time, or a quieter machine
  (consistent with the existing note that wall-clock here misleads by up to ~2×).

## Phase 1 step 4 (journal 0004)

### C-27 "`--mir-opt` never changes what a program computes" (`crates/cjc-mir-exec/src/lib.rs:6678` doc: "byte-identical to `cjc-eval` for every program")
- **Verdict:** QUALIFIED · ENFORCED for the tested shapes
- **As tested on `eaf6af9`:** REFUTED. CSE across a reassignment printed `3, 3` instead of
  `3, 6`; LICM past a field write printed 3 instead of 6; unrolling leaked a body `let`
  (H-15). After journal 0004: `tests/mir_opt_miscompile.rs`, 14 programs × (eval, plain MIR,
  `--mir-opt`, default passes, 6 pass orders) agree; 11 of them fail on the old optimizer.
- **Limit:** "every program" is not tested; M4 and M5 (H-15) are open.

### C-28 "Batched ops are batch-invariant" (row i of `op(batch)` = `op(row i)`, bitwise)
- **Verdict:** VERIFIED for the listed ops · ENFORCED (`tests/batch_invariance.rs`)
- **As tested:** batch sizes 1, 2, 7, 64; rows first, middle, last; row passed alone and as a
  zero-copy slice. Runtime: softmax, layer_norm, sum/mean/var/std/max/min/sort along an axis,
  matmul, linear. Autodiff: softmax and layer_norm forward and input gradient, cross-entropy
  gradient. On `eaf6af9` 12 of the 15 tests fail (H-12, H-16, H-17, D4).
- **Limit:** attention, conv2d and pooling were checked by reading the code only; `batch_norm`
  is batch-dependent by definition.

### C-29 PyTorch `use_deterministic_algorithms` checklist
- **Verdict:** VERIFIED (by code reading) · CHECKED
- **As tested:** every op on the list mapped to its CJC equivalent
  (`docs/program/PHASE1-STEP4-DESIGN.md` §1). None runs in parallel or has a size-dependent
  order, so none is nondeterministic in PyTorch's sense. Correctness findings: index coercion
  (fixed, D4), NaN rules that differ between sibling ops (open, D5), view bugs (fixed, H-12).

## Phase 1 step 5 (journal 0005)

### C-30 "No implicit FMA" (program goal; `docs/ARCHITECTURE-NOTES.md` §9)
- **Verdict:** VERIFIED · ENFORCED
- **As tested:** `tests/determinism_source_guards.rs` scans all library sources and Cargo
  configs (2026-12-17: none found). Mutation: adding `a.mul_add(b, c)` to `cjc-runtime`
  fails `no_fma_in_library_code` with the file and line. Covers Rust sources only; there is no
  code generation from `.cjcl`.

### C-31 "Bit-identical math functions in every crate" (program goal)
- **Verdict:** VERIFIED (library code) · ENFORCED
- **As tested:** same test, libm method list; `cjc-repro/src/dmath.rs` exempt (it implements
  them). Mutation: adding `a.exp()` fails `no_platform_libm_in_library_code`. Cross-OS bit
  identity of `dmath` itself rests on the earlier musl comparison (ADR-0046) and the CI matrix,
  not on this test. Test code may still use libm.

### C-32 "Keyed random draws are independent of thread count and schedule"
- **Verdict:** VERIFIED · TESTED
- **As tested:** `tests/philox_keys.rs`: Random123 known-answer vectors (3 of 3); 100,003
  uniforms and normals filled by 1, 2, 3, 4 and 8 threads with uneven blocks in reverse order
  equal the serial fill bitwise; per-worker split keys reproduce under any join order; 8,192
  derived keys distinct; mean, variance and a 64-bin chi-square on 10^6 draws plausible; the
  five builtins give identical bits in eval, MIR and `--mir-opt`, under two different
  `--seed`s, and leave the executor's own stream untouched. Stream pinned by hash.

## Phase 1 step 6 (journal 0006)

### C-33 "Bits do not depend on which worker runs a unit, or when" (thermal contract, ADR-0060)
- **Verdict:** VERIFIED · TESTED (property)
- **As tested:** `tests/prop_tests/determinism_props.rs` P3 and P4 and `cjc-detcheck`'s
  `determinism.worker_assignment` / `repeated_runs`: random shapes and data over 13 kernels,
  each under forced schedules (units shuffled, 1–16 workers, 0–50 µs seeded delays) equal the
  one-thread reference bitwise; fixed proptest seed, 64 cases per property. Planted bugs in
  kernel bodies (matmul band offset from start order), the binned merge and the Philox fill
  are caught. Bugs in rayon's own branch are not visible to the forced schedule; C-34 covers
  them. Quantum kernels are not reached by the hook.

### C-34 "Bits do not depend on thread count, thermal mode or throttling" (program Phase 1 step 6)
- **Verdict:** VERIFIED · TESTED (property)
- **As tested:** P1 (thread cap 1–16) and P2 (thermal mode, cap 0–16, adaptive on/off,
  arbitrary burst/sustain patterns of length 1–8) over the same 13 kernels and generated
  inputs; extends the fixed-input `tests/thermal_contract.rs` (step 3). Planted rayon-branch
  bugs (completion-order collect, left fold when threads > 1, start-order unit numbering) each
  fail P1 and P2. The three `.cjcl` programs also agree across `cjc-eval`, MIR and `--mir-opt`.

## Phase 1 step 7 (journal 0007)

### C-35 "A reduction on the fixed tree does not depend on the scheduler, for any combine" (program Phase 1 step 7)
- **Verdict:** PROVED (model) · TESTED (bridge). Main theorem pending the learning gate.
- **As proved:** `proofs/lean/CJCProofs/FixedTree.lean`, core Lean 4.36.0, no Mathlib, no
  `sorry`. For any `combine : α → α → α` (no laws), any `map` and any finishing order in which
  every unit appears (repeats allowed), the scheduled reduction equals the serial fixed-tree
  reduction (`scheduler_independent`, statement to be written by Adam; proof checked in scratch
  as one term from `tree_congr` and `runSchedule_mem`). Supporting theorems proved:
  `slots_disjoint` (`for_each_unit`), `incomplete_schedule_detected`, `splitPoint_pow2`, and
  `completion_order_fold_not_independent` (folding in finishing order is schedule-dependent).
  `#print axioms`: none, or `propext`/`Quot.sound` only.
- **Scope:** proves the model, not the Rust code (no Aeneas). Assumptions A1–A4 in the file
  header. Link by test: `tests/lean_model_bridge.rs` checks Rust's split point equals Lean's for
  n ≤ 2^16 and near 2^17..2^40, and `fixed_tree_reduce`'s shapes equal Lean's for n = 1..64 (a
  balanced-split mutant fails at n = 3).

## Phase 2 step 1 (journal 0008)

### C-36 "`cjc-eval`, MIR, `--mir-opt` and `--mir-mono` give the same result, to the bit"
- **Verdict:** QUALIFIED · ENFORCED (fixed corpus) · TESTED (campaign)
- **As tested:** `cjc-difffuzz`, 180,000 generated programs (3 profiles, seeds from 6,000,000 and
  7,000,000), no disagreement; 1,500 programs rerun by `fuzz/difffuzz/tests/tier_a.rs`.
- **Scope:** scalars, strings, arrays, tensors, helpers, `if`, counted loops. No structs, closures,
  `match` or gradients. Accepted exception (owner decision 2026-12-19): the optimizer may delete or
  move a type or shape error, but not a division by zero (journal 0008, B6). Agreement does not show that a kernel
  shared by the executors is right.
- **Rule (journal 0045):** values by bits, errors by kind, errors of kind `Other` by their text, panics never.
  41,000 more programs with that rule, from seed 980,000,000: no disagreement.

### C-37 "The fuzzer finds planted optimizer bugs"
- **Verdict:** QUALIFIED · CHECKED
- **As tested:** of the three H-15 miscompiles put back one at a time, 60,000 programs found one
  (round 1), then two after harness fixes (round 2). The third needed 300,000 more. Both
  single-executor mutants were found in both rounds. Three shared-kernel mutants are invisible to
  this comparison. Evidence: `bench_results/phase2_step1/`.

### C-38 "A program's result does not depend on the schedule, to the bit"
- **Verdict:** QUALIFIED · ENFORCED (12 programs) · TESTED (campaign)
- **As tested:** `cjc-difffuzz --profile parallel`, 400 generated programs under 2,800 schedules
  (thread counts, throttle patterns, forced unit orders), no difference. Extends C-33 from single
  kernels to whole programs.
- **Scope:** one machine; plain MIR; `matmul`, `bmm` and element-wise operations on tensors of
  102,400 elements.

### C-39 "A tensor operation equals the same scalar operation on each element, to the bit"
- **Verdict:** QUALIFIED · ENFORCED (1,200 programs) · TESTED (campaign)
- **As tested:** 90,000 generated programs with 113,181 rewrites found one difference, tensor / scalar,
  now fixed (journal 0010); then 40,000 programs with 76,327 rewrites and no known gap, no difference.
- **Scope:** axes of at most 17; `+ - * /`, negation, `abs`, `matmul`, `bmm`, transpose, reshape,
  slice, `set`; `mean_axis` against `sum_axis / n`. The same runs check a view against its copy and a row against that row alone.

### C-40 "CJC's numeric operations give the right answer, judged by NumPy, Julia and exact arithmetic"
- **Verdict:** QUALIFIED · TESTED (campaign)
- **As tested:** 116,168 operations from 8,000 generated programs. `+ - * / %`, `sqrt` and `floor` give
  the nearest f64; inexact operations stay inside their error bounds (`oracles/fuzz.py`). Integer `**`
  was wrong above 2^53 and is now exact (journal 0012; 60,298 more operations). NaN in `max`,
  `min` and `relu` now gives NaN (journal 0020; 232,988 operations), and so do `clamp`,
  `argmax`, `cummax` and the windows (journal 0022, `oracles/extremum.py`). `var` and `std` no
  longer overflow needlessly (journal 0021).
- **Scope:** tensors of at most 17 per axis. `gelu` and `softmax` are checked against CJC's own formula.

### C-41 "Data-frame verbs agree with dplyr"
- **Verdict:** QUALIFIED · ENFORCED (executors only, 600 chains) · TESTED (dplyr campaign)
- **As tested:** 8,000 chains of 11 verbs, no difference after applying CJC's rules for group order and NaN in a
  filter. NaN in a descending sort now follows dplyr (journal 0012), and so does a missing cell of a left join:
  NaN, no longer 0 (journal 0023). Group keys keep the type of their column (journal 0025). Both zeros are one key
  (journal 0026). 10,000 more chains since then, with -0 in the data: no difference.
- **Scope:** CSV frames without missing values; one join key. Categorical columns are covered
  by Rust tests only (T6, fixed in journal 0012).

### C-42 "CJC's first-order gradients are right, judged by exact arithmetic, PyTorch and JAX"
- **Verdict:** QUALIFIED · ENFORCED (CJC against itself, 1,500 graphs) · TESTED (campaign)
- **As tested:** 11,941 random graphs over all 38 operations, after three fixes (journal 0013),
  and 6,000 more after the `cross_entropy` fix (journal 0016). Against itself 99,529 graphs, equal to
  the bit except the sign of zeros (journal 0017). `pow(x, 0)` at 0 is fixed (journal 0018), and so is
  `batch_norm` (journal 0019). Exception: lost digits in tails such as `1 - tanh^2` (Scholium job 0001).
- **Scope:** small tensors. Not at kinks such as `relu(0)`. No second derivatives.

### C-43 "CJC's unsafe code makes no bad memory access"
- **Verdict:** QUALIFIED · ENFORCED (bounds tests) · TESTED (AddressSanitizer, by hand)
- **As tested:** clean after four fixes (journal 0014): 1,972 tests of the crates with unsafe numeric
  code, 5,060 fuzzer programs and 3,984 gradient graphs. The code before the fixes is the control, and all four errors were reported.
- **Scope:** Windows, AVX2 and AVX-512 paths of this machine. Not aliasing, not data races, not
  `cjc-cli` or `polytrace`.

### C-44 "The fuzzer reaches most of CJC"
- **Verdict:** REFUTED
- **As tested:** it reaches 9% of the lines of `cjc-runtime`, 26% of `cjc-mir-exec`, and none of
  `cjc-quantum` or the type checker (journal 0014). A clean campaign says nothing about the rest. With the statistics
  functions it is 21% of `cjc-runtime` (journal 0043).

### C-45 "Random search finds the planted faults within 4,000 programs"
- **Verdict:** QUALIFIED · TESTED (20 starts per fault)
- **As tested:** 12 of 15 faults in every start. `zero` in 13 of 20, `cse` in 1, `licm` in none (journal 0015).
- **Scope:** this is the baseline for an evolved search. It depends only on the seeds.

### C-46 "The CSV reader types columns as pandas does"
- **Verdict:** QUALIFIED · ENFORCED (15 columns) · TESTED (pandas campaign)
- **As tested:** 9,000 random columns, no difference after one CJC rule: booleans with a missing cell become 1, 0 and NaN
  (journal 0024, `oracles/csv_types.py`). The old reader got 3,069 of them wrong.
- **Scope:** columns of 1 to 6 cells. `NA` is text in CJC. Not `StreamingCsvProcessor`, not `cjcl locke`.

### C-47 "Ranks and the statistics built on them agree with SciPy"
- **Verdict:** QUALIFIED · ENFORCED (11 tests) · TESTED (SciPy campaign)
- **As tested:** 14 functions on 6,000 random inputs with ties and both zeros, no difference (journals 0027 to
  0029, `oracles/ranks.py`). Before, -0 and 0 were not tied, `auc_roc` ignored all ties, and the p-values of the
  three rank tests were not corrected for them.
- **Scope:** up to 11 values. For NaN see C-50. The p-values are the large-sample approximations, without continuity correction.

### C-48 "A LazyView gives the same result as its steps run one by one"
- **Verdict:** QUALIFIED · ENFORCED (8 tests) · TESTED (random chains)
- **As tested:** 1,000,000 random chains of up to six steps, through `collect` and `collect_batched`, no difference in names, types
  or bits (journal 0030, `tests/lazy_view.rs`). Before, 45,260 of 200,000 differed.
- **Scope:** steps that are valid one by one. Not summaries that stream, which have their own order of groups. A computed column
  without rows is Float.

### C-49 "Grouped medians, quantiles and IQRs agree with NumPy"
- **Verdict:** QUALIFIED · ENFORCED (3 tests) · TESTED (NumPy campaign)
- **As tested:** 100,000 random groups, 41,898 with a NaN, no difference and no effect of the order of rows
  (journal 0031, `oracles/medians.py`). Before, 27,863 panicked and 10,450 were wrong.
- **Scope:** up to 60 finite values or NaN per group. Not infinities. Rust only.

### C-50 "The sign of a NaN changes no sort, rank or statistic"
- **Verdict:** QUALIFIED · ENFORCED (5 tests) · TESTED (SciPy and NumPy campaign)
- **As tested:** 166,744 calls of 26 kinds on arrays with NaN of both signs, no difference (journal 0032, `oracles/ranks.py --nan`).
  NaN is the largest value in sorts and ranks, and a statistic of data with a NaN is NaN. Before, 65,364 differed.
- **Scope:** the functions listed in journal 0032. Charts: see C-51. Not `cjc-abng`.

### C-51 "A chart of data with missing values is the chart without them"
- **Verdict:** QUALIFIED · ENFORCED (7 tests)
- **As tested:** 40 random data sets in 21 kinds of chart, byte for byte (journal 0033, `tests/chart_nan.rs`). Lines, areas and steps have a
  gap instead. Before, some charts panicked and others wrote `NaN` into the file.
- **Scope:** rows where all values are missing. A row with one good value still counts for the range of its axis.

### C-52 "A test of data with a NaN never prints a p-value"
- **Verdict:** QUALIFIED · ENFORCED (3 tests)
- **As tested:** 20 kinds of call with a NaN at every position, in both executors (journal 0034, `tests/p_values.rs`). `fdr_bh` and
  `bonferroni` agree with `p.adjust` in R on 20,000 random lists.
- **Scope:** NaN in the data only. It does not say that a p-value of other data is right.

### C-53 "Bartlett's test agrees with R and SciPy"
- **Verdict:** VERIFIED · ENFORCED (4 tests)
- **As tested:** 2,000 random calls against SciPy to 1e-10, two answers of R to 1e-12, and the same bits in three units of the data
  (journal 0035, `tests/bartlett.rs`, `oracles/tests_scipy.py`). Before, every call was wrong.
- **Scope:** `bartlett_test`.

### C-54 "The F-test agrees with R and SciPy"
- **Verdict:** VERIFIED · ENFORCED (4 tests)
- **As tested:** 4,000 random calls against SciPy to 1e-10, four answers of R to 1e-12, and 5,000 random pairs in both orders (journal 0036,
  `tests/f_test.rs`, `oracles/tests_scipy.py`). Before, 185 of the 4,000 p-values were above 1.
- **Scope:** `f_test`, also for a group without variance.

### C-55 "Distribution functions are right at infinity, NaN and 0"
- **Verdict:** QUALIFIED · ENFORCED (4 tests)
- **As tested:** 680 edge calls of 21 functions against SciPy (journal 0037, `tests/distribution_edges.rs`, `oracles/distributions.py`).
- **Scope:** the edges only. Large parameters: see C-56. Quantiles: see C-57.

### C-56 "Chi-squared, t and F are accurate up to 1e12 degrees of freedom"
- **Verdict:** VERIFIED · ENFORCED (6 tests)
- **As tested:** 280 calls against integrals in 40 digits: errors up to 6e-10 for `chi2_cdf`, 7e-16 for `t_cdf` and 4e-11 for `f_cdf`
  (journal 0038, `tests/large_parameters.rs`, `oracles/large_parameters.py`). Before, up to 0.5, 6e-4 and 96.
- **Scope:** absolute error of the cdf from 3,000 to 1e12 degrees of freedom. `gamma_cdf` and `beta_cdf` use the same code, and agree with
  SciPy for parameters up to 200,000.

### C-57 "Quantiles of t, chi-squared and F are accurate for any p"
- **Verdict:** VERIFIED · ENFORCED (6 tests)
- **As tested:** 1,080 calls for p from 1e-300 to 1 - 1e-15, checked with 50-digit tail probabilities: relative errors up to 1e-12. Before,
  357 were wrong by more than 1e-9 (journal 0039, `tests/quantiles.rs`, `oracles/quantiles.py`).
- **Scope:** 0.5 to 5,000 degrees of freedom. For `normal_ppf`, see C-58.

### C-58 "The normal quantile is accurate to the last digits"
- **Verdict:** VERIFIED · ENFORCED (6 tests)
- **As tested:** 5,117 calls against 60 digits: relative errors up to 8.0e-16. Before, up to 1.1e-9 (journal 0040,
  `tests/normal_quantile.rs`, `oracles/normal.py`).
- **Scope:** p from 1e-307 to 1 - 1e-16. Below, the error is up to 2e-9.

### C-59 "Very small p-values keep their digits"
- **Verdict:** VERIFIED · ENFORCED (8 tests, 1 unit test)
- **As tested:** 5,437 p-values of 14 tests against 50 digits: relative errors up to 1.4e-12. Before, 1,398 were wrong by more than 1e-9, and
  953 of them were 0 (journal 0042, `tests/small_p_values.rs`, `oracles/small_p.py`).
- **Scope:** the step from the statistic to the p-value, down to 1e-300. `tukey_hsd` and `anderson_darling` still approximate.

### C-60 "The fuzzer tests the statistics functions"
- **Verdict:** QUALIFIED · ENFORCED (4 of the fuzzer's tests)
- **As tested:** 83 functions in 60,000 programs without a disagreement. Of six planted faults it found five, all within the first 254
  programs (journal 0043, `bench_results/phase2_fuzz_stats/`).
- **Scope:** differences between executors, and the effect of the order of the data on 11 functions. A formula that is wrong everywhere in the
  same way is invisible to it.

### C-61 "The p-value of `tukey_hsd` is exact, also when it is tiny"
- **Verdict:** SUPPORTED · ENFORCED (`tests/open_findings_phase2.rs`)
- **As tested:** relative error at most 4.9e-9 against the exact k = 2 identity on 120 cases down to p = 4e-272, 2.5e-15 against
  mpmath on 7 cases with k = 3 to 20; 606 values of `oracles/small_p.py` within 6.1e-10 (journal 0044).
- **Scope:** df >= 1. SciPy is reliable only for p > 1e-5 here and R's `ptukey` is wrong in heavy tails; neither is the judge.

### C-62 "Each elementwise derivative rule is written once, and the backward pass agrees with itself to the bit"
- **Verdict:** SUPPORTED · ENFORCED (`crates/cjc-ad/tests/one_rule_per_op.rs`, the gradient fuzzer's self-check)
- **As tested:** the 16 elementwise ops have one forward rule and one pullback (`crates/cjc-ad/src/rules.rs`), used by the
  constructors, `reforward`, the backward pass and the fused layers; the rules keep the old formulas' bits on 423 inputs.
  `backward` is `backward_with_seed(ones)`, to the bit with the sign of zero, on 19,915 fuzzer graphs; fused MLP layers have
  the gradients of the same layer from separate ops, to the bit, for all 9 activations (journal 0046).
- **Scope:** reverse mode on `f64`. Structural and row-wise ops were one copy before and are not generic over `Scalar` yet.

### C-63 "The gradients of sigmoid and tanh are accurate to a few ulp everywhere, the tails included"
- **Verdict:** SUPPORTED · ENFORCED (`crates/cjc-ad/tests/sigmoid_tanh_tails.rs`)
- **As tested:** the slopes are computed from the input, `s / (1 + s)²` with `s = e^-|x|` (sigmoid) and `4s / (1 + s)²`
  with `s = e^-2|x|` (tanh), in the one rule every site uses. Against mpmath at 50 digits on 12,045 inputs from 1e-8 to 800
  and both signs, the largest error is 3.15 ulp (sigmoid) and 3.07 ulp (tanh); before, the slopes were 0 at sigmoid x > 37
  and tanh |x| > 19 (`oracles/act_grad.py`). The 80-digit judge's job-0001 cases on the 1,468 fuzzer graphs that changed
  drop from 570 to 46, none in a plain sigmoid or tanh group (journal 0047).
- **Scope:** sigmoid and tanh, including the fused layers. GELU and SiLU are C-97. Costs one
  exponential per element: `tanh` forward and backward is 1.44× slower than at `f0486bf`.

### C-64 "Second derivatives are exact up to rounding, with no step size"
- **Verdict:** SUPPORTED · ENFORCED (`crates/cjc-ad/tests/exact_second_order.rs`; fuzzer self-check "gradient_and_hvp
  and backward")
- **As tested:** `hvp`, `gradient_and_hvp`, `hessian`, `hessian_diag` and `double_backward` run the one backward pass on
  dual tensors after a forward pass with tangent `v` (forward-over-reverse, ADR-0050). Scholium's `second_order_exact`
  case within 1e-13; cross-entropy's `diag(p) - p pᵀ` within 4e-16; ⟨u, Hv⟩ = ⟨Hu, v⟩ within 1e-13 on five graph families;
  the gradient part equals `backward` to the bit on 19,915 fuzzer graphs, whose first-order bits are those of `e297a1b`.
  Against a 120-digit reference on 1,791 graphs (`oracles/hvp.py`): no "CJC wrong"; 80 graphs miss the first-order
  tolerance where PyTorch or JAX also does, CJC's error at most 16 times that teacher's (journal 0048).
- **Scope:** second derivatives of one parameter (H·v, its rows, its diagonal). Zero curvature at kinks, as in JAX. Not
  for graphs with `StructField` or `MapLookup` between parameter and loss (an error). No Taylor mode (`Jet<N>`). One
  H·v costs 3-7 backward passes.

### C-65 "Every derivative rule is within a few ulp of the exact value, up to second order, away from documented edges"
- **Verdict:** SUPPORTED · ENFORCED (`crates/cjc-ad/tests/edge_rules.rs`; `oracles/rules.py` exits 0 only when every
  case off the reference is in its `KNOWN` list)
- **As tested:** 861 fixed cases (`cjc-difffuzz rules`): 19 unary ops, pow at 8 exponents, division, softmax and
  cross-entropy, at signed zeros, subnormals, overflow edges, ±1e300, infinities and NaN. Against closed forms at 60
  digits, value, first and second derivative are within 1.8 ulp for every op except GELU's tails and sigmoid
  and SiLU below x = -745 (known, journal 0049), cross-entropy's gradient (2.7 ulp) and SiLU's slope (6.7 ulp at
  x = 20, inside the 8 ulp tolerance; corrected in journal 0051, which first read "0.5 to 2.7 ulp for every op"). Since journal 0075 SiLU's slope is within 1.1 ulp there,
  and GELU is off only at |x| >= 20. ChainRules 1.74.15 and JAX 0.4.35 run on the same cases; where no
  reference exists their outcome kinds are listed as conventions. Cross-entropy's gradient has Stan's form.
- **Scope:** single ops at fixed points; graphs are C-62 to C-64's. Second derivatives where a zero tangent meets an
  infinite value use strong zeros (as JAX). abs, relu, clamp and pow(0) give gradient 0 at NaN.

### C-66 "Kahan summation keeps infinities"
- **Verdict:** SUPPORTED · ENFORCED (`crates/cjc-repro/tests/kahan_infinities.rs`)
- **As tested:** every accumulator in `cjc-repro` (`KahanAccumulatorF64`, `F32`, `F64x4`, `F64x8`, `kahan_sum_f64`,
  `kahan_sum_f32`) gives the IEEE sum (±inf or NaN) for nine inputs with infinities, NaN or overflow; [inf, 1] gave NaN
  before. Finite sums keep their bits.
- **Scope:** `cjc-repro` only. 14 hand-written Kahan loops in 9 other files are not fixed (journal 0049). Costs about 5%
  per `add`.

### C-67 "From `.cjcl`, the runtime tape costs about 2× a hand-written adjoint; without the interpreter, about 100×"
- **Verdict:** SUPPORTED (measured once, not enforced)
- **As tested:** a 400-node scalar graph (100 rounds of sin, mul, add, tanh|sigmoid). Rust: tape 81-115× slower than a
  hand-written adjoint with the same gradient bits. `.cjcl`: 1.8-2.5×, median 2.2, 5 alternating rounds. Release,
  Windows 11, 2026-12-21 (`bench_results/phase3_step5/`, journal 0050).
- **Scope:** scalar graphs; the tape's cost is per node (2-4 µs) and small next to large tensor ops. Wall clock.

### C-68 "Every autodiff op is specified: its reference rule, how it is checked, and its known edges"
- **Verdict:** SUPPORTED · ENFORCED (`crates/cjc-ad/tests/spec_covers_every_op.rs`: a `GradOp` without a row in
  `docs/AUTODIFF-SPEC.md` fails)
- **As tested:** 40 `GradOp` variants, 40 rows. ChainRules locations from the pinned package; Scholium sweep of
  `b01737e` 141/141, ledger intact; 19/19 CAS specs pass (journal 0051).
- **Scope:** the spec lists evidence, it does not re-check it. 10 ops have no Scholium record (the fuzzer checks them); the open
  findings are in its §4.

### C-69 "Scholium accepts jobs 0001-0003 (sigmoid/tanh tails, exact second order, one copy per rule)"
- **Verdict:** SUPPORTED in the Scholium scratch clone (`cjc-phase3-jobs`, `f62046c`); not yet in Scholium itself
  (PR pending)
- **As tested:** CJC `ebc0cfe`; 96, 144 and 361 records, all pass; gate attempt 2 `accept` under per-kind required
  checks (owner decision 2026-12-21; attempt 1 `retry` with no failing check). Second-order records now include
  determinism and H·v symmetry. Journal 0052.
- **Scope:** job 0003's "one copy" criterion holds per crate, not across `cjc-ad` and `cjc-runtime`. Kani not run.

### C-70 "No CJC value is a signaling NaN, so `x * 1`, `x / 1` and `x - 0` keep every bit of every float a program holds"
- **Verdict:** SUPPORTED on x86-64 (this machine); argued for AArch64 with `FPCR.DN = 0` from IEEE 754 §6.2.3, not
  tested there
- **As tested:** `tests/no_signaling_nan.rs` (5) and `cjc-repro` `nan::tests` (4). Before the change a map held a
  decoded signaling NaN and `x * 1.0` as two keys (printed `2` in both executors); after, `1` in eval, MIR-exec and
  optimized MIR-exec. Mutation (no `quiet_nan` in `Tensor::from_bytes`) fails 3 of 5. Journal 0053, ADR-0062.
- **Scope:** decoders in `cjc-runtime` and `cjc-snap` (source scan). `cjc-abng`, `cjc-cana-compress` and
  `cjc-locke` binary formats still decode raw bits. RISC-V and default-NaN modes are outside the claim.

### C-71 "`cjc-egraph` restores congruence exactly and deterministically, and every equality it finds has a replayable explanation"
- **Verdict:** SUPPORTED by tests (not proved; Kani not run, owner decision Q3)
- **As tested:** `crates/cjc-egraph/tests/egraph.rs`, 16 tests: rebuild equals a naive congruence closure on 150
  deterministic random cases; saturation independent of rule order on egg's division example; node-limited runs
  repeat bit for bit; every explanation in the saturated example replays as rule instances and congruences.
  Mutations of rebuild: 3 of 4 caught, the fourth shown equivalent. Journal 0054.
- **Scope:** generic over any totally ordered operator type. No performance claim.
- **On MIR (step 7):** the proof of every rewrite the `egraph` pass makes on 10,000 seeded random trees replays (773
  trees changed, 811 rule steps); two mutations of the recorded reason are caught. Rule steps are checked up to
  equalities already in the graph. Journal 0055, step 7 addendum.

### C-72 "The `egraph` pass gives the same results as today's pipeline, bit for bit"
- **Verdict:** SUPPORTED by tests (differential; not proved)
- **As tested:** `tests/egraph_pass_parity.rs`: `tests/fixtures` and `fuzz/corpus` under the default sequence,
  with `egraph` instead of and after `strength_reduce`, and `egraph` alone vs no passes; 12 targeted programs
  (signed zeros, NaN, infinities, i64 extremes, printing calls, failing operands) also match the AST interpreter.
  Differential fuzzer with a fifth executor `mir-egraph`: 10,000 programs, 0 disagreements. Whole tracked
  corpus (184 files): 166 same, 0 differ, 16 non-deterministic (clock), 1 timeout, 1 parse-error fixture. Mutants of R1, R3, R8, R9 caught. Journal 0055.
- **Scope:** owner decision Q4: the pass is not in the default sequence. Rules fire only where a kind is known
  statically (literal trees), as in strength reduction. Cost: 19.3× strength reduction's cycles (journal 0055); not a speed claim.

### C-73 "Every rule the `egraph` pass applies is exact for every input its condition admits"
- **Verdict:** PROVED by Z3 against a model of the runtime, and by Lean for the ring and Bool forms; NaN
  payloads by ADR-0062 D2 and a hardware test, not proved
- **As tested:** Scholium job 0008: `specs/rewrite/r01-r15.json`, 31 records `unsat` (z3-solver 5.5.0);
  3 known-bad rules refuted (`x+0.0` at `-0.0`, R8 hiding a failure, Int `x*1.0`); 4 spec mutations refuted.
  `lean/ScholiumProofs/Rewrite.lean`. `tests/rewrite_certificates.rs` ties the records to `rules()`.
  Journal 0056.
- **Since C-141** overflow is an error, which Scholium's model does not have. `oracles/rule_cert.py` has it and proves the
  30 forms again in CI. The Int form of R14 is gone (journal 0117).
- **Scope:** the model is transcribed from `binop_int`, `binop_float`, `eval_unary`; that the pass checks the
  conditions correctly is tested (C-72), not proved.

### C-74 "The e-graph keeps its union-find and hash-consing invariants, and a rule's condition says yes only when strength reduction's would"
- **Verdict:** SUPPORTED by property tests (not proved; Kani not run, owner decision Q3)
- **As tested:** `tests/egraph_properties.rs` (proptest, 3 properties x 512 cases); `egraph_pass.rs` module
  `properties` (10,000 seeded MIR trees, 76,666 subtrees, every rule form accepted at least once). Mutations:
  7 of 7 caught (3 in the e-graph, 4 in the conditions). Journal 0057.
- **Scope:** random inputs, not all inputs. The matcher property is relative to `optimize::static_kind`,
  `is_int_total` and `is_trivial_operand`; their link to the runtime is C-72 and C-73.

### C-75 "`cjc-eval` and MIR agree on unit-variant patterns" (finding F1 fixed)
- **Verdict:** SUPPORTED by tests
- **As tested:** `tests/adt/` runs six ADT programs in eval, MIR and optimized MIR against hand-worked output;
  with the old eval, 3 fail in eval only. AST scan of all 184 tracked programs: none uses a bare variant name as a
  pattern, so no tracked output changes. Journal 0058.
- **Scope:** changes eval's output for programs matching on unit variants other than `None`, or on `None`
  against a non-enum value: they now print what MIR printed.

### C-76 "`cjcl check` finds every missing case of a `match` and every unreachable arm"
- **Verdict:** SUPPORTED by tests (Maranget's algorithm, JFP 2007; not proved for CJC's implementation)
- **As tested:** `tests/adt/exhaustiveness.rs`, 11 tests with nested variants, tuples, structs, records,
  booleans, integers, a recursive enum, `Any` scrutinees and signed-zero literals; 8 fail on the old flat check.
  No new diagnostic on the 184 tracked programs. Journal 0058.
- **Scope:** no guards in CJC. Types come from the checker or are inferred from patterns; a pattern on an
  unknown struct is treated as a constructor of its own. The checker runs in `check`, `ci` and `doctor`, not
  in `run`.

### C-77 "Writing one element of an unshared array or tensor copies all of it, in both executors"
- **Verdict:** SUPPORTED by exact byte counts (a defect, to be fixed in Phase 5 step 2)
- **As tested:** n writes to an n-element array allocate 72.4, 288.7 and 1,153 MB at n = 1,000, 2,000 and 4,000:
  n x n x 72 bytes, where 72 is the size of `Value`. eval allocates the same at 4,000. `t = t.set(..)` allocates 8.6,
  33.2 and 130.4 MB: n x n x 8 bytes. `bench_results/baseline/2026-12-23_datawolf/`, journal 0059.
- **Scope:** variables holding the array or tensor directly. Struct fields use the same code by reading; not measured.
- **Update 2026-12-23:** FIXED in Phase 5 step 2 (C-79).

### C-78 "Running `a * b + c - d` as three tensor operations gives the same bits as one fused loop"
- **Verdict:** SUPPORTED by test, one input set per size
- **As tested:** output hashes equal to Rust's fused loop at n = 1e3 and 1e6 (and Julia's at 1e3). Three operations
  allocate 24 MB against 8 MB and take 2.88x as long (CI 2.80-3.04). Journal 0059.
- **Scope:** finite inputs in [-1, 1), no FMA on either side. NaN payloads and infinities were not tested.

### C-79 "An element write copies only when the value is shared"
- **Verdict:** SUPPORTED by tests and exact byte counts
- **As tested:** `tests/mosaic`: 4x the writes allocate less than 6x the bytes; a shared value is copied once. 4,000 array
  writes: 1,153 MB to 1.2 MB, 0.013x the time in MIR and 0.022x in eval; 4,000 tensor writes about 0.5x.
  `bench_results/phase5_step2/ab.md`, journal 0060.
- **Scope:** `a[i] = v` and `t = t.set(..)` on a variable. `let u = t.set(..)` copies, as it must.

### C-80 "Sharing is never observable: a write through one variable does not change another"
- **Verdict:** SUPPORTED by a property test (256 random programs in eval, MIR and optimized MIR, against a model)
- **As tested:** arrays, tensors and structs; assignment, element copies, calls that write their parameter, closures,
  `array_push`. With copy-on-write switched off the test fails.
- **Scope:** maps and sets are shared by design and are not covered. An exception in ADR-0048's `a = array_push(a, x)`, when
  `x` assigns `a`, was fixed the same day (`tests/test_move_on_last_use.rs`).

### C-81 "A CJC program cannot create a reference cycle through a map"
- **Verdict:** SUPPORTED by tests (ten ways to close a cycle, each an error in all three executors) and by reading:
  `Value::Map` is the only variant that holds values and is written through a shared handle
- **Scope:** `cjc-snap` builds maps while decoding, from data that cannot contain a cycle. Cost: inserting a
  1,000-element array takes 6.7x as long.

### C-82 "`@memoize` and `memo_call` return what the function would return"
- **Verdict:** WAS WRONG in both executors, fixed 2026-12-24 (journal 0061). SUPPORTED by tests since, for functions that
  depend only on their arguments.
- **As tested:** two functions with equal arguments, tail calls into and out of a memoized function, a map changed by the
  call, arguments that cannot be hashed, redefinition, errors; eval, MIR and optimized MIR (`tests/test_decorators.rs`).
- **Scope:** a function with side effects runs them on the first call only. **Not true for a function that returns a map or
  set** which the caller then changes: later calls return the changed one.

### C-83 "Deep recursion stops with an error, at the same call in every executor"
- **Verdict:** WAS WRONG: the process aborted beyond about 105 calls. SUPPORTED by tests since 2026-12-24 (journal 0062,
  ADR-0064)
- **As tested:** 10,000 nested calls work and 10,001 give `E8003`, for five shapes of recursion in eval, MIR and optimized MIR
  (`tests/recursion_limit.rs`, release). Tail calls of 30,000 work in all three.
- **Scope:** release builds, on the stack that `cjcl` or `with_deep_stack` provides; measured on Windows. A recursive call
  inside a very deeply nested expression can need more stack per call. Debug builds overflow at about 6,000 calls for the
  worst shape.

### C-84 "Register code gives what the interpreter gives: the same bits, errors and output"
- **Verdict:** SUPPORTED by tests and fuzzing (journal 0063, ADR-0065)
- **As tested:** every operator on edge values, control flow, calls, the recursion limit, and 22 kinds of function that must
  not be compiled, against the tree interpreter on plain and optimized MIR (`tests/regcode.rs`). Fuzzer: 8,000 programs of numeric functions and 10,000 mixed programs, no disagreement. All 16,044
  generated numeric functions were compiled.
- **Correction 2026-12-26 (journal 0076):** the tests and the fuzzer left out the escape labels that `cjcl` adds, so that count was not true of `cjcl`: a computed `let` could keep a function out. Fixed, see C-98.
- **Speed:** inside the executor, 15x on integer and float loops, 13x on `fib(20)`, 8x on Collatz lengths, 1.1x when an
  interpreted loop makes tiny calls.
- **Scope:** MIR only. `cjcl run` without `--mir-opt` uses eval and gains nothing. A function that touches an array, a
  tensor, a string or a builtin is not compiled.

### C-85 "Planning the optimizer passes takes time in proportion to the program"
- **Verdict:** WAS WRONG: 15 to 24 times the time for twice the functions. SUPPORTED by measurement since 2026-12-24
  (journal 0064)
- **As tested:** 10 to 2,400 small functions, 0.05 to 36 ms. The plans are byte-identical to the old ones in 1,720 comparisons.
  A test counts one prediction per program (`tests/planner_scaling.rs`).
- **Scope:** the planner of `--mir-opt`. The legality gate is still quadratic with a small constant.

### C-86 "Writing a result into a temporary never changes a value"
- **Verdict:** SUPPORTED by tests since 2026-12-24 (journal 0065, ADR-0066)
- **As tested:** every operator, side and nine sizes with special values, by bits against scalar code; nine kinds of view against each
  other; tensors held by variables, arrays, tuples, structs, closures and globals; forced schedules with 1, 3 and 16 workers
  (`tests/tensor_in_place.rs`). 10,000 fuzzer programs. Ten planted mistakes caught.
- **Speed:** `a * b + c - d` takes 2 allocations, was 26, and 0.23 to 0.64 of the time through `cjcl run --mir-opt`. Two of five real
  programs gain nothing measurable.
- **Scope:** NaN bits are not compared (ADR-0062). Compound assignment in the AST executor and methods still allocate.

### C-87 "Broadcasting, method calls and `push` give the same results with fewer allocations"
- **Verdict:** SUPPORTED by tests since 2026-12-24 (journal 0066, ADR-0048 amended)
- **As tested:** broadcasting against views read index by index, for every pair of shapes up to rank 3 with sizes 0 to 3 and up to rank 4
  with sizes 1 and 2, views, ranks 7 to 10 and errors (`tests/small_allocations.rs`); `push` against `array_push` in every program of
  `tests/test_move_on_last_use.rs`. 9,000 fuzzer programs. Fourteen planted mistakes caught.
- **Speed:** 0.69 of the time for the MLP benchmark and 0.87 to 0.94 for three other programs, through `cjcl run`. Three of seven gain
  nothing measurable.
- **Scope:** `push` is in place only for `a = push(a, x)`. Matrix products, transposes and the gradient tape still allocate as before.

### C-88 "`matmul`, `dot`, `sum` and `exp` have stated error bounds that hold"
- **Verdict:** DERIVED by hand (`exp`: by script) and SUPPORTED by tests since 2026-12-24 (journal 0067, `docs/spec/ACCURACY-BOUNDS.md`)
- **Bounds:** `matmul` g(m) S with m = min(k, 64) + ceil(log2(ceil(k / 64))), 70 at k = 4,096; `sum` 0.5 ulp; `dot` 0.5 ulp + u S; `exp` 1.0216 ulp.
- **As tested:** 80 inputs with exact references, among them cancellation, subnormal products and values that a plain loop loses
  (`tests/accuracy_bounds.rs`). `exp`: 10^6 points against the bound of their slice, and a directed search. Eight planted mistakes: all caught.
- **Scope:** no overflow, no NaN. The bounds of `matmul` and `dot` are proved in Lean for a model since journal 0112 (C-136); `sum` has C-134, `exp` is not checked by a proof assistant. `exp` below 1 ulp is not proved.

### C-89 "`a op= b` is `a = a op b`, and a top-level `return` is the same error in every executor"
- **Verdict:** WAS WRONG in the AST executor (`op=`) and in MIR (`return` of a call). SUPPORTED by tests since 2026-12-24 (journal 0068)
- **As tested:** eleven operators on 17 x 17 values, tensors in variables, arrays and structs, and fourteen top-level returns, in eval, MIR, MIR without register
  code and optimized MIR (`tests/executor_differences.rs`). Seven planted mistakes caught. 20,000 fuzzer programs, which now contain `op=`.
- **Scope:** `a[f()] op= b` runs `f` twice in every executor.

### C-90 "`mish(x)` is within 4 ulp for x >= -700"
- **Verdict:** WAS WRONG for negative x: all digits lost below about x = -37. SUPPORTED by tests since 2026-12-24 (journal 0069)
- **As tested:** 35 points against a 60-digit reference, 5,000 points of the tail against `x e^x` (`tests/mish_accuracy.rs`); 42,000 random points, worst 3.23 ulp
  (`bench_results/mish_tail/compare.txt`). Four planted mistakes caught. The formula changed in journal 0075; the 35 points and the tail were tested again, the 42,000 were not.
- **Scope:** measured, not proved. Below x = -708 e^x is subnormal and digits are lost; below about -745 the result is -0.0. `mish(-inf)` is NaN.

### C-91 "`cjc-evolve` gives the same run for the same seed at any thread count"
- **Verdict:** SUPPORTED by tests since 2026-12-25 (journal 0070)
- **As tested:** logs and survivors are equal at 1, 2, 3, 8 and 64 threads for NSGA-II, MAP-Elites and lexicase, with islands (`tools/cjc-evolve/tests/engine.rs`).
  17 planted mistakes caught, among them results taken in the order they finish.
- **Scope:** the evaluator must be deterministic, so no score may include time. Tested on Windows only so far.

### C-92 "`cjc-formula` finds accurate formulas for GELU and SiLU's slope, and a cheaper `mish`, and beats random search"
- **Verdict:** SUPPORTED, with limits, by an experiment on 2026-12-25 (journal 0071)
- **As measured:** 8 seeds not used for tuning, 120,000 proposals each. Cheapest formula with at most 1.2 lost bits: GELU and SiLU's slope cheaper than random search on 8 of 8 seeds, by
  0.5 to 2.5 of about 30 cost units; `mish` below today's cost on 5 of 8 seeds, random search on none (`bench_results/phase6_step2/experiment.txt`).
- **Scope:** the tool was tuned on these three targets. On a fourth, GELU's slope, that version failed on 8 of 8 seeds (journal 0072); C-94 is about the improved one.

### C-93 "The formulas found are faster: GELU 0.74, `mish` 0.34 of today's time"
- **Verdict:** SUPPORTED by an interleaved A/B on 2026-12-25; the formulas were adopted the same day (journal 0075)
- **As measured:** tensors of 4,096 values in [-8, 8), 41 rounds, medians, A/A 1.01 and 1.00 (`bench_results/phase6_step2/speed.txt`). SiLU's slope: no difference.
- **Scope:** one Windows machine, release build, through the tensor API. Accuracy on held-out points: `bench_results/phase6_step2/heldout.txt`.

### C-94 "`cjc-formula` repairs GELU's slope, which random search does not"
- **Verdict:** SUPPORTED, with limits, by an experiment on 2026-12-25; the formula was adopted the same day (journal 0075)
- **As measured:** 8 seeds not used for tuning, 120,000 proposals each. A formula with at most 1.2 lost bits on 8 of 8 seeds, by random search with the same rules on none
  (`bench_results/phase6_slope/experiment.txt`). On held-out points the pick loses 1.15 bits, today's formula all 64. On GELU, SiLU's slope and `mish` it is cheaper than random search on 23 of 24 seeds, equal on one.
- **Scope:** the tool is now tuned on four targets. No claim about others.

### C-95 "Breeding programs finds planted faults that the generator misses"
- **Verdict:** SUPPORTED for two faults, `cse` and `licm`; NOT SHOWN for faults the search was not tuned on, and WRONG for `zero`. Experiment on 2026-12-25 (journal 0073)
- **As measured:** 20 starts of at most 4,000 programs. `cse` in 20 starts against 4, `licm` in 10 against 0, `zero` in 12 against 19; seven unseen faults without a clear difference
  (`bench_results/phase6_fuzz/comparison.md`). With equal CPU time (6,400 generated programs) the generator finds `cse` in 4 and `licm` in 0.
- **Scope:** choosing rare programs as parents is not shown to beat choosing any. 70,000 bred programs found no fault in today's compiler, which is no proof that there is none.

### C-96 "`cjc-rules` finds every rule of the `egraph` pass by itself, with its conditions, and no other rule worth adding"
- **Verdict:** SUPPORTED on 2026-12-25 (journal 0074), for terms of up to 5 nodes and the programs of this repository
- **As measured:** all 21 forms follow from what the search finds with 3 nodes (`tools/cjc-rules/tests/rules.rs`). 1,300 rules of up to 5 nodes that save work are proved by Z3, 502 are open, none is refuted
  (`bench_results/phase6_rules/rules_5_nodes.txt`). In 3,326 operators of real programs they apply at 23 places today, 21 of which constant folding does already, and at 66 at most if MIR knew all types (`uses.txt`).
- **Scope:** Int, Float and Bool without `**`; one set of literals; two variables of a kind. The programs are mostly tests and demos.

### C-97 "GELU, its slope and SiLU's slope keep their digits for every finite x of normal size"
- **Verdict:** WAS WRONG: GELU was -0.0 below x = -7.2, its slope 0 there and NaN beyond 1e154. SUPPORTED · ENFORCED since 2026-12-25 (journal 0075, ADR-0067; `crates/cjc-ad/tests/gelu_silu_formulas.rs`)
- **As tested:** 12,000 points in [-12, 12) against mpmath (`bench_results/phase6_adopt/compare.txt`): SiLU's slope 0.39 to 0.65 ulp on average away from its zero; GELU's value and slope below 0.6 ulp on average for x > -0.5,
  and up to 47 on average in the left tail, where the rounding of `k` counts (worst 330). Scholium's stability probes of GELU failed before and pass now. 13 planted mistakes caught.
- **Scope:** measured, not proved. The tanh approximation of GELU. Near a zero of the slope the relative error is large, as for any formula. SiLU underflows below x = -745. Slopes at infinity and GELU's second derivative at 1e300 are NaN.

### C-98 "A function of numbers is compiled to register code whatever its `let`s look like"
- **Verdict:** WAS WRONG for a computed local without `mut`. SUPPORTED · ENFORCED since 2026-12-26 (journal 0076; `tests/regcode.rs`)
- **As tested:** with the escape labels that `cjcl` adds: 19,967 of 19,967 generated functions compiled, 59,901 runs, no disagreement with the interpreters; `cjc-difffuzz numeric` fails if one is not compiled. 3 planted mistakes caught.
- **Speed:** the function with `let i = k * 3` takes 4.3 instead of 74.3 ms, 17x (`bench_results/mir_types_step1/speed.txt`).
- **Scope:** functions that qualify otherwise (ADR-0065). In this repository's programs it frees one more function.

### C-99 "Each lambda is its own function in both executors"
- **Verdict:** WAS WRONG with `--mir-opt` for lambdas without captures: two with the same number of parameters became one, and a `let` in one overwrote a variable of its caller. Also WRONG with `--multi-file` for lambdas with captures: an imported module could call the main file's lambda. SUPPORTED · ENFORCED since 2026-12-26 (journal 0077; `tests/test_mir_kinds.rs`, `test_module_visibility.rs`)
- **Scope:** tested on hand-written programs; the fuzzers do not generate this shape.

### C-100 "An inferred kind is the kind of the real value"
- **Verdict:** SUPPORTED · ENFORCED (journal 0078, ADR-0068; `tests/test_mir_kinds.rs`, `cjc-difffuzz kinds`)
- **As tested:** 2.2 billion comparisons over 208 programs of this repository and 3.1 million over 1,500 generated ones, 0 wrong; 14 of 14 planted mistakes caught.
- **Scope:** not covered: 5 PINN programs that take longer than 25 s. A test result, not a proof. It holds for a program that runs by itself, not across lines of a REPL.
- **Speed:** none claimed; an interpreted loop is as fast as before (ratio 0.997). The first number, 1.000, came from comparing a build with itself (journal 0077).

### C-101 "Register code can be extended to functions that use arrays, and is then 6.7 times faster on the PINN example"
- **Verdict:** SUPPORTED by a prototype that is NOT in the product (journal 0079, `bench_results/mir_types_step3/`)
- **As tested:** `examples/08_pinn_heat_equation.cjcl` 1578 to 248 ms, ratio 6.67 (5.82 to 7.70), control 1.01. Six other programs, tensor programs among them: no measurable change. Same output, errors included, on 202 programs of the repository (17 more print timings
  and cannot be compared; 5 slow PINN programs were left out), 45 edge cases and 3,600 generated programs.
- **Scope:** `--mir-opt` only. Release build without LTO, one machine.

### C-102 "With `--mir-opt`, functions with arrays, tensors and strings run as register code, with the same results; the PINN example is 8.6 times faster"
- **Verdict:** SUPPORTED (journal 0080, ADR-0069, `bench_results/mir_types_step4a/`)
- **As tested:** `examples/08_pinn_heat_equation.cjcl` 1763 to 200 ms, ratio 8.6 (6.4 to 9.3), control 1.00. No measurable slowdown on numeric code or on six tensor and example programs. Same output on 202 programs of the repository, 45 edge cases and 149,397 runs of generated programs; 15 of 15 planted mistakes caught.
- **Scope:** `--mir-opt` only. One program with this gain; one that spends its time inside tensor builtins gains nothing. Release build, one machine. A test result, not a proof. 17 programs print timings and could not be compared; 5 slow PINN programs were left out.

### C-103 "With `--mir-opt`, functions with method calls run as register code, with the same results; the reinforcement learning example is 1.7 times faster than before"
- **Verdict:** SUPPORTED (journal 0081, ADR-0069, `bench_results/mir_types_step4b/`)
- **As tested:** `examples/06_reinforcement_learning.cjcl` 57 to 34 ms, ratio 1.7 (1.3 to 2.1), control 1.00. No measurable slowdown on ten other programs, on a busy machine: a few percent would not be seen. Same output on 202 programs of the repository and 149,346 runs of generated programs; 23 of 23 planted mistakes caught.
- **Scope:** `--mir-opt` only, compared with step 4a. Release build, one machine. Programs whose time is inside the methods gain less. A test result, not a proof.

### C-104 "`cjc-eval` and MIR without the optimizer give the same results, output and errors, with no known exception"
- **Verdict:** SUPPORTED (journal 0082, `bench_results/mir_default_step1/`)
- **As tested:** `cjc-difffuzz sweep`: 76,613 programs, 0 different: the programs of the repository, those inside its Rust tests, and a call of every builtin, method and cast that the source code names, with a few kinds of arguments. 16 of 17 planted mistakes caught; the other one changes no result.
- **Scope:** Not compared: 218 programs that may write files or depend on the machine, and 544 that do not parse or do not repeat. Many builtins were only called with arguments that they reject. `--mir-opt` still has a known gap: it removes an unused calculation that would fail. A test result, not a proof.

### C-105 "Bastion can be imported, and its functions agree with numpy, scipy and statsmodels on the tested calls"
- **Verdict:** SUPPORTED (journal 0083, `tests/test_bastion_library.rs`)
- **As tested:** 108 calls of the 56 shipped functions, run through `import`; both executors print the same. 639 of 736 planted mistakes in the library caught.
- **Scope:** Trust level: Tested. One or a few inputs per function. BAS-2 (`rolling_var` on large offsets) was open until C-139. BAS-3 is C-107. Results with random draws are checked only within 0.03 to 0.05.

### C-106 "Both executors resolve imports the same way: `pub import`, `m.f(..)`, ambiguous names and missing modules"
- **Verdict:** SUPPORTED (journal 0084, ADR-0070, `tests/test_library_imports.rs`)
- **As tested:** 20 tests with about 60 small multi-file programs, each run in both executors with the same value or error. All 18 planted mistakes caught.
- **Scope:** Trust level: Tested. Functions only; names of structs, enums and globals are shared between modules as before. The fuzzers do not generate programs with several files.

### C-107 "`norm_sf`, `norm_logsf` and `exp_ppf` of Bastion are accurate in the tails"
- **Verdict:** SUPPORTED (journal 0085, `bench_results/bas3_tails/`)
- **As tested:** 6,000 random points each against 60-digit arithmetic. Largest relative error: `norm_sf` 1.4e-13 for x up to 30, `norm_logsf` 9.8e-14 for z from -37 to 1e150, `exp_ppf` 1.5e-16.
- **Scope:** Trust level: Tested, not a proven bound. Above x = 37.5 `norm_sf` is subnormal and loses digits.

### C-108 "`snap_load` returns an error, not a panic, for a wrong data length in the header"
- **Verdict:** SUPPORTED (journal 0086, `crates/cjc-snap/tests/decode_untrusted_lengths.rs`)
- **As tested:** 10 wrong lengths for each file version, in debug and release builds; the old code panics in both. 3 of 3 planted mistakes caught.
- **Scope:** Trust level: Tested. Only the length in the file header. Deep nesting (SNAP-1) and unchecked sparse matrices can still panic or overflow the stack.

### C-109 "`snap_decode` refuses category codes without a level and sparse matrices whose indices point outside them"
- **Verdict:** SUPPORTED (journal 0087, `crates/cjc-snap/tests/decode_invalid_indices.rs`)
- **As tested:** both places that decode categories; all 1,024 small sparse matrices in one test (27 valid, 997 refused). 8 of 8 planted mistakes caught.
- **Scope:** Trust level: Tested. Columns out of order within a row are accepted. Deep nesting (SNAP-1) is still open.

### C-110 "Compiling a regular expression stops at the node limit and refuses the same patterns as before"
- **Verdict:** SUPPORTED (journal 0088, `crates/cjc-regex/tests/node_limit.rs`, `node_limit_memory.rs`)
- **As tested:** eight patterns far over the limit stay under 16 MB; the exact boundary for four kinds of repeats; 17,115 random patterns, old against new (run once). 5 of 6 planted mistakes caught, the sixth is harmless.
- **Scope:** Trust level: Tested. Memory while compiling only. Deeply nested patterns can still overflow a small stack.

### C-111 "Every builtin that a program can call by name has known effects"
- **Verdict:** SUPPORTED (journal 0089, `tests/test_effect_registry_complete.rs`)
- **As tested:** 782 names, read from the source of the eleven dispatch functions. 8 of 8 planted mistakes caught.
- **Scope:** Trust level: Tested for completeness. The flags themselves come from reading the code and are not tested one by one. The effect check as a whole is not sound: a user function without an annotation counts as pure.

### C-112 "Z3 proves the optimizer's rewrite rules as they are in the code"
- **Verdict:** SUPPORTED (journal 0090, `oracles/rule_cert_egraph.txt`, `crates/cjc-mir/src/egraph_pass.rs`)
- **As tested:** `rule_cert.py` proves 31 of 31 lines with z3-solver 5.5.0. A unit test writes the lines from `rules()` and compares them with the file. All 26 wrong rules in `rule_cert_bad.txt` are refuted.
- **Scope:** Trust level: Proven-Model. The model of CJC's operators in `rule_cert.py` was written by hand. The proof job in `ci.yml` passed on GitHub on 2026-12-27.

### C-113 "A regex pattern that does not compile is an error in both executors, never 'no match'"
- **Verdict:** SUPPORTED (journal 0091, `tests/test_regex_errors.rs`)
- **As tested:** 22 broken patterns in the 9 builtins that take a pattern, and as literals; both operators. Old against new engine on random patterns: no difference except the ones named in the journal (run once). 13 of 13 planted mistakes caught, one of them after a test was added.
- **Scope:** Trust level: Tested. Programs only: the older Rust functions of `cjc-regex` still return "no match". Unknown escapes such as `\q` are accepted.

### C-114 "`col` can name anything in a program, and `col("name")` stays a column unless the program has its own function `col`"
- **Verdict:** SUPPORTED (journal 0092, `tests/test_col_name.rs`, `tests/test_library_imports.rs`)
- **As tested:** 8 uses as a name and 6 as a column, in `cjc-eval`, MIR and MIR with `--mir-opt`; an imported `col`; the REPL. 66 runs of the example and data programs print the same as before. 13 of 13 planted mistakes caught (with C-115), one of them after a test was added.
- **Scope:** Trust level: Tested. As with other builtins, a variable `col` that holds a function does not win in a call.

### C-115 "Vizor works in a program with several files, in exactly the modules that import it"
- **Verdict:** SUPPORTED (journal 0092, `tests/test_library_imports.rs`)
- **As tested:** plots from the main file, from a module, through `pub import`, behind an alias and as a single function; five ways to use it without the import. Both executors.
- **Scope:** Trust level: Tested. Only with `--multi-file`; single files keep their old rule.

### C-116 "`==`, `!=` and `assert_eq` follow one rule for arrays, tuples, structs and enums, and never call something different because it cannot be compared"
- **Verdict:** SUPPORTED (journal 0093, `tests/test_equality_and_sum.rs`)
- **As tested:** 38 pairs in both orders, at the top level, in a function and with `assert_eq`; 144 pairs of plain values alone and inside an array. `cjc-eval`, MIR and `--mir-opt` agree. 16 of 16 planted mistakes caught (with C-117), two of them after a test was added.
- **Scope:** Trust level: Tested. The first difference decides, so a tensor behind it gives no error. `array_contains` and `array_unique` still compare printed text.

### C-117 "`sum` of Floats does not depend on the order and has the bits of `Tensor.sum`"
- **Verdict:** SUPPORTED (journal 0093, `tests/test_equality_and_sum.rs`)
- **As tested:** 20 orders of 200 numbers from 1e-20 to 1e19; cancellation cases; Ints, NA, empty arrays.
- **Scope:** Trust level: Tested. For Floats, `mean(a)` is `sum(a) / n` since C-132. A total of Ints that does not fit is an error (C-141).

### C-118 "Assigning to a part at any depth gives the same result as reading, changing and writing back each level by hand"
- **Verdict:** SUPPORTED (journal 0094, `tests/test_nested_assignment.rs`)
- **As tested:** 600 random programs with 2 to 4 levels of arrays and structs, 4 to 11 statements each, with `=`, `+=`, `-=`, `*=`, copies of the whole value, and indices with side effects. `cjc-eval`, MIR and `--mir-opt` agree. All planted mistakes caught, two of them after a test was added.
- **Scope:** Trust level: Tested. The random programs have no errors; those are tested one by one. Tuples and tensors cannot be written this way.

### C-119 "A nested write copies only levels that have another handle, so its time does not depend on the length of the row"
- **Verdict:** SUPPORTED (journal 0094; `a_failed_write_changes_nothing` checks the pointers)
- **As measured:** release build, interleaved, 9 pairs: rows of 100 take 0.30 to 0.31 of the time of the form by hand, rows of 4,000 take 0.02 to 0.03. Plain writes `a[i] = v` got slower: 2 to 13% more CPU time in a loop that does nothing else.
- **Scope:** Trust level: Tested; the times are Checked on one machine.

### C-120 "A function of the main file does not replace a builtin inside an imported module"
- **Verdict:** SUPPORTED (journal 0095, `tests/test_library_imports.rs`)
- **As tested:** calls, values, closures, pipes, recursion, default arguments, top-level code of a library, and functions of `vizor`; `cjc-eval` and plain MIR. All planted mistakes caught, one after a test was added.
- **Scope:** Trust level: Tested. Functions only: a top-level *variable* of the main file that holds a function still replaces a builtin that is missing in the executors' name lists, such as `sum`. A library also still finds other functions of the main file without an import.

### C-121 "Both executors call the same thing for a name that is a local variable and a builtin"
- **Verdict:** SUPPORTED (journal 0096, `tests/test_local_function_names.rs`)
- **As tested:** 48 programs where a local function wins and 16 where the builtin is called, for four builtins; `cjc-eval`, MIR and `--mir-opt`. All planted mistakes caught.
- **Scope:** Trust level: Tested. That `for x in array` called the program's own `len` in MIR is fixed by C-123.

### C-122 "A function does not see or change the local variables of its caller"
- **Verdict:** SUPPORTED (journal 0097, `tests/test_function_scopes.rs`)
- **As tested:** 21 programs by hand and 400 random ones; `cjc-eval`, MIR and `--mir-opt` agree. All planted mistakes caught.
- **Scope:** Trust level: Tested. A function still sees the variables of a top-level block that calls it, in both executors.

### C-123 "Loops and f-strings do not call functions of the program"
- **Verdict:** SUPPORTED (journal 0098, `tests/test_generated_calls.rs`)
- **As tested:** six ways to have an own `len` or `to_string`, with several loops, f-strings and wrong results: 120 programs; `cjc-eval`, MIR and `--mir-opt` agree. All planted mistakes caught.
- **Scope:** Trust level: Tested. Loops over tensors: C-124.

### C-124 "Both executors loop over the same values"
- **Verdict:** SUPPORTED (journal 0099, `tests/test_generated_calls.rs`)
- **As tested:** arrays, 7 programs with tensors of one dimension, 4 tensors with other shapes, 8 other values; `cjc-eval`, MIR and `--mir-opt` agree. One function decides for both. All planted mistakes caught.
- **Scope:** Trust level: Tested. `cjcl check` does not know the loop variable inside functions (E0106).

### C-125 "Bastion's manifest lists every function that a program can call, and no other"
- **Verdict:** SUPPORTED (journal 0100, `tests/test_pkg_manifest.rs`)
- **As tested:** `cjcl pkg check lib/bastion`: 56 `pub fn`s, 56 entries. A missing, private or invented name is an error, and so is an unknown key. All planted mistakes caught.
- **Scope:** Trust level: Tested. The claim is about the list. The levels, scopes and assumptions were written by reading and running each function; no tool checks them yet (steps A3 and A4).

### C-126 "The unit of the data does not change the p-value of Bastion's permutation tests"
- **Verdict:** SUPPORTED (journal 0101, `tests/test_permutation_tests.rs`)
- **As tested:** 40 random data sets per function as whole numbers and in 9 (mean) or 7 (correlation) other units, with the same random orders; `cjc-eval`, MIR and `--mir-opt` agree. Before the fix, 213 of 560 such pairs differed. All planted mistakes caught.
- **Scope:** Trust level: Tested, for up to 9 values per sample. For a correlation, not when the values are more than about 1e5 times their spread. The p-value can be 0, because the observed order is not counted.

### C-127 "The hash of a library function changes when, and only when, code that it can reach changes"
- **Verdict:** SUPPORTED (journal 0102, `tests/test_pkg_hashes.rs`)
- **As tested:** 180 random edits in 60 generated libraries with four styles of imports, against the graph that they were generated from. One edit in each of Bastion's 56 functions, against a search for words. The runtime hash is computed again with other code.
- **Scope:** Trust level: Tested. "Only when" holds for functions. Types, constants and methods are followed by bare name, and code at the top of a file counts for every function, so those can change a hash without need. The runtime hash covers the sources of 28 crates, not the compiler, its flags or external crates such as rayon.

### C-128 "All 56 functions of Bastion print the same bits in `cjc-eval`, MIR and optimized MIR, with 1 and 8 threads"
- **Verdict:** SUPPORTED (journal 0103, `lib/bastion/certs/`, `tests/test_pkg_certificates.rs`)
- **As tested:** `cjcl pkg attest lib/bastion`: 146 calls and one line with series of 3,000 values. The result is recorded, so each test run compares the executors with it; only that comparison does not vary the threads.
- **Scope:** Trust level: Tested. It shows that the results do not depend on the way of running, for these inputs. It does not show that they are right. Whether a builtin really used several threads was not measured. The certificates name the runtime of 2026-12-29; after a change there `cjcl pkg trust` says Unverified until `cjcl pkg attest --write` runs again.

### C-129 "`cjcl pkg verify` refuses invented results, unproved Lean theorems and Z3 claims without a case"
- **Verdict:** SUPPORTED for the listed cases (journal 0104, `tests/test_pkg_verify.rs`)
- **As tested:** a certificate with an invented result and right hashes; Lean files with `sorry`, an own axiom, `Classical.choice`, `native_decide`, a wrong proof, and a false statement added with the kernel check switched off; Z3 files with a counterexample, with contradicting assumptions and with `echo`; an edited cache entry.
- **Scope:** Trust level: Tested. It does not judge whether a theorem says something about the code. Since journal 0110, `--write` renews a proof only for the same functions and the same runtime; after a change, a person must say that the model still fits. The evidence runs without a sandbox. `reduce` is the first library here with Lean proofs.

### C-130 "A change in a dependency makes the certificates of every function above it old, and the policy sees it"
- **Verdict:** SUPPORTED for the tested tree (journal 0105, `tests/test_pkg_tree.rs`)
- **As tested:** three small packages, two levels deep, with one package used twice; a changed private function in the lowest one.
- **Scope:** Trust level: Tested. No real library in this repository has a dependency yet. The policy covers functions that the exports of the package can reach by name.

### C-131 "`cjcl pkg selftest` notices a checker that no longer refuses forged evidence"
- **Verdict:** SUPPORTED for the planted faults (journal 0106, `tests/test_pkg_selftest.rs`)
- **As tested:** a checker that accepts everything, one that refuses everything, and single faults planted in the real one.
- **Scope:** Trust level: Tested. It covers 14 known forgeries. It does not show that no other one exists.

### C-132 "`mean` of an array is the exact sum, rounded once, divided by the number of values"
- **Verdict:** SUPPORTED (journal 0107, `tests/test_exact_mean.rs`)
- **As tested:** 200 lists with much cancelling, subnormal numbers and ties, against Python's `math.fsum`, bit for bit, in `cjc-eval`, MIR and `--mir-opt`. Seven orders of one list. Accumulators with up to 2^100 values, made by merging.
- **Scope:** Trust level: Tested. Two roundings, so not always the float nearest to the true mean. `inf` if the sum is too large for a float. Whole numbers are turned into floats first. Not for `mean` in data frames.

### C-133 "The library `reduce` adds exactly, and combines values in a tree that depends only on their number"
- **Verdict:** SUPPORTED (journal 0108, `tests/test_reduce_library.rs`, `cjcl pkg verify lib/reduce`)
- **As tested:** `sum_exact` and `mean_exact` have the bits of Python's `math.fsum`, and of that divided by n, for 200 lists in the tests and 10,000 in a single run. `reduce_tree` builds the trees that Lean printed for 1 to 64 values and those of the Rust function for 14 sizes up to 700. `sum_tree` has the bits of a `matmul` entry for 14 sizes up to 1,000. 85 printed lines are equal in `cjc-eval`, MIR and `--mir-opt`, with 1 and 8 threads.
- **Scope:** Trust level: Tested, for all four functions; C-134 has the proofs about models. `sum_exact` is exact for the floats that it gets. Whole numbers above 2^53 are rounded to floats first. `mean_exact` rounds twice.

### C-134 "For at most 2^100 values, a model of the exact sum gives the float nearest to the true sum, in any order"
- **Verdict:** SUPPORTED (journal 0109, `lib/reduce/certs/exact_sum.lean`, `lib/reduce/certs/tree.lean`, `tests/test_reduce_proof.rs`)
- **As proved:** Lean 4.36.0, axioms `propext` and `Quot.sound`. The result does not depend on order, blocks or merges; no 64-bit limb overflows; ties go to the even float; overflow is where IEEE 754 has it. For `reduce_tree`: the shape depends only on the number of values, the left part has the largest power of two below it, and every value is used once, in order.
- **As tested:** the link to the code. 344 cases have the same bits in Lean and in Rust, and those without doubling also through `sum_exact` in three executors. The trees agree for 1 to 64 values.
- **Scope:** Trust level: Proven-Model, **not** Proven-Code. No machine checked that the model is the Rust code. Not in the model: the executors, `Tensor.sum`, the conversion of whole numbers, the compiler.

### C-135 "One call of the Rust function `add` does what the Lean model says, for every float"
- **Verdict:** SUPPORTED for calls that do not carry digits over (journal 0111, `proofs/kani/add.rs`, `scripts/check_kani.sh`, CI workflow "Kani").
- **As proved:** Kani 0.69.0 with CBMC 6.11.0, from every state inside the bounds of the Lean proof: the limbs, the counters, the bounds for the next step, and no integer overflow. No check failed. Seven planted mistakes in this step were refused by Kani; one of them, a fault for a single float, passes the random test.
- **Scope:** It lifts no trust level. **Open:** the call that also carries digits over, once every 2^30 values, had no answer after 25 minutes. Not covered: `merge`, `finalize`, the machine code, and that the statements in Rust and Lean say the same.

### C-136 "For every number of products, a model of the matmul and dot kernels stays within its error bound"
- **Verdict:** SUPPORTED (journal 0112, `lib/blas/certs/bounds.lean`, `tests/test_blas_proof.rs`)
- **As proved:** Lean 4.36.0, axioms `propext` and `Quot.sound`. An entry of a product meets at most m = min(k, 64) + ceil(log2(ceil(k / 64))) roundings and is off by at most ((1 + u)^m - 1) S + (1 + u)^m k 2^-1075; also bounds for `vdot` and `axpy`. Rounding to the nearest float is shown to be the kind of rounding that the bounds need.
- **As tested:** the link to the code. 76 pairs of vectors with up to 1,000 values, 10 single products near or below the smallest float, and 96 cases of `a x + y` have the same bits in Lean and in Rust, also through the vector kernel of this machine (AVX-512). That all vector kernels agree is a test in the runtime.
- **Scope:** for finite inputs and a finite result; no overflow in the model. Underflow is covered: the theorems have no condition on the size of a product. A small error compared with S can be a large one compared with the result. The library functions are in C-142.

### C-137 "A number literal is the number that stands there, or an error"
- **Verdict:** SUPPORTED (journal 0113, `tests/test_number_literals.rs`)
- **As tested:** 22 literals with values, 381 whole numbers around the powers of two, and 18 literals that are errors, also in patterns; the same in `cjc-eval`, MIR and optimized MIR.
- **Scope:** floats are rounded to the nearest `f64`, also with the suffix `f32`; beyond the largest one they are an infinity. About literals only, not about results of calculations.

### C-138 "A whole number does not get into a variable that is declared `f64`"
- **Verdict:** SUPPORTED (journal 0114, `tests/test_declared_float.rs`)
- **As tested:** 29 programs that are refused and 18 that must stay as they were; the same in `cjc-eval`, MIR, specialized MIR and optimized MIR; 19 planted mistakes.
- **Scope:** parameters, return values, `let`, `const`, later assignments and struct fields. Not the elements of an array, enum variants, generic types, variables that a lambda captured, or fields of structs from imported files. No other declared type is checked when a program runs.

### C-139 "The rolling functions of Bastion keep their digits for values that are large compared with their spread"
- **Verdict:** SUPPORTED (journal 0115, `tests/test_bastion_rolling.rs`)
- **As tested:** variance, deviation, z-score, covariance, correlation and slope agree with exact arithmetic to 2e-13 for levels up to 1e12 and windows up to 90 values, in both executors. 12 reference values at 1e8 and 1e12.
- **Scope:** Trust level: Tested. No error bound is proved. The error grows with the window, because the sums are plain sums.

### C-140 "Variance, skewness, kurtosis, covariance and correlation do not depend on the level of the data"
- **Verdict:** SUPPORTED (journal 0116, `tests/test_large_level_statistics.rs`)
- **As tested:** the builtins agree with exact integer arithmetic to 3e-14 for levels up to 1e15 and 4 to 5,000 values; rotating or reversing the data changes no bit; both executors agree.
- **Scope:** Trust level: Tested. The functions in `stats.rs`, `t.var()`, `t.std()` and the axis forms. Not the hypothesis tests with a mean of their own (t-tests, ANOVA, Jarque-Bera and others), `acf`, or data frames.

### C-141 "A whole-number calculation gives the exact result or an error, and the optimizer neither loses nor adds such an error"
- **Verdict:** SUPPORTED (journal 0117, `tests/test_integer_overflow.rs`)
- **As tested:** `+ - * / %` on 196 pairs of edge values, as literals and in register code, against arithmetic with 128 bits; powers, negation, `abs`, `sum` in several orders, columns of data frames; 22 programs in which the optimizer could lose or cause an error. `cjc-eval`, MIR and optimized MIR agree, also in the message. Z3 proves the rewrite rules with overflow as an error. 35 planted mistakes, all caught.
- **Scope:** Trust level: Tested; the rewrite rules are proved for a model of the executors. Shifts drop bits. `int(x)` of a float that is too large still gives the largest whole number. If two calculations of a loop fail, `--mir-opt` may report the other one.

### C-142 "The products of `lib/blas` stay within a proved error bound"
- **Verdict:** SUPPORTED (journal 0118, `lib/blas/certs`, `tests/test_blas_library.rs`)
- **Trust level:** Bounded for `vdot`, `axpy`, `gemv` and `gemm`; Tested for `roundings`. The proof (C-136) is about a model of the kernels.
- **As tested:** 51 pairs of vectors with up to 4,097 values, 12 cases of `axpy` and 36 calls in the certificate have the bits of an own Python version, whose errors were compared with the bound in exact fractions. `roundings(k)` equals Lean's number for 407 values. `cjc-eval`, MIR and optimized MIR agree. 15 planted mistakes, all caught.
- **Scope:** finite inputs and a finite result. The bound is small compared with the sum of the sizes of the products, not with the result.

### C-143 "`spmv` of `lib/blas` stays within the bound of `gemm`, counted over the stored entries of a row"
- **Verdict:** SUPPORTED (journal 0119, `lib/blas/certs`, `tests/test_blas_library.rs`)
- **Trust level:** Bounded. The theorem is the one of C-136, about a model of the summing routine, which `csr_matvec` calls.
- **As tested:** 30 rows with 0 to 200 entries have the bits of an own Python version, whose errors were compared with the bound in exact fractions; 61 rows equal `gemv` of their stored entries; 17 kinds of damaged input are errors. `cjc-eval`, MIR and optimized MIR agree.
- **Scope:** finite inputs and a finite result. No claim about speed.

### C-144 "Large matrix products of `lib/blas` take about twice the time of NumPy on one thread, and large sparse products about 5.5 times that of SciPy, or 1.5 after `compact`"
- **Verdict:** SUPPORTED, for this machine (`docs/program/PHASE-B-BLAS-REPORT.md`, section 4; `bench/blas_vs_numpy/run.py`)
- **As measured:** 2027-01-01, Windows 11, release build, 11 alternating rounds, strictly one thread. `gemm` 512 x 512: ratio 2.0; `spmv` with 200,000 entries: 5.6, compact 1.5; `gemv`: 1.3 to 1.4; `vdot` with 100,000 values: 2.0; `axpy` with 100 values: 1.0.
- **Before C-146:** `spmv` 5.3, compact 2.5; `gemv` 1.7 to 2.6; `vdot` 2.9. **Before C-145:** `spmv` 14, `gemv` 6 to 8, `vdot` 32 and 35. The limit of one thread was not strict in those runs (journal 0120).
- **Scope:** other programs were running, and two runs of the same program differ mostly by less than a factor of two, once by five. Read the ratios as sizes.

### C-145 "`vdot`, `gemv`, `axpy` and `spmv` are 1.4 to 11 times faster than before, with the same bits"
- **Verdict:** SUPPORTED, for this machine; the bits are ENFORCED (unit tests in `accumulator.rs` and `fixed_tree.rs`, `tests/test_blas_library.rs`; journal 0120)
- **As measured:** 2027-01-01, i7-11390H, release, one thread, 9 alternating rounds, median of old time / new time: `vdot` with 100,000 values 10.7; `gemv` 2.5 (100 x 100) and 3.9 (500 x 500); `axpy` 1.35 (100 values) and 2.5 (100,000); `spmv` 1.75 (1,000 entries) and 2.8 (200,000), about 6 after `compact`.
- **Same bits:** 60,000 pairs of vectors, 3,000 products with a vector and 300 matrix products against the old code, with NaN, infinities and cancelling.
- **Scope:** `vdot` gains from 256 values on, and is 16 to 37% slower than before if nearly everything cancels. `gemm` is unchanged. `compact` needs about a fifth of the memory for what is kept; the peak while building is the same.

### C-146 "A second round makes `vdot`, `gemv` and compact `spmv` 1.1 to 1.9 times faster again, and reading a field of a record twice as fast, with the same bits"
- **Verdict:** SUPPORTED, for this machine; the bits are ENFORCED (unit tests in `accumulator.rs` and `fixed_tree.rs`, `tests/test_blas_library.rs`; journal 0121)
- **As measured:** 2027-01-01, i7-11390H, release, one thread, 11 alternating rounds against commit `7e56c7a`, median of old time / new time: `vdot` 1.10 (100 values) and 1.57 (100,000); `gemv` 1.84 (100 x 100) and 1.34 (500 x 500); `spmv` 1.34 (1,000 entries) and 1.04 (200,000), after `compact` 1.59 and 1.85; 50 reads of a field of a record 2.2 in MIR and 1.9 in `cjc-eval`, 5 rounds.
- **Same bits:** 144,000 pairs of vectors of 6 kinds against the exact sum, and 6,000 dense and 6,000 sparse matrices against the definition.
- **Scope:** `vdot` is slower than before for 64 to 200 numbers that nearly cancel (0.8), for 300 and more products near 1e-310 (0.6), and for a bell curve with 1,000 values (0.8). `gemm` and `axpy` are unchanged. A stored entry of a compact matrix takes 12 bytes instead of 16; the peak while building is the same.
