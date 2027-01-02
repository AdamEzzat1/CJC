# CJC-Lang architecture notes (Phase 0, step 2)

Written 2026-12-13 against master `ebe9cf7` (worktree `claude/cjc-lang-dapp-v2-acea01`).
Purpose: the map that every later phase of `docs/program/DAPP-PROGRAM-v2.md` works from.
Every statement cites the code. Where code and docs disagree the code wins, and the
disagreement is listed in section 10. Memory layout and ownership are covered separately in
`docs/MEMORY-MOSAIC.md` (draft, awaiting Adam's confirmation).

## 0. The one-paragraph version

CJC-Lang is an **interpreted** language. Source goes Lexer → Parser → AST, and then either the
AST is walked directly (`cjc-eval`), or it is lowered AST → HIR → MIR, optionally optimised, and
the MIR tree is interpreted (`cjc-mir-exec`). **There is no native code generation of any
kind**: no bytecode VM, no register allocation, no C/asm/LLVM/Cranelift emission, no JIT.
All numerical speed comes from builtins written in Rust (tensors, linalg, AD, quantum, data),
which `rustc`/LLVM compiles as part of the CJC binary. This shapes three parts of the program:
the "assembly gap analysis" (Phase 0 step 6b, Phase 5) compares CJC's *Rust kernels* with
idiomatic Rust, and separately measures the *interpretation overhead* of CJC-Lang loops;
"no implicit FMA in codegen" is currently a property of the Rust kernels and of
`rustc`'s defaults; and a real backend (SSA → regalloc → machine code) would be new work.

## 1. Crates (31 under `crates/`, all workspace members)

The `cjcl` binary is the root package (`src/main.rs`, calling `cjc_cli::cli_main()`); the
`cjc-cli` crate also builds a `cjc` binary with the same entry.

| Layer | Crates |
| --- | --- |
| Front end | `cjc-lexer`, `cjc-parser`, `cjc-ast`, `cjc-diag`, `cjc-types` (type checker), `cjc-module` (multi-file) |
| IRs | `cjc-hir` (AST → HIR, captures), `cjc-mir` (HIR → MIR, CFG, SSA overlay, optimiser, escape analysis, `@nogc` verifier) |
| Executors | `cjc-eval` (AST tree-walk), `cjc-mir-exec` (MIR interpreter, with register code for most functions, ADR-0065 and ADR-0069) |
| Runtime | `cjc-runtime` (Value, builtins, tensors, COW buffers, linalg, accumulators, SIMD, runtime policy), `cjc-dispatch`, `cjc-repro` (SplitMix64, Kahan, `dmath`) |
| Numerics libraries | `cjc-ad` (autodiff), `cjc-quantum`, `cjc-data` (TidyView), `cjc-vizor` (plots), `cjc-regex`, `cjc-snap` (serialisation) |
| Research subsystems | `cjc-cana`, `cjc-nss`, `cjc-cana-nss`, `cjc-cana-compress` (cost models, thermal/pressure prediction), `cjc-abng`, `cjc-dharht`, `cjc-locke`, `cjc-cronos-gan`, `polytrace` + `horus` (Seshat profiler) |
| Tools | `cjc-cli`, `cjc-analyzer` (LSP, experimental) |

**External runtime dependencies of shipped crates** (the program's "zero runtime
dependencies" goal; to be confirmed with `cargo tree` at the end of Phase 0):

| Crate | Dependency | Default on? |
| --- | --- | --- |
| `cjc-runtime` | `rayon 1` (`crates/cjc-runtime/Cargo.toml:14-20`, `default = ["parallel"]`) | **yes** |
| `cjc-abng` | `memmap2 0.9`; `zstd 0.13` behind `compression` | memmap2 yes, zstd no |
| `cjc-vizor` | `png`, `flate2` behind `png` | no |
| `cjc-analyzer` | `lsp-server`, `lsp-types`, `serde`, `serde_json` | yes (tool crate) |
| `polytrace` | `backtrace` behind `collect-live` | no |

So "zero runtime dependencies" is **not** literally true of the default build today
(`rayon`, `memmap2`); see `docs/CLAIMS.md` C-01.

## 2. Pipeline and IRs

| Stage | Types | Entry |
| --- | --- | --- |
| AST | `Program` `crates/cjc-ast/src/lib.rs:83`, `Expr`/`ExprKind` :565/:577 | `cjc_parser::parse_source` |
| HIR | `HirProgram` `crates/cjc-hir/src/lib.rs:32`, `HirExprKind` :338 | `AstLowering` :684 |
| MIR (tree form) | `MirProgram` `crates/cjc-mir/src/lib.rs:64`, `MirFunction` :127, `MirExprKind` :303 | `HirToMir` :576 |
| CFG | `MirCfg` `crates/cjc-mir/src/cfg.rs:52`, `BasicBlock` :110 | built from tree MIR |
| SSA | `SsaForm` `crates/cjc-mir/src/ssa.rs:69`, `PhiNode` :56 (overlay on the CFG) | analysis only |

The MIR is executed in **tree form** (ADR-0001). The CFG + SSA layer exists for analysis, and
`ssa_optimize::optimize_cfg` (`crates/cjc-mir/src/ssa_optimize.rs:39`) is **not called** from
any shipped path (only from `tests/language_hardening/test_lh09_optimizer.rs`).

**Type checker.** `TypeChecker` (`crates/cjc-types/src/lib.rs:2518`) is **not** on the default
`cjcl run` path: `cmd_run` (`crates/cjc-cli/src/lib.rs:1002`) lexes, parses, runs `verify_nogc`
(:1044) and executes. The checker runs in `cjcl check`, `ci`, `doctor`, and the library API
`run_program_type_checked` (`crates/cjc-mir-exec/src/lib.rs:6805`).

**Which executor runs.** `cjcl run FILE` with no flags uses **`cjc-eval`**
(`crates/cjc-cli/src/lib.rs:1108`). `--mir-opt` selects `cjc-mir-exec` with optimisation and,
by default, thermal-aware pass planning (:1072-1097); `--mir-opt --no-thermal-aware` selects the
plain optimised MIR path (:1099-1106); `--pinn-weights` selects the PINN v2 planner (:1063).

## 3. MIR optimiser (`crates/cjc-mir/src/optimize.rs`)

- Default sequence `DEFAULT_PASS_SEQUENCE` (:33-41): `constant_fold → strength_reduce → dce →
  cse → licm → loop_unroll → cf_round_2`. `vectorize`, `specialize`, `monomorphize` are no-ops
  (:2037-2047); there is no inliner; `fusion_rewrite` exists but is not in the default sequence.
- Per-function pass plans come from CANA (`cana_plan_for`, `crates/cjc-mir-exec/src/lib.rs:6543`;
  thermal variant `cana_thermal_aware_plan_for` :6642).
- **Float semantics in the optimiser.** Floats *are* constant-folded (`fold_float_binop` :708,
  `Pow` via `det_powf`). No pass reassociates floats. Strength reduction rewrites `x+0 → x` only
  for statically-`Int` `x` (because `-0.0 + 0.0 = +0.0`), `x*0 → 0` only for total Int
  expressions, never for floats; `x*1`, `x/1`, `x-0` are bit-exact; `x*2 → x+x` is bit-exact.
  There is no `x-x` rule. This already satisfies the program's float-rewrite traps (section
  "Hard rules"). Since C-141 whole-number arithmetic can overflow with an error, and `x*0 → 0` only holds for
  variables and literals. Probed on 19 edge expressions (integer wrap, `i64::MIN / -1`, shifts,
  float `%`, NaN, ±inf): folded and unfolded results are identical in all three modes
  (`docs/CLAIMS.md` C-09).

## 4. Runtime and threading

- **Parallelism is `rayon` in `cjc-runtime`** (default feature) plus `std::thread::scope` in
  `cjc-quantum` (`kernels.rs:36-48`) and `cjc-abng` (explicit `n_threads`).
- Parallel kernels: matmul row bands when any dim ≥ 256 (`tensor.rs:942-946`; bands for m, n ≥
  512 at :1013-1035, row-parallel Kahan otherwise at :1045-1058), `bmm` over batches (:1143-1158),
  element-wise SIMD binops for n ≥ 100 000 (`tensor_simd.rs:50-119`, fixed 4096 chunks).
- **No cross-thread float reduction exists**: every parallel site splits into independent rows,
  batches or elements. Band size depends on the live thread count (`tensor.rs:1021-1022`), but
  each output entry is computed by one thread in a fixed order, so bits do not change.
- **Thread count** (`crates/cjc-runtime/src/runtime_policy.rs:325`, `effective_threads`):
  explicit `--threads` wins; otherwise `ThermalMode` gives Cool = cores/4, Balanced = cores/2
  (default), MaxPerf = cores. `run_parallel` (:455-481) adds a wall-clock burst/sustain
  throttle (`SUSTAIN_WINDOW` 2000 ms :369, `IDLE_RESET` 500 ms :374).

## 5. Autodiff (`crates/cjc-ad/src/lib.rs`)

- Forward mode: `Dual { value, deriv }` (:35).
- Reverse mode: `GradGraph` (:380), a flat arena of `GradOp` nodes (:204). Construction order is
  a topological order; `backward` (:1439) marks nodes reachable from the loss, then walks
  `for i in (0..=loss_idx).rev()` (:1458), seeding the loss with ones. The tape order is
  therefore fixed by program order: deterministic by construction.
- Gradient fan-in uses `accumulate_grad` (:3619) → `add_assign_unchecked`, a plain element-wise
  add in node order (deterministic, not compensated). `unbroadcast` (:3662) uses Kahan.
- Second order (`hvp`, `gradient_and_hvp`, `hessian`, `hessian_diag`, `double_backward`) is exact
  since journal 0048: forward-over-reverse, the one backward pass run on `DualTensor`s
  (`crates/cjc-ad/src/value.rs`). It was central differences before (Scholium job 0002).
  A tangent that is exactly zero contributes zero (`rules::strong`, journal 0049), as JAX's symbolic zeros.
- From `.cjcl`: `GradGraph.new()` / `g.parameter(..)` etc. and the 24 `grad_graph_*` builtins go
  through `dispatch_grad_graph` (`crates/cjc-ad/src/dispatch.rs:230`), a thread-local ambient
  graph, called from `cjc-eval` (`lib.rs:2884`) and `cjc-mir-exec` (`lib.rs:2510`, :3003).

## 6. The thermal-awareness layer

There are two independent pieces, and **neither reads a hardware sensor** (no thermal-zone,
MSR or WMI access anywhere; "no sensors" comments at `crates/cjc-mir-exec/src/lib.rs:350`
and `crates/cjc-cana/src/physical_cost.rs:100`).

1. **Runtime policy** (`crates/cjc-runtime/src/runtime_policy.rs`): `ThermalMode` caps the
   thread count, and `run_parallel` throttles sustained work by wall-clock time. It changes
   *who runs which chunk and when* and, for large matmul, *the band size*
   (`tensor.rs:1021-1022`). It does not change any reduction order. `NumericMode` and
   `batch_size` are stored but read by no kernel (getters/setters only, `builtins.rs:1921`,
   :1976, :1986).
2. **CANA thermal-aware pass planning** (`crates/cjc-cana/src/thermal_cost_model.rs`):
   `ThermalAwareCostModel` halves the predicted benefit of `THERMALLY_AGGRESSIVE_PASSES`
   (:58: `loop_unroll`, `vectorize`, `specialize`, `monomorphize`) when predicted pressure is
   ≥ 0.80. Pressure comes from `NssPressurePredictor`, a deterministic synthetic trace built
   from the MIR (`crates/cjc-cana-nss/src/lib.rs:304-311`), not from the machine. It only
   chooses among semantics-preserving passes. Note: `loop_unroll` *is* in the default sequence,
   so the CLI comment claiming thermal predictions "don't change PassPlans today"
   (`crates/cjc-cli/src/lib.rs:1087-1092`) is stale.

**Status against program goal 5** ("thermal awareness provably invisible to numerical
results"): true today by inspection (scheduling-only effects; pass choice among
float-exact passes), but **not enforced** by any type or API boundary, and there is no test
that varies the thermal mode and checks bits. That is Phase 1 step 3.

## 7. Where reductions happen

Full inventory in `docs/DETERMINISM-HAZARDS.md`. Summary:

| Reduction | Accumulator | Order-invariant? |
| --- | --- | --- |
| `Tensor::sum`, `sum_axis`, `mean_axis`, layer-norm, linalg trace/norms/lstsq, stats | `BinnedAccumulatorF64` (`crates/cjc-runtime/src/accumulator.rs:127`): exact Kulisch superaccumulator, 68 i64 limbs, one final rounding (ADR-0049) | **yes, and correctly rounded** |
| `BinnedAccumulatorF32` (:415) | f64 per-exponent bins | only below 2^29 values per bin; not correctly rounded |
| matmul < 64 (all dims), bmm < 64, matmul 256-511 parallel path, cholesky, softmax, most of `cjc-ad`, hypothesis tests | `KahanAccumulatorF64` (`cjc-repro`) | no (fixed order, so reproducible) |
| matmul tiled (any dim ≥ 64, or m, n ≥ 512 in parallel), QR/eigh Householder dots, interpreter `var`/`std` methods, quantum, vizor, abng, locke | naive `+=` / `.sum()` | no (fixed order, so reproducible) |

## 8. Where RNG happens

`cjc_repro::Rng` (SplitMix64, `crates/cjc-repro/src/lib.rs:54`, `fork` :169). The CLI `--seed`
(default 42, `crates/cjc-cli/src/lib.rs:276`, :364) seeds `Interpreter::new` /
`MirExecutor::new` (`cjc-eval/src/lib.rs:251`, `cjc-mir-exec/src/lib.rs:527`). Other
generators: a local SplitMix64 copy in `cjc-quantum/src/lib.rs:70`, a Knuth LCG for
`slice_sample` (`cjc-data/src/lib.rs:4585`), SplitMix-style mixers in nss, cronos-gan, abng,
locke. **Update 2026-12-17 (Phase 1 step 5):** Philox4x32-10 with JAX-style keys in
`crates/cjc-repro/src/philox.rs` (`Key::from_seed`, `split`, `fold_in`, `bits`,
`uniform_f64`, `normal_f64`), reachable from `.cjcl` as `rng_key`, `rng_split`, `rng_fold_in`,
`rng_uniform`, `rng_normal` (`crates/cjc-runtime/src/builtins.rs`). Keyed draws are pure
functions of the key; the executor stream above is unchanged.

## 9. Where FMA could happen

Nowhere today: no `mul_add`, no `_mm256_fmadd_pd`, no `target_feature(enable = "fma")`, no
`.cargo/config.toml`, no `target-cpu` (root `Cargo.toml:158-160` sets only `lto = true`,
`codegen-units = 1`). AVX2 kernels use separate mul and add (`tensor_simd.rs:346-347`, header
comment :12 bans fmadd); `Tensor::fused_mul_add` (`tensor.rs:538`) is two roundings in software.
`rustc` never contracts `a*b+c` on its own, so this holds even under `target-cpu=native`.
**Enforced since 2026-12-17** by `tests/determinism_source_guards.rs` (and `clippy.toml`),
together with the no-platform-libm rule; see hazards H-6 and H-7.

## 10. Code vs docs disagreements found while mapping

| Doc says | Code says |
| --- | --- |
| `Tensor::matmul` small path "binned accumulation" (`tensor.rs:956`; also Scholium job 0005's text) | Kahan (`tensor.rs:961-975`) |
| CLI: thermal predictions "don't change PassPlans today" (`cjc-cli/src/lib.rs:1087-1092`) | `loop_unroll` is in both the default sequence and `THERMALLY_AGGRESSIVE_PASSES` |
| CLI header: `--mir-opt` is "CF + DCE" (`cjc-cli/src/lib.rs:17`); `run_program_optimized` "6-pass" | 7-entry default sequence (`optimize.rs:33-41`) |
| `docs/SYNTAX.md:134-147`: `100i64`, `3.14f64` etc. are valid literals | they evaluated to **0** (audit finding A-01); fixed on 2026-12-31, journal 0113 |
| Program text: "zero external runtime dependencies" | `rayon` and `memmap2` in the default build |
| Program text: Scholium job 0004 = matmul batch invariance etc. | Scholium numbering: 0004 binned accumulator, 0005 matmul, 0006 argmax (see `docs/program/PHASE0-STATUS.md`) |
