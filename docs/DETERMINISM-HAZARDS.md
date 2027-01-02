# Determinism hazard list (Phase 0, step 4)

Written 2026-12-13 against master `ebe9cf7`. Merged with Scholium's findings (repo
`C:\Users\adame\scholium`, jobs 0000-0006, `reports/tensor`). Shipped code only
(`crates/*/src`, test modules excluded).

**Determinism has three levels, and the hazards differ by level:**

- **D1 reproducible:** same program, same input, same build, same machine → same bits.
- **D2 invariant:** also the same bits across thread counts, batch sizes, input sizes, build
  features, and thermal/throttle schedules. That is the program's goal 1.
- **D3 portable:** also the same bits across OS, CPU and toolchain.

Most hazards below are D2 or D3; CJC is D1-clean on everything probed so far.

Status key: **Confirmed** = reproduced (command or Scholium record cited); **Code** = traced
in the code, not yet reproduced; **Fixed** = verified fixed on master.

## H-1. Matmul uses different summation schemes by size and build feature (D2) — Confirmed

`Tensor::matmul` (`crates/cjc-runtime/src/tensor.rs:920-958`):

| Condition | Path | Per-entry accumulation |
| --- | --- | --- |
| all dims < 64 | `matmul_sequential` (:961-975) | Kahan, k ascending |
| any dim ≥ 64, no `parallel` feature or all < 256 | `matmul_tiled` (:952-953 → `tensor_tiled.rs:63-90`) | naive axpy, k ascending in tiles |
| `parallel` feature and any dim ≥ 256, m, n ≥ 512 | row bands of tiled (:1013-1035) | naive |
| `parallel` feature and any dim ≥ 256, otherwise | row-parallel Kahan (:1045-1058) | Kahan |

Consequences:
- The same row gives different bits as the batch grows past 64. This is **Scholium job 0005**,
  confirmed by `scholium tensor-sweep` on `ebe9cf7`: 2 failing checks, ledger tip
  `9e5061a1…ba8836`.
- In 256-511, the default build (Kahan) and a `--no-default-features` build (tiled) differ.
- `bmm` (`tensor.rs:1121-1136`) has no ≥ 256 branch, so `bmm` and `matmul` on the same 300×300
  matrix use different schemes.
- The comment at `tensor.rs:956` and Scholium job 0005's text both say the small path is
  "binned"; the code is Kahan.

Program items: Phase 1 step 2 (fixed reduction structure), JAX `vmap` and vLLM
batch-invariant mode as teachers.

**Update 2026-12-15:** fixed on branch `claude/dapp-phase1-determinism` (`e047d64`;
not yet on master, so not marked Fixed). One structure for every shape and build: 64-product
plain chunks combined in a power-of-two-split tree
(`crates/cjc-runtime/src/fixed_tree.rs`, ADR-0059, journal 0002). The table above describes
`ebe9cf7`.

## H-2. Dispatch-context-dependent accumulators (D2) — Code

`dispatch_sum_f64` / `dispatch_dot_f64` (`crates/cjc-runtime/src/dispatch.rs:121-159`) use Kahan
in serial mode and Binned in parallel / nogc / strict / linalg mode. So `kernel_bridge`
matmul, linear, layer-norm and conv (`crates/cjc-runtime/src/kernel_bridge.rs:386-553`) can give
different bits depending on the execution context. Not yet reproduced from `.cjcl`.

## H-3. Order-dependent but fixed-order reductions (D2 under refactoring) — Code

Kahan and naive sums are reproducible (D1) but not order-invariant, so any future
parallelisation, tiling or loop reorder changes the bits. Sites that matter:
- interpreter `var`/`std` tensor methods: naive `.sum()` at `crates/cjc-eval/src/lib.rs:3199-3208`
  and `crates/cjc-mir-exec/src/lib.rs:4060-4071`, while `Tensor::sum`/`mean` use the exact
  accumulator. User-visible statistics are computed by two schemes.
- QR and eigh Householder dots (`crates/cjc-runtime/src/linalg.rs:152-215`, :556-612).
- `cjc-data` `tidy_dispatch.rs:1230-1243` (mean, var); quantum `pure.rs`, `density.rs`,
  `qml.rs:234`; `hypothesis.rs`, `stationarity.rs`; vizor, abng, locke (about 40 sites total).
- `cjc-abng/src/blr.rs:1106` uses a lane-parallel Kahan order only when `d ≥ 8 && d % 4 == 0`.
- Gradient fan-in in `cjc-ad` (`accumulate_grad`, `lib.rs:3619`) is a plain add in node order.

## H-4. The binned accumulator — Fixed (D2), with a residual

- **Scholium job 0004** (found on CJC `31058a8`): `BinnedAccumulatorF64` was not
  order-invariant (16 distinct bit patterns over 50 orderings of 1000 values).
- **Fixed on master** by `170f5ed` / ADR-0049: now an exact Kulisch superaccumulator
  (`accumulator.rs:127`, 68 i64 limbs, one rounding). Scholium's order-invariance checks pass on
  `ebe9cf7`, and the oracle case `sum-scholium-job0004` gives the exact
  `3.0000000000000004` in both executors (`bench_results/oracles/`).
- **Residual:** `BinnedAccumulatorF32` (`accumulator.rs:415`) is still f64-binned: order-invariant
  only while a bin holds < 2^29 values, and not correctly rounded.
- **Open decision (Adam):** Scholium's `ExactAccumulator` (one i128 per exponent bin) is a
  different exact design from master's 68-limb one. Phase 1 step 1 is a choice between the two,
  not a port.

## H-5. Float sort and NaN (D1-correctness, D2 under input order) — Confirmed

- `sort` on arrays (`crates/cjc-runtime/src/builtins.rs:852`) compares with
  `partial_cmp(..).unwrap_or(Equal)`. NaN is "equal" to everything, so the comparator is not a
  total order. Repro (both executors):

  ```
  sort([3.0, NaN, 1.0, 2.0])  →  [3, NaN, 1, 2]     (not sorted)
  sort([NaN, 3.0, 1.0, 2.0])  →  [NaN, 1, 2, 3]
  sort([3.0, 1.0, NaN, 2.0])  →  [1, 3, NaN, 2]
  ```

  The result depends on where the NaN starts. Since Rust 1.81 a non-total comparator may also
  panic in `sort_by`.
- About 33 more `unwrap_or(Equal)` sites: `sort_axis`/`argsort_axis` (`tensor.rs:2645-2727`),
  `cjc-data` (`lib.rs:2948`, :2967, :4126-4307, :5170, :7870; median/quantile
  `agg_kernels.rs:106`, :126), `sparse_eigen.rs:93`, :205, vizor stats.
- Three `partial_cmp(..).unwrap()` sites panic on NaN (`cjc-quantum/src/pure.rs:215`,
  `cjc-vizor/src/layout.rs:571`, `render.rs:2126`).
- Inconsistency: `argsort` (`tensor.rs:2070`) and `topk` (:1535) use `total_cmp` (NaN last,
  −0 < +0); `sort` and `sort_axis` do not.
- `argmax`/`argmin` skip NaN (`tensor.rs:1370-1395`): `argmax([3, NaN, 1, 2]) = 0` and
  `argmax([NaN, NaN]) = 0` (both executors), where NumPy and Julia return the NaN's index.
  Related to, but distinct from, **Scholium job 0006** (empty input returns 0).

## H-6. Platform libm (D3) — Fixed, enforced (2026-12-17)

- No shipped code calls platform `sin`/`exp`/`ln`/`powf` etc.: all go through
  `crates/cjc-repro/src/dmath.rs` (ADR-0046) via the `DetMath` trait (180 `det_*` call sites).
- `dmath` lacks `cbrt`, `asinh`, `acosh`, `exp2` and all f32 variants, so the first person to
  need one will reach for the platform version.
- **Not enforced:** no `clippy.toml` `disallowed_methods`, CI clippy is warnings-only
  (`.github/workflows/ci.yml:31-32`), no source-scanning test. Test-harness code is not
  covered either (the ABNG canary cross-OS break fixed in `72e93b1` came from test code).
- The program's assumption "some crates use platform libm, the quantum crate has its own" is
  out of date: everything uses dmath.
- **Update 2026-12-17 (Phase 1 step 5):** enforced by `tests/determinism_source_guards.rs`,
  which scans every crate's `src/` (outside `#[cfg(test)]` modules) for the libm methods and
  fails with file and line; `clippy.toml` lists the same methods for editors. Test-harness
  code is still not covered, on purpose: tests may use libm as an oracle. The 2026-12-17 scan
  found none in library code.

## H-7. FMA (D3) — Clean, enforced (2026-12-17)

No `mul_add`, `fmadd` or `target_feature = "fma"`; no rustflags (see
`docs/ARCHITECTURE-NOTES.md` §9). **Update 2026-12-17 (Phase 1 step 5):** enforced by
`tests/determinism_source_guards.rs` (`mul_add` calls, FMA intrinsics, an `fma` target
feature, `target-cpu`/`target-feature`/`fp-contract` in a Cargo config, `rustflags` in the
root manifest) and `clippy.toml`. Note: `avx512f` (enabled in three kernels) implies the `fma`
CPU feature in LLVM, but `rustc` never emits the `contract` flag, so separate `fmul`/`fadd`
are not fused.

## H-8. Thread count, throttling and thermal state (D2) — Clean by inspection, not tested

- No cross-thread float reduction exists (`docs/ARCHITECTURE-NOTES.md` §4).
- Matmul band size is `ceil(m / current_num_threads())` (`tensor.rs:1021-1022`), which depends on
  the thermal mode and on the wall-clock throttle (`runtime_policy.rs:369-481`). Bits are
  unaffected only because each entry is computed whole inside one band. **Nothing enforces
  that**; the program's Phase 1 step 3 contract ("thermal chooses which worker and when, never
  chunk boundaries or combine order") is today an accident of the kernel's structure.
- CANA's thermal-aware planner can change whether `loop_unroll` runs
  (`crates/cjc-cana/src/thermal_cost_model.rs:58`). Unrolling is float-exact, so this is
  invisible to results today, but only because every gated pass happens to be exact.
- No test varies `--threads`, `ThermalMode` or the throttle schedule and compares bits.

- **Update 2026-12-16 (Phase 1 step 3, ADR-0060, journal 0003): enforced.** Matmul bands are a
  fixed 32 rows (step 2). All parallel kernels run on `cjc_runtime::schedule` units fixed by
  shape; thermal policy chooses only concurrency; cross-unit reductions only via `reduce_units`
  (unit order, fixed tree); CANA's thermal penalty applies only to float-exact passes. A
  source-scan test rejects parallelism outside the schedule layer, and bit tests vary thermal
  mode, thread cap, adaptive and injected throttle patterns (`tests/thermal_contract.rs`).
- **Update 2026-12-17 (Phase 1 step 6, journal 0006): property-tested.** Random shapes and data
  across 13 kernels under random thread caps, arbitrary throttle patterns, forced worker
  assignment (`schedule::force_schedule`: shuffled units, up to 16 workers, seeded delays) and
  repeated runs (`tests/prop_tests/determinism_props.rs`, `tools/cjc-detcheck`). Six planted
  schedule bugs are each caught. Quantum kernels run their own threads and are covered by thread
  count and throttle only.

## H-9. Hashing (D3) — Low

No `HashMap`/`HashSet` in shipped code. Three `DefaultHasher::new()` uses (SipHash with fixed
keys, but its output is not stable across Rust releases): `cjc-data/src/detcoll/det_open.rs:96`
(slot order exposed by `iter()` at :228; callers told to use `iter_sorted()`), and shape
fingerprints in `dharht.rs:501` and `dharht_memory.rs:914`. Any stored or golden fingerprint
can change on a toolchain upgrade.

## H-10. Second-order AD depends on a step size (D2 in a parameter) — Confirmed (Scholium)

`hessian`, `hessian_diag` and `double_backward` use central differences (`eps = 1e-5`): rel err
3.50e-11 on `ebe9cf7` (Scholium sweep, ledger tip `4a46b93b…c01d7b`), and the "same" Hessian
changes with `eps`. **Scholium job 0002.** Fixed in journal 0048: forward-over-reverse, exact up to
rounding, no step size (the `.cjcl` `hessian_diag` still accepts an `eps` and does not use it).

## H-11. Duplicated derivative formulas drift apart (D1 across code paths) — Confirmed (Scholium)

`backward` vs `backward_with_seed` differ by 1 ulp on `ln` and in the sign of zero on `clamp`
(Scholium sweep on `ebe9cf7`, the 2 non-second-order failures). Fused and unfused paths carry
separate copies. **Scholium job 0003.** Also job 0001 (sigmoid/tanh gradient tails), which the
oracle case `sigmoid-grad-tail` reproduces through the language: `sigmoid'(-40) = 4.25e-18`
(correct) but `sigmoid'(+40) = 0`. Fixed in journals 0046 (one copy of each rule, one backward
pass, fused equal to unfused to the bit) and 0047 (the sigmoid and tanh tails).

## H-12. View-unaware reductions (D1-correctness) — Confirmed (Scholium)

Reductions read the underlying buffer instead of the view: 39 view-consistency plus 6
reductions-on-views failures in `scholium tensor-sweep` on `ebe9cf7`. Scholium patch 0003
applies cleanly to master and is not merged.

- **Update 2026-12-16 (Phase 1 step 4, journal 0004): fixed.** Scholium patch 0003 applied as a
  CJC change (Scholium untouched): `sum`, `sum_axis`, the `reduce_axis` family, `max/min_axis`,
  `var_axis`, `sort_axis` and `argsort_axis` index the logical copy with logical strides.
  Reproduced first on `eaf6af9`: transposed `[[1,2],[3,4]]`, `sum_axis(0)` gave `[4,6]` (should
  be `[3,7]`); a row slice panicked. Step 4 also found the same class one level down (H-17).

## H-15. `--mir-opt` changed what programs compute (D1 across optimization levels) — Fixed

Found by the Phase 1 step 4 audit (`docs/program/PHASE1-STEP4-DESIGN.md` §3), reproduced on
`eaf6af9`, fixed in journal 0004. Every float rewrite was already exact; these were semantic:

- **M1 CSE** merged two equal `let`s across a reassignment of an operand:
  `let mut x = 1.0; let a = x*3.0; x = 2.0; let b = x*3.0;` made `b` 3 (top-level code).
- **M2 LICM** did not count `p.x = ..` (or `a[i] = ..`, or writes inside expression-position
  `if`/blocks/tail expressions) as writing `p`, so it hoisted `let v = p.x` out of the loop: a
  loop summing `p.x` while incrementing it printed 3 instead of 6.
- **M3 loop_unroll** spliced the body copies flat, so a `let` in the body leaked into the next
  copy and past the loop in `__main`. `loop_unroll` is a "Universal" pass, so CANA's thermal
  planner may toggle it (ADR-0060): until this fix, thermal pressure could change the output of
  a top-level program. Also: a `break` inside an expression-position `if` was not detected.

Fix: one complete variable-effects walker (`VarEffects`, `crates/cjc-mir/src/optimize.rs`)
shared by CSE, LICM and unrolling; CSE scans in order and forgets an expression when anything
it reads is written or rebound; LICM refuses lets that could shadow or be shadowed; an unrolled
copy of a body that binds a name is a block (let-free bodies stay flat, so CANA's node counts and
committed plans do not move). Tests: `tests/mir_opt_miscompile.rs` (14; 11 fail on the old optimizer),
run through eval, plain MIR, `--mir-opt`, default passes and six explicit pass orders.

**Still open:** M4 SCCP `Lattice::meet` compares floats with `==`, so `0.0` and `-0.0` merge
(`ssa_optimize.rs:243`; not on the `--mir-opt` path). M5 DCE can delete an Int `a/0`; LICM can
raise one for a loop that runs zero times. Neither reproduced yet.

## H-16. Batch-variant autodiff rules (D2, and wrong values) — Fixed

`GradGraph::softmax`, `layer_norm` and `cross_entropy` normalised over the **whole flattened
tensor**, so on `[B, C]` input row 0 depended on every other row (their docs said "along the
last axis"). Reproduced: `[[0,1],[5,6]]` row 0 gave `[0.0018, 0.0049]`, alone `[0.269, 0.731]`.
Fixed in journal 0004 by one row-wise kernel module (`rowwise`, `crates/cjc-ad/src/lib.rs`)
shared by forward, `reforward` and both backward passes (also closes the H-11 duplication for
these three). 1-D inputs keep their exact bits. AD `gather` on any axis other than 0 of a 2-D
input read indices as flat positions; now one select-along-axis rule for every rank.

`GradGraph::batch_norm` normalised the whole tensor, not each feature as its doc says. Fixed in
journal 0019 (batch-dependent by definition either way).

**Still open:** `cumsum` has no axis form.

## H-17. Contiguous views on longer buffers (D1-correctness) — Fixed

A slice that keeps offset 0 and standard strides (row 0 of a batch) counts as contiguous but
sits on the whole batch's buffer. Fast paths that borrowed the raw buffer without trimming to
`len()` then worked on every row: `Tensor::softmax` of row 0 of a 2-row batch failed with
`ShapeMismatch`, element-wise binops built results with oversized buffers, and the `fused_*`
kernels computed over the whole buffer. Found by the step 4 "row as a view" batch test; fixed
by trimming at the seven sites in `crates/cjc-runtime/src/tensor.rs`.

## H-18. Stateful random streams (D2 capability) — Addressed (2026-12-17)

Every random draw came from one SplitMix64 stream per executor (`cjc_repro::Rng`), plus
private SplitMix64 copies (`cjc-quantum/src/lib.rs:70`, `pure.rs:1407`,
`cjc-runtime/src/state_space.rs:116`, `cjc-data/src/dataset_plan.rs:425`, `detcoll/mod.rs:56`)
and LCGs (`cjc-data/src/lib.rs:4585`, `cjc-quantum/src/mps.rs:1377`,
`cjc-runtime/src/distributions.rs:1062`). Deterministic today, since nothing draws in
parallel, but a stateful stream cannot be shared by workers without fixing the order of draws.
Phase 1 step 5 added Philox4x32-10 with JAX-style keys (`crates/cjc-repro/src/philox.rs`) and
five `rng_*` builtins: a keyed draw is a function of `(key, index)` only, so any partition and
any schedule give the same bits (`tests/philox_keys.rs`). The SplitMix64 stream and the
private copies stay, so no golden moved; the mixture of generators is a known inconsistency.

## H-13. User-visible nondeterminism by design — Documented

`clock` (`cjc-eval/src/lib.rs:2442`, `cjc-mir-exec/src/lib.rs:2650`), `datetime_now`
(`cjc-runtime/src/datetime.rs:28`, marked NONDET), `getenv` (`builtins.rs:4655`). Fine as long
as nothing numeric depends on them; there is no "deterministic mode" that rejects them.

## H-14. Front-end value errors invisible to parity (D1-correctness) — Confirmed

Not a nondeterminism, but it defeats the main determinism test: suffixed and malformed numeric
literals evaluate to 0 in **both** executors (audit A-01), so executor parity passes on wrong
values. Any check that compares eval vs MIR cannot see bugs in the shared front end.

## Checked and clean

| Item | Evidence |
| --- | --- |
| Pointer addresses influencing results | only `aligned_pool.rs:52` (alignment offset) |
| `Rc::ptr_eq` ordering | tests only |
| Integer overflow build-profile dependence | `checked_*` in `binop_int` of both executors and in the folders; an overflow is an error in every build (C-141) |
| Constant folding vs runtime | 19 edge expressions identical in eval / MIR / MIR+thermal (`docs/CLAIMS.md` C-09) |
| Signed zero through negation | `-0.0`, `-z`, `1/(-0.0) = -inf` correct in both executors |
| AD tape order | reverse construction order, fixed (`cjc-ad/src/lib.rs:1458`) |
| Sensors / real thermal readings | none exist |

## Not yet checked (carry to Phase 1)

- D3 portability: no cross-OS bit comparison was run here. In CI (3 OSes), D3 is enforced
  only where a test hard-codes a golden value that every OS must reproduce (the ABNG demo
  canaries in `.github/workflows/cross-platform-determinism.yml`). The cronos-gan
  "Byte-Identity" jobs (`.github/workflows/cjc-cronos-gan-determinism.yml:93-145`) compare two
  runs **on the same OS**; their comment says identity is verified "when all three matrix runs
  upload the same artifact value", but there is no upload or cross-job comparison step. The
  cross-platform claim for cronos-gan is therefore CLAIMED, not ENFORCED (`docs/CLAIMS.md` C-11).
- `NumericMode` / strict mode paths end to end.
- The quantum and ABNG thread-count-dependent chunking (docs claim bit-identical; not tested
  here).
