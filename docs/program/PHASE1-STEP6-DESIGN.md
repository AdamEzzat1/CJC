# Phase 1 step 6: determinism property tests

- **Program text** (`docs/program/DAPP-PROGRAM-v2.md`, Phase 1 step 6): "Property tests:
  bitwise identity across thread counts, injected throttling schedules, repeated runs and
  random worker assignments. Add these as checks Scholium can call."
- **Branch:** `claude/dapp-phase1-determinism`, on `09fbe11`.
- **Status:** approved 2026-12-17 (§5); implemented (journal 0006).

## 1. Audit: what already exists

| Property | Covered today | Where | Gap |
|---|---|---|---|
| Thread count | Yes, at fixed inputs | `tests/thermal_contract.rs` `kernels_bits_do_not_depend_on_thermal_policy` (threads 0,1,2,3,8 × 3 modes × adaptive × 5 throttle patterns); `tests/philox_keys.rs` (1,2,3,4,8 threads) | One fixed input per kernel. Shapes, unit sizes and data are never varied, so a bug that only shows at an odd shape (a ragged last unit, a size just above a threshold) is not searched for |
| Injected throttling | Yes, 5 hand-picked patterns | `runtime_policy::force_throttle_pattern` (thread-local, `#[doc(hidden)]`, `crates/cjc-runtime/src/runtime_policy.rs:437`) | Patterns are fixed; arbitrary patterns are never generated |
| Repeated runs | Partly | `tests/test_determinism.rs`, `tests/test_stress_parallel_invariance.rs`, golden hashes | Same process, same thread pool; never repeated under a different schedule |
| Random worker assignment | **No** | — | `schedule::for_each_unit` and `schedule::reduce_units` (`crates/cjc-runtime/src/schedule.rs:66`, `:97`) hand units to rayon. Tests cannot choose which worker runs which unit, or in what order units finish. "Units may run in any order" is claimed in the doc comment but never exercised adversarially |
| Callable by Scholium | **No** | Scholium's `determinism` check (`scholium/crates/scholium-check/src/determinism.rs`) repeats a `DiffOp` N times in one process and compares SHA-256 hashes. It never varies threads or schedules | No CJC entry point Scholium could run as a subprocess |

Other facts the design rests on:

- proptest 1.11.0 is already a root dev-dependency (`Cargo.toml:125`); `tests/prop_tests/` holds
  six property suites. bolero is used for fuzzing. Nothing new to install.
- Workspace uses resolver 2 (`Cargo.toml:88`), so features turned on by dev-dependencies do not
  reach normal (shipped) builds.
- Policy state is thread-local, so test threads do not race each other's policy.
- Quantum kernels run their own `std::thread::scope` workers, sized by `schedule::max_concurrency()`.
  A schedule hook in `schedule.rs` does not reach them; they stay covered by thread-count and
  throttle properties only.

## 2. Decisions

### D1: a forced-schedule hook in `schedule.rs`

Add `schedule::force_schedule(Option<ForcedSchedule>)`, thread-local and `#[doc(hidden)]`,
the same shape as `force_throttle_pattern`:

```rust
pub struct ForcedSchedule {
    pub workers: usize, // 1..=16 std threads
    pub seed: u64,      // drives the permutation, the assignment and the delays
    pub max_delay_us: u32, // per-unit busy-wait, 0 = none ("throttling")
}
```

When set, `for_each_unit` and `reduce_units` skip rayon. They shuffle the unit indices with
SplitMix64(`seed`), deal them to `workers` scoped threads by a seeded assignment, and each
worker spins a seeded delay before each unit. So units start and finish in an order the test
chooses, on workers the test chooses. Results still land at index `u` and still combine on the
fixed tree, so the contract says the bits must not move.

Rejected:
- *A custom rayon `ThreadPool` with few threads*: changes the thread count, not the order; rayon's
  work stealing stays in charge, so it cannot force an adversarial order.
- *Gate the hook behind a cargo feature (`schedule-hooks`)*: zero cost in shipped builds, but it
  splits `cjc-runtime` into two configurations and diverges from the step 3 precedent. The cost of
  the always-compiled hook is one thread-local read per `for_each_unit`/`reduce_units` call, the same
  as the throttle hook already pays. If Adam prefers the feature gate, it is a small change (§4 Q1).

### D2: a property suite, `tests/prop_tests/determinism_props.rs`

Added to the existing `prop_tests` binary. Each property compares against a reference computed
serially with one thread and no hook. Properties:

| # | Property | Generated |
|---|---|---|
| P1 | Thread count | threads ∈ 1..=16 |
| P2 | Throttling | arbitrary `Vec<bool>` throttle patterns (len 1..=8), thermal mode, adaptive on/off |
| P3 | Worker assignment | `ForcedSchedule { workers 1..=16, any seed, delay 0..=50 µs }` |
| P4 | Repeated runs | the same case run 3× back to back, each under a fresh random schedule from P1–P3 |

Kernels under test, with generated shapes and data (values from wide-exponent distributions so
reordering would show in the bits):

- `Tensor::matmul` in both regimes (sizes straddling the 2^24 threading threshold), `bmm`;
- element-wise SIMD binop around its 100 000 threshold;
- `sum` / binned exact accumulator, and `reduce_units` with float addition;
- `reduce_units` with a non-associative string combine (the shape of the tree must be equal, not
  just the value);
- Philox `fill_uniform_f64` / `fill_normal_f64` split across workers (step 5);
- quantum single-qubit and CNOT kernels (P1, P2 only; see §1);
- three `.cjcl` programs (matmul + reduction, Philox draws, a small training loop) through `cjc-eval`
  and `cjc-mir-exec` under P1–P3, all must give identical output.

Runtime budget: 64 cases per property by default, sizes capped so the suite finishes in under a
minute in release; `PROPTEST_CASES` raises it for soak runs.

**Seed policy.** CI runs with a fixed proptest seed (`RngSeed::Fixed`), so a failing run is
reproducible bit for bit, as the rest of the project is. Setting `CJC_PROPTEST_RANDOM=1` switches to
a fresh seed for exploration; any failure found that way is minimised by proptest and committed as
a regression case.

### D3: a check Scholium can call, `tools/cjc-detcheck`

A new workspace binary crate, `publish = false`, not a dependency of any shipped crate. It runs the
P1–P4 properties with its own SplitMix64 case generator (no proptest, so it has no dev-only
dependency) and prints one JSON object per check in Scholium's `CheckResult` shape:

```json
{"check":"determinism.worker_assignment","verdict":"pass","detail":"256 cases bit-identical",
 "evidence":{"kernel":"matmul","cases":256,"seed":7,"sha256":"…"}}
```

Exit codes follow Scholium's CLI: 0 accept, 1 fail, 2 usage error. Flags: `--seed`, `--cases`,
`--kernel`, `--json`.

**Scholium itself is not changed.** Calling `cjc-detcheck` from `scholium sweep` is a Scholium PR,
which only Adam can approve (§4 Q3). This step only makes the check callable.

Rejected: *a `cjcl determinism` subcommand*: puts a test-only harness in the shipped CLI.

### D4: proof the suite catches things (mutations)

Each mutation must fail at least one property; each is reverted afterwards and recorded in
`bench_results/phase1_step6/`:

1. `reduce_units` combines values in completion order instead of unit order.
2. `Partition` unit size derived from `max_concurrency()`.
3. matmul's fixed tree replaced by a left fold over rayon chunks.
4. Philox fill ignoring its `start` offset (caught in step 5 too; here by P3).
5. `for_each_unit` writing a unit's output to the slot of the worker that ran it.
6. the binned accumulator replaced by naive `+=` in parallel `sum`.

### D5: docs

`docs/CLAIMS.md` C-33 (schedule-independence under random worker assignment, evidence = P3 and
mutations), `docs/DETERMINISM-HAZARDS.md` updates, journal 0006, and this note's owner decision.

## 3. Learning gate

Phase 1's gate is "I write the fixed-tree combine myself" (still open from step 2). For this step,
the forced-schedule executor in D1 is about ten lines of real logic (shuffle, deal to workers, spin,
write to slot `u`). Adam could write that piece himself; it exercises exactly the idea the
contract rests on: *who runs a unit, and when, must not matter*.

## 4. Owner decisions needed

- **Q1:** Hook always compiled, thread-local and `#[doc(hidden)]` (recommended, as step 3), or behind
  a `schedule-hooks` cargo feature?
- **Q2:** Fixed proptest seed in CI with opt-in random exploration (recommended), or proptest's
  default random seed?
- **Q3:** `tools/cjc-detcheck` as a standalone binary emitting Scholium-shaped JSON (recommended),
  with Scholium wiring left to a later Scholium PR you approve?
- **Q4:** Who writes the forced-schedule executor: you (learning gate) or me?

## 5. Owner decision

**Owner decision (2026-12-17):** "Approve recommended". Q1: the hook is always compiled,
thread-local and `#[doc(hidden)]`. Q2: fixed proptest seed in CI, random exploration opt-in.
Q3: `tools/cjc-detcheck` as a standalone, unshipped binary; Scholium is not changed. Q4: Claude
writes the forced-schedule executor; Adam's Phase 1 gate stays the fixed-tree combine.

## 6. Implementation notes (what changed from §2)

- **`Tensor::sum` dropped, `ReduceBinned` added.** `Tensor::sum` is serial
  (`crates/cjc-runtime/src/tensor.rs:711` calls `binned_sum_f64` on the whole buffer), so no
  schedule reaches it. The step 1 accumulator is tested instead where a schedule can reach it:
  `reduce_units` merging one `BinnedAccumulatorF64` per unit, which must equal the serial
  `binned_sum_f64` bit for bit.
- **The `.cjcl` programs return their result instead of printing it.** Both executors echo
  `print` to stdout (`cjc-eval/src/lib.rs:2379`, `cjc-mir-exec/src/lib.rs:2555`) with no quiet
  mode, and stdout is `cjc-detcheck`'s JSON channel. Each program is a `fn main() -> Any`
  returning `[sum, tensor_list_hash([t])]`; the three executors must return the same value.
- **The forced path is separate code.** With the hook set, `for_each_unit` and `reduce_units`
  run `forced_run`, not the rayon branch. So P3 tests what the *kernels* do with their units
  (a body that depends on start order, worker or timing); a bug in the rayon branch itself can
  only be caught by P1/P2. The mutations (D4) are chosen to cover both.
- **Philox kernels compare against the one-call stream.** Filling unit by unit must equal
  `key.uniform_f64(n)` / `normal_f64(n)`, not only the reference schedule.
- **Proptest case count:** 64 per property in release, 12 in debug (matmul in debug is ~20×
  slower).
