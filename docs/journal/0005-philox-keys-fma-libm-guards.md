# 0005: Philox keys, and guards for "no FMA" and "no platform libm"

- **Date:** 2026-12-17
- **Phase / step:** Phase 1 step 5 (design and audit: `docs/program/PHASE1-STEP5-DESIGN.md`)
- **Findings addressed:** H-6, H-7 (now enforced), new H-18 (`docs/DETERMINISM-HAZARDS.md`);
  claims C-30, C-31, C-32 (`docs/CLAIMS.md`)
- **Owner decision (2026-12-17):** "Approve recommended" (D1–D6 as in the design)
- **Commit(s):** uncommitted (on `ce79259`, branch `claude/dapp-phase1-determinism`)
- **Status:** done. Workspace `cargo test --workspace --release --no-fail-fast`: 12,619 passed, 0 failed, 125 ignored (step 4: 12,601; +18 = 4 philox unit + 8 `philox_keys` + 6 `determinism_source_guards`). Mutations 7/7 caught.

## The problem

The program asked for three things. The audit found two already true but unguarded, and one
missing:

- **No implicit FMA:** true. Nothing calls `mul_add`, no FMA intrinsic, no `fma` target
  feature, no rustflags. Nothing stopped the next change from adding one; CI's clippy only
  warns.
- **Bit-identical math in every crate:** true since 2026-09-26 (ADR-0046); the program's "some
  crates use platform libm" was stale. Again nothing enforced it.
- **Philox with JAX-style keys:** missing. All randomness came from one stateful SplitMix64
  stream per executor (plus private copies), which workers cannot share without agreeing on an
  order of draws.

## Alternatives rejected

- Moving `Tensor.randn` and the other existing random builtins to Philox. Every seeded output,
  the golden hash `0x1f74_89ba_5f5d_518b` and the chess weight hash would move; that belongs to
  a release that re-locks goldens on purpose.
- Threefry-2x32 (JAX's default): equally good, but the program names Philox.
- `clippy.toml` alone as the guard: CI's clippy is warn-only. A test fails the build; the
  `clippy.toml` is added as well, for editors.
- A new `Value` variant for keys: a key packs into one `Int`, keeping primitives minimal.

## What changed

- `crates/cjc-repro/src/philox.rs`: `philox4x32_10` (Random123), `Key` with `from_seed`,
  `child`/`split`, `fold_in`, `bits`, `word`, `uniform_at`, `normal_at`, `fill_*` from any
  start index, `uniform_f64`, `normal_f64`, and `to_i64`/`from_i64`. Counter word 3 is a domain
  tag (data 0, split 1, fold-in 2). Uniforms take the top 53 bits (same mapping as
  `Rng::next_f64`); normals are Box–Muller on one block with `dmath::ln` and `dmath::sin_cos`,
  `1 - u` keeping the log finite.
- `crates/cjc-runtime/src/builtins.rs`: `rng_key`, `rng_split`, `rng_fold_in`,
  `rng_uniform`, `rng_normal` in the shared dispatch; names added to both executors' builtin
  lists and to the effect registry (pure / alloc, not NONDET).
- `tests/determinism_source_guards.rs` and `clippy.toml`.
- Docs: hazards H-6, H-7, H-18; claims C-30 to C-32; `docs/ARCHITECTURE-NOTES.md` §8, §9; the
  vault's Builtins Catalog.

## Verification

- Random123 known-answer vectors for `philox4x32_10`, 3 of 3 (fetched 2026-12-17 from
  `DEShawResearch/random123`, `tests/kat_vectors`), passed on the first run.
- `tests/philox_keys.rs`, 8 tests: parallel fill at 1, 2, 3, 4, 8 threads with uneven blocks in
  reverse order equals the serial fill bitwise (100,003 uniforms and normals); per-worker split
  keys reproduce under any join order; 8,192 derived keys distinct; moments and a 64-bin
  chi-square on 10^6 draws; the builtins equal the Rust API in eval, MIR and `--mir-opt` under
  `--seed` 42 and 7; keyed draws leave `Tensor.randn` unchanged; bad arguments rejected. The
  stream is pinned by two hashes (new golden values for a new stream, not changed ones).
- `tests/determinism_source_guards.rs`, 6 tests: the tree is clean; fixtures show the guard
  flags `mul_add` (method and path), FMA intrinsics and an `fma` target feature, the libm
  methods (method and path forms), and ignores `fused_mul_add`, comments, `graph.exp(a)` and
  `#[cfg(test)]` modules. Writing the fixtures found a gap in the guard itself: `f64::ln(x)` was
  missed because zero-argument names required `()`; fixed.
- Mutation checks (`bench_results/phase1_step5/mutations.txt`), each caught: no key bump
  between rounds (known answers); split sharing the data domain tag (disjointness); fill
  ignoring its start index (parallel fill); normals taking sin for even indices (pin); a
  52-bit uniform mapping (pin); `a.mul_add(b, c)` and `a.exp()` added to
  `cjc-runtime/src/tensor.rs` (guard reports `tensor.rs:2945`).
- No existing test or golden value was changed.

## Measurements

None needed: no existing code path changed. The builtins are new; the guards are tests.

## Open

- `cargo clippy -p cjc-repro` fails with 18 errors that predate this step (approximate-constant
  and equal-operand lints in `dmath.rs`), so CI's clippy step must be tolerating them. Not
  touched here.
- `dmath` lacks `exp2`, `cbrt`, `asinh`, `acosh` and every `f32` variant; `clippy.toml` says
  so for those methods.
- The private SplitMix64 copies and LCGs remain (H-18).
