# Phase 1 step 5: no implicit FMA, Philox keys, bit-identical math

Program text (`docs/program/DAPP-PROGRAM-v2.md:151`): "No implicit FMA. Philox RNG with
JAX-style explicit, splittable keys for parallel streams. Bit-identical math functions in every
crate (some crates use platform libm, while the quantum crate already has its own)."

Audit run 2026-12-17 on `ce79259`. Where the code and the program text disagree, the code wins.

## 1. Audit

### 1.1 FMA

| Check | Result |
| --- | --- |
| `mul_add` in any crate | none |
| `_mm*_fmadd/fmsub/fnmadd/fnmsub` intrinsics | none |
| `target_feature(enable = "fma")` | none. Enabled features: `avx2` (8), `avx512f,avx2` (3), `sse2` (1) in `cjc-runtime/src/tensor_simd.rs`, `fixed_tree.rs`, `cjc-quantum/src/simd_kernel.rs`, `cjc-dharht/src/dharht.rs` |
| `.cargo/config.toml`, `rustflags`, `target-cpu` | none; root `Cargo.toml:158` sets only release profile options |
| Native code generation from `.cjcl` (JIT, LLVM, Cranelift, WASM) | none; both executors interpret |
| Enforcement | **none**. CI runs clippy with warnings only (`.github/workflows/ci.yml:31`) |

`avx512f` implies the `fma` CPU feature in LLVM, so the AVX-512 kernels *could* use FMA
instructions, but `rustc` never emits the `contract` flag, so LLVM does not fuse a separate
`fmul` and `fadd`. The property holds today because nobody wrote `mul_add` or an FMA intrinsic.
Nothing stops the next person from writing one.

### 1.2 Math functions

The program text is stale here. The `dmath` migration landed on 2026-09-26 (ADR-0046
amendment, `0160044` and `94111b5`): `cjc-runtime`, `cjc-ad`, both executors' `**`, both MIR
constant folders, `cjc-data`, the analytics crates and `cjc-quantum` all call
`cjc_repro::dmath` (15 crates import it). A scan of every non-test source file for
`exp/ln/log*/sin/cos/tan/asin/acos/atan/atan2/sinh/cosh/tanh/a*h/cbrt/powf/powi/hypot` method
calls finds two, both in examples (`crates/cjc-ad/examples/piml_heat.rs:95`,
`pinn_harmonic.rs:121`, plotting the exact solution). `sqrt`, `abs`, `floor` and friends are
exact in IEEE 754 and need no replacement. No vectorised transcendental kernels exist.

Enforcement: **none**. Two tests use `dmath` as their oracle (`tests/test_randn_dmath.rs`,
`tests/test_erf_fdlibm.rs`); nothing fails if new library code calls `f64::exp`.

### 1.3 RNG

| Generator | Where | Kind |
| --- | --- | --- |
| `cjc_repro::Rng` | `crates/cjc-repro/src/lib.rs:54`; `fork` :169 | SplitMix64, stateful, one stream per executor (`--seed`, default 42) |
| local SplitMix64 copies | `cjc-quantum/src/lib.rs:70`, `pure.rs:1407`, `cjc-runtime/src/state_space.rs:116`, `cjc-data/src/dataset_plan.rs:425`, `detcoll/mod.rs:56` | same mixer, private state |
| LCG (Knuth MMIX constants) | `cjc-data/src/lib.rs:4585` (`slice_sample`), `cjc-quantum/src/mps.rs:1377`, `cjc-runtime/src/distributions.rs:1062` | stateful |

`.cjcl` programs reach randomness through `Tensor.randn`, `Tensor.uniform`,
`categorical_sample` and `sample_indices` (`crates/cjc-eval/src/lib.rs:2377-2409`,
`crates/cjc-mir-exec/src/lib.rs:2553-2595`), all drawing from the one executor stream. No
parallel path draws random numbers (`stats.rs:11` states "no `par_iter`"), so nothing is
nondeterministic today. The gap is capability: a stateful stream can't be split across workers
without fixing an order of draws, which is what a counter-based generator with keys removes.
There is **no Philox and no key API**.

## 2. Decisions

### D1: Philox4x32-10, in `cjc-repro`

The Random123 generator (Salmon et al., SC'11), 10 rounds, 4×32-bit counter, 2×32-bit key. It
is what cuRAND, PyTorch's CUDA generator and TensorFlow use, and its published
known-answer vectors pin it bit for bit. Pure integer arithmetic (32×32→64 multiplies, XOR),
so it is portable by construction; no floats until the final conversion.

*Rejected:* Threefry-2x32 (JAX's default). Equally good, but the program names Philox.
*Rejected:* a counter-mode SplitMix64. No published test vectors and weaker statistics.

### D2: Keys, JAX style, with domain tags

```rust
pub struct Key([u32; 2]);
Key::from_seed(seed: u64) -> Key
key.split(n: usize) -> Vec<Key>       // child j = philox(key, ctr = [j_lo, j_hi, 0, TAG_SPLIT])[0..2]
key.fold_in(data: u64) -> Key         //          philox(key, ctr = [d_lo, d_hi, 0, TAG_FOLD])[0..2]
key.bits(block: u64) -> [u32; 4]      //          philox(key, ctr = [b_lo, b_hi, 0, TAG_BITS])
key.uniform_f64(n) / key.normal_f64(n)
```

Element `i` of any draw depends only on `(key, i)`. A parallel fill gives the same bits as a
serial one for every thread count and every assignment of blocks to workers, so the thermal
layer may schedule it freely (ADR-0060). The counter's third and fourth words carry a domain
tag, so a key's split children, fold-ins and data blocks never share a counter.

Uniform `f64` uses the top 53 bits of a 64-bit word (`(w >> 11) * 2^-53`), the same mapping as
`Rng::next_f64`. Normals use Box–Muller with `dmath::ln`, `sqrt` and `dmath::sin_cos`, one
pair per Philox block.

### D3: additive; the SplitMix64 stream and its goldens stay

`Rng`, `--seed`, `Tensor.randn`, `Tensor.uniform`, `categorical_sample` and `sample_indices`
keep drawing from SplitMix64, so the golden hash `0x1f74_89ba_5f5d_518b`, the chess weight
hash and every seeded test stay where they are. The local SplitMix64 copies and LCGs stay too:
they are deterministic, and consolidating them would move goldens in quantum, data and
state-space code for no determinism gain. They are listed in `docs/DETERMINISM-HAZARDS.md`
as a known inconsistency.

*Rejected:* moving the default stream to Philox now. Every seeded output moves; it belongs with
a release that re-locks goldens on purpose.

### D4: `.cjcl` surface, five builtins, keys as `Int`

`rng_key(seed)`, `rng_split(key, n)`, `rng_fold_in(key, data)`, `rng_uniform(key, shape)`,
`rng_normal(key, shape)`. A key is the two 32-bit words packed into one `i64` (no new `Value`
variant, keeping primitives minimal). `rng_split` returns an array of `Int` keys. Wired in the
three places (`builtins.rs`, `cjc-eval`, `cjc-mir-exec`) and listed in the builtins catalog.

### D5: enforce "no FMA" and "no platform libm" with a source-scan test

New `tests/determinism_source_guards.rs` walks `crates/*/src` (skipping `#[cfg(test)]`
modules, `tests/`, `examples/`, `benches/` and `cjc-repro/src/dmath.rs`) and fails on:

- `mul_add(`; FMA intrinsics (`fmadd`, `fmsub`, `fnmadd`, `fnmsub`); `"fma"` in a
  `target_feature`; `rustflags`, `target-cpu` or `fp-contract` in any Cargo config;
- calls of `exp, exp2, exp_m1, ln, ln_1p, log, log2, log10, powf, powi, sin, cos, tan, sin_cos,
  asin, acos, atan, atan2, sinh, cosh, tanh, asinh, acosh, atanh, cbrt, hypot` as methods.

A test fails the build; clippy in CI only warns. Mutation checks: insert one `x.mul_add(y, z)`
and one `x.exp()` into `cjc-runtime` and confirm the test names the file and line. False
positives (a non-float method named `log` or `exp`, such as the AD graph's `graph.exp(a)`) go
in an explicit allowlist with a reason.

*Rejected:* `clippy.toml` `disallowed-methods` alone. It is the right tool, but CI's clippy is
warn-only and nobody runs it locally before tests. Adding the `clippy.toml` as well is cheap
and is part of this step.

### D6: tests

- Philox: the Random123 known-answer vectors for `philox4x32_10` (zero, all-ones and π-digit
  counter/key), fetched from the Random123 distribution and cited in the test.
- Keys: split children distinct from each other and from the parent's data stream; `fold_in`
  distinct per datum; split and fold-in are pure functions (same input, same bits).
- Parallel invariance: `uniform_f64(n)` filled serially, by `rayon` with 1, 2, 4, 8 threads
  and by a shuffled block order is bitwise equal.
- Statistics, coarse: mean and variance of 10^6 uniforms and normals within 5σ. Not a
  substitute for TestU01; Random123's own BigCrush results are cited instead.
- Executor parity: each builtin gives the same bits in `cjc-eval`, `cjc-mir-exec` and under
  `--mir-opt`.
- Golden check: the full workspace suite with no golden value changed.

## 3. Learning gate

Optional, matching the learning mode: Adam writes the Philox round function, about 8 lines
(two 32×32→64 multiplies, the hi/lo split, the XOR with the key and the counter permutation),
against the known-answer test. I write everything around it.

## 4. Owner decision

**Owner decision (2026-12-17):** "Approve recommended": D1–D6 as written; Claude writes the
Philox round (the optional learning exercise was not taken). Implementation and results:
`docs/journal/0005-philox-keys-fma-libm-guards.md`.
