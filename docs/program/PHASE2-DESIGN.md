# Phase 2: differential fuzzer, design

- **Program text:** `docs/program/DAPP-PROGRAM-v2.md`, "Phase 2: Differential fuzzer". It ends with
  "This phase shows whether evolution is worth doing."
- **Base:** `ce35d09`. Phase 1 is not merged; its learning gates are still open.
- **Status:** approved 2026-12-18 ("Approve recommended": Q1–Q6 as recommended). Steps 1
  to 6 done except `same_outcome` (journals 0008, 0009, 0011, 0013 to 0015; report: `PHASE2-REPORT.md`). Q6 done (journal 0010), before step 3 on Adam's
  decision of 2026-12-19.

## 1. Audit: what exists

| Piece | Today | Gap |
|---|---|---|
| Program generator | `tests/bolero_fuzz/program_gen.rs` (252 lines): bytes to well-formed source, with helpers, `if`, bounded `for`, integer edge values | Only `i64`, `f64`, `bool`. No tensors, arrays, strings, closures, structs or gradients. Emits text, so it has no types to shrink or classify by |
| Fixed variants | `tests/test_mir_fuzz.rs`: 12 templates | Superseded by the generator |
| Executor comparison | `fuzz_generated_eval_mir_parity`, `fuzz_optimizer_parity` (`tests/bolero_fuzz/mod.rs`) | When both executors fail, any two errors count as equal |
| Raw-byte targets | `fuzz/`: cargo-fuzz `lexer`, `parser`, `complex_eval` | Its own Cargo workspace; no generated programs |
| Teachers | `oracles/`: Julia, NumPy, PyTorch, JAX, R, mpmath, pinned; JSON cases | 17 hand-written cases, 14 ops |
| Schedules | `tools/cjc-detcheck` and `schedule::force_schedule` (step 6) | 3 fixed `.cjcl` programs |
| Archive, shrinking to source, known-gap list | none | |

Tools present: nightly Rust with `llvm-tools`, `cargo-fuzz` 0.13.1, proptest, bolero.
`cargo-llvm-cov` is absent and not needed: nightly `-Cinstrument-coverage` plus `llvm-tools` does it.

### Evidence that typed tensor programs are the right target

Hand probes on 2026-12-18 with a release `cjcl`, none reachable by today's generator:

| Program (`a` is a Tensor) | `cjc-eval` | MIR `--mir-opt` |
|---|---|---|
| `a + 3`, `a - 3`, `3 + a`, `3 - a`, `3 / a` | error: cannot apply | works |
| `a.sum_axis(0)`, `a.mul(a)`, `a.neg()`, `a.scalar_mul(2.0)`, `a.set([0,0], 9.0)` | works | error: no method |

Causes: `crates/cjc-eval/src/lib.rs:1718-1731` lacks arms that
`crates/cjc-mir-exec/src/lib.rs:1858-1876` has, and the MIR method table lacks five methods. Both break
prime directive 7.

A third bug is invisible to any executor comparison because **both** share it: tensor divided by a
scalar (`Int` or `Float`) is computed as `t * (1/s)`, two roundings instead of one. Measured in both
executors: `[49.0] / 49` gives `0.9999999999999999` and `[5.0] / 3.0` gives `1.6666666666666665`,
while NumPy, and CJC's own scalar `5.0 / 3.0`, give `1.0` and `1.6666666666666667`. Only a teacher
(or the metamorphic rule "tensor op = scalar op per element") finds that kind. Fixing it changes
output bits, so it needs Adam's decision (Q2, Q6).

## 2. What "the Turso template" means here

Read as a template only; no code copied. From its differential-fuzzer guide and `swarm.rs`:

- a run is replayable from **seed + profile**;
- the generator is **type- and schema-aware**, so programs are valid by construction;
- **swarm testing**: each run rescales the feature weights, so rare combinations occur;
- failures are **minimized automatically**, and a **probe** tool replays one file side by side;
- **known gaps** are an explicit list: avoided by default, counted, and switchable off to retest;
- a run can be **required to reach** given shapes, so lost coverage fails loudly.

## 3. Design

### D1: location

`fuzz/difffuzz/`, crate `cjc-difffuzz` (lib + bin), `publish = false`. `fuzz/Cargo.toml` is its own
workspace root, so the crate names the root workspace with `package.workspace`. Dev-only, checked
with `cargo tree` as in Phase 1. The old byte-driven generator stays; its tests are not changed.

### D2: the genome is a typed AST

```rust
enum Ty { Int, Float, Bool, Str, Array(Box<Ty>), Tensor(Vec<usize>) }   // shapes are static
struct Program { helpers: Vec<Func>, body: Vec<Stmt>, outputs: Vec<(Expr, Ty)> }
fn generate(seed: u64, profile: &Profile) -> Program;
fn print(p: &Program) -> String;
```

Tensor shapes are part of the type, so broadcasting, `matmul` and axis arguments are right by
construction. Deliberately wrong programs are a separate, low-weight choice. Randomness is local
SplitMix64. **This type is also what the evolutionary agent will mutate**, so the later comparison
changes only the search, not the language or the oracles.

### D3: oracles, cheapest first

| Tier | Oracle | Compares | Rule |
|---|---|---|---|
| A | `cjc-eval` = MIR = `--mir-opt` | outcome and every output | exact bits (§4) |
| B | schedules: thread caps, throttle patterns, forced schedules | one executor against itself | exact bits |
| C | metamorphic: `x` against a copy; view against materialised copy; batch row against row alone; tensor op against the scalar op per element | CJC against itself | exact bits |
| D | teachers: NumPy (broadcasting, views, promotion), Julia (numerics), R (TidyView, strings) | CJC against teacher | tolerance per op; **mpmath decides** |
| E | gradients: PyTorch or JAX, `scholium check` | CJC-AD against teacher | tolerance; mpmath decides |

A to C run in-process on every program. D and E start other runtimes, so programs go over in
batches, reusing the `oracles/` format and version lock. Scholium is called, never changed.

### D4: output, shrinking, known gaps

- `cjc-difffuzz run --seed S --count N --profile P`, `loop`, and `probe FILE`.
- On a failure: shrink on the typed AST (drop statements, replace an expression by a child or a
  literal of the same type, shrink shapes), keeping a step only if the **same class** of failure
  remains. Write `min.cjcl`, the original, the seed and each outcome.
- `known_gaps.rs`: one entry per accepted difference, with an issue or journal reference.

### D5: MAP-Elites archive

Cells keyed on behaviour: op family, maximum rank, broadcasting pattern, depth, and memory tier.
One smallest program per cell. Here it only **measures** diversity and seeds regressions; it does
not steer generation. Steering is the evolutionary experiment.

### D6: proving the fuzzer works

A fuzzer that reports nothing proves nothing. Before any campaign counts, it must find, from a
fixed seed and budget:

1. the parity gaps in §1, on `ce35d09`;
2. planted mutants: the three H-15 optimizer miscompiles put back one at a time, a wrong
   broadcast stride, a reduction that ignores view strides, a swapped `matmul` index.

Missed mutants are reported, not tuned away.

## 4. Comparison rule for tier A

Programs return their results from `main`; both executors echo `print`, so stdout is not used.

- Floats compare by bits: `-0.0` differs from `0.0`. Any NaN equals any NaN, since NaN payloads are
  an open owner decision (D5, Phase 1 step 4).
- Success against failure is a divergence. So is a panic, whatever the other side does.
- Failure against failure: **owner decision Q3**.

## 5. Steps, each with its own commit and journal entry

| Step | Delivers | Done when |
|---|---|---|
| 1 | Typed AST, generator, printer, tier A, shrinker, `probe`, known gaps | D6 passes for tier A |
| 2 | Tiers B and C | schedule and view mutants found |
| 3 | Tier D | finds the tensor / scalar rounding unaided |
| 4 | Tier E | a planted VJP sign error is found |
| 5 | Archive, coverage, AddressSanitizer run | coverage reported per crate; `tensor_simd` checked |
| 6 | Campaign and phase report | bugs per CPU-hour and cells filled, the baseline evolution must beat |

Every confirmed bug gets a minimized regression test, and confirmed math bugs become drafts of
Scholium jobs for Adam to file.

Risk: AddressSanitizer on Windows MSVC may not link with this workspace. If so, step 5 says so and
does not claim the check.

## 6. Owner decisions

- **Q1. Branch.** (a) **A new branch and worktree, `claude/dapp-phase2-fuzzer`, from `ce35d09`
  (recommended)**: the Phase 1 branch stays reviewable while its gates are open. (b) Continue on
  the Phase 1 branch.
- **Q2. What to do with bugs found.** (a) **Fix clear parity bugs, one commit each with a regression
  test; bring anything that changes documented semantics or output bits to Adam (recommended)**.
  (b) Only record bugs in Phase 2 and fix them later.
- **Q3. Both executors fail: when is that equal?** (a) **Same error kind, such as shape mismatch,
  index or unsupported op; wording ignored (recommended)**. (b) Any two failures are equal, as
  today. (c) Identical text.
- **Q4. The ten divergent operations in §1.** (a) **Make both executors accept the union
  (recommended)**: integer promotion already works for `*` and `/`, and the five methods already
  work in `cjc-eval`. (b) Reject them in both.
- **Q5. Adam's piece.** The program asks for at least one core piece per phase.
  (a) **`same_outcome`, the §4 comparison rule, about 10 lines (recommended)**: it defines what
  counts as a bug. (b) The shrinker's candidate order.
- **Q6. Tensor / scalar rounding.** (a) **Fix it to true IEEE division once step 3 has found it
  unaided, as its own commit, with any golden that moves listed (recommended)**. (b) Keep the
  reciprocal and document it.
