# 0053: the rewrite contract, and no signaling NaNs

- **Date:** 2026-12-21
- **Phase:** DAPP Phase 4 step 1 (`docs/program/PHASE4-DESIGN.md`)
- **Decision record:** [[ADR-0062 Rewrite Contract and Quiet NaNs]]
- **Claim:** C-70

## Problem, and how it surfaced

Phase 4 adds an e-graph that rewrites MIR. Before writing it, step 1 had to state when a rewrite may fire. The two
optimizers each carry a hand-written copy of strength reduction (`cjc-mir/src/optimize.rs:1384`,
`ssa_optimize.rs:652`), with the rules' limits written only in comments.

Listing them turned up two things.

1. The rules fire only on literal trees. `static_kind` is `Unknown` for every variable, so `x * 1 → x` never fires
   on a variable `x`. Today the rules overlap with constant folding.
2. `x * 1.0`, `x / 1.0` and `x - 0.0` quiet a signaling NaN (`0x7ff0…01` becomes `0x7ff8…01`). The design said no
   program could see that. Checking it showed the opposite: maps compare float keys by bits (`det_map.rs:334`),
   so a map held the signaling NaN and `x * 1.0` as two keys. The first rule to fire on a variable would have
   changed that program's output. The owner had answered the design's question on the wrong premise; asked again,
   the owner chose to remove signaling NaNs from the language.

## Alternatives rejected

- **Declare NaN bits unobservable** (the first answer). False as a description of CJC: maps observe them.
- **Canonicalize NaN map keys.** Changes maps for every NaN, and leaves rewrites exact only "up to NaN".
- **Forbid the three float rules.** Keeps bits but turns off the rules for every float variable, and Z3's
  FloatingPoint theory cannot model payloads, so float certificates would need another tool.

## The change

- `cjc_repro::quiet_nan` sets the quiet bit of a NaN and keeps its sign and payload, as x86-64 and AArch64 do.
- Every decoder a program reaches calls it: `Tensor.from_bytes`, typed storage, `snap_load`/`snap_decode`,
  `tensor_snap`. F16 already canonicalised.
- A source scan fails on any new raw float decode in `cjc-runtime` or `cjc-snap`.
- ADR-0062 states the contract (D1 exact or nothing; D2 no signaling NaNs; D3 side-condition vocabulary; D4 what
  never qualifies; D5 constant folding; D6 certificates by kind) and lists today's 15 rules (R1-R15) with their
  certificate plans. The [[Determinism Contract]] gains rule 11.

**Bits that change:** a signaling NaN decoded from bytes now has its quiet bit set. Nothing else.

## Verification

- `tests/no_signaling_nan.rs`, 5 tests: the map program prints `1` in eval, MIR-exec and optimized MIR-exec;
  `Tensor.from_bytes` for f64 and f32 (other specials unchanged bit for bit); crafted `snap` bytes; `tensor_snap`;
  the source scan.
- `cjc-repro` `nan::tests`, 4 tests, including "`quiet_nan` equals the hardware's `x * 1.0`" on this target.
- Mutation: removing `quiet_nan` from `Tensor::from_bytes` fails 3 of the 5.
- Workspace suite: see "Checks".

## Measurements

None. One `is_nan` per decoded element on paths that already copy bytes; no hot loop decodes.

## Tradeoff

A program that stored a signaling NaN in a file and reads it back gets the quiet NaN. In exchange every float a
program holds behaves the same under `x`, `x * 1`, `x / 1` and `x - 0`, which the e-graph relies on. The formats of
`cjc-abng`, `cjc-cana-compress` and `cjc-locke` still decode raw bits; they read files written from quiet values, and
routing them through `f64_from_bits_quiet` is a follow-up.

## Checks

Workspace suite at the step 1 tree (`cargo test --workspace --no-fail-fast`, debug, 2026-12-21/22): 384 test
binaries, 12,840 passed, 0 failed, 122 ignored. One target failed to build: the `cjc-mir` doctests, with
"unresolved import `cjc_egraph`". The suite ran for hours, and step 3 added `egraph_pass.rs` to the worktree before
it reached those doctests, so it compiled a mix of old and new files. On the current tree,
`cargo test -p cjc-mir --doc` passes (3 ignored, as before). `fixed_tree::tests::golden_hash_same_in_every_build` (0x1f74_89ba_5f5d_518b) passed.

## Interview version

**60 seconds.** Before adding an e-graph optimizer, I wrote down exactly when a rewrite may fire: same bits, same
type, same error, same effects, for every input the rule's side conditions allow. Writing out the rules surfaced a
hole. Multiplying a signaling NaN by 1 quiets it, and CJC's maps compare float keys by bits, so `x * 1 → x` could
change a program's output. Rather than forbid the rule or blur NaN semantics, we made signaling NaNs impossible:
every byte decoder quiets them, a source scan keeps it that way, and arithmetic never creates one. Now the identity
rules are exact bit for bit, and every rule gets a machine-checked certificate.

**Follow-up questions.**

1. *Why not just say NaN payloads are unspecified?* Because the language already exposes them: map keys compare
   bits. Saying "unspecified" would make the spec lie. Removing the only source of signaling NaNs made the stronger
   statement true.
2. *Is `x * 1 → x` exact for quiet NaNs on every platform?* On x86-64 and AArch64 with default settings, yes: IEEE
   754 §6.2.3 has an operation with one NaN input return that NaN. RISC-V returns a default NaN from all arithmetic,
   so payloads differ there even without rewrites; ADR-0062 puts such targets outside the NaN-payload promise.
3. *Why did the rules never fire on variables?* MIR is untyped at this stage; the optimizer only knows the kind of
   literal-built expressions. A rule like `x * 1 → x` on an unknown `x` could erase a type error (`"a" * 1`), so
   it is right that it waits for type information.
