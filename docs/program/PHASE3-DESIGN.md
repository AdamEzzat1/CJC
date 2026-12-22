# Phase 3 design: autodiff correctness, through Scholium

- **Date:** 2026-12-20
- **Base:** `master` at `2f38c75` (Phases 1 and 2 merged).
- **Program:** `docs/program/DAPP-PROGRAM-v2.md`, "Phase 3".
- **Status:** approved. **Owner decision (2026-12-20):** "Approve recommended": Q1–Q7 all take answer (a).
- **Branch:** `claude/dapp-phase3-autodiff`, from `master` at `2f38c75`.
- **Progress:** step 1 (job 0003) done, journal 0046; step 2 (job 0001) done, journal 0047; step 3 (job 0002) done, journal 0048, ADR-0050; step 4 done, journal 0049; step 5 design written, journal 0050, `PHASE3-STEP5-AD-AS-TRANSFORM.md` (accepted 2026-12-21: no transform now); step 6 done, journal 0051, `docs/AUTODIFF-SPEC.md`; step 7 done in the scratch clone, journal 0052 (Scholium PR pending). Report: `PHASE3-REPORT.md`.

## 1. Where things stand (the code wins)

| Item | State in `crates/cjc-ad/src/lib.rs` | Scholium |
|---|---|---|
| Job 0001, sigmoid/tanh tails | not done: `backward` still uses `1 - s` and `1 - t*t` (lines 1530, 1550, 2781, 2798). 32 sites name these ops | derivation CAS-checked, `specs/proposed/` |
| Job 0002, exact second order | not done: `hessian`, `hessian_diag` and `double_backward` take central differences, `eps = 1e-5` (line 2158), error 3.5e-11, and the answer depends on `eps` | `second_order_exact:*` fail |
| Job 0003, one copy per rule | not done: two backward passes (`backward` line 1357, `backward_with_seed` line 2678); the GELU constant `0.044715` appears 22 times in `cjc-ad` and 4 in `cjc-runtime` | open, structural |
| Broadcast fix (job 0000) | merged: `994e332` "backward reduces broadcasts" is on `master` | records attempt 1 and 2 |
| Job 0006, `argmax` of empty | half done: the builtin errors (journal 0044); `Tensor::argmax` still returns `usize` | open |
| `cross_entropy` gradient | fixed in journal 0044 (was in job 0001's family) | no case |
| `Dual` numbers | exist (`Dual`, line 35), not used by the backward pass | |

`cjc-ad` is 10,276 lines; `GradOp` has about 40 variants. Teachers available: JAX 0.4.35, PyTorch 2.9.1, mpmath,
Julia 1.10.13 with ForwardDiff and ChainRulesCore (as a dependency, not ChainRules itself). Stan is not installed.

Scholium: `C:/Users/adame/scholium` at `9eebe04`, clean. As in Phases 1 and 2 it is used through a scratch clone; its
repository changes only through a PR Adam approves.

## 2. Order of work

Job 0003 comes first, because 0001 and 0002 both depend on it:

1. **Step 1, job 0003, one rule per op.** A module of scalar rules, `fwd` and `grad` for each op, generic over a small
   `Scalar` trait implemented by `f64` and `Dual`. Every copy (backward, `backward_with_seed`, `reforward`,
   `vmap_forward`, fused MLP paths, runtime kernels) calls it. `backward(loss)` becomes `backward_with_seed(loss, ones)`.
   Bits: wherever two copies disagreed (`ln`, `clamp`'s signed zero, ...), one answer wins; each is listed in the journal.
2. **Step 2, job 0001.** sigmoid' = σ(x)σ(−x), tanh' = 4/(e^x + e^−x)², from the input. With step 1 it is one edit
   instead of 16. Bits move for every sigmoid and tanh gradient; tail gradients become right.
3. **Step 3, job 0002, exact second order.** Forward-over-reverse: run the reverse pass on `Dual` values, giving a
   Hessian-vector product for about the cost of one backward pass; `hessian` is n of them. Reference: JAX
   `jacfwd(jacrev(f))`. The finite-difference versions are removed (or kept under another name, §6 Q4).
4. **Step 4, cross-check every rule** against ChainRules.jl (and JAX for edge cases: 0, ±∞, NaN, signed zeros), and the
   log-density rules of the statistics ops against Stan (§6 Q5). Findings become fixes or Scholium job drafts.
5. **Step 5, design doc:** should CJC move from a runtime tape to AD as a compiler transform (JAX-style)? Pros, cons, cost.
   No implementation.
6. **Step 6, `docs/AUTODIFF-SPEC.md`:** per op, the ChainRules reference, verification tier, Scholium record hash, status.
7. **Step 7, Scholium:** sweep and ledger verify before and after; jobs 0001 to 0003 closed through Deriver →
   Implementer → Checker → gate in the scratch clone, with a Scholium PR for Adam.

Each step is its own commit, journal entry and claims; each change of result bits is named before it lands.

## 3. How each step is checked

- Scholium `sweep`, `check`, `stability --grad`, `ledger verify`, before and after each step.
- The fuzzer's gradient tier (tier E: PyTorch, JAX, 80-digit reference) on the seeds of journal 0041, old against new.
- Step 1: the two backward passes agree bit for bit on the fuzzer's graphs (today 30 signed zeros differ); fused and
  unfused MLP gradients are bit-identical.
- Step 3: `second_order_exact:*` within 1e-13; ⟨u, Hv⟩ = ⟨Hu, v⟩; no step size anywhere; JAX `jacfwd(jacrev)` on random
  graphs.
- The determinism rules hold: no FMA, no reassociation, fixed order of every sum.

## 4. Risks

- Step 1 touches every backward rule. It is the largest change of the program so far, and fused paths are hot: speed is
  measured A/B (skill `cjc-ab-bench`) before and after.
- Making rules generic over `Dual` can slow the `f64` path if the compiler does not specialise. Measured in step 1.
- Second-order rules for ops that are not twice differentiable (`relu`, `abs`, `clamp`, `max`) need a stated convention
  (0 at the kink, as JAX).

## 5. Learning gate

From the program: Adam implements forward-over-reverse for one op himself and passes it through `scholium check`. Proposed:
`sin` or `exp` once step 3's machinery is in place, prepared like `same_outcome` with a `todo!()` and tests.

## 6. Questions for Adam

- **Q1. Branch.** (a) **New branch `claude/dapp-phase3-autodiff` from `master`, in a new worktree (recommended)**: this
  session's folder stays on the merged Phase 2 branch, and no branch is switched. (b) Continue on
  `claude/dapp-phase2-fuzzer`.
- **Q2. Second order.** (a) **Forward-over-reverse with `Dual` (recommended)**: reuses step 1's generic rules, one
  backward pass per Hessian-vector product. (b) Reverse-over-reverse: record the backward pass on the tape; most general,
  most work. (c) Taylor mode: higher orders, an epic of its own.
- **Q3. Order.** (a) **0003 → 0001 → 0002 (recommended)**, as in §2. (b) 0001 first as a quick fix in all 16 places, then
  0003.
- **Q4. The finite-difference Hessian.** (a) **Replace it; `hessian` becomes exact and its results change (recommended)**.
  (b) Keep it as `hessian_fd` beside the exact one.
- **Q5. Stan for the log-density rules.** It is not installed. (a) **Use Stan's published derivative formulas (Stan Math
  docs and source) as a written reference, and mpmath for the numbers; install nothing (recommended)**. (b) Install
  CmdStan (needs a C++ toolchain) in `oracles/`.
- **Q6. ChainRules.jl.** (a) **Add `ChainRules` to the pinned Julia environment in `oracles/julia` (recommended)**, a
  package, not a new toolchain. (b) Read its rules from the source only.
- **Q7. Job 0006.** (a) **Finish it in step 1: `Tensor::argmax` returns `Option<usize>` (recommended)**. (b) Leave it, the
  builtin already errors.

## 7. Step 1 survey (2026-12-20)

Read on the new branch, before any code change. Line numbers are in `crates/cjc-ad/src/lib.rs` at `2f38c75`.

- **Same op set.** `backward` (line 1357) and `backward_with_seed` (line 2678) have arms for the same ops; the seed
  version folds `Input | Parameter` into one arm. The rules themselves are written twice.
- **Three differences outside the rules**, so today `backward(loss)` is not `backward_with_seed(loss, ones)`:
  1. *Parameter gradients.* `parameter()` (line 431) stores `Some(zeros)`. `backward` adds into it, so a gradient of
     `-0.0` becomes `+0.0` (`0 + -0 = +0`). `backward_with_seed` replaces a slot that is all zeros, so `-0.0` stays.
     This is the source of the signed-zero differences between the two passes.
  2. *Which nodes collect.* `backward` collects only at `GradOp::Parameter`; `backward_with_seed` collects at any node
     whose slot is `Some`, which `push_node(op, tensor, Some(..))` can give to any op.
  3. *Reachability.* `backward` first marks the nodes reachable from the loss; `backward_with_seed` walks all `n` nodes
     from the end. The result is the same (unreached nodes have no gradient), but nodes after `loss_idx` are visited.
- **Copies of the formulas outside the two passes.** The GELU constant and the `1 - s` / `1 - t*t` forms appear 31
  times in `lib.rs` and 10 times in `cjc-runtime` (`ml.rs` 4, `tensor.rs` 2, `kernel_bridge.rs` 2, `builtins.rs` 1,
  `hypothesis.rs` 1). The runtime ones are forward kernels and builtins; step 1 checks each one, and only those that
  are derivative rules move to the shared module.
- **Callers.** `backward_with_seed`, `double_backward` and `hessian` are called from `lib.rs` itself and from two test
  files (`tests/fuzzer_findings.rs`, `tests/hessian_broadcast_fix.rs`).

Decision needed inside step 1, proposed here: the merged pass collects parameter gradients like `backward_with_seed`
(the first gradient replaces the zeros, so its sign of zero is kept), because that is what the gradient is. Bits move
only for gradients that are exactly `-0.0`, and the journal lists them.
