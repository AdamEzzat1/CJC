# Phase 3 step 5: should CJC move from a runtime tape to AD as a compiler transform?

- **Date:** 2026-12-21
- **Program:** `docs/program/DAPP-PROGRAM-v2.md`, Phase 3 item 3; `PHASE3-DESIGN.md` step 5. Design only, no code.
- **Journal:** 0050. **Claims:** C-67.
- **Status:** accepted. **Owner decision (2026-12-21):** "Accept and commit": Q1 (a), no transform now; A in a later
  phase, B and C as in §6. Q2 (an ADR) not decided; the decision lives in this doc for now.

## 1. Short answer

**Not now.** CJC has no native backend: MIR is interpreted (`docs/ARCHITECTURE-NOTES.md` §1: "no bytecode VM, ...
no JIT"). Code produced by a transform would run in the same interpreter. Measured from `.cjcl`, that saves about
2× on scalar code and nothing measurable on tensor code, for a change to the parser, both executors, MIR and every
rule. The gap a transform closes for users (they must write `grad_graph_mul(s, q)` instead of `s * q`, and there is no
`grad(f)`) can be closed more cheaply first (§6). A transform becomes worth it when a native backend exists: then the
same graph runs about 100× faster than through the tape (§4).

## 2. What exists (the code wins)

- **The tape is already an IR.** `GradGraph` (`crates/cjc-ad/src/lib.rs`) is a flat arena of `GradOp` nodes (40
  variants) in program order: straight-line SSA, much like a JAX jaxpr. `backward` walks it in reverse; since step 3
  the same walk runs on `DualTensor`s for exact H·v; `vmap_forward` (:1641) and `reforward` (:1528) replay it.
- **From `.cjcl`** there are 39 `grad_graph_*` builtins (`crates/cjc-ad/src/dispatch.rs`) on one thread-local graph
  (ADR-0016). Both executors call the same dispatcher, so they agree by construction (`docs/AD_MIR_COVERAGE_AUDIT.md`).
  The graph is built while the program runs ("define by run"), so `if`, `while` and function calls in user code
  already work: the tape records whichever ops ran.
- **Not reachable from `.cjcl`:** H·v, `hessian`, `gradient_and_hvp` (steps 3 and 4), and forward mode (`Dual`).
  `grad_graph_grad_of`, the finite-difference fallback that ADR-0016 and the audit describe, does not exist in the
  code any more.
- **Plain arithmetic is not differentiable.** `sin(x) * q` on floats is ordinary interpretation; only values built
  with `grad_graph_*` calls are on the tape.
- **MIR** (`crates/cjc-mir`): tree form, with a CFG and SSA built on demand (ADR-0001, ADR-0012); closures are
  lambda-lifted; types are names (`return_type: Option<String>`), `Any` is allowed. `cjc-eval` interprets the AST
  and never sees MIR.

"JAX-style" means two things that are often merged. JAX does **not** transform Python source: it *traces* a function
into a jaxpr, then transforms the jaxpr (`jvp`, transpose for `grad`, batching for `vmap`). CJC already has the jaxpr
(the tape) and one transform on it (`vmap_forward`). What it lacks is the **function-level API** (`grad(f)` returning a
function, composable as `grad(grad(f))`) and staged control flow. A true *source* transform, which differentiates
MIR before it runs, is the Enzyme or Zygote model, not JAX's.

## 3. Options

| | A. Keep the tape, widen it | B. Trace into the tape (JAX's model) | C. MIR source transform (Enzyme's model) |
|---|---|---|---|
| What changes | builtins for `hvp`, `gradient_and_hvp`, `jvp` | `grad(f)` runs `f` once on tracer values, records a `GradGraph`, returns gradients; `s * q` works on tracers | `grad(f)` compiles to a new MIR function `f_adjoint` before the program runs |
| Parser / AST / HIR | none | none (a builtin taking a function) | `grad` as a compile-time form |
| Executors | dispatcher only (shared) | operators must dispatch on a tracer value in both executors; ADR-0016 kept a new `Value` variant out on purpose | `cjc-eval` never sees MIR: it needs its own AST transform, or the two executors stop agreeing (prime directive 7) |
| Rules | existing (`rules.rs`) | existing | every builtin and operator again, as MIR emitters, plus rules for control flow and mutation |
| Control flow | as now (define by run) | as now; retrace per shape | loops need their own stack of saved values: allocation in loops, against `@nogc` |
| Determinism | unchanged | unchanged if traces are cached by shape in a `BTreeMap` | MIR optimizer passes (`loop_unroll`, `fusion_rewrite`) would now see adjoint code; each must keep float order |
| Speed now | as now | as now | about 2× on scalar code, none on tensor code (§4) |
| Size (estimate) | hundreds of lines | a few thousand | ten thousand or more, about `cjc-ad`'s size again |

## 4. What the tape costs (measured)

The function of the A/B bench `small`: 100 rounds of `sin`, `mul`, `add`, then `tanh` or `sigmoid`, on two scalar
parameters. Release, Windows 11, 2026-12-21, wall clock, median of 15 batches (`bench_results/phase3_step5/`).

**Rust, no interpreter** (`tapecost.rs`), three runs:

| Version | per call |
|---|---|
| forward only, plain `f64` | 6.9-8.2 µs |
| hand-written adjoint (what a transform would emit) | 11.4-13.1 µs |
| forward mode, `Dual`, one pass per parameter | 13.0-16.8 µs |
| `GradGraph` (the tape) | 925-1,507 µs |
| **tape / adjoint** | **81-115×** |

The adjoint costs 1.5-1.8 forward passes. The tape and the adjoint give the same gradient bits; `Dual` differs in the
last place (another order of operations). The tape's cost is per node, 2-4 µs (each node is a one-element
`Tensor`, its gradient another), so it vanishes on large tensors: on the 20,000-element `chain` bench, its 10 nodes cost tens of µs of 11 ms.

**From `.cjcl`** (`cjcl run --time`, `tape.cjcl` against `transformed.cjcl`, the same function with `tanh` only and
the adjoint written by hand in `.cjcl`, 200 calls, 5 alternating rounds): the tape is **1.8-2.5× slower** (median 2.2).
Results agree to the last place (116.20532658672069 against ...79: the adjoint sums in another order). The interpreter,
not the tape, dominates: a transform whose output is interpreted gains about 2×.

## 5. Pros and cons of a transform

**For:**
- `grad(f)`, `jvp(f)`, `hessian(f)` as values; composable to any order (today: second order only, from Rust).
- Users write ordinary code; plain `f64` arithmetic becomes differentiable.
- The adjoint is visible and checkable: `cjcl emit --stage mir` would show it, and `@nogc` could verify it.
- With a native backend later, the 81-115× of §4 becomes available, and the optimizer can fuse adjoint code.

**Against:**
- Without a backend the gain is about 2×, on scalar code only.
- Two executors: `cjc-eval` would need its own transform on the AST, and both must stay bit-identical.
- A second copy of every rule, as MIR, undoing step 1's "one copy of each rule" unless the rule table is shared (the
  `Scalar` trait could be implemented by a MIR builder that emits instead of computes).
- Data-dependent loops need a stack of saved values, so allocation inside loops; `@nogc` functions could not be
  differentiated as they are.
- Weak types in MIR (`Any`) make activity analysis (which values need derivatives) conservative.
- Every MIR optimizer pass becomes part of the determinism contract for gradients.

## 6. Recommendation

1. **Now (option A, small):** expose `grad_graph_hvp`, `grad_graph_gradient_and_hvp` and a forward-mode `jvp` as
   builtins, so steps 3 and 4 reach `.cjcl`; correct ADR-0016 and the audit, which still describe
   `grad_graph_grad_of`. A later phase, not Phase 3.
2. **Next, if the ergonomics matter (option B):** `grad(f)` by tracing into the existing tape. This is JAX's design and
   keeps one rule table, one IR and one backward pass. It needs a decision on how operators reach a tracer in both
   executors (a `Value` variant, or `Tensor` handles), which reverses part of ADR-0016 and needs its own ADR.
3. **Only with a native backend (option C):** a MIR transform, driven by the same `rules.rs` table through a `Scalar`
   implementation that emits MIR. Before then it costs as much as `cjc-ad` and buys about 2×.

## 7. Questions for Adam

- **Q1.** Accept the recommendation (no transform now; A in a later phase; B and C as above)? Or (b) plan B now;
  (c) plan C now anyway.
- **Q2.** Record the decision as an ADR (ADR-0061, the next free number: 0051-0055 are reserved, 0056-0060 taken) once you decide, or leave it in this doc?
