# CJC-Lang autodiff specification

- **Date:** 2026-12-21. **Revision:** `b01737e` (branch `claude/dapp-phase3-autodiff`).
- **Program:** `docs/program/DAPP-PROGRAM-v2.md` Phase 3 item 4; `docs/program/PHASE3-DESIGN.md` step 6; journal 0051.
- **Code:** `crates/cjc-ad/src/lib.rs` (`GradOp`, `GradGraph`), `rules.rs` (one copy of each scalar rule, generic over
  `Scalar`), `value.rs` (`GradValue`, `DualTensor`). Where this file and the code disagree, the code wins.
- **Enforced:** `crates/cjc-ad/tests/spec_covers_every_op.rs` fails if a `GradOp` variant has no row below.

## 1. What the engine computes

- **Reverse mode.** `GradGraph` records `GradOp` nodes in program order. `backward(loss)` is
  `backward_with_seed(loss, ones)`: one walk from the loss down, each node's pullback from `rules.rs`. Fan-in adds in
  node order; `unbroadcast` sums broadcast axes with Kahan (H-11 fixed, journal 0046).
- **Second order.** `hvp`, `gradient_and_hvp`, `hessian`, `hessian_diag`, `double_backward`: forward-over-reverse,
  the same backward walk on `DualTensor`s (ADR-0050). Exact up to rounding; no step size.
- **Forward mode.** `Dual` (scalars), with the same rules through `Scalar`.
- **From `.cjcl`:** 39 `grad_graph_*` builtins (ADR-0016, `crates/cjc-ad/src/dispatch.rs`); first order only. No
  compiler transform (journal 0050).

## 2. Conventions

These hold for every op; §3 notes the exceptions. Evidence: `bench_results/phase3_step4/rules_after.md`.

1. **Kinks take the zero branch.** `abs'(0) = 0`, `relu'(0) = 0`, and second derivatives at kinks are 0, as JAX.
   `clamp`'s slope is 1 on the closed interval `[min, max]` and 0 outside it.
2. **A NaN input gives a zero slope at the ops with branches** (`abs`, `relu`, `clamp`, `pow(x, 0)`): their tests
   (`x > 0`, `x >= min`) are false for NaN. ChainRules and JAX give NaN for some of them.
3. **Strong zeros** (`rules::strong`, journal 0049). A tangent that is exactly 0 contributes exactly 0, even against
   an infinite value: exp″(710) = +inf, (x²)″(+inf) = 2. JAX does the same through symbolic zeros; ChainRules with
   ForwardDiff gives NaN. A NaN that does not come from 0 · inf stays: sqrt″(-1) is NaN.
4. **Domain edges follow IEEE.** ln′(0) = +inf, ln″(0) = -inf, sqrt′(0) = +inf; outside the domain (ln, log2, sqrt of
   a negative number) value and derivatives are NaN. ChainRules throws `DomainError` there.
5. **Signed zeros:** values keep IEEE's sign (elu(-0) = -0). Gradients reaching a leaf keep their sign: `backward`
   starts each accumulator at the first contribution, not at +0 (journal 0046).
6. **Summation.** Every gradient reduction is in a fixed order (no FMA, no reassociation); Kahan accumulators keep
   infinities (C-66).
7. **Teachers that differ by platform.** JAX on CPU flushes subnormals to zero, so at ±5e-324 and ±1e-310 it answers
   for ±0. Those rows are not CJC findings.

## 3. Ops

Tiers: **L** a Lean theorem covers the general rule (Scholium `lean/ScholiumProofs/Vjp.lean`, `Broadcast.lean`,
`Tensor.lean`, `lean-mathlib/ScholiumMathlib/ChainRule.lean`); **C** Scholium's CAS check of the transcribed formula
passes (`tools/cas/vjp_check.py` on `specs/ops/*.json`, 19 of 19 pass, 2026-12-21); **A** Scholium's adjoint
dot-product test and gradcheck pass; **M** largest error against 60-digit closed forms on `cjc-difffuzz rules`' 27
points, ulp of value / slope / second derivative, documented edges left out; **F** the fuzzer's gradient tier (80-digit
reference, JAX, PyTorch; journal 0013) and H·v judge (journal 0048) on random graphs with the op; **H** Herbie input
written (`reports/herbie/*.fpcore`), not run.

ChainRules references are `rrule` methods in ChainRules 1.74.15 (pinned, `oracles/teachers.lock.json`), found by
`methods(rrule, ...)`; paths are under its `src/rulesets/`. "NNlib" means ChainRules has no rule: the op lives in
NNlib or Flux, which are not installed. Scholium records are the ledger `entry_hash` (first 12 hex digits) of the
op's first record in the sweep of `b01737e` (`bench_results/phase3_step6/ledger_b01737e.jsonl`, 141 records, all pass,
`ledger verify` intact); each op has records through `backward` and `backward_with_seed`.

| `GradOp` | ChainRules reference | Tiers | M (y / d / h ulp) | Scholium record | Status |
|---|---|---|---|---|---|
| `Input` | (leaf) | F | | | no gradient |
| `Parameter` | (leaf) | F | | | gradients accumulate here |
| `Add` | `+`, `Base/arraymath.jl:447` | L (`broadcast_adjoint`, `vjp_fanout`) A F | | `1f8a2234ecf3` (12) | verified |
| `Sub` | `-`, `Base/arraymath.jl:431` | L A F | | `c035a6064465` (12) | verified |
| `Mul` | broadcast `*`, `Base/broadcast.jl:186`; scalar `Base/fastmath_able.jl:261` | L (`vjp_diag`) C A M F | 0.49 / 0 / 0 (x·x) | `6abf22f8dec2` (12) | verified |
| `Div` | `/`, `Base/fastmath_able.jl:176` | C A M F | 0.47 / 0.79 / 0.66 (1/x); 0.5 / 0 / 0 (x/2) | `7300c4c54c64` (12) | verified; (1/x)″ open at ±0 and ±inf (§4) |
| `Neg` | `-`, `Base/arraymath.jl:418` | A M F | 0 / 0 / 0 | `97bb7a33a886` (4) | verified |
| `MatMul` | `*`, `Base/arraymath.jl:47` | L (`vjp_adjoint`, `transpose_matmul`) A F | | `4e3817acd40d` (2) | verified; fixed reduction tree (ADR-0059) |
| `Sum` | `sum`, `Base/mapreduce.jl:28` | L (`fsum_*`, `sum_all_eq_sum_of_rows`) A F | | `b8a95d449304` (4) | verified |
| `Mean` | `mean`, `Statistics/statistics.jl:11` | A F | | `d102242ef280` (4) | verified |
| `ScalarMul` | `*`, `Base/arraymath.jl:99` | A M F | 0 / 0 / 0 | `591273412f14` (4) | verified |
| `Exp` | `exp`, `Base/fastmath_able.jl:63` | C A M F | 0.67 / 0.67 / 0.67 | `5005e3f3a40c` (4) | verified |
| `Ln` | `log`, `Base/fastmath_able.jl:67` | C A M F | 0.49 / 0.47 / 0.79 | `91192c8cb6f1` (4) | verified |
| `Log2` | `log2`, `Base/fastmath_able.jl:70` | C A M F | 0.37 / 0.58 / 1.3 | `bee7aae9983f` (4) | verified |
| `Sin` | `sin`, `Base/fastmath_able.jl:12` | C A M F | 0.43 / 0.46 / 0.43 | `7a1fbff617e4` (4) | verified |
| `Cos` | `cos`, `Base/fastmath_able.jl:24` | C A M F | 0.46 / 0.43 / 0.46 | `160491c56b91` (4) | verified |
| `Sqrt` | `sqrt`, `Base/fastmath_able.jl:62` | C A M F | 0.45 / 0.77 / 1.8 | `6b2857bed98a` (4) | verified |
| `Pow` | `^`, `Base/fastmath_able.jl:203` | C A M F | 0.56 / 0.71 / 0.73 (8 exponents) | `77ae3e033cca` (4, n = 2.5) | verified |
| `Abs` | `abs`, `Base/fastmath_able.jl:81` | C A M F | 0 / 0 / 0 | `4ee5bf30cd90` (4) | verified; conventions 1, 2 |
| `Sigmoid` | NNlib (`σ`) | C H A M F | 1.2 / 0.95 / 1.2 | `770bfe8a8005` (4) | verified for x > -745; below, the value underflows to 0 (§4) |
| `Relu` | `max`, `Base/fastmath_able.jl:226` (NNlib `relu`) | A M F | 0 / 0 / 0 | `e5ebea59e8f6` (4) | verified; conventions 1, 2 |
| `TanhAct` | `tanh`, `Base/fastmath_able.jl:42` | C H A M F | 0.39 / 0.95 / 1.2 | `9d17551383a4` (4) | verified |
| `Clamp` | `clamp`, `Base/base.jl:228` | A M F | 0 / 0 / 0 | `82c2b161931f` (4) | verified; conventions 1, 2 |
| `Gelu` | NNlib (`gelu`, tanh form) | C H A M F | 6.2 / 9.2 / inf at x = -2 and the tails | `ffa63dad1c64` (4) | known: Scholium job draft 0007 |
| `Silu` | NNlib (`swish`) | C A M F | 1.2 / **6.7** / 1.1 | `5d5d72d31422` (4) | slope 6.7 ulp at x = 20 (§4); underflow below -745 |
| `Elu` | NNlib (`elu`) | C A M F | 0.39 / 0.43 / 0.43 | `172b2b274fa5` (4) | verified; expm1 since journal 0049 |
| `Selu` | NNlib (`selu`) | C A M F | 1.1 / 1.1 / 1.1 | `4d80d3036dde` (4) | verified; expm1 since journal 0049 |
| `Softmax` | NNlib (`softmax`) | A M F | 0.62 / 0 / 0 | `d3b11dc8540a` (4) | verified |
| `CrossEntropy` | NNlib/Flux (`logitcrossentropy`); Stan `categorical_logit` (same gradient form) | M F | 0.69 / 2.7 / 0.6 | none | verified by M and F only |
| `LayerNorm` | NNlib/Flux | A F | | `cbd5dbe9e76c` (4) | verified; H·v loses digits as the teachers do (journal 0048) |
| `BatchNorm` | NNlib/Flux | F | | none | verified by F only; H·v as `LayerNorm` |
| `Where` | `ifelse`, `Core/core.jl:34` | F | | none | verified by F only |
| `Reshape` | `reshape`, `Base/array.jl:112` | F | | none | verified by F only |
| `TransposeOp` | `transpose`, `LinearAlgebra/structured.jl:191` | L (`transpose_transpose`) A F | | `7c0e5250043a` (2) | verified |
| `CatOp` | `cat`, `Base/array.jl:363` | F | | none | verified by F only |
| `GatherOp` | `getindex`, `Base/indexing.jl:59` | F | | none | verified by F only |
| `Einsum` | none (ChainRules has no einsum; OMEinsum's rule, not installed) | | | none | verified by `tests/test_einsum_grad.rs` only: finite differences of an independent naive einsum, exact closed-form gradients and H·v (ADR-0056 C3); not yet in Scholium or the fuzzer |
| `StructField` | none (ChainRulesCore's no-rule fallback) | F | | none | verified by F only |
| `MapLookup` | none (ChainRulesCore's no-rule fallback) | F | | none | verified by F only |
| `MlpLayer` | composite: `*`, `+`, activation | F | | none | fused and unfused bit-identical (`one_rule_per_op.rs`) |
| `MlpLayerMatMul` | composite: `*`, `+`, activation | F | | none | as `MlpLayer` |

Second order as a whole: Scholium `second_order_exact` (`hessian`, `hessian_diag`, `double_backward`), record
`c8b8ff017388`, relative error 1.29e-16; `crates/cjc-ad/tests/exact_second_order.rs`; H·v judge (journal 0048).

Note on **C**: for `Sigmoid` and `TanhAct`, `specs/ops/` still holds the formula from the output (`s(1 - s)`,
`1 - t²`); the code has used `specs/proposed/sigmoid_grad_stable.json` and `tanh_grad_stable.json` since journal 0047.
All pass the CAS check; moving them is step 7. Ops without a spec (`Add`, `Sub`, `Neg`, `ScalarMul`, `Relu`, `Clamp`,
`Softmax`, the shape ops) are linear, piecewise linear or covered by a Lean theorem.

## 4. Open findings

| Finding | Evidence | Next |
|---|---|---|
| GELU: value 6 ulp and slope 9 ulp at x = -2; 0 or NaN in the tails | `rules_after.md`; journals 0047, 0049 | Scholium job draft 0007 |
| SiLU's slope `σ(1 + x(1 - σ))` loses digits as x grows (6.7 ulp at x = 20): `1 - σ` cancels | `cjc-difffuzz rules`, journal 0051 | `σ(x)(1 + x σ(-x))`, as sigmoid in job 0001; needs an owner decision |
| sigmoid and SiLU underflow just below x = -745 (true value about 1e-321); JAX does the same | journal 0049 | documented here |
| (1/x)″ is +0 at x = ±0 (true limit ±inf, JAX ±inf) and NaN at ±inf (true 0) | `rules_after.md`, conventions table | not yet diagnosed |
| No `CrossEntropy`, `BatchNorm` or shape-op records in Scholium | this table | step 7 |
| ChainRules has no rules for the activations, softmax and the norms (NNlib, Flux not installed) | `oracles/julia/rules.jl` | installing NNlib needs an owner decision |
