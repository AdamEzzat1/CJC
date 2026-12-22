# 0049: every derivative rule against ChainRules, JAX and a 60-digit reference

- **Date:** 2026-12-21
- **Phase / step:** Phase 3, step 4, `docs/program/PHASE3-DESIGN.md`
- **Claims:** C-65, C-66
- **Owner decisions (2026-12-21):** asked four questions after the cross-check; Adam chose the recommended answer to each:
  fix `KahanAccumulatorF64` now; strong zeros for tangents; elu and selu through expm1; document the remaining edges in
  the spec (step 6), GELU's tails as a Scholium job
- **Commit(s):** the commit that adds this file (on `8a10c56`, branch `claude/dapp-phase3-autodiff`)
- **Status:** done; workspace suite 12,829 passed, 0 failed, 125 ignored (383 binaries), after one disclosed test change

## The cross-check

New tools, all deterministic (no random inputs):

- `cjc-difffuzz rules --out FILE` (`fuzz/difffuzz/src/rules.rs`): 861 cases. 19 unary ops, `pow` at 8 exponents and
  `x / b` at 4 denominators, each at 27 points (signed zeros, the smallest subnormals, 1e-8, ±0.5 to ±40, the overflow
  edges of exp at 709/710 and -745/-746, ±1e300, ±inf, NaN); softmax and cross-entropy (two targets) at 8 vectors. For
  each: the value, the first derivative (`backward`) and the second (`gradient_and_hvp`, direction e_0).
- `oracles/julia/rules.jl`: ChainRules 1.74.15 (added to the pinned Julia environment, owner decision Q6(a); nothing
  else in the manifest moved). Its second derivative is ForwardDiff through the rule's pullback, forward-over-reverse
  like CJC. ChainRules has no rule for the activations or softmax (they live in NNlib).
- `oracles/py/rules_jax.py`: JAX 0.4.35, `grad` and `jvp` of `grad`.
- `oracles/rules.py`: a 60-digit mpmath reference from the closed forms of f, f' and f'' wherever the input is finite
  and f smooth; elsewhere (infinities, NaN, kinks, domain edges) only the kinds (NaN, ±inf, ±0, finite) are compared,
  as conventions. Its first version computed σ(1 - σ) and 1 - tanh² in mpmath, which cancel even at 60 digits once
  |x| is a few hundred; it called CJC's correct σ'(709) = 1.2e-308 wrong. The reference uses e^-|x| / (1 + e^-|x|)² and
  1 / cosh² now.

**Stan** (owner decision Q5(a): its published formulas, nothing installed). Cross-entropy is the one log-density rule
with a gradient in `cjc-ad`; Stan's `categorical_logit` and `log_softmax` give ∂/∂z = softmax(z) Σt - t, the same form
CJC uses, and the judge finds CJC within 2.67 ulp of the 60-digit reference for value, gradient and H e_0.

### What it found

Away from the findings below, every op's value, first and second derivative is within 0.5 to 2.7 ulp of the reference
(table in `bench_results/phase3_step4/rules_before.md`). **Correction (journal 0051):** except SiLU's slope, 6.7 ulp
at x = 20 (inside the 8 ulp tolerance, so the judge did not list it): `1 - σ` cancels. Many of JAX's differences are its CPU backend flushing
subnormals to zero: it takes ln(-5e-324) as ln(-0) = -inf.

| Finding | Where | Decision |
|---|---|---|
| `KahanAccumulatorF64` turns an infinity into NaN: [inf, 1] sums to NaN, as do [inf, inf] and a running sum that overflows and comes back | `crates/cjc-repro/src/kahan.rs`, `lib.rs`: the compensation `(t - s) - y` is `inf - inf` | fixed: the compensation is 0 once the sum is not finite |
| NaN where a second derivative is ±inf or finite: exp'' at 710, (x²)'' at inf, (1/x)'' and log2'' at subnormals, pow(3)'' at 1e300 | a zero tangent times an infinite value in the product rule; ChainRules + ForwardDiff do the same, JAX does not (symbolic zeros) | fixed: strong zeros |
| elu and selu off by up to 6.5 million ulp near 0, and +0 instead of a negative number for x in (-1.1e-16, 0) | `e^x - 1` in `rules.rs` | fixed: expm1 |
| sigmoid and SiLU underflow to 0 just below x = -745 (true value about 1e-321) | `1 / (1 + e^-x)` with `e^745 = inf` | spec (step 6); JAX does the same |
| GELU: value 6 ulp and slope 9 ulp at x = -2, tails 0 or NaN at ±20 and ±1e300 | known since journal 0047 | its own Scholium job: draft `docs/program/scholium-job-drafts/0007-gelu-tails.md`, for step 7 |
| abs, relu, clamp and pow(0) give gradient 0 at a NaN input | the kink branches test `v > 0` | spec (step 6) |

### The fixes

**Kahan with infinities.** In all eight Kahan updates of `cjc-repro` (`KahanAccumulatorF64`, `F32`, the `x4` and `x8`
lanes and their tails, `kahan_sum_f64`, `kahan_sum_f32`):
`compensation = if t.is_finite() { (t - sum) - y } else { 0.0 }`. A sum that is ±inf or NaN is final, so there is
nothing to compensate. Bits change only where a sum was NaN and is now ±inf (or stays NaN). `Tensor::sum` and `mean` use
the exact binned accumulator and were never affected. Not changed: 14 hand-written copies of the same update in 9 other
files (`cjc-quantum/src/pure.rs`, `cjc-data/src/lib.rs`, `cjc-runtime/src/linalg.rs`, and others), which share the bug;
a follow-up.

**Strong zeros.** `rules::strong(t, r)`: a tangent `t` that is exactly zero contributes exactly zero, so when `r`, the
contribution computed from it, is NaN, the result is `t`. Every tangent product and quotient goes through it: `Dual`'s
product and quotient rules and its chain rules (exp, ln, sqrt, sin, cos, pow, log2, tanh), `lift`, and `DualTensor`'s
`mul_elem`, `div_elem`, `scalar_mul`, `matmul` and elementwise forward tangents. In `matmul`, an entry that comes out NaN
is recomputed from its products with `strong` and summed through `tree_dot_strided` against ones (multiplying by 1 is
exact), so it keeps ADR-0059's order. Bits change only where a tangent was NaN. H·v stays linear in v: a zero in v
never contributes, even against an infinite Hessian entry. It is not a mask for real NaN: sqrt'' at -1 is still NaN.

**elu and selu.** `Scalar::det_exp_m1` (dmath's `det_exp_m1`; on `Dual` its slope is e^x). Every elu and selu value at
x <= 0 changes bits, and so does everything downstream of one; the slopes on the negative side (e^x) do not.

### Which bits move

- Every elu and selu value at x < 0 (and at -0, which is -0 now), and everything downstream of one. On the fuzzer's
  19,915 graphs: 377 change value, 72 gradient and 50 H·v, every one in a graph with elu or selu
  (`bench_results/phase3_step4/bits_vs_15d911d.txt`).
- Kahan sums and tangents only where they were NaN; no fuzzer graph had one.
- Nothing else: no other value, gradient or H·v of the 19,915 graphs moved.

## Checks

- `crates/cjc-repro/tests/kahan_infinities.rs`, 2 tests: nine inputs whose plain sum is ±inf or NaN, through all six
  accumulators and both one-shot functions; finite sums keep the textbook compensation to the bit. Before the fix,
  [inf, 1] gave NaN.
- `crates/cjc-ad/tests/edge_rules.rs`, 3 tests: elu and selu near 0 against mpmath, signed zeros; the second derivatives
  that were NaN (exp at 710, x² at inf, 1/x, pow and log2 at subnormals) and sqrt'' at -1 still NaN; a matmul with an
  infinite weight and a constant input has H v = 0.
- Rules judge after the fixes: 42 cases off the reference before, 17 after, all known (`KNOWN` in `oracles/rules.py`: GELU's
  tails; sigmoid and SiLU below x = -745); exit 0. The conventions table went from 67 rows to 59.
- Fuzzer: 19,915 graphs, 0 disagreements between CJC's own paths, the "gradient_and_hvp and backward"
  self-check included.
- Scholium's sweep (scratch clone, built against this tree): 141 of 141 pass.
- H·v judge on the first 2,000 graphs: 1,791 graphs, exit 0, no "CJC wrong"; the same known groups as in journal 0048.
- Workspace suite, release: 12,828 passed, 1 failed, 125 ignored (383 binaries). The failure was
  `shared_rules_keep_the_old_bits`, which pinned elu's and selu's old forward bits.
- **Purposeful test change:** in `crates/cjc-ad/tests/one_rule_per_op.rs`, `shared_rules_keep_the_old_bits` no longer
  compares the forward values of elu and selu with `e^x - 1`; their slopes are still compared bit for bit. With it,
  `cjc-ad`'s 163 tests pass, so the suite is 12,829 passed, 0 failed.

## Speed

Interleaved A/B, `8a10c56` against new, 11 rounds (`cjc-ab-bench`, thread cycles, release, Windows 11, 2026-12-21):

| Case | new / old (median) | range |
|---|---|---|
| `kahan`: `KahanAccumulatorF64::add` on 1,000,000 values | 1.05 | 1.03-1.13 |
| `elu_fb`: elu forward and backward, 20,000 values | 1.07 | 0.84-1.17 |
| `hvp_mlp`: one H·v of a tanh MLP layer | 1.03 | 0.89-1.15 |
| `hvp_chain`: one H·v of eight elementwise ops, 20,000 values | 1.09 | 0.89-1.37 |
| `chain` | 0.93 | 0.86-1.07 |
| `mlp_tanh` | 0.94 | 0.75-1.14 |
| `small` | 1.08 | 0.85-1.18 |

The Kahan branch costs about 5% per add, the one range that does not straddle 1. The other ranges straddle 1: no
measurable cost from expm1 or the strong zeros (whose NaN checks scan each tangent product once).

Evidence: `bench_results/phase3_step4/`.
