# 0018: The slope of `x^0` is 0, also at 0

- **Date:** 2026-12-19
- **Phase / step:** Phase 2, decision G4 of journal 0013
- **Claims:** C-42
- **Owner decision (2026-12-19):** "Commit, then G4"
- **Commit(s):** the commit that adds this file (on `9034dd7`, branch `claude/dapp-phase2-fuzzer`)
- **Status:** workspace suite 12,690 passed, 0 failed, 125 ignored (355 binaries; 2 new tests)

## The problem

CJC gives `x^0 = 1` for every `x`, so the slope is 0. The gradient used `n * x^(n-1)`, which is `0 * x^-1`. At 0 that is
`0 * infinity`, so NaN. It was also NaN for `x` below about 5.6e-309, where `1 / x` overflows. One NaN gradient
spreads to every value computed from it.

## What changed

The exponent 0 now has the slope 0, in three places in `crates/cjc-ad/src/lib.rs`: `backward` and
`backward_with_seed` share `pow_slope`, and `Dual::pow` has the same rule.

**Alternative rejected:** testing for `x == 0`. It would miss the tiny values. The function is constant, so the
exponent is what matters.

PyTorch gives 0 as well. JAX gives NaN.

## Which results move

Only exponent 0: NaN becomes 0, and for negative `x` a -0.0 can become +0.0. Other exponents keep their bits. `x^0.5` at 0
still has an infinite slope, which is correct.

## Checks

- Two tests in `crates/cjc-ad/tests/fuzzer_findings.rs`. The one for exponent 0 fails on the old code. The other
  guards exponents 1, 2, 3 and 0.5 at 0 and passes on both.
- The exception for this bug is gone from `oracles/grad.py`.
- PyTorch, JAX and the 80-digit reference, the same 5,970 graphs (seeds from 530,000,000), 116 of them with exponent 0:
  the old rule fails in one (seed 530004671: CJC and JAX give NaN, PyTorch and the reference 0), the new one in none.
  The report files it under "differs at a kink", because the graph also has a `relu`. What remains is known:
  `batch_norm` (G5) and lost digits in tails.
- Against itself: 49,741 graphs (seeds from 540,000,000), no difference apart from the sign of a zero (journal 0017).
- Scholium `sweep`: the same 138 of 141.

Evidence: `bench_results/phase2_g4/`.

## Limits

- Random graphs seldom hit this bug, since both an exponent 0 and an input 0 are needed. The regression test is the
  real protection.
- The exponent is a constant in CJC. There is no gradient with respect to it.
- The speed was not measured: one comparison per element.
