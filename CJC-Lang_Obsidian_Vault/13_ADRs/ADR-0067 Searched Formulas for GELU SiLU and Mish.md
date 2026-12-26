---
title: "ADR-0067: Searched Formulas for GELU, SiLU and Mish"
tags: [adr, numerics, ad, determinism]
status: Accepted
date: 2026-12-25
---

# ADR-0067: Searched Formulas for GELU, SiLU and Mish

- **Status:** Accepted (2026-12-25); Adam: "adopt formulas"
- **Crates:** `cjc-runtime` (`src/kernel_bridge.rs`: `kernel::gelu`; `src/tensor.rs`: `mish`), `cjc-ad` (`src/rules.rs`: GELU's value
  and slope, SiLU's slope)
- **Plan:** `docs/program/PHASE6-DESIGN.md` step 2; journals 0071, 0072, `docs/journal/0075-adopting-the-formulas.md`
- **Related:** [[ADR-0050 Exact Second Order by Forward-over-Reverse]], [[ADR-0046 Deterministic Elementary Functions (dmath)]],
  [[Determinism Contract]]
- **Tests:** `crates/cjc-ad/tests/gelu_silu_formulas.rs`, `tests/mish_accuracy.rs`

## Context

- `0.5 x (1 + tanh k)` cancels for negative x: about 9 correct digits at x = -5, `-0.0` below about -7.2.
- GELU's slope cancels there too, and is NaN for |x| above about 1e154, because `x * x` overflows and meets a 0.
- SiLU's slope `s (1 + x (1 - s))` loses digits as x grows, up to 15.6 lost bits on random points.
- `mish` is accurate since journal 0069 but needs `exp`, `ln_1p` and `tanh`.

`tools/cjc-formula` searched for better formulas and found these.

## Options considered

1. **Keep the formulas.** No bits change. Training sees a zero where a small gradient belongs, and a NaN for a huge input.
2. **Formulas written by hand** (Scholium job draft 0007). As accurate, a little dearer, and the slope's was measured slightly less
   accurate than the searched one (1.45 against 1.15 lost bits).
3. **The searched formulas** (chosen).

## Decision

### D1: GELU is `x / (1 + e^-2k)`

There is one copy, `cjc_runtime::kernel::gelu`, which the rule in `cjc-ad` calls. `e^-2k` overflows below about x = -24. The value is
right, but a dual number would be NaN, so the rule gives the slope explicitly (`lift`).

### D2: the slopes of GELU and SiLU work from `e^-|..|`, one branch for each sign of x

Nothing cancels but the slope's own zero, and x is multiplied in one factor at a time, so nothing overflows.

### D3: `mish` uses `tanh(ln u) = (u² - 1) / (u² + 1)`, one branch for each sign of x

One `exp`, no `ln_1p` and no `tanh`.

### D4: a searched formula is code like any other

It lands by a person's decision, with a test against an outside reference, and its origin is in the comment.

## Measured cost

New time / old time, medians of 41 interleaved rounds, release, Windows 11, i7-11390H, 2026-12-25, 4,096 values in [-8, 8):

| Function | New / old | Old / old |
|---|---|---|
| GELU | 0.74 | 1.01 |
| GELU's slope | 0.89 | 1.00 |
| SiLU's slope | 1.01 | 1.00 |
| `mish` | 0.34 | 1.00 |

Single rounds are noisy (`bench_results/phase6_step2/speed.txt`, `phase6_slope/speed.txt`).

## Consequences

- **Result bits change** for GELU, `mish` and the gradients of GELU and SiLU, and for every model that uses them. SiLU's value and all
  other rules keep their bits. `shared_rules_keep_the_old_bits` no longer covers the three.
- In a few regions the new forms are up to 0.11 ulp worse on average (GELU for x in 2 to 5: 0.32 to 0.42). Where the old ones cancelled
  they are better by orders of magnitude.
- In GELU's tail the rounding of `k` remains: at x = -20 the value is about 560 ulp off, still about 12 correct digits.
- **Still open:** GELU's second derivative is NaN at ±1e300; the slopes at ±infinity are NaN; SiLU underflows below x = -745.

## Verification

- 44 points against mpmath at 60 digits, value, slope and second derivative; the identities `gelu(x) - gelu(-x) = x` and
  `slope(x) + slope(-x) = 1` on 6,000 points; the same bits in both crates, in `reforward` and on dual numbers.
- 13 planted mistakes, all caught, the old formulas among them.
- Scholium: the stability probes of GELU's value and slope failed before and pass now, 20 of 20; sweeps at four seeds as before.
- Fuzzer: no disagreement; gradients against PyTorch and JAX: nothing new.
- Full suite: 13,048 passed, 0 failed, 125 ignored.
