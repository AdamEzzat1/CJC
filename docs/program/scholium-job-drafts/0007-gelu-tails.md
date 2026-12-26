# Job 0007 (draft): GELU's value and derivatives lose digits for negative x and overflow for large |x|

- **CJC revision:** journal 0049's working tree (branch `claude/dapp-phase3-autodiff`, on `8a10c56`)
- **Found by:** `oracles/rules.py` (CJC repo), 60-digit closed forms of f, f', f''; also journal 0047
- **Status:** draft for Scholium; CAS-checked math exists (`specs/proposed/gelu_stable.json`); not implemented
- **Update 2026-12-25:** done in CJC with a searched formula (journal 0075, ADR-0067), except the second derivative at ±1e300 and, at x = -20,
  the ulp limits, which the rounding of `k` exceeds. Scholium's stability probes pass. A record in Scholium's ledger needs a pull request there.

## Problem

GELU's tanh form, `0.5 x (1 + tanh(k))`, `k = √(2/π)(x + 0.044715 x³)`, in `crates/cjc-ad/src/rules.rs`:

| x | Quantity | CJC | 60-digit reference | Note |
| --- | --- | --- | --- | --- |
| -2 | value | -0.04540230591222494 | -0.04540230591222498 | 6.2 ulp; JAX the same bits |
| -2 | slope | -0.08609925662361825 | -0.08609925662361838 | 9.2 ulp; JAX 4 ulp |
| -20 | value | -0.0 | -3.38e-261 | `1 + tanh(k)` is 0 |
| -20 | slope | 0.0 | -2.94e-259 | |
| ±20 | second derivative | -2.5664e-257 | -2.5621e-257 | 0.17 % |
| ±1e300 | slope, second derivative | NaN | 1 / -0 (x > 0), 0 (x < 0) | `x³` overflows, `0 · inf` |

`1 + tanh(k)` cancels for negative k. The slope's `1 - tanh²(k)` does too.

## Proposed math

`specs/proposed/gelu_stable.json`: `x · s`, `s = 1 / (1 + e^-2k)`, and the VJP
`ybar (s + 2 x s (1 - s) c (1 + 3·0.044715 x²))` with `1 - s = 1 / (1 + e^2k)`. Since journal 0048 the rule must also
give its own second derivative (`Scalar::lift`, as sigmoid and tanh do), or the forward-over-reverse tangent of the new
slope must be checked against the closed form. Large |x|: k overflows to ±inf through `x³`; the tails need s = 0 or 1
without forming `x · 0 · inf`.

## Done when

- [ ] value, slope and second derivative within 4 / 8 / 32 ulp of the closed forms on `cjc-difffuzz rules`' points,
      `gelu` removed from `KNOWN` in `oracles/rules.py`
- [ ] fused and unfused GELU layers bit-identical (`one_rule_per_op.rs`)
- [ ] the change of bits of every GELU value and gradient named in the journal before it lands
