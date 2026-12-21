# 0047: the gradients of sigmoid and tanh keep their digits in the tails

- **Date:** 2026-12-20
- **Phase / step:** Phase 3, step 2 (Scholium job 0001), `docs/program/PHASE3-DESIGN.md`
- **Claims:** C-63
- **Owner decision (2026-12-20):** "Commit, then step 2"; the design (approved) says the bits of every sigmoid and tanh
  gradient move
- **Commit(s):** the commit that adds this file (on `f0486bf`, branch `claude/dapp-phase3-autodiff`)
- **Status:** done; workspace suite 12,812 passed, 0 failed, 125 ignored (379 binaries)

## What changed

| Slope | Before, from the output `y` | Now, from the input `x` |
|---|---|---|
| sigmoid' | `y (1 - y)` | `s / (1 + s)²`, `s = e^-abs(x)` |
| tanh' | `1 - y²` | `4s / (1 + s)²`, `s = e^-2abs(x)` |

One edit in `crates/cjc-ad/src/rules.rs`: since journal 0046 every site (the `sigmoid` and `tanh_act` ops and the fused
`mlp_layer` and `mlp_layer_matmul` with those activations) calls the same rule. Before job 0003 this was 16 places.

**Why.** Once `y` rounds to 1 (sigmoid at x > 37) or `|y|` to 1 (tanh at |x| > 19), `1 - y` and `1 - y²` are 0. The slope
there is a small normal number: sigmoid'(40) = 4.2e-18, tanh'(20) = 1.7e-17. Before that point the digits go one by one:
sigmoid'(20) had a relative error of 3.6e-8. A saturated unit passed no gradient to its weights, which matters for PINN
residuals and sensitivity studies, less for ordinary training.

**The formulas.** Scholium's derivation (job 0001, `specs/proposed/sigmoid_grad_stable.json` and `tanh_grad_stable.json`,
CAS-checked) gives `1 / ((1 + e^-x)(1 + e^x))` and `4 / (e^x + e^-x)²`, two exponentials each. Both slopes are even, so the
same functions are `s / (1 + s)²` with `s = e^-abs(x)` (and `e^-2abs(x)` for tanh): one exponential, no overflow, since
`s <= 1`, and the same bits at `x` and `-x`. The branch for `abs(x)` tests the primal value; both functions are even and
smooth, so a tangent through it (step 3) has the right derivative, 0 at x = 0.

**Accuracy**, against mpmath at 50 digits on 12,045 inputs (log-spaced from 1e-8 to 800 with both signs, a dense sweep of
[-40, 40], signed zeros, subnormals, overflow edges; `oracles/act_grad.py`):

| Slope | Largest error (ulp) | Inputs over 4 ulp |
|---|---|---|
| sigmoid', new | 3.15 (x = 17.38) | 0 |
| sigmoid', old | 9e15 (0 where the slope is not) | 2,762 |
| tanh', new | 3.07 (x = 1.74) | 0 |
| tanh', old | 9e15 | 5,490 |

**Alternative rejected:** keeping `1 - y²` near 0 and switching to the input form only in the tails. It saves the
exponential where it is cheap to lose digits slowly (`1 - y²` loses `log2(1/(1 - y²))` bits well before y rounds to 1),
and it adds a threshold whose choice would be a second rule.

### Which bits move

Every sigmoid and tanh gradient, in the last bits or more, and everything downstream of one. Forward values do not move.
Training that uses them changes in the last bits.

**Fuzzer** (`cjc-difffuzz grad`, seeds from 940000000, 20,000 seeds, 19,915 graphs): 0 disagreements between CJC's own
paths. Against step 1, 1,468 graphs change gradient value, every one through a sigmoid or tanh; no sign of zero moves.

**80-digit judge** (`oracles/grad.py`) on those 1,468 graphs:

| | Step 1 (`f0486bf`) | Step 2 |
|---|---|---|
| "accuracy lost in a tail" (job 0001) | 570 graphs, in all 7 groups | 46 graphs, group `graph` only |
| "accuracy lost, as in a teacher" | 20 | 1 |
| CJC's largest error over tolerance, `sigmoid` / `tanh` groups | 0.61 / 1.0 | 0.12 / 0.089 |
| PyTorch and JAX, same groups | about 1 | up to 2.6e14 |

PyTorch and JAX compute the slope from the output, as CJC did; the judge's reference takes no derivative formula from
anyone (80-digit differences of the forward definition), so it can rank all three. The judge shows one example of the 46:
`batch_norm` over two values after a `tanh` at x = 1.05 (seed 940001496). Its gradient is a cancellation inside
`batch_norm` and is the same at `ec57142`, `f0486bf` and now, to the last digit. The other 45 are not listed by the
judge; they are not claimed fixed or broken here. Evidence: `bench_results/phase3_step2/`.

## Checks

- `crates/cjc-ad/tests/sigmoid_tanh_tails.rs`, 4 tests: 16 reference points from mpmath within 4 ulp, x from -745 to 700;
  infinities, NaN and evenness; a graph's tail gradient; a saturated fused layer passes a gradient to its weight. All four
  fail on `f0486bf`; the edge test on evenness, because `y (1 - y)` does not give the same bits at `x` and `-x`.
- **Purposeful test change:** in `crates/cjc-ad/tests/one_rule_per_op.rs`, `shared_rules_keep_the_old_bits` no longer
  compares the slopes of sigmoid and tanh with the old formulas (their forward values still are), and
  `dual_tangent_agrees_with_the_pullback` now checks them on all of [-15, 15] instead of [-3, 3].
- Workspace suite, release, the fuzzer crate included: 12,812 passed, 0 failed, 125 ignored (379 binaries). No golden
  value pins a sigmoid or tanh gradient.

## Speed

Interleaved A/B, step 1 (`f0486bf`) against step 2, 9 rounds, thread cycles, release, Windows 11, 2026-12-20
(`bench_results/phase3_step2/ab.txt`). Ratio is new / old; above 1 is slower.

| Case | Ratio | Range |
|---|---|---|
| `tanh_fb`: one `tanh` on 20,000 values, forward and backward | 1.44 | 1.25–1.70 |
| `chain`: 8 elementwise ops (one sigmoid, one tanh) | 1.13 | 0.94–1.43 |
| `layer_tanh`: `mlp_layer` then `matmul` | 1.17 | 0.89–1.51 |
| `mlp_tanh`: `mlp_layer_matmul`, [64,32] to 64 to 16 | 1.10 | 0.97–1.30 |
| `mlp_sigmoid` | 1.09 | 0.99–1.39 |
| `exp_fb` (control, unchanged code) | 0.96 | 0.82–1.31 |
| `small` (control) | 1.05 | 0.64–1.43 |

**Slower, and the cost is the point.** The old slope was a multiply and a subtract from the stored output; the new one
evaluates one exponential per element. The backward of `tanh` alone costs about twice what it did; a layer with a matmul
hides most of it (1.1×). Step 1 had made the same cases 0.82–0.99×, so against `ec57142` they are roughly where they
started. A cheaper form exists only near 0 (`1 - y²` is exact enough while |y| is far from 1), and a switch between the
two is the threshold rejected above.

## Limits

- SiLU and GELU still compute `1 - s` and `1 - tanh²` (their slopes lose digits in the tails, less often: SiLU's slope is
  near 1 where `1 - s` vanishes). Scholium has a CAS-checked proposal for GELU, `specs/proposed/gelu_stable.json`, which
  also rewrites GELU's forward value; that changes the `gelu` builtin's results and is not part of job 0001.
- Scholium's record of job 0001 is updated in step 7.
