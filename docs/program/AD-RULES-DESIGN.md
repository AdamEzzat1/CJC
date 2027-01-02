# Phase B, library 3: `ad_rules` (the derivative rules, as functions you can call)

Date: 2027-01-01. Source: Run 2 prompt, Phase B, item 3 (`cjc-ad-rules`): "`cjc_ad::rules` now holds one copy of each derivative rule, cross-checked, with exact second order. Package what exists; don't rewrite it. Exception still open: `pinn.rs` computes u_xx by finite differences." **Not approved yet.** Nothing of it is built, except the two trials in this document.

## 1. In one minute

The rules exist, in one place, and they are well tested. A program in CJC-Lang cannot call most of them. The library gives each rule a name and its evidence. Lean can prove that the formulas are the right derivatives; that was tried for one rule.

The open exception has a good answer. A network can carry its derivatives in x along with its value, using graph operations that exist. In a trial this gave u_xx to 16 digits, where the finite differences give 7.

## 2. What exists

| Piece | State |
|---|---|
| `crates/cjc-ad/src/rules.rs` | 16 rules with one value and one slope each: exp, ln, log2, sin, cos, sqrt, pow, abs, sigmoid, relu, tanh, gelu, silu, elu, selu, clamp |
| Second derivatives | the same code on `Dual` numbers, which carry a derivative along. No step size |
| Accuracy | value, slope and second derivative against 60-digit values on 861 cases: at most 2.4, 1.3 and 3.7 ulp, away from listed edges (`docs/AUTODIFF-SPEC.md`, section 3) |
| Cross-checks | ChainRules, JAX, PyTorch, Scholium. Its records for GELU and SiLU belong to older formulas |
| Proof | none for a rule. Scholium's Lean files prove the chain rule in general |

**What a program can reach today:** the rules run inside a gradient graph. No builtin returns the slope of a function at a point. `symbolic_derivative` is a name that only returns an error. `grad_graph_*` has no single operation for abs, log2, clamp, sigmoid, relu, elu and selu (the last four exist as activations of a layer). Second derivatives reach the language only as `hessian_diag`, a method of a graph object.

## 3. How does the library reach the rules?

| Option | For | Against |
|---|---|---|
| **One builtin `ad_rule(name, order, x)`** | the same Rust code that the gradients use; numbers and tensors | a new primitive |
| Write the formulas again in CJC-Lang | no builtin | a second copy, which the prompt forbids and which was the original fault (journal 0046) |
| Build a small graph for each call | no builtin | costs microseconds per call; seven rules have no operation |

**I recommend the first.** `order` is 0, 1 or 2; `pow` and `clamp` take their numbers as further arguments. One arm in `cjc-ad`, so both executors share it. No existing result changes.

## 4. What the library exports

**For each rule two functions**, for a number or a tensor: `slope_tanh(x)` and `curvature_tanh(x)`, and so on. Trust levels belong to functions. A single `slope(name, x)` would have to carry the weakest level of all rules, and its scope would be a table.

**And one function for networks:** `layer(state, w, b, activation)` takes the graph nodes of u, u_x and u_xx and returns those after the layer (section 6).

**Edges are part of the scope**, as in the specification: slope 0 at the kink of `abs` and `relu`; slope 1 on the closed interval of `clamp`; slope 0 for NaN at `abs`, `relu`, `clamp` and `pow(x, 0)`; sigmoid and silu are 0 below x = -745; the curvature of gelu is NaN at ±1e300.

## 5. What can be proved?

**That the formula is the derivative, for all real x.** The rules do not use the textbook form. Sigmoid's slope is `s / (1 + s)^2` with `s = e^-|x|`, because the textbook form loses its digits. So "is this still the derivative?" is a real question.

**Tried for this design:** Lean 4.36.0 accepts this theorem for sigmoid, for every real x, with no axioms other than Lean's three standard ones. It took 16 seconds, most of it for loading Mathlib.

**That needs Mathlib.** It is installed with Scholium, in the same version as our Lean. But `cjcl pkg verify` starts Lean without it, so `verify` needs a setting for its folder. Who does not have Mathlib sees "not checked here", as with every missing tool today.

**What is not proved: the rounding.** The theorem is about real numbers. How many digits the floats keep remains tested.

| Level | Would mean | Fits? |
|---|---|---|
| **Proven-Model** | a theorem about a model; that the code follows it is tested | yes, if the scope begins with "The formula is proved, its rounding is only tested" |
| Bounded | a proved limit for the error | not without a proved limit for our `exp` and `tanh` first. That belongs to library 4 |
| Tested | as today | says less than we would know |

**I recommend Proven-Model for the slopes and for the curvatures with a formula of their own, and Tested for the rest:** the curvature of gelu, and `layer`. A reader could take "Proven" for "exact". The first sentence of the scope must prevent that. If you think it does not, Tested is the honest choice, with the theorem as an extra.

## 6. The open exception: u_xx in `pinn.rs`

All 12 network trainers in `crates/cjc-ad/src/pinn.rs` get their derivatives in x and t from differences such as `(u(x+e) - 2 u(x) + u(x-e)) / e^2`. So does the example `pinn_heat_1d_pure.cjcl`.

**Measured** (a tanh network with two layers of 16; largest error divided by the largest value):

| | Differences, step 1e-4 (the usual default) | Carried along |
|---|---|---|
| u_xx | 1.5e-7 | 3.2e-16 |
| its slope in one weight, which the training uses | 3.2e-8 | 4.4e-16 |
| graph nodes | 23 | 31 |

The carried version was a program in CJC-Lang, 24 points, the same output in `cjc-eval` and optimized MIR.

**No step size is good for everything.** For u_xxx, which the KdV trainer uses, a step of 1e-4 gives an error of 7e-4 and a step of 1e-3 gives 1e-6. The default there is 1e-4, so that derivative has only 3 digits.

**How it works.** Through a layer, u, u_x and u_xx go through the same weights. At the activation f, the chain rule gives

- f(u)
- f'(u) u_x
- f'(u) u_xx + f''(u) u_x^2

Each is an ordinary graph operation, so the backward pass gives the slopes in the weights without new code.

| Option | For | Against |
|---|---|---|
| **Carry the derivatives through the network** | exact up to rounding; no step size; no new kind of operation for tanh and sin | other activations need f' and f'' as graph operations |
| `hvp` of the graph | exists | gives u_xx, but not its slope in the weights, which training needs |
| Leave the differences | no work | 3 to 7 digits, and a step size to choose |

**I recommend the first, in two parts.** `layer` and the example in CJC-Lang belong to this library. Changing the 12 trainers in Rust changes the result bits of every training run, so that is its own step with its own OK. Ten files under `tests` name trainers; if an existing test must change, I show you first. Better derivatives do not promise better trained networks: that gets measured, not assumed.

## 7. Tests

- **Bits:** every slope and curvature equals what a graph gives for the same rule.
- **Accuracy:** against 60-digit values from mpmath, on the 861 cases and at new random points. The limits stand in the scope.
- **Edges:** kinks, signed zeros, infinities, NaN, as in the specification.
- **`layer`:** u, u_x, u_xx and their slopes in all weights against 50-digit values; and close to differences, as a second way.
- **Planted mistakes** in the builtin, the library and the Lean formulas.

## 8. Steps

Each ends with tests, planted mistakes, a journal entry and your OK.

| Step | Content |
|---|---|
| D1 | The Lean theorems, and `cjcl pkg verify` can use Mathlib. No numeric code changes |
| D2 | The builtin `ad_rule` and `lib/ad_rules` with the slopes and curvatures. The runtime of the packages changes, so their certificates are renewed |
| D3 | `layer`, and the example `pinn_heat_1d_pure.cjcl` without differences |
| D4 | The 12 trainers in Rust, if you want it. Training before and after, accuracy and time |
| D5 | The closing report. Then I stop |

## 9. Decisions for you

| # | Question | Options | Recommended |
|---|---|---|---|
| 1 | How do programs reach the rules? | one builtin; formulas written again; small graphs | **One builtin** |
| 2 | One function per rule, or one for all? | `slope_tanh(x)`; or `slope("tanh", x)` | **One per rule** |
| 3 | Which level for a proved formula with tested rounding? | Proven-Model; or Tested | **Proven-Model, with the limit in the first sentence** |
| 4 | May proofs use Mathlib? | yes, development only; or only core Lean, and then no such theorems | **Yes** |
| 5 | The 12 trainers in Rust? | change them in D4; or leave them and document the error | **Change them, as the last building step** |

## 10. For you to write

The step at the activation, about five lines: from u, u_x, u_xx and the values of f, f' and f'' to the three numbers after it. It is the chain rule, used twice. The usual mistake is to forget the term with f''. The tests compare with 50-digit values. You can also ask for the answer.

## 11. Risks

- **"Proven" can be read as "exact".** That is decision 3.
- **The formulas in Lean are a copy of those in Rust** and can drift apart. A test evaluates both at the same points; a change of the runtime needs a person, as with `blas`.
- **Mathlib is large and changes often.** The version is pinned together with Lean.
- **`1 - y^2` in the tails.** With plain graph operations the slope of tanh becomes 0 where it should be tiny. The absolute error stays tiny too. If that matters, `layer` needs f' as a graph operation of its own.
- **Essex** could use the library for its constant fitting. That waits for your explicit go-ahead and is not part of this.
