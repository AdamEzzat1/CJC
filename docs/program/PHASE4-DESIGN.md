# DAPP Phase 4 design: an e-graph with certified rewrites

- **Status:** questions answered 2026-12-21 (section 5). Steps 1-7 done, report in `PHASE4-REPORT.md` (ADR-0062, journals 0053-0058; Kani not run, Q3; F1 fixed). Step 4 deviation: rewrite specs live in Scholium's `specs/rewrite/`, not `specs/proposed/` (journal 0056).
- **Branch:** `claude/dapp-phase4-egraph`, base `26a1c05` (Phases 1-3 merged).
- **Program:** `docs/program/DAPP-PROGRAM-v2.md`, "Phase 4".
- **Numbers that are free:** journal 0053, claim C-70, ADR-0062 (0061 is held for Phase 3 step 5's open Q2).

## 1. What exists today (survey, 2026-12-21)

| Area | What the code has | Where |
|---|---|---|
| e-graph | none: no hash-consing, union-find or saturation anywhere in `crates/` | `grep` |
| Rewrite rules | two copies of the same hand-written strength reduction, one on tree MIR and one on CFG MIR | `cjc-mir/src/optimize.rs:1384`, `ssa_optimize.rs:652` |
| Float traps | both copies already avoid them: `x + 0` only for Int, `x * 0` only for total Int, no reassociation | the same, and their tests at `ssa_optimize.rs:1137` |
| Constant folding | folds floats with the runtime's own operations, including `det_powf` | `optimize.rs:759` |
| Scholium specs | VJP specs only (`op`, `forward`, `vjp`); `specs/proposed/` has `gelu_stable.json`; `specs/selftest/wrong_vjp.json` is the known-bad spec. There is no spec kind for a rewrite rule | scratch clone of Scholium |
| Lean | core Lean, no Mathlib; theorems over `Lean.Grind.CommSemiring`. No IEEE-754 model | `scholium/lean/ScholiumProofs/` |
| Exhaustiveness | top-level only: enum variants and `bool`; error E0130. Nested patterns, tuples, structs and literals are not analysed. Runs in `cjcl check` and `run_program_type_checked`, not in `cjcl run` | `cjc-types/src/lib.rs:3170` |
| Symbolic shapes | `ShapeDim::Known(n)` and `ShapeDim::Symbolic(name)`, unified at type check | `cjc-types/src/lib.rs:427`, `:946` |
| Toolchains | Lean 4.36 present. Z3: `z3-solver` 5.5.0 installed 2026-12-22 in `oracles/.venv-z3` (owner decision Q2). **Not installed:** cvc5, Kani, OCaml, GHC. Kani does not run on Windows; WSL is not enabled on this machine | `which`, `pip list`, `wsl --status` |

### Two findings from the survey

**F1, the AST interpreter matches unit variants wrongly (bug, since `3b84f0b`).** `cjc-eval` treats a bare name
in a pattern as a binding unless it is `None` (`cjc-eval/src/lib.rs:1453`). The HIR lowering, and so MIR-exec, looks
the name up among all declared variants (`cjc-hir/src/lib.rs:2205`). So with `enum E { P, Q }`:

```
match Q { P => 1, _ => 2 }      // cjcl run: 1 (wrong)   cjcl run --mir-opt: 2
```

The same happens nested: `match X(B) { X(A(n)) => n, Y => 7 }` returns 7 in eval and fails with "non-exhaustive
match" in MIR-exec. This breaks prime directive 7: the two executors disagree. The fix changes eval's output for
every program that hits it. It belongs to step 6 below.

**F2, three float rules are exact except on signaling NaNs.** `x * 1 → x`, `x / 1 → x` and `x - 0 → x` are applied
to floats by both optimizers. Measured on this machine (rustc release): `x * 1.0` turns the signaling NaN
`0x7ff0000000000001` into the quiet `0x7ff8000000000001`; quiet NaN payloads, `-0.0` and infinities are kept. A
`.cjcl` program can build a signaling NaN (`Tensor.from_bytes`), but no builtin found shows NaN bits:
`snap_hash` canonicalises NaN (`cjc-snap/src/encode.rs:72`). So today the difference cannot be seen. **Correction (step 1):** it can: maps compare float keys by bits
(`det_map.rs:334`). See ADR-0062. The e-graph
needs a stated rule for it: question Q1.

## 2. Goal and limits

An e-graph is a set of equivalence classes of expressions. Rewrites only add equalities, so the order in which rules
fire does not matter, and the cheapest equal expression is picked at the end. Phase 4 builds one for MIR's pure
expressions, makes every equality it adds explainable, and lets Scholium's gate decide which rules may be used.

Limits:
- **Exact rules only.** A rule may fire only where it gives the same bits for every input, including `±0`, NaN,
  `±∞` and subnormals (with the NaN rule from Q1). Never reassociate, never contract to FMA.
- **Same bits as today.** Phase 4 adds no rule that changes any program's output; the rule set starts as today's
  strength reduction. New rules come later, one certificate each.
- **Deterministic.** Class ids, iteration order, match order and the extraction tie-break are fixed by structure;
  limits are counts, never time.
- **Zero dependencies** in the shipped crate.

## 3. Steps

### Step 1: semantics first (ADR-0062)

Write the rewrite contract: when a rule is exact (bit equality on every input of its static type; the NaN rule from
Q1), what side conditions it can carry (static kind Int, Float or Bool, "operand is total", "operand is trivial"),
and what never qualifies. Each of the two optimizers' current rules gets a row and a certificate plan. No code.

### Step 2: the e-graph (`crates/cjc-egraph`, new, zero dependencies)

- A `Language` trait: an operator with child ids; equality and ordering derived, so it can key a `BTreeMap`.
- **Hash-consing:** `BTreeMap<ENode, Id>` over canonical nodes; adding an existing node returns its class.
- **Union-find:** path compression; the smaller id becomes the representative, so the result does not depend on
  call order.
- **Rebuild** (egg's deferred congruence closure): after a batch of unions, re-canonicalise the parents of merged
  classes until no two distinct classes hold the same node. **This is the learning gate: you write it.** I prepare the
  function with `todo!()`, its contract and tests.
- **Bounded saturation:** apply rules in table order, collect matches in id order, apply them, rebuild; stop at a
  fixed point, or at an iteration or node limit. Hitting a limit is reported, never silent.
- **Extraction:** bottom-up cheapest node per class, ties broken by node order. Cost counts operations, so the
  result can only be smaller.
- **Explanations (mandatory):** every union records why: a rule name with its substitution, or congruence. `explain(a,
  b)` returns the chain of rewrites from `a` to `b` (egg's proof forest). A test replays every chain and checks each
  step is a real rule instance.

References read, not depended on: egg (Willsey et al., POPL 2021) and Cranelift's aegraphs.

### Step 3: MIR binding and the rule table

- Bind only pure expressions: literals, variables, and `Binary` or `Unary` whose operands have a known static kind.
  Calls, indexing and field access are leaves (never rewritten through), so no side effect can move or vanish.
- One rule table replaces the two hand-written copies' logic as data: pattern, result, side conditions, certificate
  id. Q4 decides whether the old passes are replaced or kept beside it.
- A new pass name `egraph` in `PassPlan`, run only under `--mir-opt` (and only by name, until Q4's choice).
- Gates: every program in the test suite gives the same bits with and without the pass; parity of both executors;
  the Phase 2 differential fuzzer gains an "e-graph on/off" axis.

### Step 4: rule certificates through Scholium

- A new Scholium spec kind `specs/proposed/rewrite_<name>.json`: left side, right side, static type, side
  conditions, certificate.
- **Integer and Boolean rules:** an SMT-LIB query over 64-bit bit-vectors, `(assert (not (= lhs rhs)))`, which must
  be `unsat` (Z3; Q2).
- **Float rules:** an SMT-LIB query in the FloatingPoint theory, checked by Z3; plus, for each rule that is an
  algebraic identity, a Lean theorem over a commutative semiring (Scholium's existing style) that states the real
  identity. The real-number proof is the specification; the Z3 query is the float guarantee. SMT-LIB FP has a single
  NaN, which matches Q1(a); under Q1(b) the query is over bit-vectors instead.
- **Everything else** is restricted to integer or index code, or rejected.
- **Known-bad rule:** `specs/selftest/rewrite_float_add_zero.json` (`x + 0.0 → x` on floats). The gate must reject
  it with the counterexample `x = -0.0`.
- Scholium's gate learns a `rewrite` record kind (per-kind checks, as in Phase 3) through a Scholium PR you approve.
- CJC tests: every float rule is run on `-0.0`, `+0.0`, NaN, `±∞`, a subnormal and the extremes, in both executors.

### Step 5: Kani harnesses

Harnesses for the union-find (the representative is the minimum, `find` is idempotent), hash-consing (no two classes
hold the same canonical node after rebuild), and the MIR rule matcher (a match implies the side conditions). Kani
cannot run here (Q3). Whatever Q3 decides, the same properties also run as property tests on Windows.

### Step 6: type-system teachers

- **Design note** (`docs/program/PHASE4-TYPED-INDICES.md`): Dex-style typed indices (`for i: n.`, index sets as
  types, `n=>Float` tables) compared with `ShapeDim::Symbolic`. What each catches at compile time, what CJC would
  need, cost. No code.
- **Exhaustiveness:** replace the flat check with Maranget's usefulness algorithm ("Warnings for pattern matching",
  JFP 2007), the one OCaml and Rust use: nested variants, tuples, structs, literals with wildcards, `bool`. It also
  reports unreachable arms (warning). Missing cases are reported as example patterns, e.g. `X(B)`.
- **ADT test suite** (`tests/adt/`): nested enums, recursive enums, unit and tuple variants, shadowing a variant name,
  in both executors, with parity and determinism tests. **This fixes F1**: eval learns the declared variant names, so
  its results change for programs that match on a unit variant other than `None`.
- OCaml and GHC are not installed. I use their documented behaviour as the reference, not their compilers; with your
  approval I can install OCaml to compare warnings case by case.

### Step 7: reporting

Journal per step (0053 onward), claims from C-70, `cargo tree` check, Scholium sweep and ledger verify, the Phase 4
report, then stop.

## 4. Questions for the owner

- **Q1, NaN bits.** (a) CJC declares NaN payloads and signaling-ness unobservable: any NaN may become any other NaN,
  as `snap` already treats them. The current rules stay. (b) Rewrites must keep NaN bits too: `x * 1`, `x / 1` and
  `x - 0` stop applying to floats in both optimizers. Recommended: (a), written into ADR-0062 and the determinism
  contract, because no program can see the difference and the SMT-LIB FP theory makes the same assumption.
- **Q2, Z3.** Install `z3-solver` into a Python virtual environment under `oracles/` (dev only), or write the queries
  without checking them. Recommended: install.
- **Q3, Kani.** Kani needs Linux. You enable WSL2 (an admin action on Windows) and I install Kani inside it, or Kani
  is skipped and the same properties run as property tests. Recommended: skip for now.
- **Q4, integration.** (a) The e-graph pass is added beside today's passes and must agree with them. (b) It replaces
  the two strength-reduction copies (one rule table for both optimizers). Recommended: (a) in this phase, (b) once
  it has matched on the suite and the fuzzer.

## 5. Owner decisions (2026-12-21)

- **Q1:** first answered "NaN bits unobservable". Step 1 found that premise wrong (maps compare NaN keys
  by bits, `det_map.rs:334`). Asked again, the owner chose **no signaling NaNs**: decoders quiet them, so the
  current float rules keep every bit. ADR-0062 D2.
- **Q2:** install Z3 (`z3-solver` in a virtual environment under `oracles/`, pinned in `teachers.lock.json`).
- **Q3:** Kani skipped; its properties run as property tests. Recorded as not run.
- **Q4:** the e-graph pass runs beside today's passes and must match them bit for bit; replacing them is later work.
