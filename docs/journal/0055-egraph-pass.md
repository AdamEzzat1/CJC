# 0055: the egraph pass, R1-R15 by equality saturation

- **Date:** 2026-12-22
- **Phase:** DAPP Phase 4, step 3 (`docs/program/PHASE4-DESIGN.md`)
- **Commit:** `8800bf0` on `claude/dapp-phase4-egraph`
- **Decision:** ADR-0062 (D1 exact or nothing, D3 side conditions, D7 rule table); owner decision Q4
  (the pass runs beside today's passes and must give the same bits)
- **Claim:** C-72

## Problem

CJC has two copies of its algebraic simplifications: tree strength reduction (`optimize.rs`) and the SSA
version (`ssa_optimize.rs`). They had drifted: R9 (`x*2 → x+x`) is in the first only, R3, R5, R7 and
R10-R15 in the second only. Each copy applies its rules in one fixed order, top-down, so whether a
rewrite happens depends on where it sits. Step 2 built an e-graph; step 3 binds it to MIR and runs the
union of both rule sets as one pass.

## Alternatives rejected

- **Replace strength reduction now.** Owner decision Q4: first beside it, with a gate that both give
  the same results. Replacing comes after the certificates (step 4) and a measured cost.
- **Put every MIR expression in the e-graph.** Calls, field reads and indexing have effects or can
  fail. If the e-graph could merge two calls `f()` (hash-consing does exactly that), extraction could
  evaluate one call where the program had two. So only literals, `Binary` and `Unary` become nodes.
- **Analyses stored on e-classes (egg's `Analysis`).** Kind, "cannot fail" and "trivial" are computed
  on demand from a class's nodes. The trees here are a few dozen nodes, so caching buys nothing, and
  the step 2 crate stays generic.

## The change

`crates/cjc-mir/src/egraph_pass.rs`:

- **Operators** `MOp`: `Int(i64)`, `Float(u64)` (the bits, so `-0.0` and `+0.0` are different
  literals), `Bool`, `Bin(u8)`, `Un(u8)`, and `Opaque(n, Var|Other)`. `BinOp` is not `Ord`, so
  operators are stored as their position in a fixed table; a test round-trips every one.
- **Opaque leaves.** Every other subexpression becomes `Opaque(n)` with its own `n` per occurrence, so
  the e-graph never merges, reorders, drops or duplicates it. The pass visits inside them separately,
  in the same places strength reduction does (call arguments, blocks, `if`, lambdas).
- **Side conditions** are properties of an e-class: its static kind (the first member with a known
  kind), "cannot fail" (`is_int_total` over classes) and "trivial" (a literal or a variable read).
  They are sound for a class because every rule is exact (D1): all members of a class have the same
  type, error and effects. The recursions carry a path set, so a class that became cyclic after a
  union (`x = x*1`) does not loop, and `x + x` still sees `x` twice.
- **Rules:** the 21 forms of R1-R15 as patterns with exact literals (`Int(0)`, `Float(1.0 bits)`,
  ...). R11 and R13 have no condition: short circuit means the dropped side is never evaluated.
- **Cost:** node count, with `* / % **` at 2, so `x*2 → x+x` is taken as strength reduction does.
- **Back to MIR.** Extraction gives a DAG. Converting it to a tree duplicates shared nodes, which is
  safe only for pure ones; if a shared node contains an `Other` leaf, the tree is left as it was.
- **Registration:** `"egraph"` in `apply_pass_with_diagnostics`; not in `DEFAULT_PASS_SEQUENCE`. New
  runner `cjc_mir_exec::run_program_with_passes_with_executor(program, seed, passes)`.

## Verification

- `tests/egraph_pass_parity.rs` (3 tests):
  - every `.cjcl` file in `tests/fixtures` and `fuzz/corpus` gives the same output, error or panic
    under the default sequence, the default with `egraph` instead of `strength_reduce`, and the
    default with `egraph` after it; and `egraph` alone gives the same as no passes;
  - 12 targeted programs where the rules fire, with `i64::MIN`/`MAX`, `-0.0` (printed, and through
    `1/x` as a second witness of the sign), NaN, infinities, mixed Int/Float, printing calls inside
    `* 0`, `* 2` and `false && ...`, errors inside dropped operands, strings; plus parity with the AST
    interpreter;
  - a guard that the pass fired: 26 rule unions on the targeted programs.
- 9 unit tests in the module.
- **Mutations** (each restored after):

  | Mutation | Caught by |
  | --- | --- |
  | R1 on Float (`is_numeric`) | targeted program `-0.0 + 0` |
  | R8 without "cannot fail" | `(1 % 0) * 0` and the printing call in `tick(1) * 0` |
  | R3 matching `-0.0` | unit test `sub_minus_zero_float_never_fires` |
  | R9 without "trivial" and without the DAG guard | `tick(2) * 2` prints twice |
  | R9 without "trivial", DAG guard kept | not caught: the guard blocks the duplication (two layers) |

  The first version of the targeted programs could not catch the duplication mutant: its call
  mutated an array, and arrays are values in CJC, so nothing showed. A call that prints fixed it.
- **Differential fuzzer:** a fifth executor `mir-egraph` (only the `egraph` pass, so the rules fire on
  literal trees before constant folding). 10,000 programs, profile mixed, seeds 0..10000: 8,270 ran to
  a value, 18,510 metamorphic rewrites, **0 disagreements** among the five executors, 196 s.
- **Whole corpus:** every tracked `.cjcl` file (184), each in its own process with a 300 s limit, release build.
  A control runs the default pipeline twice first; a program whose output changes between two identical runs
  cannot be compared. Result: **166 same, 0 differ**; 16 set aside as non-deterministic (all call `clock()` or
  print timings; checked by grep); 1 timeout (`bench/bench_transformer_throughput.cjcl`, over 300 s for 7 runs);
  1 parse-error fixture. A first run without the control reported 3 bench programs as different on every
  comparison, including `egraph` alone vs no passes; the same pipeline twice also differed, so it was the clock.

## Measurements

Thread CPU cycles (`QueryThreadCycleTime`) to run one pass over all 904 functions of the parseable corpus, MIR
lowered once, the two passes interleaved and alternating order, 15 rounds, release, Windows 11, 2026-12-22:

| Pass | Median cycles | Rewrites |
| --- | --- | --- |
| `strength_reduce` | 3.97e6 | 4 |
| `egraph` | 7.81e7 | 24 rule unions |
| ratio | **19.3×** (range 16.1-24.2) | |

The e-graph pass is about 19 times slower: roughly 86,000 cycles per function, about 20 ms for the whole corpus.
Most of it is fixed cost per arithmetic tree: a fresh e-graph, and `rules()` rebuilt (21 boxed closures) for every
tree, even `i + 1`. Building the rules once per function, and skipping trees with no literal a rule could match,
are the obvious fixes; neither is done. The pass is not in the default sequence, so no program pays this today.
The rewrite counts are not comparable units (one rewrite vs one class union).

## Tradeoff

One pass holds the rule set that two copies held, and the result no longer depends on traversal order.
The price is building an e-graph per expression tree. The pass is not in the default sequence, so no
program pays it today.

## Interview version

**60 seconds.** CJC's optimizer had two hand-written copies of its algebraic simplifications, and they
had drifted. I replaced them, beside the old code for now, with one pass built on an e-graph: each
arithmetic expression tree goes in, the 21 rules add equalities until nothing new appears, and the
cheapest equal tree comes out. The hard part is effects. Anything that might fail or print stays an
opaque leaf, with its own identity per occurrence, so the e-graph can never merge two calls, drop one
or duplicate one. Side conditions like "x is an Int" are asked of an e-class, which is sound because
every rule is exact, so everything in a class has the same type. A gate runs the test programs, the
fuzz corpus and 10,000 fuzzed programs with and without the pass, and requires identical output.

**Follow-up questions.**

1. *Why can't a call be an ordinary e-graph node?* Hash-consing would merge two syntactically equal
   calls into one node, and extraction could then evaluate it once. For a pure expression that is
   fine; for `f()` that prints, it changes the output. Opaque leaves with an index per occurrence keep
   them distinct.
2. *Why is it safe to check a side condition on a class instead of on the matched node?* Every rule
   is exact: both sides have the same value, type and failure for every input. So all members of a
   class agree on kind and on whether they can fail, and any member's answer is the class's answer.
3. *How do you know the gate isn't passing because nothing happened?* A test counts rule unions on
   the targeted programs (26), and mutants that weaken a rule's condition make the gate fail. One
   weakened rule was not caught, and I showed why: a second guard blocks the same bug.

## Addendum (2026-12-22, step 5)

Step 5's matcher property found a hole in this gate: with R5's condition weakened to "numeric", an Int
`2 * 1.0` became the Int 2, and nothing failed, because `print` shows the Float `2.0` as `2`. A 13th
targeted program now divides after the rewrite (`(7 * 1.0) / 2`: 3.5 as a Float, 3 as an Int), and the
gate catches that mutation of R3, R5 and R7. Journal 0057.

## Addendum (2026-12-22, step 7): the proof chain of a rewrite

The program asks every rewrite to record its proof chain and the journal to cite it. Step 2 recorded the reasons, but
nothing showed a chain for a MIR rewrite. This is one, for `((2 + 3) * 1 - 0) < 7`, which the pass turns into
`(2 + 3) < 7`:

```
Sub(Mul(Add(2, 3), 1), 0) = Mul(Add(2, 3), 1)  [R2 x-0]
Mul(Add(2, 3), 1) = Add(2, 3)                  [R4 x*1]
```

The `<` on top is congruence: its left side is replaced by something equal. `egraph_pass.rs` pins this chain
(`the_cited_explanation`), and `every_rewrite_the_pass_makes_has_a_replayable_proof` replays the proof of every
rewrite on 10,000 seeded random trees: 773 trees change, 811 rule steps, each an instance of the named rule with its
condition true. A tree changes exactly when its proof uses a rule.

**A trap found on the way.** The first version of the test called `explain(root, result)` and got an empty chain.
Ids name nodes, not terms: once `x * 1 = x`, `(x * 1) < 7` and `x < 7` are the same node, so there is nothing to
explain at the top and the rewrite is one level down. A proof of a whole term has to explain each child as well.
Counted the wrong way, only 96 of the 773 changed trees seemed to change. `explain`'s documentation now says so.

**Mutations** of the recorded reason, both caught by both tests: every union blamed on the first rule; rule unions
recorded as congruence. **Limits:** a rule step is checked up to equalities already in the graph (its operands may be
any equal form), and proofs are checked in tests, not printed or stored by a compile.
