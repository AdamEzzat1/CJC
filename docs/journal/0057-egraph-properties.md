# 0057: the Kani properties, as property tests

- **Date:** 2026-12-22
- **Phase:** DAPP Phase 4, step 5 (`docs/program/PHASE4-DESIGN.md`)
- **Decision:** owner decision Q3: Kani is skipped (it needs Linux; WSL is off), and its properties
  run as property tests. **Kani was not run.**
- **Claim:** C-74

## Problem

The design planned three Kani harnesses:

1. **union-find:** the representative is the smallest id; `find` is idempotent;
2. **hash-consing:** after rebuild, no two classes hold the same canonical node;
3. **the rule matcher:** a match implies the side conditions.

Kani would prove them for all inputs up to a size bound. Without it, they are tested on random inputs,
which finds bugs but proves nothing.

## Alternatives rejected

- **Drop the properties.** Steps 2-4 test the e-graph and the rules, but none states these three
  facts directly. Property 3 in particular was untested: the step 3 gate checks outputs, not that a
  condition answered for the right reason.
- **proptest inside `cjc-mir`.** Property 3 needs the pass's private analyses, and `cjc-mir` has no
  dev-dependencies. A seeded SplitMix64 generator (as in step 2's tests) keeps it deterministic and
  dependency-free. Properties 1-2 use only the public e-graph API, so they use proptest from the
  workspace root, where it already is a dev-dependency (shrinking found the case below).

## The change

- **`tests/egraph_properties.rs`** (proptest, 512 cases each, up to 60 random adds, unions and
  rebuilds over leaves, a unary and two binary operators):
  - the smaller representative survives every union; `find(find(x)) = find(x)`; every class's
    representative is its smallest member;
  - after rebuild: class nodes are canonical, no canonical node is in two classes, the memo maps
    each canonical node into its class, and congruent ids are equal;
  - monotonicity: every equality of a prefix of the actions holds after the whole sequence.
- **`egraph_pass.rs`, module `properties`** (10,000 seeded random MIR trees, depth 4: Int, Float and
  Bool literals including `i64::MIN`, `-0.0`, NaN, infinity and a subnormal; variables; calls;
  all 21 binary and 3 unary operators; a third of operators get an identity literal on one side):
  - before saturation, every class's kind, "cannot fail" and "trivial" equal strength reduction's
    `static_kind`, `is_int_total` and `is_trivial_operand` on its subtree (76,666 subtrees);
  - **the design's property:** every match a rule's condition accepts satisfies strength
    reduction's own predicate for that rule on the subtree `x` came from;
  - after saturation: no class holds nodes of two different known kinds, known kinds and
    totality survive;
  - the whole pass keeps the expression's kind, and never adds, duplicates or reorders a call; it
    drops one only behind `&&`/`||`;
  - a guard: every one of the 21 rule forms is accepted at least once (fewest: `!!x`, 4 times).
- `optimize::is_trivial_operand` became `pub(crate)` so the test can call it.

## Verification

**A wrong property, found and corrected.** The first version asserted `lookup(node) = class id`.
proptest shrank a failure to `a`, `g(a)`, `union(a, g(a))`: the class `a = g(a)` holds `g(0)` under
node id 1, and `lookup` returns 1. That matches the step 2 design: `add` and `lookup` return node ids,
and every API that takes an id calls `find` (`class`, `find`, `union`). So the property was too
strong; it is now `find(lookup(node)) = class`. Nothing in `cjc-egraph` changed. The first coverage
guard was also wrong: it read `Report.rule_unions` as per rule, but it is per iteration, so it
reported 19 rules as never firing. Matches are now counted per rule directly.

**Mutations** (each restored after):

| Mutation | Caught by |
| --- | --- |
| U1 union keeps the larger id | all 3 e-graph properties |
| U2 rebuild repairs one batch only | hash-consing and monotonicity |
| U3 rebuild skips the final canonicalization | hash-consing |
| K1 `!x` is Bool for any `x` | matcher property, kind of `!(-((y*true) << (y-false)))` |
| K2 `/` counts as "cannot fail" | matcher property, `MAX / MIN` |
| K3 a call counts as trivial | matcher property, `f1()` |
| K4 R5 admits any numeric `x` | matcher property: `R5 x*1.0` accepted on `i64::MIN` |

K4 is the case this step exists for: a rule condition that is too weak. I first wrote that the step 3
gate would miss it, then checked: it did. Its targeted programs contain `2 * 1.0`, but `print` shows the
Float `2.0` as `2`, so turning it into the Int 2 changes nothing printed. The step 4 certificates prove
R5 for Float `x` only, and the coupling test checks names, not conditions. Only this property caught
K4. I added a targeted program to the step 3 gate where the kind shows (`(7 * 1.0) / 2` is 3.5 as a
Float, 3 as an Int); with it, the step 3 gate also catches K4, and the same mutation of R3 and R7.

Also: `cjc-mir` library tests 205 pass; `cjc-egraph` 16; step 3 and 4 gates pass (the step 3 gate with
the added program, 13 targeted programs).

## Tradeoff

Random testing instead of bounded proof. The matcher property is checked against strength
reduction's functions, not against the runtime; the step 4 certificates and the step 3 gate connect
those to the runtime.

## Interview version

**60 seconds.** The plan was to prove three properties of my e-graph with Kani, a Rust model checker,
but it doesn't run on Windows, so the owner chose property tests instead and I record Kani as not run.
Two properties are about the data structure: the union-find always keeps the smallest id as the
representative, and after a rebuild no expression form lives in two classes. The third is the one
that matters for correctness: whenever a rule's condition says yes, strength reduction's own
predicate must also say yes for that subterm. Seven deliberate bugs, three in the e-graph and four in
the conditions, are each caught. One property I wrote was wrong, and the shrinker showed why in three
steps.

**Follow-up questions.**

1. *What did the shrinker find?* `a`, `g(a)`, then `union(a, g(a))`. `lookup(g(a))` returned the id
   `g(a)` was added under, not the class's representative. The API is designed to return node ids and
   to `find` on every use, so the property was wrong, not the code. I fixed the property and wrote
   down why.
2. *Why compare against strength reduction rather than the runtime?* The question here is narrower:
   does the e-graph ask the same question the old pass asked? The runtime question is answered by the
   Z3 certificates (step 4) and the differential tests (step 3). Splitting it keeps each test small.
3. *How do you know random trees exercise the rules?* A guard counts accepted matches for every rule
   form and fails if any is zero. The first random generator never put identity literals next to the
   right operators; biasing a third of the operators fixed it.
