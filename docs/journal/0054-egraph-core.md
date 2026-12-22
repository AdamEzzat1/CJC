# 0054: CJC's own e-graph

- **Date:** 2026-12-21
- **Phase:** DAPP Phase 4 step 2 (`docs/program/PHASE4-DESIGN.md`)
- **Crate:** `crates/cjc-egraph` (new, no dependencies)
- **Claim:** C-71

## Problem

Phase 4 needs equality saturation over MIR: apply rewrite rules without committing to an order, then pick the
cheapest equal expression. CJC had none (no hash-consing, union-find or saturation in `crates/`). The program asks for
CJC's own, with zero dependencies, egg and Cranelift's aegraphs as references only, and an explanation for every
equality.

## Alternatives rejected

- **Depend on `egg`.** Breaks "zero runtime dependencies", and egg uses hash maps, so match order would need
  checking against the determinism rules.
- **Aegraphs (Cranelift's acyclic e-graphs).** They rewrite eagerly in one pass and keep the graph acyclic, which is
  cheaper but loses full saturation and is built around Cranelift's side-effect skeleton. CJC's MIR rewrites in this
  phase are few and pure; the general form is simpler to certify and explain.
- **Explanations reconstructed after the fact.** Recording a reason on every union (egg's proof forest) costs one
  slot per node and makes every explanation exact.

## The change

`cjc-egraph` (`src/egraph.rs`, `src/rewrite.rs`, `src/extract.rs`):

- **Nodes and ids.** `Node<O> { op, children: Vec<Id> }`; `O` must be totally ordered, so nodes key `BTreeMap`s.
- **Hash-consing.** `add` canonicalizes children and returns the existing id of an equal node.
- **Union-find.** Path compression; the smaller id stays the representative, so the result never depends on call
  order (`the_smaller_id_stays_the_representative_whatever_the_order`).
- **Rebuild** (the learning gate; owner chose to study the answer). egg's deferred congruence closure: for each
  merged class, in ascending order, take its parents, drop their stale forms from the hash-cons table,
  canonicalize, union the ones that now match (`Why::Congruence`), put them back deduplicated; loop until no class
  is pending; finally make every class's node list canonical, sorted and unique.
- **Saturation.** Search every rule (in rule order, classes ascending), keep matches whose condition holds, add all
  right-hand sides, then union, then rebuild. Limits are counts (iterations, nodes), never time; the report says
  which stopped it.
- **Extraction.** Bottom-up fixed point; a class takes a strictly better (cost, node) pair, so ties go to the smaller
  node. Shared subterms are emitted once.
- **Explanations.** Each union records `Given`, `Rule(name)` or `Congruence` in a proof forest (re-rooted on union);
  `explain(a, b)` walks both paths to their common ancestor.

## Verification

16 tests in `crates/cjc-egraph/tests/egraph.rs`, all pass; clippy clean.

- **Rebuild against an oracle:** 150 deterministic random cases (up to 6 terms of depth 3, up to 4 unions, rebuild
  sometimes between unions); the partition equals a naive congruence closure over every pair of nodes, and the
  invariants hold (canonical, sorted, unique class nodes; no node in two classes; every node in the hash-cons table,
  in its own class).
- **Saturation:** `(/ (* a 2) 2)` saturates to `a` with egg's four textbook rules, the same with the rules reversed; a
  false condition blocks a rule; a condition sees its match.
- **Limits:** associativity and commutativity on a six-term sum stop at the node limit (reported), and two runs give
  the same report, node count, class count and extraction; an iteration limit is reported.
- **Explanations:** every pair of equal nodes in the saturated example has a chain that replays: each rule step is an
  instance of the named rule, each congruence step joins equal operators whose children have valid explanations.
- **Mutations of rebuild:** one batch only (3 tests fail); class nodes not re-canonicalized (2); hash-cons table not
  updated (3). Skipping the duplicate check against the hash-cons table changes nothing: merged classes concatenate
  their parent lists, so congruent parents always meet in one list. The check is kept as defence, and documented.

## Measurements

None yet. Step 3 binds MIR and is where cost matters; it will be measured there against the existing passes.

## Tradeoff

A proof-forest slot and a stored copy of each node cost memory per node; explanations are exact in return. No time
limit means a large graph could run long; the node limit bounds it instead, deterministically.

## Learning gate

The program asks the owner to write the rebuild step. The function was prepared with `todo!()`, its contract and
the 16 tests; the owner chose to study the answer. To revisit: why only a merged class's parents can break
congruence; why the loop must repeat (a congruence union merges more classes); and why the duplicate check against
the hash-cons table is redundant (the mutation above).

## Interview version

**60 seconds.** I wrote an e-graph for CJC's compiler with no dependencies. An e-graph holds many equal versions of an
expression at once: rewrite rules only add equalities, so the order rules fire in doesn't matter, and at the end you
extract the cheapest version. The heart is rebuild: after merging classes, nodes like `f(a)` and `f(b)` may now be
equal and must be merged too. Following egg, I defer that to one batch and only look at the merged classes' parents.
Everything is deterministic: ordered maps, the smaller id always wins a merge, ties break on node order, and limits
are counts, never time. Every merge records why, so any equality can be explained as a chain of rule applications
and congruences, which a test replays.

**Follow-up questions.**

1. *Why defer congruence instead of restoring it on every union?* Each union can cascade. Doing it once per batch
   lets a saturation round apply all its rewrites and repair once, which is egg's main speed-up; correctness is the
   same because nothing reads the graph between the unions and the rebuild.
2. *How is the result independent of rule order?* Each round searches all rules before applying any, and adding
   nodes never changes existing classes, so the set of equalities after a round is the same whatever the order. A
   test runs the rules forwards and backwards and compares.
3. *What stops it from running forever?* Saturation stops at a fixed point, an iteration limit or a node limit, and
   reports which. Associativity plus commutativity on a six-term sum hits the node limit, and two runs give
   identical results.
