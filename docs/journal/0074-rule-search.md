# 0074: a search for rewrite rules

- **Date:** 2026-12-25
- **Phase:** DAPP Phase 6, step 4 (`docs/program/PHASE6-DESIGN.md`)
- **Claims:** C-96
- **Tests:** `tools/cjc-rules/tests/rules.rs`; `oracles/rule_cert_bad.txt` for the checker
- **Evidence:** `bench_results/phase6_rules/`

## Problem

The `egraph` pass has 15 rules in 21 forms, all written by hand (journal 0055). Did we miss useful ones? The step also had a test of its own: with today's rules hidden, does the search find them again?

## What was built

`tools/cjc-rules`, a development tool. **No CJC crate changed and no rule was added.**

1. **Enumerate.** All terms of up to 5 nodes over Int, Float and Bool: every operator except `**`, two variables of each kind, and the literals 0, 1, 2, 0.0, 1.0, 2.0, `true` and `false`. That is 62,000 terms in under a second.
   A larger term is only built on the cheapest member of a group, so nothing contains `x * 1` once that is known to be `x`.
2. **Group** the terms that give the same result on 1,761 sample inputs.
3. **Drop** what follows from smaller rules, with our own e-graph.
4. **Prove.** `oracles/rule_cert.py` asks Z3 for inputs on which the two sides differ. Each counterexample becomes a sample, and the search runs again until none is refuted.

**The conditions are found, not written.** `x * 0` and `0` have the same value, but only one of them runs `f()` when x is a call. So a term also records which operands it evaluates, in which order.
The search then names the operands that must be free of effects and errors: `x * 0 -> 0 | pure x`, but `false && x -> false` without a condition.

There is no comparison with random search, as for steps 2 and 3: within its limits the search is complete.

## Results

- **The hidden rules are found.** All 21 forms (27, with Int and Float apart) follow from the rules of up to 3 nodes. The pass and the test share their list of names, so a new rule must be added to the test.
- **3 nodes:** 185 rules, 181 proved, none refuted. The other 4 have `%` on floats, which this model leaves open.
- **5 nodes, rules that save work:** 57 refuted in three rounds (52, 3, 2), then none (`rounds.txt`). 1,300 proved and 502 unknown at 3 s per rule; an unknown counts as unproved.
- **They have almost nowhere to apply.** In the repository's 196 programs outside the fuzzer, with 3,326 operators (`uses.txt`):

| rules | places today | at most, if every kind were known |
|---|---|---|
| the pass's 21 forms | 2 | 28 |
| all proved rules that save work | 23 | 66 |
| the 502 unproved | 0 | 0 |

"Today" means that the kinds are visible in the expression itself, since MIR has no static types. Of the 23 places, 21 are `0 - 5` and the like, which constant folding does already.
Some of the 66 cannot really apply: `x != x -> false` is wrong for floats, where it is the usual NaN test.

**Recommendation: add none of them.** Each rule costs a certificate and time in every compilation. What limits the pass is that MIR does not know types, not that rules are missing. That confirms finding E-5 of the design.

## What went wrong on the way

- **My samples were too weak, twice.** 400 inputs let 298 false rules through; and with no Int equal to a Float, `xi == xf -> false` looked true. A false rule also hides true ones, because it merges their groups.
- **`-(-x)` was never built.** Terms one node below the limit were stored without their values. The test with the hidden rules caught it.
- **One of my "wrong" rules is right.** `(-x) / (-1) -> x` holds even for the smallest integer, because both steps wrap. Z3 proved it, and I replaced it in the list.

## Limits

- Terms of at most 5 nodes, 8 literals and two variables of a kind, so no associativity of three operands. `**`, tensors, strings and calls are not covered.
- The Z3 model is written by hand. The tests compare the search's own evaluator with both executors; the model only through the rules both agree on.
- 502 rules are unproved. Longer runs would settle some; none matches a program here.
- The programs are this repository's: many tests and demos, few large applications.

## Checks

35 planted mistakes, 33 caught, 2 harmless (`planted_mistakes.txt`); four of them only after I added checks. A 36th broke a line that turned out to be redundant, so I removed the line and the mistake. 26 wrong rules, all refuted by Z3.
Full suite: 13,043 passed, 0 failed, 125 ignored.

## Interview version

**60 seconds.** "My compiler had 21 hand-written rewrite rules, and I wanted to know what I had missed. So I enumerated all 62,000 small expressions, grouped those that behave the same, and had an SMT solver prove or refute each equality.
With my rules hidden, it found all of them again, including their side conditions, such as that `x * 0` may only become `0` if x has no effects. It also proved about 1,300 others. Then I counted where they would apply in real programs: almost nowhere.
So I added none. The bottleneck is missing type information, and now I have numbers for that."

**How does it find side conditions?** Each term is run with a log of which operands it evaluates and in what order. If the logs of two equal terms differ, the operands responsible must be pure.

**Why both sampling and a solver?** Sampling is fast and can only refute. The solver is slow and can prove. Samples cut millions of pairs to a few thousand, the solver decides those, and each counterexample makes the samples better.

**Was it worth it if you added nothing?** It answers a question I would otherwise keep asking, and it says what to do next: types in MIR, not more rules.
