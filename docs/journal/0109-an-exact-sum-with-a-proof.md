# 0109: An exact sum with a proof

- **Date:** 2026-12-30
- **Work:** Run 2 ecosystem prompt, Phase B, library 1, step R3 (`docs/program/REDUCE-DESIGN.md`)
- **Claim:** C-134
- **Proofs:** `lib/reduce/certs/exact_sum.lean`, `lib/reduce/certs/tree.lean`
- **Tests:** `tests/test_reduce_proof.rs`, table `tests/refs/lean_exact_sum.txt`, printed by Lean

## Problem

Tests showed that `sum_exact` is right for thousands of lists. The promise is about every list. The reason why it holds was only a comment in the Rust code.

## What is proved

About a **model** of the accumulator, for at most 2^100 values:

| Theorem | In words |
|---|---|
| `finalize_eq_spec` | One by one, in blocks or in any tree of merges: the result depends only on the values, by the rule in `spec`. No 64-bit limb ever overflows |
| `order_independent` | The order does not matter |
| `nearest` | No other float is nearer to the exact sum. If two are as near, it is the even one |
| `overflow` | From half a step beyond the largest float on, the result is an infinity |

About a model of `reduce_tree`, for every `f`:

| Theorem | In words |
|---|---|
| `split_largest` | The left part has the largest power of two below the number of values |
| `shape_only_from_number` | The shape of the tree depends only on the number of values |
| `every_value_once_in_order` | Every value is used once, and the order stays |
| `shape_splits` | Both parts are split in the same way |

So both functions are **Proven-Model** now. `mean_exact` and `sum_tree` stay Tested.

## How it works

A float is a whole number times 2^-1074. The accumulator keeps the sum of these whole numbers in 68 parts of 32 bits.

1. The model computes with 64-bit numbers that wrap around, like a release build.
2. After each step, all parts but the last are small: at most 2^30 additions come between two carries.
3. The last part follows from the size of the whole sum. That is where the limit of 2^100 values comes from.
4. So nothing wraps, and the parts stand for the exact sum.
5. The rounding is compared with the two floats around the exact sum.

The axioms are `propext` and `Quot.sound`. Several lemmas of Lean's own library use `Classical.choice`, which our check refuses, so the proof avoids them.

## The link to the code

It is a test, not a proof. Lean runs the model on 344 cases, and Rust gives the same bits: one by one, as a slice, and merged in two orders. Among them are ties at each of the 32 places in a limb, subnormal numbers, overflow, and almost 2^100 values, by doubling. `sum_exact` in the library gives the same results in all three executors.

`scripts/check_lean.ps1` checks that both tables are what Lean prints.

## Checks

- 17 planted mistakes in the models: a proof fails for each.
- 21 planted mistakes in a copy of the Rust accumulator: 20 are caught. The other one counts one addition too few after a merge, and there is room for that. The first table missed three more; it got the cases that they needed.
- `cjcl pkg verify` runs both proofs. Without Lean, the two functions count as Tested.
- Full suite: 13293 passed, 0 failed, 125 ignored.

## Limits

- **The proof is about the model.** If model and code differ in a case that is not in the table, nothing notices it.
- Not in the model: the way from `sum_exact` through the executors and `Tensor.sum`, the conversion of whole numbers, the compiler.
- Any change of the Rust runtime makes the certificates old. `verify --write` renews them only for the same functions; whoever changes the accumulator must compare it with the model again.

## Interview version

"Our exact sum had many tests, but tests only cover the lists you try. So I wrote a model of it in Lean and proved that the result is always the float nearest to the true sum, in any order. The proof is about the model, so I also run the model and the Rust code on the same 344 cases and compare every bit."

**Q: What does the proof not cover?**
A: The link to the Rust code. A machine checked the model, but that the model is the code rests on tests and on reading both.

**Q: What was the hard part?**
A: Not the rounding, as I had expected, but the last of the 68 parts. The others stay small because of the carries. For the last one you need the size of the whole sum.

**Q: How do you know that the comparison is good enough?**
A: I planted mistakes in the Rust code. Three were not found at first, so the table had gaps. I added the missing cases.
