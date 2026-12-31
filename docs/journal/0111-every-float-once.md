# 0111: Every float, one step

- **Date:** 2026-12-31
- **Work:** Run 2 ecosystem prompt, Phase B, library 1, step R4
- **Claim:** C-135
- **Code:** none changed. The trial used a copy of the f64 half of `crates/cjc-runtime/src/accumulator.rs`
- **Report:** `docs/program/PHASE-B-REDUCE-REPORT.md`

## Problem

The Lean proof for `sum_exact` is about a model. That the Rust code does the same as the model was checked with 344 cases and by eye. Can a machine check a part of it for all inputs?

## Kani

Kani takes a Rust function and a statement, and hands both to a solver. The solver looks for any input that breaks the statement. If there is none, the statement holds for all of them.

The Lean proof goes from one `add` to the next. So the statement is about one call: **from every state that the Lean proof allows, `add` of any 64 bits does what `add` of the model does.**

- The three right limbs change by the right digits, and all others stay.
- The counters for infinities, NaN and pending values move as in the model.
- The limbs stay inside the bound that the next step needs.
- No integer overflows. Kani adds this check by itself.

Instead of all 68 limbs, the statement looks at one limb whose number the solver may choose. That is the same claim, and much less work.

## Results

- **Proved in 81 seconds**: 451 checks, 0 failed.
- **The proof is not empty.** Four interesting cases are possible under the assumptions: a negative limb with a full `pending`, the largest exponent, a subnormal float, and a full counter.
- **Eight planted mistakes, all refused**, each at the assertion that it breaks. Six belong to the proved statement. Two were tried on the statement about the carrying call, which can be refuted but was not proved, and is not kept.
- **No answer for one kind of call.** After 2^30 values, `add` also carries digits over, through all 68 limbs. At the limit of 25 minutes the solver had neither proved nor refuted it.

Before Kani, the same statement ran as a random test: 200,000 states, and seven planted mistakes were caught. A wrong statement shows up there in a second.

## Setup

Kani does not run on Windows. It runs in Debian 13 under WSL: Kani 0.69.0, CBMC 6.11.0, 2.5 GB. Debian found no server names, so it got the addresses from Windows in its `hosts` file. `wsl --unregister Debian` removes everything.

## Kept, as a CI job

On the same day it was decided to keep it. The statement is `proofs/kani/add.rs`, and `scripts/check_kani.sh` puts it behind a copy of the f64 half of the accumulator. The runtime itself does not change, so all certificates stay valid. The workflow "Kani" runs the script when the accumulator or the statement changes.

The script needs 104 seconds. It also fails if the assumptions rule out one of the four cases, if the heading that ends the f64 half is missing, or with another version of Kani. The first two were tried.

**One planted mistake shows why it is worth having:** `add` ignored one single float, the one nearest to pi. The random test passed. Kani found it in 54 seconds.

## Limits

- **`sum_exact` stays Proven-Model.** `merge`, `finalize` and the carrying call are not covered.
- The statement exists twice, in Rust and in Lean. A person must see that they agree.
- The proof does not run on Windows without WSL, and no trust level depends on it.
- Kani uses its own Rust compiler, a beta of 1.102, and trusts its solver. It does not look at the machine code.

## Interview version

"I had a proof about a model of my code, and wanted to know that the code does the same. A model checker proved it for one step: every possible float, from every allowed state, in 81 seconds. One rare case was too hard for it, and I say so."

**Q: How can it check every float in 81 seconds?**
A: It does not try them one by one. It turns the code into one large logical formula, and a solver shows that no input breaks it.

**Q: How do you know that the proof is not empty?**
A: Wrong assumptions can rule out everything, and then anything is "proved". So I asked the solver to show that the interesting cases are possible, and I planted mistakes to see it refuse them.

**Q: Why is the code still not called proven?**
A: The final rounding, merging and one rare call are not covered. The label is for the whole function, not for the part that worked.
