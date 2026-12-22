# Phase 3 step 5 evidence (journal 0050)

Built on `e642dd1`. Release, Windows 11, 2026-12-21. Wall clock: the ratios are large next to this machine's noise.

- `tapecost.rs`: Rust, no interpreter. 100 rounds of sin, mul, add, tanh|sigmoid on two scalar parameters: plain
  forward, hand-written adjoint, `Dual` (one pass per parameter), `GradGraph`. Median of 15 batches, three runs:
  forward 6.9-8.2 µs, adjoint 11.4-13.1 µs, Dual 13.0-16.8 µs, tape 925-1,507 µs; tape / adjoint 81-115×. Tape and
  adjoint gradients have the same bits. Built as a bin of the A/B crate (`../phase3_step4/ab_bench.rs`'s `new/`).
- `tape.cjcl`, `transformed.cjcl`: the same function (tanh only) from `.cjcl`, 200 calls each, `cjcl run --time`,
  5 alternating rounds. Microseconds: tape 487174, 360773, 316556, 321086, 239469; adjoint 202308, 163967, 178603,
  126872, 113381. Ratios 1.77-2.53, median 2.20. Outputs 116.20532658672069 and 116.20532658672079.
