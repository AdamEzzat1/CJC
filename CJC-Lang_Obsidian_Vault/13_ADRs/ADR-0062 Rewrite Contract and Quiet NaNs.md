---
title: "ADR-0062: Rewrite Contract and Quiet NaNs"
tags: [adr, determinism, numerics, optimizer, mir, egraph]
status: Accepted
date: 2026-12-21
---

# ADR-0062: Rewrite Contract and Quiet NaNs

- **Status:** Accepted (2026-12-21). Owner decision (2026-12-21): "No signaling NaNs", after the first answer
  ("NaN bits unobservable") was found to rest on a wrong premise (Context, F2).
- **Crates:** `cjc-repro` (`src/nan.rs`: `quiet_nan`, `f64_from_bits_quiet`, `QUIET_BIT`), `cjc-runtime`
  (`src/tensor.rs` `Tensor::from_bytes`; `src/tensor_dtype.rs` `as_complex_vec`, `to_f64_vec`, `get_as_f64`,
  `bytes_to_f64_vec`; `src/tensor_snap.rs` decode), `cjc-snap` (`src/decode.rs` `read_f64_le`, `typed_raw_to_f64`).
  The contract governs `cjc-mir` (`src/optimize.rs`, `src/ssa_optimize.rs`) and the e-graph to come.
- **Plan:** `docs/program/DAPP-PROGRAM-v2.md` Phase 4 step 1; design `docs/program/PHASE4-DESIGN.md`; journal
  `docs/journal/0053-rewrite-contract.md`.
- **Related:** [[Determinism Contract]] (rule 11 added), [[Float Reassociation Policy]], [[MIR Optimizer]]. ADR-0061
  is held for Phase 3 step 5's open question.
- **Tests:** `tests/no_signaling_nan.rs` (5), `cjc-repro` `nan::tests` (4).

## Context

Phase 4 builds an e-graph that applies rewrite rules to MIR. Before any rule is added, the project needs a written
answer to "when may a rewrite fire?". Today that answer exists only as comments in two hand-written copies of the
same strength reduction (`optimize.rs:1384`, `ssa_optimize.rs:652`).

The survey for this ADR found:

1. **Both copies already avoid the classic float traps.** `x + 0` fires only for Int, `x * 0` only for an Int that
   cannot fail, and nothing reassociates.
2. **The rules fire only on literal trees.** A rule needs the static kind of its operand
   (`optimize::static_kind`), and that is `Unknown` for every variable, call, field and index. So the rules act on
   expressions such as `(2 + 3) * 1`, which constant folding also handles. Typed MIR would widen them; the contract
   below is written for that day.
3. **F2: signaling NaNs were observable.** `x * 1.0`, `x / 1.0` and `x - 0.0` turn a signaling NaN
   (`0x7ff0000000000001`) into a quiet one (`0x7ff8000000000001`), measured with rustc release on x86-64. The
   design first said no program could see this. That was wrong: `DetMap` compares float keys by bits
   (`det_map.rs:334`), and this program printed `2` in both executors:

   ```
   let x = Tensor.from_bytes(b"\x01\x00\x00\x00\x00\x00\xf0\x7f", [1], "f64").get([0]);
   m = map_set(map_set(map_new(), x, 1), x * 1.0, 2);
   print(len(map_keys(m)));
   ```

   No rewrite fired (rule 2 above), so no output was wrong yet; but the first rule that fires on a variable would
   have changed this program's output.

## Options considered

- **No signaling NaNs (chosen).** Every decoder a program reaches quiets what it reads. Arithmetic never makes a
  signaling NaN, so every NaN a program holds is quiet, and `x * 1 → x` keeps every bit.
- **Canonicalize NaN map keys.** Hash and compare every NaN as one key. Changes the meaning of maps for every NaN, not
  only signaling ones, and leaves `x * 1 → x` exact only "up to NaN".
- **Keep all bits exact, no language change.** `x * 1`, `x / 1` and `x - 0` could not apply to floats that might be
  signaling NaNs, which is every float variable. Float certificates would have to model NaN payloads, which Z3's
  FloatingPoint theory does not.

## Decision

### D1: A rewrite is exact or it does not fire

A rewrite `l → r` may fire at a site only if, for every value its free variables can hold there (given its side
conditions), evaluating `r` gives the same result as `l`: the same type, the same bits (D2), the same error or none,
and the same effects in the same order. "Same bits" covers `±0`, `±∞`, subnormals and NaNs.

### D2: No CJC value is a signaling NaN

Every decoder that turns bytes into an `f64` a program can see calls `cjc_repro::quiet_nan`, which sets the quiet bit
(`0x0008_0000_0000_0000`) and keeps sign and payload, the same as x86-64 and AArch64 hardware. Covered:
`Tensor.from_bytes` (f64 and f32), typed storage (`get_as_f64`, `to_f64_vec` for F32 and BF16, `as_complex_vec`,
`bytes_to_f64_vec`), `snap_load`/`snap_decode` (scalars and typed tensors), and `tensor_snap` decode. F16 already
canonicalised NaN. A source scan (`every_float_decoder_quiets`) fails on any new raw float decode in `cjc-runtime`
or `cjc-snap`.

With D2, IEEE-754 §6.2.3 behaviour (an operation with one quiet NaN input returns that NaN) makes `x * 1`, `x / 1`
and `x - 0` bit-exact for every float a program holds, on targets that propagate NaN payloads (x86-64; AArch64 with
`FPCR.DN = 0`, the default). Targets that return a default NaN (RISC-V; AArch64 with `DN = 1`) change payloads in
plain arithmetic too and are outside CJC's bit-identity promise for NaN payloads.

### D3: Side conditions come from a fixed vocabulary

A rule may require: the static kind of an operand is Int, Float or Bool (`static_kind`); an operand cannot fail
(`is_int_total`); an operand is trivial, when the rule duplicates it (`is_trivial_operand`); a literal's sign (`+0.0`
only). An operand of kind `Unknown` never satisfies a kind condition: `"a" * 1` is an error that `x * 1 → x` would
erase. A rule that drops an operand (`x * 0 → 0`, `false && x → false`) needs that operand total or never evaluated.

### D4: What never qualifies

Reassociation and distribution of float operations; FMA contraction; `x + 0.0 → x` and `x * 0 → 0` on floats;
`x - x → 0`, `x / x → 1` and `x == x → true` on floats; any rule whose side condition is "probably". These are
rejected, not deferred.

### D5: Constant folding is a rewrite whose certificate is "the same function"

Folding is exact when the folder calls the very function the executors call: wrapping `i64` arithmetic, IEEE `+ - * /
%` on `f64`, `cjc_repro::dmath::int_pow` and `det_powf` for `**` (`optimize.rs:715`, `:759`; `cjc-mir-exec`
`binop_int` / `binop_float`; `cjc-eval` likewise). A folder that reimplements an operation needs a certificate like
any other rule.

### D6: Certificates by kind

| Kind | Certificate | Checked by |
|---|---|---|
| Int (wrapping `i64`) | SMT-LIB over 64-bit bit-vectors: `(assert (not (= l r)))` is `unsat` | Z3 (Phase 4 step 4) |
| Bool | the same over `Bool` | Z3 |
| Float | SMT-LIB FloatingPoint `(_ FloatingPoint 11 53)`, value equality; plus the D2 payload clause | Z3, and a CJC test on the target |
| Algebraic identity | a Lean theorem over a commutative (semi)ring, Scholium's style; the real identity is the specification, the Z3 query the float guarantee | Lean, `#print axioms` |
| Effects (dropping or duplicating an operand) | the D3 condition, argued in the rule's spec | review |

The known-bad rule `x + 0.0 → x` on floats must be rejected with the counterexample `x = -0.0`.

### D7: Today's rules

`T` = tree optimizer (`optimize.rs:1384`), `S` = SSA optimizer (`ssa_optimize.rs:652`). Every rule below is exact
under D1-D3; certificates come in step 4.

| # | Rule | Side condition | In | Certificate |
|---|---|---|---|---|
| R1 | `x + 0 → x`, `0 + x → x` (Int `0`) | `x` Int | T, S | BV64 |
| R2 | `x - 0 → x` (Int `0`) | `x` Int or Float | T, S | BV64; FP + D2 |
| R3 | `x - 0.0 → x` (`+0.0` only) | `x` Float | S | FP + D2 |
| R4 | `x * 1 → x`, `1 * x → x` (Int `1`) | `x` Int or Float | T, S | BV64; FP + D2 |
| R5 | `x * 1.0 → x`, `1.0 * x → x` | `x` Float | S | FP + D2 |
| R6 | `x / 1 → x` (Int `1`) | `x` Int or Float | T, S | BV64 (wrapping div); FP + D2 |
| R7 | `x / 1.0 → x` | `x` Float | S | FP + D2 |
| R8 | `x * 0 → 0`, `0 * x → 0` (Int `0`) | `x` Int and total | T, S | BV64 + D3 |
| R9 | `x * 2 → x + x` (Int `2`) | `x` Int or Float, trivial | T | BV64; FP (both exact, same rounding) |
| R10 | `true && x → x`, `x && true → x` | `x` Bool | S | Bool + D3 |
| R11 | `false && x → false` | none (`x` not evaluated) | S | Bool + D3 |
| R12 | `false \|\| x → x`, `x \|\| false → x` | `x` Bool | S | Bool + D3 |
| R13 | `true \|\| x → true` | none (`x` not evaluated) | S | Bool + D3 |
| R14 | `--x → x` | `x` Int or Float | S | BV64 (wrapping neg); FP (sign flip, every bit) |
| R15 | `!!x → x` | `x` Bool | S | Bool |

The two copies differ: R3, R5, R7 and R10-R15 exist only in S, R9 only in T. The e-graph's rule table (step 3) holds
their union.

## Measured cost

`quiet_nan` is one `is_nan` test per decoded element, on paths that already copy bytes. Not measured; no hot loop
decodes bytes.

## Consequences

- **Result bits change for one input class (named before landing):** a signaling NaN read by `Tensor.from_bytes`,
  typed storage, `snap_load` or `tensor_snap` decode now has its quiet bit set. Every other value decodes bit for bit
  (`tensor_from_bytes_quiets_and_keeps_everything_else`). The map program above now prints `1` in all three modes.
- **Not covered by D2:** the binary formats of `cjc-abng`, `cjc-cana-compress` and `cjc-locke` decode with
  `f64::from_bits` and can return a signaling NaN from a hand-crafted file. They read files they wrote from CJC
  values, which are quiet. Open follow-up: route them through `f64_from_bits_quiet`.
- A new decoder in `cjc-runtime` or `cjc-snap` must quiet, or the source scan fails.
- A new rewrite rule needs a D7 row, a D6 certificate, and Scholium's acceptance before it fires (step 4).

## Verification

- `tests/no_signaling_nan.rs`: the map program in eval, MIR-exec and optimized MIR-exec (`1` each); `Tensor.from_bytes`
  for f64 and f32; crafted `snap` bytes; `tensor_snap` round trip; the source scan.
- `cjc-repro` `nan::tests`: non-NaN values unchanged bit for bit; sign and payload kept; quiet NaNs unchanged;
  `quiet_nan` equals the hardware's `x * 1.0` on this target.
- Mutation: removing `quiet_nan` from `Tensor::from_bytes` fails 3 of the 5 integration tests.

## Certificates delivered (Phase 4 step 4, 2026-12-22)

D6 is met for every rule in D7. Scholium job 0008 (`tools/smt/rewrite_cert.py`, `specs/rewrite/r01-r15.json`)
checks 21 rule forms against a Z3 model of the runtime (kinds, wrapping BV64, binary64 round-to-nearest-even
with signed zeros, short circuit, failing operands): 31 records, all `unsat`, z3-solver 5.5.0. Three known-bad
rules are refuted (`x+0.0` at `-0.0`; R8 without "cannot fail"; R5 for an Int `x`). Lean
(`lean/ScholiumProofs/Rewrite.lean`) proves the ring forms over any commutative ring, including `BitVec 64`,
and the Bool forms. NaN payloads remain under D2. CJC keeps the records in
`tests/refs/rewrite_certificates.jsonl`; `tests/rewrite_certificates.rs` fails if `egraph_pass::rules()` and
the records disagree, so a new rule cannot land without its certificate. Journal 0056, claim C-73.

## Integer overflow is an error (2027-01-01)

**Owner decision (2026-12-31):** "Yes, an error": whole-number arithmetic that does not fit in 64 bits stops the program
(E8006) instead of wrapping. What that means here (journal 0117, C-141):

- D3, "total": whole-number `+ - *` and unary `-` can fail, so R8 holds only for a variable that is an Int, a literal, or
  literals whose result fits.
- D5: the folders use `checked_*` and leave an overflow in the program.
- D6: the Int certificates are made with overflow as an error (`oracles/rule_cert.py`, in CI). Scholium's records wrap.
- D7: R14 `--x → x` is for Floats only. R9 stays: `x * 2` and `x + x` overflow for the same x, and the message does
  not name the operator.
- Dead code and loop hoisting treat overflow like division by zero (`int_arith_may_fail`).
