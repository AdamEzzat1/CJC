# CJC-Lang audit, Phase 0 (2026-12-13)

Method: the `jestyr-audit` skill (design-trap catalog, implementation-bug catalog, verification
review, S0-S4 severity rubric, Confirmed / Suspected / Question evidence labels), adapted to
CJC, then the `jestyr-readiness` falsification gate on every Confirmed finding (repro, control,
alternative explanations, anchor re-read, prior art, consequence). De-duplicated against
Scholium jobs 0001-0006 and patches 0001-0003 (`C:\Users\adame\scholium`).

**Adaptation.** Jestyr's richest bug source is "safe source lowered to C with UB". CJC emits no
C and no machine code (`docs/ARCHITECTURE-NOTES.md` §0), so that axis is replaced by its CJC
analogue: **the shared front end vs the two executors.** Executor parity (eval vs MIR) is CJC's
main correctness net, and it is structurally blind to any bug *before* the split (lexer,
parser, AST constants) or *below* it (shared runtime builtins). Both A-01 and A-02 are
exactly that shape.

## Scope

Examined: lexer number literals, constant folding vs runtime (19 edge expressions), integer
overflow/shift/division semantics, float sort and NaN ordering, argmax, string length, the
`dot` builtin, matmul/bmm path selection, accumulators, thermal/threading paths, CI gates for
determinism, dmath/FMA enforcement. Probes in `docs/audit/repros/`, run against
`target/release/cjc.exe` built from `ebe9cf7` (clean tree), both executors.

Not examined (and why): memory-mosaic invariants (blocked on Adam's confirmation of
`docs/MEMORY-MOSAIC.md`); type-checker soundness beyond "is it on the run path"; module
system; regex; snap; quantum and ABNG internals; Scholium's own areas (AD rules, views), which
Scholium already covers and which are cross-referenced instead of re-audited.

## Summary

| Severity | New | Extends a Scholium job | Total |
| --- | --- | --- | --- |
| S0 unsound | 2 (A-01, A-02) | 0 | 2 |
| S1 trap | 2 (A-03, A-04) | 1 (A-05 ↔ job 0005) | 3 |
| S2 unspecified | 7 | 0 | 7 |
| S3 robustness | 1 (suspected) | 0 | 1 |
| S4 ergonomic/perf | 1 | 0 | 1 |

The two things that matter most:

1. **A-01: documented numeric literal forms evaluate to 0.** `3.14f64`, `100i64`, `1e`,
   `99999999999999999999` all silently become `0` in both executors, and `cjcl check` reports
   OK. `docs/SYNTAX.md:134-147` documents the suffixed forms as valid.
2. **A-02: `sort` on an array containing NaN returns unsorted output** that depends on where
   the NaN started.

Neither can be caught by executor parity, which is the project's main correctness net. Both
point to the same gate gap: **no independent oracle sits on front-end values or on shared
builtins.** `oracles/` (Phase 0 step 6b) is the start of that oracle.

## Findings

### A-01 [S0] Suffixed, malformed and out-of-range numeric literals evaluate to 0

*Status 2026-12-31:* fixed (journal 0113).

- **Where:** `crates/cjc-lexer/src/lib.rs:469` (`float_value`: `parse().unwrap_or(0.0)`),
  :451-460 (`int_value`: `from_str_radix(..).unwrap_or(0)` and `parse().unwrap_or(0)`); the
  token text includes the suffix (:1487-1508) and the exponent branch accepts no digits
  (:1474-1484).
- **Confidence:** Confirmed.
- **What happens:** the lexer accepts `2.5f64`, `7i64`, `1e`, `3e+`, and integers above
  `i64::MAX` as well-formed tokens; the value accessors cannot parse that text and fall back
  to 0. The literal is wrong before either executor sees it.
- **Repro** (`docs/audit/repros/a01_literals.cjcl`, both `cjcl run` and
  `cjcl run --mir-opt --no-thermal-aware`):

  | source | prints | expected |
  | --- | --- | --- |
  | `2.5f64` | `0` | `2.5` |
  | `7i64` | `0` | `7` |
  | `1e`, `3e+` | `0`, `0` | lex error |
  | `99999999999999999999` | `0` | lex error (out of range) |
  | `0xFFFFFFFFFFFFFFFF` | `0` | lex error, or a defined wrap |
  | `1.5e3` (control) | `1500` | `1500` |

  `cjcl check` on the same file: "OK — no errors".
- **Alternatives ruled out:** (1) the parser handles suffixes elsewhere: no, the AST already
  holds `FloatLit(0.0)` (`cjc-parser/src/lib.rs:1717-1720` takes `tok.float_value()`);
  (2) a `print` formatting issue: no, `7i32 + 1` prints `1`.
- **Prior art:** none tracked. `tests/test_lexer.rs:57-66` lexes `1f32` and `100i64` but
  checks only the token kind, never the value. The fallback is deliberate at the API level
  (`int_value`'s doc comment, `crates/cjc-lexer/src/lib.rs:450`: "Does not panic; returns `0`
  on invalid input"), but nothing documents that it reaches user programs as a value.
- **Why it matters:** a silent wrong number at the language's most basic level, invisible to
  parity tests, type checking and determinism tests (the wrong value is perfectly
  reproducible).
- **Suggested fix (options):** (a) parse the value in the lexer and emit `E0005`/`E0006` on
  failure, stripping a valid suffix before parsing; (b) keep accessors but return
  `Result` and make the parser report. (a) keeps the "a token is valid iff it has a value"
  invariant in one place. Either way: a conformance test per documented literal form that
  checks the *value*.

### A-02 [S0] `sort` with NaN returns unsorted, input-order-dependent output

*Status 2026-12-20:* fixed in the runtime and in data frames (journals 0031 and 0032) and in charts (journal 0033).
Open in `cjc-abng`.

- **Where:** `crates/cjc-runtime/src/builtins.rs:852`
  (`fa.partial_cmp(&fb).unwrap_or(Ordering::Equal)`).
- **Confidence:** Confirmed (`docs/audit/repros/a02_nan_sort.cjcl`, both executors).
- **What happens:** NaN compares "Equal" to every value, so the comparator is not a strict
  weak order (not transitive), and the sort's postcondition does not hold.
  `sort([3, NaN, 1, 2]) = [3, NaN, 1, 2]`; `sort([NaN, 3, 1, 2]) = [NaN, 1, 2, 3]`;
  `sort([3, 1, NaN, 2]) = [1, 3, NaN, 2]`. Since Rust 1.81 `sort_by` may also panic on a
  non-total comparator.
- **Alternatives ruled out:** (1) NaN constructed differently in each call: same `let n =
  0.0 / 0.0`; (2) executor difference: identical in both.
- **Prior art:** none found in tests; `argsort` and `topk` already use `total_cmp`
  (`tensor.rs:2070`, :1535), which shows the intended pattern.
- **Same pattern elsewhere (not reproduced):** `sort_axis`/`argsort_axis`
  (`tensor.rs:2645-2727`), cjc-data sorts and median/quantile (`agg_kernels.rs:106`, :126),
  `sparse_eigen.rs:93`, :205, vizor stats; about 33 sites (`docs/DETERMINISM-HAZARDS.md` H-5).
- **Suggested fix:** `total_cmp` everywhere (NaN last, −0 before +0), or reject NaN with an
  error. Decide once and document it as a DECIDED semantics item.

### A-03 [S1] `argmax`/`argmin` silently skip NaN

- **Fixed 2026-12-19** (journals 0020 and 0022). The empty tensor is still open.

- **Where:** `crates/cjc-runtime/src/tensor.rs:1370-1395`. **Confidence:** Confirmed
  (`a03_argmax_nan.cjcl`).
- `argmax([3, NaN, 1, 2]) = 0`, `argmax([NaN, NaN]) = 0`, `argmax([1, 5, NaN]) = 1`. NumPy
  and Julia return the NaN's index (NaN propagates). About 20 `fold(NEG_INFINITY, f64::max)`
  reductions drop NaN the same way.
- **Scholium overlap:** job 0006 covers the *empty* tensor (returns 0, a non-existent index).
  This is the NaN half of the same API decision; fix both together (`Option`/`Result`, and a
  NaN policy).

### A-04 [S1] `len` on strings counts UTF-8 bytes

- **Where:** `crates/cjc-runtime/src/builtins.rs:815` (`s.len()`). **Confidence:** Confirmed
  (oracle case `str-len-unicode`).
- `len("é") = 2`, `len("👍") = 4`, `len("日本") = 6`. R (stringr), Julia and NumPy count code
  points (1, 1, 2). Undocumented either way (`docs/SYNTAX.md` is silent). Users coming from
  any teacher language get a different answer with no warning.
- **Fix options:** document bytes and add `str_chars`/`str_graphemes`; or switch to code
  points. A spec decision (S1 because silent; would be S2 if documented).

### A-05 [S1][determinism] Matmul summation scheme depends on size and build feature

- **Extends Scholium job 0005.** Job 0005 established batch non-invariance at the 64
  threshold. New facts from this audit (`docs/DETERMINISM-HAZARDS.md` H-1):
  - there are **four** paths, not two (`tensor.rs:920-958`, :1013-1058), switching at 64, 256
    and 512;
  - in 256-511 the default build (Kahan) and a `--no-default-features` build (tiled, naive)
    give different bits: the result depends on a Cargo feature;
  - `bmm` has no ≥ 256 branch, so `bmm` and `matmul` on the same matrix disagree;
  - the code comment (`tensor.rs:956`) and job 0005's text say the small path is "binned";
    it is Kahan.
- **Confidence:** Confirmed for the 64 threshold (Scholium tensor-sweep on `ebe9cf7`); the
  feature and bmm divergences are traced in code, not reproduced (Suspected).

**Status 2026-12-15: fixed on the branch** (journal 0002, committed `e047d64`, branch `claude/dapp-phase1-determinism`):
one reduction structure for `matmul`, `bmm` and the fused kernels (ADR-0059). Scholium's 2
batch-invariance checks pass; `tests/test_phase1_matmul_tree.rs` covers the feature, thread,
thermal and bmm cases. The stale "binned" comment went with the deleted code.

### A-06 [S2][determinism] Accumulator choice depends on dispatch context

`dispatch_sum_f64`/`dispatch_dot_f64` (`crates/cjc-runtime/src/dispatch.rs:121-159`): Kahan in
serial mode, Binned in parallel/nogc/strict/linalg mode, feeding `kernel_bridge` matmul,
linear, layer-norm and conv. **Suspected** (traced, not reproduced from `.cjcl`).

### A-07 [S2] Two summation schemes for user-visible statistics

`Tensor::sum`/`mean` are exact (binned); the interpreters' `var`/`std` tensor methods use
naive `.sum()` (`cjc-eval/src/lib.rs:3199-3208`, `cjc-mir-exec/src/lib.rs:4060-4071`), as do
`cjc-data` mean/var (`tidy_dispatch.rs:1230-1243`). **Confirmed** by code trace. Consequence:
`var` is not order-invariant while `mean` is; refactors will change `var`'s bits.

### A-08 [S2] Integer shift and `MIN / -1` semantics are accidental

`1 << 64 = 1`, `1 << 65 = 2` (count masked mod 64), `i64::MIN / -1 = i64::MIN`,
`i64::MIN % -1 = 0`, `i64::MAX + 1` wraps. Consistent in eval, MIR and the constant folder
(`optimize.rs:664`), and not build-profile dependent (explicit `wrapping_*`). **Question:** is
any of this decided? No doc says so. Jestyr's catalog flags exactly these as accidental
semantics to pin down.

### A-09 [S2] The type checker is not on the default run path

`cjcl run` goes lex → parse → `verify_nogc` → execute (`crates/cjc-cli/src/lib.rs:1002-1108`);
`TypeChecker` runs only in `check`, `ci`, `doctor` and `run_program_type_checked`.
**Confirmed.** Consequence: annotations are advisory on the run path. Not a bug by itself,
but it should be a DECIDED item, and `cjcl check` passing A-01 shows that even the check
path does not look at literal values.

### A-10 [S2][determinism] Thermal invisibility is true but unenforced

Matmul band size depends on the live thread count (`tensor.rs:1021-1022`), and the thread count
depends on the wall-clock throttle (`runtime_policy.rs:369-481`). Bits are unaffected only
because each entry is computed in one band in a fixed order. CANA's thermal planner can toggle
`loop_unroll` (`thermal_cost_model.rs:58`), and the CLI comment saying it cannot
(`cjc-cli/src/lib.rs:1087-1092`) is stale. No test varies threads, thermal mode or throttling
and compares bits. **Confirmed** (code). Phase 1 step 3.

### A-11 [S2][determinism] dmath-only and no-FMA are conventions, not gates

All shipped math goes through dmath and no FMA exists (`docs/DETERMINISM-HAZARDS.md`
H-6/H-7), but there is no `clippy.toml` `disallowed_methods`, and CI clippy is warnings-only
(`.github/workflows/ci.yml:31-32`). The ABNG cross-OS canary break (fixed `72e93b1`) is the
precedent: it came from test code using platform `sin`/`exp`. **Confirmed** (absence of a gate).

### A-12 [S2][determinism] The cronos-gan cross-OS byte-identity claim is not enforced

`.github/workflows/cjc-cronos-gan-determinism.yml:93-145` says identity holds "when all three
matrix runs upload the same artifact value", but no step uploads or compares across jobs; each
OS compares two runs on itself. **Confirmed** (workflow read). Readiness: CLAIMED, not ENFORCED.

### A-13 [S2] `DefaultHasher` fingerprints are not stable across Rust releases

`cjc-data/src/detcoll/det_open.rs:96` (slot order, exposed by `iter()` :228),
`dharht.rs:501`, `dharht_memory.rs:914`. SipHash keys are fixed, but `DefaultHasher`'s
algorithm is explicitly unspecified across releases. **Suspected** impact (depends on whether
any fingerprint is persisted or compared to a golden value).

### A-14 [S3] Three `partial_cmp(..).unwrap()` sites panic on NaN

`cjc-quantum/src/pure.rs:215` (SVD singular values), `cjc-vizor/src/layout.rs:571`,
`render.rs:2126`. **Suspected** (not reproduced; needs a NaN reaching those paths).

### A-15 [S4] `dot` copies its inputs and rounds products before the exact sum

`crates/cjc-runtime/src/builtins.rs:1194-1197`: two `to_vec()` copies plus a collected
`Vec` of products (6 allocations, 3n doubles per call, measured in `bench/baseline`), then
`binned_sum_f64`. The result is "exact sum of rounded products", not a correctly rounded dot
product (the oracle's ill-conditioned case passes only because its products are exact).
Both a memory item (program goal 4) and an accuracy-claim wording item.

**Status 2026-12-14: partly fixed** (journal 0001, committed `5f545b7`, branch
`claude/dapp-phase1-determinism`): the products `Vec` is gone (`binned_dot_f64`, bits
unchanged); the two `to_vec()` copies remain, so M6 is not met. The rounded-products wording
item is unchanged.

## Non-findings (checked and fine)

| Checked | Result |
| --- | --- |
| Constant folding vs runtime | identical on 19 edge expressions in eval, MIR, MIR + thermal (`repros/fold_vs_runtime.cjcl`) |
| Integer overflow build-profile dependence | none: `wrapping_*` everywhere (eval `lib.rs:1822`, MIR `lib.rs:1905`, folder `optimize.rs:664`) |
| Division by zero | `E8002` runtime error in both executors |
| Signed zero through negation and division | `-0.0`, `-z`, `1/(-0.0) = -inf` correct |
| Float strength reduction | `x+0`, `x*0` never rewritten for floats; no `x-x` rule (`optimize.rs:1239-1308`) |
| Broadcasting | agrees with NumPy (spec) on 3 oracle cases, including the incompatible-shape error |
| Elementary functions | ≤ 0.674 ulp on all edge points incl. `sin(1e22)` (oracle) |
| FMA, HashMap, pointer-order dependence | none in shipped code |
| AD tape order | fixed reverse construction order |

## De-duplication against Scholium

| Scholium item | Status on `ebe9cf7` | This audit |
| --- | --- | --- |
| Job 0001 sigmoid/tanh grad tails | open; reproduced through `.cjcl` by oracle case `sigmoid-grad-tail` (CJC ties PyTorch/JAX, behind Julia ForwardDiff) | not re-filed |
| Job 0002 exact second order | open (sweep: rel err 3.50e-11) | not re-filed |
| Job 0003 one copy per formula | open (ln 1 ulp, clamp ±0 in sweep) | not re-filed |
| Job 0004 binned accumulator | **fixed** by ADR-0049; oracle case `sum-scholium-job0004` exact in both executors | design choice remains (H-4) |
| Job 0005 matmul batch invariance | open; **passes** on the Phase 1 branch (2026-12-15, ADR-0059) | **extended** by A-05 |
| Job 0006 argmax empty | open | NaN half added as A-03 |
| Patch 0003 view reductions | not merged; 45 tensor-sweep failures | not re-filed |
| Patch 0002 GELU/ELU/SELU cancellation | does not apply; whether master covers it is **UNTESTED** | carried to Phase 3 |

## Issues (milestones)

Grouped as shipping units; acceptance criteria are tests, not intentions.

- **M1 "Literal values are exact or rejected"** — A-01. Accept: a conformance test per
  documented literal form in `docs/SYNTAX.md` asserting the *value* in both executors; `1e`,
  `3e+`, out-of-range integers produce a lex diagnostic; `cjcl check` reports them.
- **M2 "Total order for floats"** — A-02, A-03, A-14, Scholium 0006. Accept: one documented
  NaN/±0 policy; a property test that `sort` output is sorted and a permutation of the input
  for inputs containing NaN and ±0, for every sort/argmax/median site.
- **M3 "One reduction structure"** — A-05 (Scholium 0005), A-06, A-07, A-10. Phase 1 step 2-3.
  Accept: Scholium matmul batch-invariance checks pass for m ∈ {1, 8, 63, 64, 65, 256, 1000},
  `--no-default-features` gives identical bits, and a test varying `--threads` and
  `ThermalMode` is bitwise stable.
  *Status 2026-12-15:* the A-05 part is met on the branch. Scholium's batch checks (m = 8,
  64, 100) pass, and `tests/test_phase1_matmul_tree.rs` covers the full m list, the
  `--no-default-features` golden hash and threads × `ThermalMode`. A-06, A-07 and A-10
  remain open, so M3 is not closed.
- **M4 "Determinism gates in CI"** — A-11, A-12, A-13. Accept: `disallowed_methods` for libm
  methods and `mul_add` with `-D` in CI; a cross-OS job that uploads hashes and fails on a
  mismatch.
- **M5 "Pinned semantics"** — A-04, A-08, A-09. Accept: `docs/SEMANTICS.md` entries marked
  DECIDED with one conformance test each.
- **M6 "Allocation-free dot"** — A-15. Accept: allocation count per `dot` call ≤ 1 in
  `bench/baseline`, result bit-identical or more accurate (oracle).

## Unspecified / implementation-defined inventory (OPEN unless marked)

| Item | Current behaviour | Status |
| --- | --- | --- |
| Integer overflow | wraps (two's complement) | DECIDED 2026-12-31: an error, E8006 (journal 0117) |
| Shift count ≥ 64 | masked mod 64 | OPEN |
| `i64::MIN / -1`, `% -1` | wraps / 0 | DECIDED 2026-12-31: an error / 0 |
| Integer `/`, `%` on negatives | truncation toward zero (`7 / -2 = -3`, `7 % -2 = 1`) | OPEN |
| Float `%` | sign of dividend (`5.5 % -2 = 1.5`) | OPEN |
| NaN ordering in sort/argmax/median | NaN is the largest value; statistics give NaN (journal 0032) | DECIDED |
| String length unit | UTF-8 bytes | OPEN |
| Float literal overflow (`1e400`) | `inf` | OPEN |
| `mean` of empty tensor | `0.0` (Scholium records as a choice) | OPEN |
| Type annotations on the run path | advisory | OPEN |
