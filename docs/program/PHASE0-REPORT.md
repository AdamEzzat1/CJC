# Phase 0 end-of-phase report

2026-12-13 · branch `claude/cjc-lang-dapp-v2-acea01` (on master `ebe9cf7`) · nothing
committed, pushed or merged · no CJC source file changed (`git status` shows only new,
untracked files).

## 1. What changed

All of it is new docs, harnesses and data. No `crates/` file was touched.

- `docs/ARCHITECTURE-NOTES.md` (step 2): the crates, the IRs, the MIR passes, and the fact that there is no backend. Also the threading, the AD tape, the thermal layer, and where reductions, RNG and FMA live. A table lists the places where the code and the docs disagree.
- `docs/DETERMINISM-HAZARDS.md` (step 4): hazards H-1 to H-14, merged with Scholium's jobs 0001-0006.
- `docs/audit/PHASE0-AUDIT.md` with `repros/` (step 5): 15 findings, de-duplicated against Scholium.
  - Two are S0: malformed or suffixed literals silently become `0`, and `sort` with NaN.
- `bench/baseline/` (step 6) plus its results: an A/A noise floor, the machine state recorded, interleaved runs against rustc/LLVM and Julia.
- `oracles/` (step 6b): a shared JSON case format, 17 cases, and teacher versions pinned in `teachers.lock.json`. Teachers: Julia, NumPy, PyTorch, JAX, mpmath and R.
  - It can export Scholium ReferencePoints.
- `bench/asm-gap/` and `docs/ASM-GAP-ANALYSIS.md`: 5 kernels against rustc/LLVM, giving gap tasks G-1 to G-6.
- `docs/TEACHER-GAPS.md`: for each teacher area, where CJC is behind, ahead, or not yet measured.
- `skills/cjc-audit/` and `skills/cjc-change-journal/` (step 7): written with the skill-creator structure.
  - They are in repo `skills/`, because a hook blocks writes to this worktree's `.claude/skills`.
  - They are not installed yet; installing is Adam's call.
- `docs/CLAIMS.md` holds claims C-01 to C-26, each with evidence. `docs/journal/` has an empty index: no code changed, so there are no entries.

## 2. Verification

- **Scholium before = after.** No CJC code changed, so the step-1 baseline stands.
  - It was run on `ebe9cf7` with seed `20261117`.
  - `sweep`: 136 of 141 pass. Ledger tip `4a46b93b541d45a12817a723a3952295a8cd6c54200876e21359438bedc01d7b`.
  - `tensor-sweep`: 360 of 409 pass. Ledger tip `9e5061a1737550c4277f4c8b193ed3164cbf9b8432e7d2df95ff962951ba8836`.
  - `ledger verify`: all 4 committed ledgers are intact.
- **Lean / SMT / Kani: none run.** Nothing in Phase 0 needed a proof.
  - Lean: elan 4.2.4 is installed with toolchains v4.35.0 and v4.36.0. Scholium pins v4.36.0. **No default toolchain is set.**
  - z3, Kani, cargo-show-asm and Zig are not installed. I'm asking before installing any of them.
- **Executor parity:** `cjc-eval` and `cjc-mir-exec` gave identical output on every oracle case, audit repro and benchmark program. As noted in ARCHITECTURE-NOTES, parity cannot see bugs in the shared front end or the shared builtins, and A-01 is exactly such a bug.

## 3. Measurements

Machine and setup:
- i7-11390H, Windows 11, Balanced power plan.
- Clock 3418/3418 MHz at the start and the end. Temperature isn't readable without admin rights.
- **Noise floor ±52.2%** (A/A test), so only ratios whose whole 95% CI lies outside 0.48-1.52 count.
- Source: `bench_results/baseline/2026-12-13_datawolf/report.md`.

| | vs naive Rust | vs Julia |
| --- | --- | --- |
| exact `sum` 1e6 | 5.46× slower | 31.8× slower (pairwise SIMD, reassociates) |
| `dot` 1e6 | 9.59× slower, 6 allocs/call | 13.9× slower (BLAS) |
| tiled matmul 64/128 | **3× faster, bit-identical** | 2.7-3.9× slower (BLAS) |
| `exp` 1e6 | within noise | within noise |
| scalar loop 1e5 | 268× (MIR) / 511× (eval) slower | 266× slower |

Accuracy, against mpmath double-double (`bench_results/oracles/2026-12-13_datawolf/`):
- CJC's sums are correctly rounded. Julia, NumPy and PyTorch are off by up to 2.25e15 ulp on a cancellation case.
- The `sigmoid'` and `tanh'` tails are wrong in CJC, PyTorch and JAX alike. Julia's ForwardDiff stays within 1.21 ulp.

Hygiene note: during the full benchmark I ran five sub-second repro scripts.

## 4. CLAIMS.md updates

- **New:** C-01 to C-26.
- **REFUTED:**
  - C-17: literals.
  - C-20: gradient tails.
  - C-10: its premise.
  - C-26: "benchmarks reproducible to a few percent" on this laptop.
- **QUALIFIED:**
  - C-01: zero deps. The shipped CLI links 7 external crates: rayon and its 5 transitive crates, plus `memmap2`. `--no-default-features` doesn't remove rayon.
  - C-21: "builtins run at native speed".
- **VERIFIED:**
  - C-02: the binned accumulator is order-invariant.
  - C-03: sums are exact.
  - C-22: tiled matmul.
  - C-23: MIR is faster than eval.
- **UNSUPPORTED / UNTESTED:**
  - C-11: the cronos-gan "byte-identity" CI compares runs within one OS only.
  - C-24: ADR-0049's cost table.
  - C-25: README speedups, which state no conditions.

## 5. Journal entries

None. No code changed, so there was nothing to journal (`docs/journal/README.md`). The `cjc-change-journal` skill is ready for Phase 1.

## 6. Learning-gate result

**Not run.** The gate runs before each merge, and Phase 0 has no merge.

Adam's piece for this phase is still open: `higham_pass_line()` in `oracles/run.py`. It decides CJC's accuracy bar for `dot` and `matmul`:
- (a) the textbook bound `γ_k·Σ|a||b|`, ratio ≤ 1, the same bar the teachers meet; or
- (b) a tighter bar, because CJC uses Kahan or exact accumulation.

Until he decides, the report marks that bar as undecided.

## 7. Open risks and next step

**Blocked or waiting:**
1. **Mosaic section 6.** It waits on Adam's 5 answers. Nothing memory-related changes until then.
2. **Skill evals.** The evals for both new skills were written but not run, because there is no `claude` CLI. The `learning-framework` plugin is not installed either.
3. **Skill install.** Installing the skills into `~/.claude/skills` is Adam's call. The command is in `skills/README.md`.
4. **Scholium PR.** Scholium PR #2 (the `hessian` Result API) is still open.

**Biggest risks:**
- **A-01 (S0).** `1e`, `2.5f64`, `7i64` and out-of-range integer literals silently evaluate to 0 in both executors, and `cjcl check` accepts them.
- **Path-dependent matmul bits.** Matmul bits depend on the shape-selected path: Kahan, tiled, or parallel Kahan. This is H-3 and Scholium job 0005, and the benchmark hashes show it directly.
- **Unreliable wall-clock.** On this machine, wall-clock timings can't support claims under ~1.5×. Phase 5 perf work needs allocation counts, thread CPU time, or a quieter machine.

**Suggested next step: Phase 1.** Adam needs to choose between the two exact-accumulator designs: CJC's 68-limb Kulisch accumulator or Scholium's i128-per-bin one. Phase 1 can also take:
- The quick bit-preserving wins G-3 (`dot` without allocations) and G-1/G-2 (accumulator codegen).
- The A-01 lexer fix, as a separate PR.

**Stopping here for Adam's approval.**
