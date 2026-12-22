# 0051: the autodiff specification

- **Date:** 2026-12-21
- **Phase / step:** Phase 3, step 6, `docs/program/PHASE3-DESIGN.md`
- **Claims:** C-68; corrects C-65
- **Commit(s):** the commit that adds this file (on `b01737e`)
- **Status:** done

## What was done

`docs/AUTODIFF-SPEC.md`: what the engine computes, seven conventions (kinks, NaN at branches, strong zeros, domain
edges, signed zeros, summation, JAX's flush to zero), and one row per `GradOp` variant (40) with its ChainRules
reference, verification tiers, largest error in ulp, Scholium record and status; then the open findings.

Sources, all run on `b01737e`:

- ChainRules: `methods(rrule, ...)` in the pinned ChainRules 1.74.15 gives each rule's file and line; 11 ops have no
  ChainRules rule (activations, softmax, norms live in NNlib and Flux; struct and map lookups hit ChainRulesCore's
  no-rule fallback).
- Scholium (scratch clone): sweep 141 of 141 pass, ledger intact (`bench_results/phase3_step6/`); CAS check of all 19
  specs passes; the Lean theorems for the general rules (`vjp_adjoint`, `vjp_comp`, `vjp_fanout`, `vjp_diag`,
  `broadcast_adjoint`, `transpose_matmul`); Herbie inputs exist for GELU, sigmoid and tanh but were never run.
- Largest errors: step 4's 861 cases against the 60-digit closed forms, with the known edges left out.

## Findings

- **SiLU's slope** is 6.7 ulp off at x = 20: `σ(1 + x(1 - σ))` with `1 - σ` cancelling (`crates/cjc-ad/src/rules.rs`,
  pullback). Within the judge's 8 ulp tolerance, so step 4 did not list it, and journal 0049 and C-65 said "2.7 ulp
  for every op". Both are corrected. A fix (`σ(x)(1 + x σ(-x))`) changes every SiLU gradient's bits: not made.
- **(1/x)″** is +0 at ±0, where the limit is ±inf, and NaN at ±inf, where it is 0. Not yet diagnosed.
- Scholium has no records for `CrossEntropy`, `BatchNorm`, `Where`, `Reshape`, `CatOp`, `GatherOp`, `StructField`,
  `MapLookup` and the fused layers; only the fuzzer checks them. Step 7.
- Scholium's `specs/ops/sigmoid.json` and `tanh.json` still hold the formula from the output; the code uses
  `specs/proposed/`. Step 7.

## Checks

- `crates/cjc-ad/tests/spec_covers_every_op.rs`, 2 tests: every `GradOp` variant has a row, and every row is a
  variant. Mutation: renaming the `Where` row fails both.
