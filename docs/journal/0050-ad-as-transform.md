# 0050: AD as a compiler transform, design only

- **Date:** 2026-12-21
- **Phase / step:** Phase 3, step 5, `docs/program/PHASE3-DESIGN.md`
- **Design doc:** `docs/program/PHASE3-STEP5-AD-AS-TRANSFORM.md`
- **Claims:** C-67
- **Status:** accepted. **Owner decision (2026-12-21):** "Accept and commit" (Q1 (a)); no ADR yet (Q2 open). No code
  changed.

## What was done

Read how AD reaches the language (ADR-0016, `crates/cjc-ad/src/dispatch.rs`, `docs/AD_MIR_COVERAGE_AUDIT.md`,
`crates/cjc-mir`), then measured what the tape costs against the code a transform would emit, in Rust and from `.cjcl`.

## Findings

- The tape is already a jaxpr-like IR. JAX traces into an IR and transforms that; it does not transform source. What
  CJC lacks is the function-level API (`grad(f)`), not the IR.
- CJC has no native backend, so transformed code would still be interpreted. Rust: the tape is 81-115× slower than a
  hand-written adjoint on a 400-node scalar graph (same bits). `.cjcl`: 1.8-2.5× (median 2.2), because the
  interpreter dominates.
- H·v (steps 3, 4) and forward mode are not reachable from `.cjcl`.
- Stale docs: ADR-0016 and the audit describe `grad_graph_grad_of` (finite differences), which no longer exists in
  the code. Not corrected here (a later phase, with the builtins).

## Recommendation

No transform now. Expose `hvp`, `gradient_and_hvp` and `jvp` as builtins in a later phase; `grad(f)` by tracing into
the tape if the ergonomics matter; a MIR transform only once a native backend exists, driven by `rules.rs`.

Evidence: `bench_results/phase3_step5/` (`tapecost.rs`, `tape.cjcl`, `transformed.cjcl`, `README.md`).
