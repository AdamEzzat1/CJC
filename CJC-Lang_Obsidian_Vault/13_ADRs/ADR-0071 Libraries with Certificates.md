---
title: "ADR-0071: Libraries with Certificates"
tags: [adr, packaging, cli, determinism, verification]
status: Accepted
date: 2026-12-30
---

# ADR-0071: Libraries with Certificates

- **Status:** Accepted (2026-12-30). Adam approved the six decisions with the design of Phase A.
- **Crates:** `cjc-cli` (`src/pkg/`, `src/commands/pkg.rs`, `build.rs`)
- **Supersedes:** [[ADR-0013 Package Manager]], which was proposed and never built
- **Plan:** `docs/program/PHASE-A-DESIGN.md`; report `docs/program/PHASE-A-REPORT.md`
- **Related:** [[ADR-0070 Importing Libraries]], [[Module System]], [[Determinism Contract]], [[CLI Surfaces]]
- **Tests:** `tests/test_pkg_*.rs`, `cjcl pkg selftest`

## Context

A library says "tested" or "proved" in its text. Nothing tied that to the code: after an edit, the word stayed. ADR-0013 wanted to pin *which* source a program gets. That leaves open what the source is worth.

## Decision

### D1: `cjc.toml` names every public function, with a trust level
The levels are Unverified, Tested, Checked, Bounded, Proven-Model and Proven-Code. Since 2026-12-31 Tested needs parity and a comparison with other results (`tests`); a replay cannot stand in for it. Each export has a scope in plain words and its assumptions. A `pub fn` that is missing in the manifest is an error.

### D2: The code hash is per function and covers all that it reaches
That includes private functions, other files and other packages. Lost: a hash per file, because one edit would lower every function in it.

### D3: A certificate ties evidence to code and runtime
It holds the hashes of the functions, the runtime, the evidence and the result. If the code or the runtime changes, the certificate no longer counts. The runtime hash covers the sources of the 28 crates below the executors. Lost: only showing a runtime change, because then a label can be wrong.

### D4: The tool computes the level
The manifest declares a level and `cjcl pkg trust` computes what the evidence gives. A function that is worth less than declared makes `verify` fail. Without valid evidence it is Unverified. That is lower than the floor "Tested" of the original plan, because old evidence does not even show "tested".

### D5: `verify` runs the evidence again
It believes no stored result. Lean proofs may rest only on `propext` and `Quot.sound`. A tool that is missing means that its certificate does not count.

### D6: A stronger function may use a weaker one only if `assumptions` names it

### D7: Dependencies are local paths, with a policy
A project names the least trust that it needs. The policy covers the functions that are used. An exception needs a reason. Lost for now: git, a lockfile, versions and a registry, as in ADR-0013. Only two libraries exist, and downloads bring security questions of their own.

### D8: The code is a module of `cjc-cli`
Lost: the new crate `cjc-pkg` of ADR-0013. Nothing else calls it.

## What stays from ADR-0013

The name `cjc.toml`, no version ranges, no build scripts, no install hooks. Package names have no hyphens, because `import my-lib` does not parse.

## Consequences

- **Every change of a crate below the executors makes all certificates old.** `cjcl pkg verify --write` renews what still holds. It does not renew a proof about a model by itself: a person compares model and code and writes the hash (journal 0110). If nobody reads the diff, the labels lose their value.
- The CI job "Library Evidence" fails until the certificates fit the code.
- `verify` runs programs of the library without a sandbox. Proofs of dependencies need `--run-proofs`.
- **A level says that the evidence exists and holds, not that it is good.** Nobody checks by machine whether a theorem or a reference is about the right thing.
- If packages are downloaded one day, that needs a new ADR: a lockfile, checksums and a sandbox.

## Verification

- 75 tests in `tests/test_pkg_*.rs`, and 14 forgeries in `cjcl pkg selftest`.
- Planted mistakes and suite counts: journals 0100 and 0102 to 0106.
