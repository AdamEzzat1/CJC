# Proof maintenance

What the evidence behind the trust levels costs, and what to do when it is old. Design: `docs/program/PHASE-A-DESIGN.md`.

## When `cjcl pkg verify` is red

| It says | Meaning | What to do |
|---|---|---|
| `OLD: the runtime is another one now` | A crate below the executors changed | `cjcl pkg verify --write lib/bastion`, and the same for `lib/reduce`. It runs the evidence and renews what holds |
| `OLD: ... other functions now` | The library's code changed | The same, and `cjcl pkg hash --write` for the manifest |
| `not renewed: ... If the proof still describes it` | The function or the runtime below a proof changed | Compare the model with the code. Only then write the new hash from `cjcl pkg hash` into the certificate, and run `--write` again |
| `FAILED: the result is ...` | The same code gives other bits, or the certificate was edited | Find the cause first. If the change of bits is wanted, name it, then `--write` |
| `NOT CHECKED HERE` | The tool is missing or has another version | Install the pinned version. The level does not count until then |

Read the diff of the certificates before a commit. A changed `result_hash` means that some result changed. A changed `runtime_hash` alone does not.

## Pinned versions

| Tool | Version | Pinned in |
|---|---|---|
| Lean | 4.36.0 | `proofs/lean/lean-toolchain`, `crates/cjc-cli/src/pkg/tools.rs` |
| Z3 | 5.5.0 | `oracles/teachers.lock.json`, `crates/cjc-cli/src/pkg/tools.rs` |
| Kani | 0.69.0 | `scripts/check_kani.sh`, `.github/workflows/kani.yml` |
| Scholium | the build that is given; its hash is part of the cache key | nothing |

`tests/test_pkg_verify.rs` compares the first two. Kani's version is written in both files by hand; the script refuses another one.

## Measured times

Windows 11, 2026-12-29 (`reduce`: 2026-12-30), one run each, so only the order of magnitude counts.

| Evidence | Time |
|---|---|
| Bastion, parity and replay (147 lines, 3 executors, 2 thread counts), debug build | 10 s |
| Bastion, 146 references, debug build | 3 s |
| `reduce`, parity, replay and 77 references, debug build | 11 s |
| `reduce`, everything with its two Lean files | 41 s |
| Bastion, everything from the cache | 0.2 s |
| One Lean file: compile, check again, list the axioms | 10 to 20 s |
| `scripts/check_lean.ps1`, compiled before | 12 s |
| `scripts/check_kani.sh`, in Debian under WSL, 2026-12-31 | 104 s |

## Budget

The hours of upkeep of each proof are written here. If they outgrow the use, propose a lower level.

| Proof | Lines | Upkeep so far |
|---|---|---|
| `lib/reduce/certs/exact_sum.lean` | 1,255 | none, new on 2026-12-30 |
| `lib/reduce/certs/tree.lean` | 139 | none, new on 2026-12-30 |
| `lib/blas/certs/bounds.lean` | 632 | none, new on 2026-12-31 |
| `proofs/kani/add.rs` | 120 | none, new on 2026-12-31 |

**After a change of `crates/cjc-runtime/src/accumulator.rs`:** `verify --write` does not renew the proofs. Compare model and code by hand, run `cargo test --test test_reduce_proof`, and change the model first if they differ. `scripts/check_kani.sh` compares one call of `add` with the model for every float; the CI job "Kani" runs it. For `merge`, `finalize` and the carrying call, the comparison by hand is still needed. After a change somewhere else in the runtime, `git log -- crates/cjc-runtime/src/accumulator.rs` shows that the accumulator is the same; then writing the hash is enough. `tree.lean` is about `lib/reduce/mod.cjcl` and depends on no Rust file.
