# 0090: Pin what you run

- **Date:** 2026-12-27
- **Work:** Run 2 ecosystem prompt, Phase 0, repository items
- **Claims:** C-01 (updated), C-112
- **Code:** `rust-toolchain.toml`, `deny.toml`, `.github/workflows/`, `python/`, `oracles/rule_cert_egraph.txt`

## Problem

The audit listed six items: no pinned compiler, CI actions pinned by tag, no dependency check, an old pyo3, a README that said "no third-party crates", and Z3 proofs that only ran by hand.

Two were bigger than listed. Local tests ran on Rust 1.97.1 and CI on 1.101.0, because CI installs the newest version. And a first run of `cargo deny` found advisories for four crates, not only for pyo3.

## The change

1. **Compiler.** `rust-toolchain.toml` names 1.97.1. CI calls `rustup toolchain install --no-self-update`, which reads that file, so the version is written once. This replaces the action `dtolnay/rust-toolchain`. The wheel builds run in containers and get the version as an input.
2. **Dependencies.** `crossbeam-epoch` 0.9.21, `memmap2` 0.9.12, `serde_json` 1.0.157. A CI job runs `cargo deny` for the workspace and the Python bindings: known advisories, and crates from anywhere but crates.io.
3. **pyo3 and numpy 0.29.** 0.24.1, the fix that the audit names, leaves a second advisory open.
4. **Actions** are pinned by commit, with the version in a comment. `checkout` moved from v4 to v6 in the test workflows, because GitHub has retired the Node version that v4 uses.
5. **Proofs.** `rule_cert_egraph.txt` lists the 31 forms of the optimizer's rules. CI proves them, the 181 rules that the search found, and that 26 wrong rules are refuted.
6. **README** names the outside crates, the current version and the current size.

**This changes behaviour** in the Python bindings: an array that is not aligned in memory raises `ValueError`. It used to be read, which is undefined behaviour. Some error texts changed.

**Rejected:** the newest compiler. All tests and measurements so far ran on 1.97.1. **Rejected:** only updating the certificate list. A list says that someone ran the proof once.

## Checks

- Full suite: 13,137 passed, 0 failed, 125 ignored.
- None of our code calls the functions that the advisories name.
- Old and new bindings, built side by side: 90 results of all functions, with odd inputs. Values and exception types are equal; 5 error texts differ. The three unaligned arrays abort the old debug build. The old build fails the new test for them.
- The unit test for the rule list writes each line from the rule in the code: both sides, each kind of operand that the condition admits, and whether the operand may be dropped. The file cannot differ from the code.
- 3 of 3 planted mistakes in the rule file are caught: a changed constant, a missing line, a missing `pure`.
- `rule_cert.py` on an empty list fails. `cargo deny` fails on the old lock file. It also found `crossbeam-epoch` in the separate lock file of the Python bindings.
- The workflows are valid YAML, and every step of the proof job ran here. They ran on GitHub for the first time in pull request 23 on the same day; both new jobs passed.

## Found, not changed

- No CI job runs the tests of the Python bindings.
- The README's test counts are old.
- `rust-numpy` lists another fix after 0.30.0, for arrays whose stride is not a multiple of the element size. It is not released yet.
- CI on `master` is red because GitHub has no free macOS runner.

## Interview version

"We promise the same bits on every run, but CI used whatever Rust was newest that day. I pinned the compiler, the CI actions and the crates, and added a check for known security problems. It found three more affected crates than we knew about. The proofs of our optimizer rules now run in CI, and a test makes sure that we prove the rules that are in the code."

**Q: Why does the compiler matter if the source has no fused multiply-add?**
A: The compiler still chooses the instructions. I do not expect different bits, but with a pinned version I do not have to hope.

**Q: Was the program vulnerable?**
A: Not that I found. We do not call the affected functions. The update keeps the report clean, so the next line in it means something.

**Q: What does the proof job really show?**
A: That the rules hold in a model of our operators. The model was written by hand from the executor's code. That is why the claim says Proven-Model and not Proven-Code.
