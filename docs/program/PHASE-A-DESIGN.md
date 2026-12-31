# Phase A: manifest, certificates and `cjc pkg verify`

Date: 2026-12-28. Source: Run 2 prompt, Phase A. **Approved by Adam on 2026-12-28 with all six recommendations of section 10**, including the level Unverified, which changes the prompt's "drops to Tested".

## 1. What the user gets

```
cjc pkg verify            does every library function deserve the trust level it claims?
cjc pkg audit             the dependency tree with levels, as Markdown or JSON
cjc pkg hash --write      after a change: write the new code hashes into the manifest
cjc pkg selftest          do forged proofs, old hashes and broken policies get refused?
```

The question behind all of it: *which exact code was checked, by what, and is it still that code?*

## 2. What exists

| Piece | State |
|---|---|
| Package manager | ADR-0013 (2026-03, "Proposed"): `cjc.toml`, exact versions, git. No code |
| Libraries in CJC-Lang | `lib/bastion`: 8 files, 56 exported functions. Swarm and Essex are patches, not in this tree |
| Imports | `cjc-module`, ADR-0070. A library is only found next to the entry file |
| TOML reader | `crates/cjc-cli/src/toml_min.rs`: tables, `[[lists]]`, strings, arrays; no inline tables |
| SHA-256 | `cjc_snap::hash`, own code. BLAKE3 is not needed |
| Lean | 4.36.0, one theorem family (fixed tree) about a model. `scripts/check_lean.ps1`; **no CI job runs it** |
| Z3 | Certificates of the optimizer's rules; CI proves them again |
| Scholium | Checks operations of `cjc-ad` in Rust. **It cannot check a function written in CJC-Lang** |
| FPTaylor, Gappa, Coq, Sollya | Not installed |

**So all 56 Bastion functions start as Tested.** No tool here can justify more today. That is the expected result of Phase A: the machine first, higher levels in Phase B.

## 3. The manifest: `cjc.toml`

One file per package, beside `mod.cjcl`. It keeps the name from ADR-0013.

```toml
[package]
name = "bastion"
version = "0.1.0"

[[export]]
name = "rolling.rolling_var"
trust = "Tested"
determinism = "attested"
code_hash = "sha256:9f2c..."             # written by `cjc pkg hash --write`
certificates = ["certs/parity.toml"]
scope = "Population variance of each window. Finite inputs, 1 <= w <= len."
assumptions = []

[[replay]]                               # the prompt's replay contract
name = "attest"
program = "attest.cjcl"
seed = 42
data_hash = "sha256:..."
config_hash = "sha256:..."
result_hash = "sha256:..."

[[dependency]]                           # local paths only in Phase A
name = "bastion"
path = "../bastion"

[policy]
min_trust = "Tested"

[[override]]                             # a weaker rule for one dependency, with a reason
dependency = "bastion"
min_trust = "Tested"
reason = "..."
```

- Every `pub fn` that a user can reach must be listed, and every listed name must exist. Anything else is an error.
- `scope` must not be empty.
- A function that is not deterministic is an error, not a level. The effect registry says so (EFF-1).

## 4. Code hashes

**What is hashed for one function:** its text and the text of everything that it can reach in the library, as a sorted list of (full name, tokens). Tokens, so comments and spaces change nothing. A sorted list, so recursion is no problem.

Example: `rolling_zscore` calls `rolling_std`, which calls `rolling_var`. A change of `rolling_var` changes all three hashes.

"Can reach" counts every name that appears, not only calls, because functions are also passed as values. That can include too much, never too little.

**Two hashes, not one.** `window_mean` is a builtin, written in Rust. If it changes, `rolling_var` changes too, and no CJC-Lang file shows it. So a certificate stores
- `code_hash`: the library function, as above;
- `runtime_hash`: the sources of the crates that run it (lexer to executors, runtime, repro).

`crates/cjc-cli/build.rs` computes the second one at build time. A released crate carries the value in a file, because its neighbours' sources are not there.

For Rust exports (Phase B), the manifest names source files, and the hash covers whole files.

## 5. Certificates

One small file per certificate, `certs/*.toml`:

```toml
kind = "parity"               # one of: parity, replay, tests, lean, z3, scholium
exports = ["rolling.rolling_var"]
code_hashes = ["sha256:9f2c..."]
runtime_hash = "sha256:77ab..."
tool = "cjc 0.1.11"           # for proofs the pinned toolchain
evidence = "attest.cjcl"
evidence_hash = "sha256:..."
```

**Which level needs what:**

| Level | Needed certificates |
|---|---|
| Tested | parity and tests (changed on 2026-12-31, journal 0112; before, replay could stand in for tests) |
| Checked | the above, and scholium |
| Bounded | the above for Tested, and a bound that Lean proves for a model (changed on 2026-12-31, journal 0112; first planned with `fptaylor` or `gappa`) |
| Proven-Model | Tested, lean, and a test that links model and code |
| Proven-Code | Proven-Model, and a machine-checked link to the code. Nothing here can give this yet, so `verify` refuses it |

**Parity is the determinism attestation.** Each library has a program `attest.cjcl` that calls every export and prints the results with all digits. `verify` runs it in `cjc-eval`, MIR and `--mir-opt`, with 1 and 8 threads. All outputs must be equal, and equal to `result_hash`. CI does it on Windows, Linux and macOS. An export that the program does not call is an error. Where the code has no parallel part, the report says that the thread check is trivial.

**A certificate cannot name a command.** It names a kind; `cjc` builds the command. Otherwise a library could run anything.

## 6. When code changes (yours to write)

`verify` computes the hashes from the files and compares them with the certificates, never with the manifest's own `code_hash`. The rule of the prompt: a changed hash makes every certificate worthless, and the function drops to Tested.

```rust
/// What `declared` is still worth. TODO(Adam)
fn effective_trust(declared: Trust, now: &Hashes, certs: &[Certificate]) -> Trust { .. }
```

I would write the types, the callers and failing tests; you write the 5 to 10 lines. Questions that they answer:
- One of three certificates is old. Which level is left?
- Only `runtime_hash` changed. The same as a changed function?
- Are there levels below Tested? If the parity certificate itself is old, "Tested" is not true either. I would add **Unverified**, which cannot be exported or pass any policy.

## 7. What `verify` trusts

**The certificate files are claims.** Anybody who can edit the library can edit them. So `verify` runs the evidence again; hashes only decide whether an earlier run of the same thing can be reused.

**Scholium's ledger needs care.** It is a chain of hashes without a key. I wrote a ledger with two invented results, and `scholium ledger verify` said "intact: 2 entries". The chain shows accidental damage and single edits. It does not show a ledger that was rebuilt. Therefore a Scholium certificate stores the operation, shapes and seed, and `verify` calls `scholium check` again and compares the verdict. The ledger entry is kept as a reference.

**Cache:** key = evidence hash + toolchain + code hash + runtime hash. Only passes are stored, on this computer only, never in a package. `--no-cache` ignores it, and CI uses that.

**Missing tools:** `verify` reports "not checked here", and the level does not count. It never passes silently.

**Proofs from strangers:** Lean files can run code while they are checked. For a dependency, `verify` compares hashes and runs parity; it runs its proofs only with `--run-proofs`.

## 8. Self-tests

`cjc pkg selftest` builds a small library in a temporary folder, damages it in one way at a time, and expects a refusal with the right reason:

1. proof file changed; 2. proof with `sorry`; 3. code changed, hash old; 4. code and manifest hash changed, certificate old; 5. a function further down changed; 6. runtime hash different; 7. forged Scholium record with a rebuilt chain; 8. certificate of another function; 9. level higher than its evidence; 10. policy broken; 11. export missing in the manifest; 12. wrong replay result; 13. executors disagree; 14. forged cache entry with a wrong key.

The prompt asks for these as cases of Scholium's `selftest`. Scholium has one such case, a specification with a wrong derivative (`specs/selftest/wrong_vjp.json`). Libraries, manifests and policies are nothing that it knows, and Scholium changes only through PRs that you approve. I propose to keep them here.

## 9. Steps

Each ends with tests, planted mistakes, a journal entry, and your OK.

| Step | Content |
|---|---|
| A1 | Manifest reader, export list against the real `pub fn`s, `cjc.toml` for Bastion |
| A2 | Code hashes, `runtime_hash`, `cjc pkg hash`. Test: a random edit changes the hashes of exactly the functions that reach it |
| A3 | Certificates, `attest.cjcl` for all 56 functions, replay, **your `effective_trust`** |
| A4 | `cjc pkg verify` with Lean, Z3 and Scholium, cache, CI job (it also runs the Lean proofs, which no CI job does today) |
| A5 | Path dependencies, policy, `cjc pkg audit` |
| A6 | `cjc pkg selftest`, report, ADR-0071 replacing ADR-0013 |

Swarm's and Essex's replay values enter when those libraries land. Not in Phase A: downloading packages, version solving, a registry, `fn.__trust__` in Python.

## 10. Decisions for you

| # | Question | Options | Recommended |
|---|---|---|---|
| 1 | Where does the code live? | a new crate `cjc-pkg`; or a module of `cjc-cli` | **Module.** The CLI has all it needs, and nobody else calls it. It can move later |
| 2 | How fine is a code hash? | per function with all it reaches; or per file | **Per function.** With files, an edit of `rolling_zscore` drops all six functions of `rolling.cjcl`, not one |
| 3 | Does a change of the runtime invalidate certificates? | yes; or only show it | **Yes.** It costs a new run after each runtime change, and in this repository that is often. The other way, a label can be wrong |
| 4 | Is there a level below Tested? | add Unverified; or keep Tested as the floor | **Add it.** The prompt says "drops to Tested", but old evidence does not show even that |
| 5 | A function with a high level calls one with a lower level | lower it; or require that `assumptions` names the weaker one | **Require the name.** A bound on softmax given a bound on `exp` is an honest statement, if it is written down |
| 6 | Dependencies | local paths only; or git as in ADR-0013 | **Paths only.** Two libraries exist. Downloads bring security questions that Phase A does not need |

Question 4 changes a rule of your prompt, so please look at it in particular.

**Changes while building A1:** package names use letters, digits and `_`, not the hyphens of ADR-0013, because `import my-lib` does not parse. `cjcl pkg check` compares the manifest with the files; `verify` keeps its name for the step that checks evidence. The tables `[[replay]]`, `[[dependency]]`, `[policy]` and `[[override]]` are errors until the step that uses them.

**Changes while building A2:** the module resolver says which function a name means, so the hash also contains the resolved names: two swapped import aliases leave the text of a function equal but not its meaning. A file with code that runs at the import counts as a whole, for every function. `cjcl pkg check` also reports a `code_hash` in the manifest that is not that of the files. The file with the runtime hash for a released crate (`crates/cjc-cli/runtime_hash.txt`) is read, but nothing writes it yet; without it the hash is "unknown".

**Changes while building A3:** the evidence lies in the folder `certs`, which is no part of the library: `attest.cjcl` has code at the top, and by the rule of A2 it would count for every function. A certificate lists its functions as `[[function]]` tables, one hash each, so that a change is easy to read in a diff. The kind for a bound is called `bound`, not the name of a tool. Proven-Model needs `tests`; `replay` is not enough, because it links nothing to a model. The replay contract of section 3 is the certificate `replay` for now, without `[[replay]]` in the manifest and without data and configuration hashes; Bastion has neither. `cjcl pkg trust` shows the result until `verify` exists. The levels of Bastion rest on parity and replay here; the comparison with SciPy is a test of this repository and not yet a certificate.

**Changes while building A4:** Bastion's references from numpy, scipy and statsmodels are evidence of the kind `tests` now (`certs/references.txt`). `z3` is a kind of its own for an SMT-LIB file; no level rests on it alone. A Scholium certificate stores operations and shapes, not a seed, and lifts no level as long as every export is written in CJC-Lang. `verify --write` renews hashes, but not for a proof whose code changed. A missing tool or an old certificate makes the exit code 1. The option `--run-proofs` for dependencies comes with the dependencies in A5. `docs/PROOF-MAINTENANCE.md` has the measured times.

**Changes while building A5:** the policy covers the functions of a dependency that are used, not all of them. Without `[policy]` the least is Tested. An override must be weaker than the policy, and can name a dependency of a dependency. A dependency lies in the folder next to the package, because `import` finds it nowhere else. `pub import` of another package is an error, and so is an attest program that imports another package. `audit` compares hashes and says so; `verify` runs the evidence.

**Changes while building A6:** the self-test checks first that the undamaged library passes, and each case names the reason that it expects. A case without its tool is "not run"; `--require-tools` makes that an error. Case 13 changes an output by hand, because no program is known on which the executors disagree. ADR-0071 replaces ADR-0013.

## 11. Found while writing this

`rolling_cov` has the fault of BAS-2: it computes E[XY] - E[X]E[Y]. For `[1e8, 1e8+1, 1e8+2, 1e8+3]` against `[1e8, 1e8+2, 1e8+4, 1e8+6]` with a window of 3 it returns `[0, 2]`; without the offset, the right `[1.333, 1.333]`. `rolling_corr` and `rolling_beta` return `[0, NaN]` for the same input. The audit names only `rolling_var`. It fits with your fix of BAS-2.

## 12. Risks

- **Decision 3 means many new runs.** `cjc pkg verify --write` renews parity, tests and replay in one go. If that becomes a habit nobody reads, the labels lose their value. The CI job shows which levels changed.
- **`attest.cjcl` shows that executors agree, not that results are right.** The tests against SciPy and R do that. The scope texts must not mix them up.
- **Proofs cost upkeep.** The prompt asks for `docs/PROOF-MAINTENANCE.md`; A4 starts it with measured times.
