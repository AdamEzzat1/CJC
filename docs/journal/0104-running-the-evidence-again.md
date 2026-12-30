# 0104: Running the evidence again

- **Date:** 2026-12-29
- **Work:** Run 2 ecosystem prompt, Phase A, step A4 (`docs/program/PHASE-A-DESIGN.md`)
- **Claim:** C-129
- **Code:** `crates/cjc-cli/src/pkg/verify.rs`, `tools.rs`, `references.rs`; CI job "Library Evidence"
- **Tests:** `tests/test_pkg_verify.rs`

## Problem

Since step A3, a certificate says which code was checked. But it is a text file. Whoever can edit the library can write "passed" into it, with the right hashes, and `cjcl pkg trust` believes it.

## The change

`cjcl pkg verify` runs the evidence of every certificate again:

```
parity    certs/parity.toml: passed: 147 lines, equal in every executor with 1 and 8 threads
replay    certs/replay.toml: passed: 147 lines, equal to the recorded ones
tests     certs/tests.toml: passed: 146 calls against other software, the widest tolerance is 5e-2
56 functions, 0 worth less than declared
```

- **`tests` is new for Bastion.** The 146 comparisons with numpy, scipy and statsmodels were a test of this repository. They are in the library now, as `certs/references.txt`, with a certificate.
- **Lean, Z3 and Scholium** are started where a certificate names them. A certificate names a kind and a file, never a command. Nothing is downloaded. A missing tool is reported, and its certificate does not count.
- **`--write`** renews the hashes of evidence that holds. For proofs it refuses when the code changed, because no tool sees whether a model still describes the code.
- **A cache** keeps passes on this computer. The key has the evidence, the code of all functions, the runtime and the tool.
- **CI** runs all of it, and the Lean proofs, which no job did before.
- **A rule from decision 5:** a function that claims more than one it uses must name that one in `assumptions`.

## Lean needs three steps

1. `lean` compiles the file.
2. `leanchecker` gives the compiled file to the kernel again. A program in the source can add statements that were never proved. A test does so for `False`: step 1 accepts it, step 2 refuses.
3. An own program lists the axioms. `#print axioms` is not enough: for an imported file it repeats a list that is stored in the file.

Allowed are `propext` and `Quot.sound`, as in `scripts/check_lean.ps1`.

## Z3 needs two questions

"No counterexample" is also true if the assumptions exclude every case. So Z3 is asked once more without the last assertion, and then it must find a case. Only commands that state a problem are allowed; `(echo "unsat")` would print the right answer.

## Scholium lifts no level yet

It checks operations of `cjc-ad`, which are Rust. All 56 functions are CJC-Lang. `verify` runs it and shows the result, but Checked stays out of reach until a library exports Rust code (Phase B). `cjcl pkg trust` follows the same rule now.

## Checks

- 14 tests, run here with all three tools and once without any.
- 18 planted mistakes; the first run caught 16. One was real: a second run with 1 thread instead of 8 went unnoticed. A test with an invented result that depends on the number of threads catches it now. The other only changes the message when Scholium refuses; the certificate is refused either way.
- My first version accepted an empty Z3 file. A test found it.
- Full suite: 13258 passed, 0 failed, 125 ignored.

**Existing tests changed:** `tests/refs/bastion.txt` moved to `lib/bastion/certs/references.txt` with the same content, and two tests read it there. The test of Bastion's certificates expects the third one. A test used `verify` as an example of an unknown command; it is `verfy` now. `test_pkg_trust.rs` fills the new field `theorems`.

## Limits

- No library uses Lean, Z3 or Scholium yet. Those paths are tested with small examples only.
- `verify` runs programs and proofs of the library without a sandbox. For a library from strangers, look first. Step A5 adds a rule for dependencies.
- It checks that a theorem is proved, not that it says something useful about the code. A person must read it.
- The references are for small inputs. The tolerance of 5e-2 belongs to functions with random draws.
- Scholium cannot say which `cjc-ad` it was built with.
- After each change of the runtime the CI job is red until `cjcl pkg verify --write lib/bastion` runs. That is decision 3 of the design.

## Interview version

"Our libraries carry certificates that say which checks a function passed. A certificate is only a claim, so I wrote a command that runs all the evidence again: the programs in every executor, the comparisons with SciPy, and proofs in Lean and Z3 where there are some. The hard part was to not be fooled by evidence that looks fine."

**Q: How can a Lean proof look fine and be wrong?**
A: A Lean file is a program. It can switch off the check and add a false statement. Compiling succeeds. So the kernel checks the compiled file a second time, and I collect the axioms myself.

**Q: Why ask Z3 twice?**
A: If the assumptions contradict each other, there is no counterexample to anything. The second question makes sure that there is at least one case.

**Q: What if a tool is not installed?**
A: Then the certificate does not count, and the report says so. Silence would look like a pass.
