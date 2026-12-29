# 0100: What the library claims

- **Date:** 2026-12-28
- **Work:** Run 2 ecosystem prompt, Phase A, step A1 (`docs/program/PHASE-A-DESIGN.md`)
- **Claim:** C-125
- **Code:** `crates/cjc-cli/src/pkg/`, `crates/cjc-cli/src/commands/pkg.rs`, `lib/bastion/cjc.toml`
- **Tests:** `tests/test_pkg_manifest.rs`

## Problem

Bastion has 56 functions. Nothing said how well each one is tested, or for which inputs it holds. A user had to read the source, and some comments there are wrong.

## The change

A library has a manifest, `cjc.toml`. For each function it names a trust level, what the level covers (`scope`) and what it depends on (`assumptions`). `cjcl pkg check lib/bastion` compares the manifest with the files:

```
bastion 0.1.0: 56 functions
  claimed Tested        56
The manifest matches the files. The evidence for the levels was not checked.
```

The last sentence matters. This step checks that the list is complete, not that it is true. Evidence comes in A3 and A4.

- **Every file counts,** also one that `mod.cjcl` does not mention, because a program can import it directly.
- **The reader is strict.** An unknown key is an error. If `assumption` were ignored, a condition would disappear and the claim would be too strong.
- **Unverified is a level that nobody can write into a manifest.** It is a result.
- Types, constants and methods have no level. The report lists them, so they are not hidden.

**All 56 functions are Tested, none more.** The reason is `tests/refs/bastion.txt`: each function has a reference from numpy, scipy or statsmodels, for small inputs, and both executors print the same bits.

**One existing test changed:** `every_function_has_a_reference_and_can_be_imported` counted all files in the folder. It counts the `.cjcl` files now, because the manifest is a file too.

## Found by writing the scopes

I read each function and ran it at its edges. Not changed, but in the manifest:

- **`permutation_test_mean` can give a p-value that is far too small.** `[0.1, 0.2, 0.3]` against `[0.4, 0.5, 0.6]` gives 0.035. The exact value is 0.10, and the same numbers times 10 give 0.101. Equal differences should count, but rounding makes some of them a little smaller.
- **`rolling_cov`** has the fault of BAS-2, and so have `rolling_corr` and `rolling_beta`.
- `acovf` is called unbiased in its comment. It divides by n for every lag, which is the biased form.
- `ccf` of a series with itself is (n-1)/n at lag 0, not 1, because it mixes n and n-1.
- `huber_location` stops after 50 steps and does not say so.

## Checks

- 11 tests: 24 kinds of mistakes in a manifest, names and versions, files in folders, a file that does not parse, the command with its exit codes, and Bastion itself.
- 11 planted mistakes, all caught.
- Full suite: 13204 passed, 0 failed, 125 ignored.

## Interview version

"Every function in the library now has a line that says how well it is checked and when it holds. A tool makes sure that no function is missing from the list. Writing the list was the useful part: I had to run each function at its edges, and one of them, a permutation test, gave a p-value three times too small."

**Q: What is wrong with that test?**
A: It counts how many random orders give a difference at least as large as the observed one. With 0.1 and 0.2, the same difference added up in another order can be smaller by one rounding step, so it was not counted.

**Q: Why not take a higher level than Tested?**
A: A comparison with SciPy on ten numbers says something about ten numbers. For more, somebody has to prove a bound.

**Q: Does the tool check that the claims are true?**
A: Not yet, and it says so in its output. A tool that sounds as if it had checked is worse than none.
