# 0103: What a label is still worth

- **Date:** 2026-12-29
- **Work:** Run 2 ecosystem prompt, Phase A, step A3 (`docs/program/PHASE-A-DESIGN.md`)
- **Claim:** C-128
- **Code:** `crates/cjc-cli/src/pkg/attest.rs`, `certificate.rs`; `run_resolved_modules` in `cjc-eval`, `run_merged_modules` in `cjc-mir-exec`
- **Tests:** `tests/test_pkg_certificates.rs`, `tests/test_pkg_trust.rs`

## Problem

The manifest claims levels (journal 0100), and hashes say which code a function is (journal 0102). Between the two something was missing: a record of what was checked, and a rule for what is left of a claim when something changes.

## The change

**One program that calls everything.** `lib/bastion/certs/attest.cjcl` calls all 56 functions. `cjcl pkg attest lib/bastion` runs it in `cjc-eval`, MIR and optimized MIR, with 1 and with 8 threads:

```
56 functions, 147 lines: the same bits in cjc-eval, MIR and optimized MIR, with 1 and 8 threads
```

A function that the program does not use is an error. With `--write`, the result goes into two certificates, `parity.toml` and `replay.toml`.

**A certificate stores four things that can change:** the code hash of each function, the runtime hash, the hash of the evidence file, and the result.

**The rule** is `effective_trust`:

1. A certificate counts only if the function, the runtime and the evidence are what they were.
2. The kinds of evidence that are left decide which levels are possible.
3. The answer is the strongest of these, but never more than the manifest claims. If none is left, it is Unverified.

So an old Scholium certificate lowers Checked to Tested. A changed function loses everything.

## Two traps

- **"No hash" equals "no hash".** For a function that no longer exists, both lookups return nothing, and comparing them says "unchanged". The rule ends early in that case.
- **The first version compared too much.** The executors also print while they run, so the captured text had the output four times: 588 lines instead of 147. All runs agreed, so no comparison failed. Only the number of lines showed it. The recorded result would have depended on how many executors there are.

## Checks

- 9 tests for the rule. Nine wrong versions of it were tried, and all were caught.
- 10 tests for the program, the certificates and the commands, among them the whole way: record, change one thing, see the level drop, change it back.
- 13 planted mistakes in the rest. The first run missed one: nothing noticed a broken comparison between the executors, because no program is known on which they disagree. Running and comparing are two functions now, and a test gives the second one outputs that differ. Three more mistakes there are caught.
- Full suite: 13242 passed, 0 failed, 125 ignored.

**Two existing tests changed.** They copied every entry of `lib/bastion` as a file. They leave out folders now, because `certs` is one.

## Limits

- A certificate is a claim. Whoever can edit the library can edit it. `cjcl pkg verify` (A4) runs the evidence again.
- Equal bits are not right bits. The comparison with SciPy is a test in this repository, not a certificate yet.
- After each change of the runtime, all of Bastion is Unverified until `cjcl pkg attest --write` runs. That was decided on purpose. No test fails because of it, or every change of the runtime would have to touch the certificates.

## Interview version

"A label like 'tested' gets old without anybody noticing. I store with each check the hashes of the code, the runtime and the test program. If one of them is different today, the check no longer counts, and the label drops to what the rest still supports."

**Q: Who stops somebody from editing the certificate?**
A: Nobody, and the design says so. The certificate only decides whether an earlier run can be reused. Verification runs the evidence again.

**Q: Why does the label not simply drop to the lowest level?**
A: Because the other evidence is still good. If only the check against a specification is old, the tests still hold.

**Q: What was the hardest bug?**
A: One where everything agreed. I compared outputs that contained four copies of the result. The comparison passed; the line count was wrong.
