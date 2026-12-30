# 0105: What a dependency is worth

- **Date:** 2026-12-29
- **Work:** Run 2 ecosystem prompt, Phase A, step A5 (`docs/program/PHASE-A-DESIGN.md`)
- **Claim:** C-130
- **Code:** `crates/cjc-cli/src/pkg/tree.rs`, `audit.rs`; new tables in `manifest.rs`
- **Tests:** `tests/test_pkg_tree.rs`

## Problem

A function is only as good as what it calls. Until now `cjcl pkg` looked at one library. If that library uses another one, nobody asked what the other one is worth.

## The change

The manifest names dependencies and the least that they must be worth:

```toml
[[dependency]]
name = "bastion"
path = "../bastion"

[policy]
min_trust = "Checked"

[[override]]
dependency = "bastion"
min_trust = "Tested"
reason = "Only the rolling mean is used, on small windows."
```

- `cjcl pkg check` compares imports with the list, and claims with each other.
- `cjcl pkg verify` also runs the evidence of the dependencies, and then the policy.
- `cjcl pkg audit [--json]` prints the tree, the functions that are used, their levels, their assumptions and all problems.

## Rules, and why

- **The policy looks at used functions only.** If all 56 functions of a library counted, one that is Bounded could not be used because 55 others are Tested.
- **Without a policy, Tested is needed.** An unverified function never passes.
- **An exception needs a reason,** and must be weaker than the policy. Otherwise it says nothing.
- **Only the policy of the package that is asked about counts for its tree.** A dependency's own policy is about what it uses, and is checked there.
- **`pub import` of another package is an error.** The user would get functions that stand in no manifest.
- **The attest program can import only its own package.** Else the evidence would depend on code that no hash in the certificate covers.
- **A dependency lies next to the package,** because `import` finds it nowhere else. Another path is an error, not a surprise at run time.
- **Proofs of a dependency run only with `--run-proofs`.** A Lean file is a program.

## What came for free

The code hash of a function covers all that it can reach (journal 0102), also in other packages. So a changed private function at the bottom makes the certificates at the top old. No code was needed for that, only a test.

## Checks

- 11 tests with three small packages: `top` uses `mid` and `base`, and `mid` uses `base`.
- 17 planted mistakes; the first run caught 15. The two others were about the exit code, and looking at them showed the fault below. Four more mistakes, those two among them, are caught now.
- Full suite: 13270 passed, 0 failed, 125 ignored.

## A fault in step A4

`verify` dropped a certificate as soon as one of its functions had changed. An edit of one function would have lowered all 56 of Bastion, against decision 2 of the design (evidence counts per function). `cjcl pkg trust` had it right. Now the evidence runs, and if it still gives the recorded result, only the changed functions lose their level. If the result differs, nobody knows which function it comes from, and the certificate is old for all.

## Limits

- **Only small invented packages use this.** Bastion has no dependencies.
- The parity, replay and reference programs of a dependency do run without `--run-proofs`, and without a sandbox. Look at a library from strangers first.
- The audit compares hashes. It says so in its text, and in JSON as `"evidence_was_run": false`.
- Local paths only: no downloads, no versions to choose from. That is decision 6 of the design.

## Interview version

"Each of our library functions has a trust level. I added dependencies: a project says how much trust it needs, and the tool checks every function that it really uses in other libraries. An exception is possible, but it needs a written reason that shows up in the audit."

**Q: Why only the functions that are used?**
A: Because a library is mixed. I know from the code which functions can be reached, so I can be strict about those and ignore the rest.

**Q: What happens if a dependency changes something deep inside?**
A: The hash of every function above it changes, across libraries. Their certificates are old at once, and the policy fails until the evidence was run again.

**Q: Is it safe to verify a library from a stranger?**
A: Not fully. Its proofs do not run without a flag, but its test programs do, and there is no sandbox. The help text says so.
