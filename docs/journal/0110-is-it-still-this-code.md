# 0110: Is the proof still about this code?

- **Date:** 2026-12-30
- **Work:** Run 2 ecosystem prompt, Phase B, library 1, between steps R3 and R4
- **Claim:** C-129 (scope amended)
- **Code:** `renewed` in `crates/cjc-cli/src/pkg/verify.rs`
- **Tests:** `a_proof_is_not_renewed_for_another_runtime` in `tests/test_pkg_verify.rs`

## Problem

The proof for `sum_exact` is about a model of Rust code. The certificate names the hash of the library's function and the hash of the whole Rust runtime. When the function changed, `cjcl pkg verify --write` refused to renew a proof. When the runtime changed, it renewed the proof without a word.

So someone could change the accumulator, run `--write`, and the label Proven-Model would stay, although the model describes the old code.

## The change

`--write` renews a proof (`lean`, `z3`, `bound`) only for the same functions **and** the same runtime. Otherwise it says:

```
not renewed: certs/lean_sum.toml: the runtime changed. If the proof still describes it, write its hash from `cjcl pkg hash` into the certificate
```

Writing the hash by hand is the statement of a person: "I compared them." Parity, replay, tests and Scholium are renewed as before, because they run the code itself.

**Behaviour that changes:** each change of a runtime crate needs a new hash in each certificate of a proof. Today there are two, both in `lib/reduce`.

## Checks

- The new test fails on the old code. It uses a certificate with the hash of another runtime.
- Two planted mistakes, both caught: the comparison turned around, and the rule applied to all kinds.
- Full suite: 13294 passed, 0 failed, 125 ignored.

## Limits

- The tool cannot see whether the person really compared anything. The diff of the certificate shows only that somebody wrote the hash.
- The hash covers 28 crates. Most changes there have nothing to do with the accumulator, and they need the step too. If it becomes a habit that nobody thinks about, the certificate should name the files that the model describes.

## Interview version

"A proof about a model says nothing about the code if the code moves on. Our tool noticed that when a library function changed, but not when the Rust runtime below it changed. Now it stops in both cases and asks a person to confirm that the model still fits."

**Q: Why can the tool not decide it?**
A: The proof is as true as before. Whether the model still describes the code is a question about meaning, and that needs a person or a stronger tool.

**Q: Why not accept it when the tests still pass?**
A: The tests compare 344 cases. The proof claims all of them. The gap between the two is what the person looks at.

**Q: What does it cost?**
A: One line in each certificate of a proof after each change of the runtime.
