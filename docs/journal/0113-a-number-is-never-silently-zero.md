# 0113: A number is never silently zero

- **Date:** 2026-12-31
- **Work:** fixes of wrong numbers before the rest of the Run 2 prompt, part 1; audit finding A-01
- **Claims:** C-137 (new), C-17 (was refuted, holds now)
- **Code:** `Token::int_value` and `Token::float_value` in `crates/cjc-lexer/src/lib.rs`, their callers in `crates/cjc-parser/src/lib.rs`
- **Tests:** `tests/test_number_literals.rs`

## Problem

`1000f64` was 0. So were `1.5f64` and `7i64`, although `docs/SYNTAX.md` names them as valid. The audit of Phase 0 found this, and it stayed open. The same happened to every number that could not be read:

| Literal | Before | Now |
|---|---|---|
| `1000f64`, `1.5f64`, `7i64`, `5f32` | 0 | the number |
| `9223372036854775808`, `0xFFFFFFFFFFFFFFFF` | 0 | error E0003, too large |
| `-9223372036854775808` | 0 | the smallest number |
| `3000000000i32` | 0 | error E0003, too large for `i32` |
| `1e`, `3e+` | 0 | error E0003 |
| `1.5i64` | 0 | error E0008 |
| `0x_` | 0 | error E0007 |

`cjcl check` reported none of them.

## Cause

The scanner kept the suffix in the text of the token. The conversion could not read `1000f64` as a number, and its last words were `unwrap_or(0)`. So "I cannot read this" became a number like any other.

## The change

- **The conversion returns a `Result`.** All eight places in the parser have to say what happens without a value: an error, and the program does not run.
- **The minus sign belongs to the smallest number.** 9223372036854775808 alone is too large, and with a minus it is valid. The parser looks at both together.
- `0x10f32` is a hexadecimal number, not one with a suffix.

**Two decisions:**
- `0.1f32` is not rounded to 32 bits. At run time there is one kind of float.
- `1e400` stays an infinity, as in Python and Julia. It is the nearest thing that a float can say.

Suffix errors had the code E0005, whose explanation is about block comments, and a prefix without digits had E0006, about regular expressions. They have the codes now whose explanations fit.

## Checks

- 22 literals with their values, and 381 whole numbers around the powers of two, with and without suffix; the same output in `cjc-eval`, MIR and optimized MIR.
- 18 literals that are errors now, and patterns of `match`.
- **10 planted mistakes, all caught.**
- **All 237 programs in the repository were parsed before and after.** One is newly refused: the audit's own example of broken literals.
- The certificates of `bastion` and `reduce` are renewed, because the scanner is part of the runtime hash. No recorded result changed. The proofs of `reduce` still describe the code: neither the accumulator nor the tree changed.
- **Full suite** on Windows: 13,305 passed, 0 failed, 125 ignored.

## Limits

- `cjcl check` refuses `let x: f32 = 1.5f32`, because it takes every float literal for an `f64`. It did so before, and it is not fixed here.

## Interview version

"In our language, `1000f64` was zero. The converter could not read the suffix and fell back to 0 instead of failing. I made it return an error type, so every caller has to handle the failure, and then checked every existing program for changes."

**Q: Why did no test find it?**
A: One test read `100i64`, but checked only that it is a number token, never its value. And comparing the two executors cannot find it, because both got the same wrong number.

**Q: Why is a default of 0 worse than a crash?**
A: Zero is a normal value. The program goes on, and the wrong result shows up far away or never.

**Q: What is special about the smallest integer?**
A: Its size is one more than the largest positive number. Read without the minus, it does not fit.
