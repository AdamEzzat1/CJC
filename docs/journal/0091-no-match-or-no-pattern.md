# 0091: No match, or no pattern?

- **Date:** 2026-12-27
- **Work:** Run 2 ecosystem prompt, Phase 0, second half of RGX-1
- **Design:** `docs/program/REGEX-ERRORS-DESIGN.md` (approved)
- **Claims:** C-113
- **Code:** `crates/cjc-regex/src/lib.rs` (`Regex`), `crates/cjc-parser/src/lib.rs`, `cjc_runtime::builtins::compile_regex`, both executors
- **Tests:** `tests/test_regex_errors.rs`

## Problem

A regex pattern that does not compile counted as "no match". `"abc" ~= /(abc/` was `false`, and `"abc" !~ /(abc/` was `true`. A typo gave a normal-looking answer. The engine knew the reason, but `is_match` and the other functions turned the error into `false`, nothing or 0.

Some patterns compiled and did not mean what they say. Compiling stopped at a `)` without `(` and ignored the rest, so `/a)zzz/` matched every text with an `a`. `[z-a]` matched nothing. Unknown flags were ignored, so swapped arguments gave "no match".

## The change

- **Literals:** the parser compiles `/.../` and reports E0006 with the reason. `run`, `check` and the language server see the same error.
- **Strings:** the 8 builtins that take a pattern give a runtime error with their name and the reason. `~=` and `!~` check too, for a value that Rust code built.
- **A `)` without `(`, a range in the wrong order and an unknown flag** are errors.
- **Rust API:** `Regex::new` returns the reason. The old functions keep "no match", as existing callers use them.

**This changes behaviour:** programs with a broken pattern stop with an error. A broken literal stops the program even if its line never runs.

**Not in the design, added:** with the flag `x`, blanks and comments are allowed, but a blank before `)`, `|`, a quantifier or the end made the pattern fail. Nobody saw it, because it looked like "no match". With the new error, a valid pattern would have been called broken. These patterns work now.

**Rejected:** a runtime error for literals too. The typo would show up when the line runs, which may be never in a test. **Rejected:** a new return value for "broken pattern". Every caller would have to check it.

## Checks

- 22 broken patterns in 9 builtins, in both executors: an error with the same text. The same patterns as literals: E0006 at the right place.
- Old against new engine, random patterns, 796,224 searched texts: 72,384 patterns with equal results in all functions. 33,115 patterns are refused that were accepted: all have a stray `)` or a wrong range. 5,684 are accepted that were refused: all use `x`. Run once, not part of the test suite.
- The existing regex tests pass unchanged.
- 13 planted mistakes: 12 were caught at once, the last one after a test was added (the parser must check a literal with its own flags).
- Full suite: 13,146 passed, 0 failed, 125 ignored. One test and the E0006 help page were finished after the suite had started; the tests that cover them were run again.

## Found, not changed

- `str_replace` and `str_split` take plain text, `str_replace_all` takes a regex. `str_replace("a1b2", "[0-9]", "-")` changes nothing.
- An unknown escape matches the letter: `\q` matches `q`, and `\1` matches the digit 1, not group 1.
- Deeply nested patterns can still overflow a small stack (journal 0088). The parser compiles literals now, so this also holds for Rust code that parses a program on a small stack. `cjcl` works up to 2,040 nested groups, close to the limit of 4,096 bytes for a pattern.

## Interview version

"In our language a broken regex looked like a regex that did not match. The engine returned an error, and one line turned it into false. Now a broken literal is a compile error, and a broken pattern in a string is a runtime error. That also showed a second bug: in the mode that allows blanks, some valid patterns had never worked, and nobody could tell."

**Q: Why a compile error for literals?**
A: A literal cannot change while the program runs, so everything is known before. The user gets the position, and does not need a test that reaches the line.

**Q: How did you find the patterns that compiled but meant something else?**
A: I tried a table of broken patterns and looked at the ones that were accepted. A single `)` was accepted and matched four times in three letters. The parser stopped there and nobody asked if the pattern was finished.

**Q: Why keep the old Rust functions?**
A: Changing them would break callers and tests that rely on them. The new type gives the error, and the old functions are now one line each on top of it.
