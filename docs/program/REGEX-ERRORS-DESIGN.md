# Design: a broken regex pattern is an error

- **Date:** 2026-12-27
- **Status:** approved by Adam on 2026-12-27, built (journal 0091)
- **Work:** Run 2 ecosystem prompt, Phase 0, second half of RGX-1 (first half: journal 0088)

## Problem

A pattern that does not compile counts as "no match". A typo gives a normal-looking answer. Checked today on `37854f1`; both executors give the same results:

| Program | Now |
|---|---|
| `"abc" ~= /(abc/` | `false` |
| `"abc" !~ /(abc/` | `true` |
| `str_detect("abc", "(abc")` | `false` |
| `str_extract("abc", "(abc")` | empty string |
| `regex_captures("(abc", "", "abc")` | `[]` |
| `regex_capture_count("(abc", "")` | `0` |
| `regex_explain("(abc", "")` | error, as it should be |

Three more silent cases, where the pattern compiles but does not mean what it says:

| Program | Now | Why |
|---|---|---|
| `"abc" ~= /a)zzz/` | `true` | compiling stops at a `)` without `(`; the rest is ignored |
| `"m" ~= /[z-a]/` | `false` | a range in the wrong order is empty |
| `regex_captures("b", "abc", "")` | `[]` | text and flags are swapped; unknown flags are ignored |

The help page of E0006 already says that "the regex literal is validated at compile time". Nothing does that.

## Proposal

**D1. A broken literal is a compile error.** The parser compiles the pattern of `/.../` and reports E0006 with the position and the engine's reason. `run`, `check` and the language server all use the parser, and both executors get the same error.
A program with a broken literal in a function that is never called stops working. The alternative is a runtime error only: then the typo shows up when the line runs, maybe never in a test.

**D2. A broken pattern in a string is a runtime error.** This covers `str_detect`, `str_extract`, `str_extract_all`, `str_replace_all`, `str_count`, `regex_captures`, `regex_named_capture` and `regex_capture_count`. The text is the one of `regex_explain`: ``str_detect: unclosed group `(` ``. `~=` and `!~` get the same check, for a `Regex` value that Rust code built.
No match stays what it is: `false`, an empty string or `[]`.

**D3. The three silent cases are errors too:** a `)` without `(`, a range in the wrong order, and a flag other than `i`, `g`, `m`, `s`, `x`. `\)` still matches a parenthesis.

**D4. Rust API:** a new `cjc_regex::Regex::new(pattern, flags) -> Result<Regex, String>` with the search methods. The old functions (`is_match`, `find`, ...) keep their signatures and their "no match", because existing tests and callers use them. CJC-Lang itself stops using them.

## What does not change

- Valid patterns match as before, except those in D3.
- Speed: a pattern is compiled once per call, as now. A literal is compiled one more time, when the program is parsed.
- `str_split` and `str_replace`: they do not use regexes, see below.
- Unknown escapes such as `\q` match the letter, and `\1` matches the digit 1. Refusing them would break more programs and is a separate question.

## Checks

- Every broken pattern in a table of about 20, for each of the 8 functions and 2 operators, in both executors: same error text.
- The existing regex tests pass unchanged. All patterns in the CJC programs of the repository are valid.
- Old and new engine compared on random patterns, as for RGX-1: equal except for the cases in D3.
- Planted mistakes, then the full suite.

## Found, not part of this

`str_replace` and `str_split` take plain text, while `str_replace_all` takes a regex:

| Program | Result |
|---|---|
| `str_replace("a1b2", "[0-9]", "-")` | `a1b2` |
| `str_replace_all("a1b2", "[0-9]", "-")` | `a-b-` |
| `str_replace_all("a.b", ".", "-")` | `---` |

`cjc-data` has regex versions of both, but the plain ones in `cjc-runtime` are asked first. Changing this would change results of working programs, such as `str_split(s, ".")`. It needs its own decision.
