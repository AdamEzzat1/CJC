# 0088: A limit that came too late

- **Date:** 2026-12-27
- **Work:** Run 2 ecosystem prompt, Phase 0, RGX-1 (the limit; swallowed errors are still open, see below)
- **Claims:** C-110
- **Code:** `crates/cjc-regex/src/lib.rs` (`check_room_for`, `clone_from_snapshot`)
- **Tests:** `crates/cjc-regex/tests/node_limit.rs`, `crates/cjc-regex/tests/node_limit_memory.rs`

## Problem

A compiled pattern may have at most 65,536 nodes. `{n}` copies its part of the pattern n times, and nested counts multiply. The limit was checked after all copies were made. `a{99999999999}`, 14 bytes, asked for memory until the process was aborted.

## The change

The compiler checks the limit before each copy. Nodes are never removed, so a pattern that is too large in the middle is too large at the end: exactly the same patterns are refused, only earlier. The error text no longer gives the full size, because the size is no longer computed: "NFA too large: more than 65536 nodes".

| Pattern | Peak memory before | after |
|---|---:|---:|
| `((a{100}){100}){10}` | 16.5 MB | 5.3 MB |
| `((a{100}){100}){100}` | 121.5 MB | 5.3 MB |
| `((a{1000}){1000}){1000}` | aborted at a 600 MB cap | 3.9 MB |
| `a{99999999999}` | aborted at a 600 MB cap | 3.8 MB |

Release build, counting allocator, 2026-12-27.

## Checks

- The memory test fails on the old code (127 MB against a bound of 16 MB). It counts its own allocations and starts with a pattern that is harmless on the old code.
- The boundary tests pass on the old and the new code: exactly 65,536 nodes are accepted, one more is refused.
- Old and new were compared on 17,115 random patterns: 13,087 accepted with the same compiled form, 4,028 refused by both, and 41,820 searches with the same results. The comparison was run once and is not part of the test suite.
- 6 planted mistakes: 4 were caught at once, one after a test was added. The last one stops one copy later. It accepts the same patterns and memory stays bounded, so it is no mistake that matters.
- Full suite: 13,128 passed, 0 failed, 125 ignored. One assertion in `node_limit.rs` was added after the suite had started; the regex tests were run again with it.

## Found, not changed

- **Invalid patterns are silent.** `"abc" ~= /(abc/` is `false`, `str_detect` gives `false`, `regex_captures` gives `[]`, `regex_capture_count` gives 0. Only `regex_explain` reports the error. An error instead would change the language, so this waits for a decision.
- **Stack overflow on a small stack.** With a 1 MB stack, `find_captures` with `(?:a?){5000}` and a pattern with 2,000 nested groups abort the process. CJC programs run on a large stack: 16,000 optional parts and 1,500 nested groups worked there. Rust code that calls the crate directly is affected.

## Interview version

"Our regex compiler had a size limit, but it looked at the size after building everything. Fourteen bytes were enough to run out of memory. I moved the check in front of each copy. Because the compiler only ever adds, the early check gives the same answer as the late one, and I confirmed that on 17,000 random patterns."

**Q: How do you test for a memory problem without causing one?**
A: The test counts its own allocations and starts with a pattern that needs 120 MB on the old code. That fails the bound clearly and harms nothing. The patterns without an end come after it.

**Q: Why not compute the final size first?**
A: That needs a second reading of the pattern that must agree with the compiler in every detail. The check before each copy is one line and uses the real count.

**Q: One planted mistake survived. Why is that fine?**
A: It accepts the same patterns and uses at most one more copy. A test against it would test the exact memory use, not the behaviour that we promise.
