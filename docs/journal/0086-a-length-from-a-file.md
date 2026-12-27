# 0086: A length from a file

- **Date:** 2026-12-27
- **Work:** Run 2 ecosystem prompt, Phase 0, SNAP-2
- **Claims:** C-108
- **Code:** `crates/cjc-snap/src/persist.rs` (`snap_load`)
- **Tests:** `crates/cjc-snap/tests/decode_untrusted_lengths.rs`

## Problem

A `.snap` file says in its header how many data bytes follow. `snap_load` checked `file size < 48 + length`. For a length near the largest 64-bit number the sum starts again at 0, the check passes, and the program panics. A damaged or malicious file could stop any program that loads it.

## The change

The length is compared with the number of bytes that are left after the header. Nothing is added, so nothing can overflow. The number stays 64 bits wide until it is known to fit, so a 32-bit machine does not cut it off either. The error text is the same as before.

## Checks

- The new test uses eight wrong lengths for each of the two file versions, among them the one for which the old sum is exactly 0. It also loads the unchanged file, and files whose length is too small. It fails on the old code in debug builds ("attempt to add with overflow") and in release builds ("slice index starts at 48 but ends at 0").
- 3 of 3 planted mistakes in the check are caught.
- Full suite: 13,118 passed, 0 failed, 125 ignored.

## Found, not changed

- **Sparse matrices are not checked.** `snap_decode` accepts a 1x1 matrix with an entry in column 9; `to_dense` then panics.
- **`tensor_snap::decode_list` (`cjc-runtime`)** reserves memory for the number of tensors that the file claims, and computes `8 * numel`, which can overflow.
- **`cjc-cana-compress`** reserves memory for claimed lengths in `lossless_trace.rs` and `motif_dictionary.rs`.
- SNAP-3 confirmed: a category code without a level becomes an empty text.

The second and third were read in the code, not run.

## Interview version

"Our file loader trusted a length from the file. It added the header size before the check, and for a huge length the addition wrapped around to zero, so the check passed and the program crashed. I turned the comparison around: is the length larger than the bytes I have left? That needs no addition."

**Q: Rust checks bounds. Why is this still a problem?**
A: It is no memory error, but a panic. A server that loads such a file stops, where it should report an error.

**Q: Why test both debug and release?**
A: Overflow panics in debug and wraps in release. They fail in different places, and a fix could cover only one.

**Q: How do you find more of these?**
A: Search for every number read from a file and look at the first arithmetic or allocation that uses it. That gave three more places.
