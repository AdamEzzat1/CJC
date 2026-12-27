# 0087: Data that points outside itself

- **Date:** 2026-12-27
- **Work:** Run 2 ecosystem prompt, Phase 0, SNAP-3
- **Claims:** C-109
- **Code:** `crates/cjc-snap/src/decode.rs`, `SnapError::InvalidData` in `crates/cjc-snap/src/lib.rs`
- **Tests:** `crates/cjc-snap/tests/decode_invalid_indices.rs`

## Problem

A categorical column is stored as a list of categories and one number per row. If a number had no category, the decoder used an empty text. Damaged data became plausible data, and nobody was told. The code was there twice: for a single column and for a column of a data frame.

Sparse matrices had a similar gap. The decoder accepted any row offsets and column indices, and the first use, such as `to_dense`, panicked.

## The change

Both are now errors of a new kind, `SnapError::InvalidData`, with a description. The two copies of the category code are one helper. For a sparse matrix the decoder checks that the row offsets start at 0, never go down and end at the number of entries, and that every column is inside the matrix.

**This changes behaviour:** damaged data that used to load is refused. Valid data decodes as before, and the format does not change. `SnapError` has one more variant, so Rust code outside this repository that matches every variant needs one more arm.

**Rejected:** turning an unknown code into a missing value (`NA`). No encoder writes such a code, so it would still hide damage.

## Checks

- 4 of the 6 new tests fail on the old decoder. The other 2 use valid data and pass on both.
- One test tries all 1,024 combinations of offsets and columns from 0 to 3 for a 2x3 matrix with 2 entries: 27 are valid and can be used, 997 are refused.
- 8 of 8 planted mistakes in the checks are caught.
- Full suite: 13,124 passed, 0 failed, 125 ignored.

## Found, not changed

- Columns that are not in order within a row are accepted. `sparse_add` merges rows and expects order, so it could give a wrong result. This was read in the code, not run. `SparseCsr::from_coo` always sorts.
- A sparse matrix may claim a very large number of columns, which is legal; `to_dense` then asks for that much memory.
- A data frame without columns keeps whatever row count the file claims.

## Interview version

"Our decoder replaced an unknown category with an empty string. That is worse than a crash, because the program goes on with wrong data. I made it an error. The same decoder accepted sparse matrices whose indices pointed outside the matrix, so I check the four facts that all later code relies on, once, where the data comes in."

**Q: Why not keep loading and only warn?**
A: The program cannot tell a real empty category from a damaged one afterwards. Only the decoder knows.

**Q: Why check in the decoder and not in `to_dense`?**
A: Many functions index the matrix. One check at the entrance covers all of them and costs one pass over data that was just read anyway.

**Q: How do you know the check is not too strict?**
A: For small matrices I tried every combination and compared the decision with a separately written rule. Empty rows are the case that a careless check would refuse, and one planted mistake does exactly that.
