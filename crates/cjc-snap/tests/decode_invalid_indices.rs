//! SNAP-3: `snap_decode` must reject data that points outside itself.
//!
//! A category code without a level used to decode as an empty text, so damaged
//! data became plausible data. A sparse matrix was accepted with any row
//! offsets and column indices, and the first use of it panicked.

use cjc_runtime::{SparseCsr, Value};
use cjc_snap::{
    encode_categorical, encode_dataframe, encode_sparse_csr, snap_decode, snap_decode_v2,
    DataFrameColumnData, SnapError,
};

fn categorical(levels: &[&str], codes: &[u32]) -> Vec<u8> {
    let levels: Vec<String> = levels.iter().map(|s| s.to_string()).collect();
    let mut buf = Vec::new();
    encode_categorical(&levels, codes, &mut buf);
    buf
}

fn dataframe(levels: &[&str], codes: &[u32]) -> Vec<u8> {
    let levels: Vec<String> = levels.iter().map(|s| s.to_string()).collect();
    let mut buf = Vec::new();
    encode_dataframe(
        &["c"],
        &[cjc_snap::encode::COL_TYPE_CATEGORICAL],
        &[DataFrameColumnData::Categorical { levels: &levels, codes }],
        codes.len(),
        &mut buf,
    );
    buf
}

fn sparse(nrows: usize, ncols: usize, offsets: &[usize], cols: &[usize], vals: &[f64]) -> Vec<u8> {
    let mut buf = Vec::new();
    encode_sparse_csr(nrows, ncols, offsets, cols, vals, &mut buf);
    buf
}

/// The payload is an `InvalidData` error whose text contains `text`, with and
/// without the v2 header.
fn assert_invalid(bytes: &[u8], text: &str) {
    let v2 = [b"CJS\x01\x02\x00".as_slice(), bytes].concat();
    match snap_decode(bytes) {
        Err(e @ SnapError::InvalidData(_)) => {
            assert!(e.to_string().contains(text), "wrong text: {e}")
        }
        other => panic!("expected InvalidData ({text}), got {other:?}"),
    }
    assert!(matches!(snap_decode_v2(&v2), Err(SnapError::InvalidData(_))));
}

fn strings(v: &Value) -> Vec<String> {
    match v {
        Value::Array(a) => a
            .iter()
            .map(|x| match x {
                Value::String(s) => s.to_string(),
                other => panic!("expected a string, got {other:?}"),
            })
            .collect(),
        other => panic!("expected an array, got {other:?}"),
    }
}

#[test]
fn snap3_category_code_without_a_level_is_an_error() {
    let text = "category code";
    for encode in [categorical as fn(&[&str], &[u32]) -> Vec<u8>, dataframe] {
        assert_invalid(&encode(&["a", "b"], &[0, 2]), text); // one too many
        assert_invalid(&encode(&["a", "b"], &[u32::MAX, 0]), text);
        assert_invalid(&encode(&[], &[0]), text); // no levels at all
    }
}

#[test]
fn snap3_valid_categories_still_decode() {
    // The last level, and a level that really is the empty text.
    let (levels, codes) = (["a", "", "c"], [2, 1, 0, 2]);
    let want = ["c", "", "a", "c"];
    assert_eq!(strings(&snap_decode(&categorical(&levels, &codes)).unwrap()), want);
    match snap_decode(&dataframe(&levels, &codes)).unwrap() {
        Value::Struct { fields, .. } => assert_eq!(strings(&fields["c"]), want),
        other => panic!("expected a struct, got {other:?}"),
    }
    // No rows need no levels.
    assert!(strings(&snap_decode(&categorical(&[], &[])).unwrap()).is_empty());
}

#[test]
fn snap3_sparse_column_outside_the_matrix_is_an_error() {
    let text = "column index";
    assert_invalid(&sparse(1, 1, &[0, 1], &[9], &[1.0]), text);
    assert_invalid(&sparse(2, 3, &[0, 1, 2], &[2, 3], &[1.0, 2.0]), text); // one too many
    assert_invalid(&sparse(1, 0, &[0, 1], &[0], &[1.0]), text); // no columns
    assert_invalid(&sparse(1, 1, &[0, 1], &[usize::MAX], &[1.0]), text);
}

#[test]
fn snap3_sparse_row_offsets_must_describe_the_entries() {
    let text = "row offsets";
    let (c, v) = ([0, 1], [1.0, 2.0]);
    assert_invalid(&sparse(2, 2, &[1, 1, 2], &c, &v), text); // does not start at 0
    assert_invalid(&sparse(2, 2, &[0, 1, 3], &c, &v), text); // ends after the entries
    assert_invalid(&sparse(2, 2, &[0, 1, 1], &c, &v), text); // ends before the last entry
    assert_invalid(&sparse(3, 2, &[0, 2, 1, 2], &c, &v), text); // goes down
    assert_invalid(&sparse(3, 2, &[0, 9, 2, 2], &c, &v), text); // too large in the middle
    assert_invalid(&sparse(0, 2, &[2], &c, &v), text); // entries without rows
}

fn decode_sparse(bytes: &[u8]) -> SparseCsr {
    match snap_decode(bytes).unwrap() {
        Value::SparseTensor(s) => *s,
        other => panic!("expected a sparse matrix, got {other:?}"),
    }
}

#[test]
fn snap3_valid_sparse_matrices_still_decode() {
    // Empty first and last rows, and an entry in the last column.
    let s = decode_sparse(&sparse(4, 3, &[0, 0, 2, 3, 3], &[0, 2, 1], &[1.0, 2.0, 3.0]));
    assert_eq!(s.row_offsets, [0, 0, 2, 3, 3]);
    assert_eq!(s.to_dense().to_vec(), [0.0, 0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0]);
    // No entries, and no rows.
    assert_eq!(decode_sparse(&sparse(2, 2, &[0, 0, 0], &[], &[])).nnz(), 0);
    assert_eq!(decode_sparse(&sparse(0, 0, &[0], &[], &[])).nrows, 0);
}

/// Every small matrix that decodes can be used without a panic, and every one
/// that is refused breaks one of the rules.
#[test]
fn snap3_all_small_sparse_matrices() {
    let (mut accepted, mut refused) = (0, 0);
    for n in 0..4usize.pow(5) {
        let d = |i: u32| n / 4usize.pow(i) % 4;
        let (offsets, cols) = ([d(0), d(1), d(2)], [d(3), d(4)]);
        let valid = offsets[0] == 0
            && offsets[0] <= offsets[1]
            && offsets[1] <= offsets[2]
            && offsets[2] == 2
            && cols.iter().all(|&c| c < 3);
        match snap_decode(&sparse(2, 3, &offsets, &cols, &[1.0, 2.0])) {
            Ok(Value::SparseTensor(s)) => {
                assert!(valid, "accepted {offsets:?} {cols:?}");
                s.to_dense();
                s.matvec(&[1.0, 2.0, 3.0]).unwrap();
                accepted += 1;
            }
            Err(SnapError::InvalidData(_)) => {
                assert!(!valid, "refused {offsets:?} {cols:?}");
                refused += 1;
            }
            other => panic!("{offsets:?} {cols:?}: {other:?}"),
        }
    }
    // Middle offset 0, 1 or 2; two columns out of three each.
    assert_eq!((accepted, refused), (27, 997));
}
