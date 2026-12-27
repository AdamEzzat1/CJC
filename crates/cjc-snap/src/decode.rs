//! Decoding of canonically-encoded CJC values.
//!
//! Reads the binary format produced by `encode::snap_encode` and reconstructs
//! a `Value`. Returns `SnapError` on malformed input.

use std::collections::BTreeMap;
use std::rc::Rc;
use std::cell::RefCell;

use cjc_runtime::value::Bf16;
use cjc_runtime::complex::ComplexF64;
use cjc_runtime::f16::F16;
use cjc_runtime::{Tensor, Value};

use crate::encode::*;
use crate::SnapError;

// ---------------------------------------------------------------------------
// Cursor -- a simple reader over a byte slice
// ---------------------------------------------------------------------------

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Cursor { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    /// A `Vec` capacity for `count` elements that each take at least
    /// `min_bytes` of the remaining input.
    ///
    /// Counts come from the payload, so they are untrusted: a few bytes can
    /// claim billions of elements, and an allocation failure aborts the
    /// process (it is not a panic). The count is therefore only a hint,
    /// capped by how many elements the rest of the input could hold. A
    /// well-formed payload is never capped below its real size; the vector
    /// still grows if the hint is low, and decoding a short payload fails with
    /// `UnexpectedEof` when the bytes run out.
    fn capacity_hint(&self, count: usize, min_bytes: usize) -> usize {
        count.min(self.remaining() / min_bytes.max(1))
    }

    fn read_byte(&mut self) -> Result<u8, SnapError> {
        if self.pos >= self.data.len() {
            return Err(SnapError::UnexpectedEof);
        }
        let b = self.data[self.pos];
        self.pos += 1;
        Ok(b)
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], SnapError> {
        // `n > remaining` rather than `pos + n > len`: `n` comes from the
        // payload and `pos + n` can overflow.
        if n > self.remaining() {
            return Err(SnapError::UnexpectedEof);
        }
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn read_u16_le(&mut self) -> Result<u16, SnapError> {
        let bytes = self.read_bytes(2)?;
        Ok(u16::from_le_bytes(bytes.try_into().unwrap()))
    }

    fn read_u64_le(&mut self) -> Result<u64, SnapError> {
        let bytes = self.read_bytes(8)?;
        Ok(u64::from_le_bytes(bytes.try_into().unwrap()))
    }

    fn read_i64_le(&mut self) -> Result<i64, SnapError> {
        let bytes = self.read_bytes(8)?;
        Ok(i64::from_le_bytes(bytes.try_into().unwrap()))
    }

    fn read_f64_le(&mut self) -> Result<f64, SnapError> {
        let bits = self.read_u64_le()?;
        Ok(cjc_repro::f64_from_bits_quiet(bits))
    }

    fn read_string(&mut self) -> Result<String, SnapError> {
        let len = self.read_u64_le()? as usize;
        let bytes = self.read_bytes(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| SnapError::Utf8Error)
    }

    fn read_raw_bytes(&mut self) -> Result<Vec<u8>, SnapError> {
        let len = self.read_u64_le()? as usize;
        let bytes = self.read_bytes(len)?;
        Ok(bytes.to_vec())
    }
}

/// Element count of a tensor shape read from the payload. An overflowing
/// product cannot describe real data, so it is an error rather than a panic
/// (or a silently wrapped size).
fn checked_numel(shape: &[usize]) -> Result<usize, SnapError> {
    shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or(SnapError::UnexpectedEof)
}

/// Decode `numel` fixed-width elements from `raw`, which must hold at least
/// `numel * width` bytes.
fn decode_fixed_width(
    raw: &[u8],
    numel: usize,
    width: usize,
    f: impl Fn(&[u8]) -> f64,
) -> Result<Vec<f64>, SnapError> {
    if numel > raw.len() / width {
        return Err(SnapError::UnexpectedEof);
    }
    Ok(raw.chunks_exact(width).take(numel).map(f).collect())
}

/// Shared by TAG_TYPED_TENSOR and TAG_CHUNKED_TENSOR: convert raw element
/// bytes of dtype `dtype_tag` to f64.
fn typed_raw_to_f64(dtype_tag: u8, raw: &[u8], numel: usize) -> Result<Vec<f64>, SnapError> {
    match dtype_tag {
        0 => decode_fixed_width(raw, numel, 8, |b| cjc_repro::f64_from_bits_quiet(u64::from_le_bytes(b.try_into().unwrap()))),
        1 => decode_fixed_width(raw, numel, 4, |b| cjc_repro::quiet_nan(f32::from_bits(u32::from_le_bytes(b.try_into().unwrap())) as f64)),
        2 => decode_fixed_width(raw, numel, 8, |b| i64::from_le_bytes(b.try_into().unwrap()) as f64),
        3 => decode_fixed_width(raw, numel, 4, |b| i32::from_le_bytes(b.try_into().unwrap()) as f64),
        4 => Ok(raw.iter().take(numel).map(|&b| b as f64).collect()),
        _ => {
            // Other dtypes (Bool, Bf16, F16, Complex) fall back to f64 zeros.
            // Each of them takes at least one byte per element, so a payload
            // with fewer raw bytes than elements cannot be a real tensor;
            // without this check a 30-byte payload could request a
            // terabyte-sized zero fill.
            if numel > raw.len() {
                return Err(SnapError::UnexpectedEof);
            }
            Ok(vec![0.0f64; numel])
        }
    }
}

/// Read category levels: `[n_levels: u32][level strings]`.
fn read_levels(cursor: &mut Cursor<'_>) -> Result<Vec<String>, SnapError> {
    let bytes = cursor.read_bytes(4)?;
    let n_levels = u32::from_le_bytes(bytes.try_into().unwrap()) as usize;
    // Each level is at least its 8-byte length prefix.
    let mut levels = Vec::with_capacity(cursor.capacity_hint(n_levels, 8));
    for _ in 0..n_levels {
        levels.push(cursor.read_string()?);
    }
    Ok(levels)
}

/// Read `n_rows` category codes (u32 each) and return the level of each row.
/// A code without a level is an error: it can only come from damaged data.
fn read_coded_rows(
    cursor: &mut Cursor<'_>,
    levels: &[String],
    n_rows: usize,
) -> Result<Vec<Value>, SnapError> {
    let mut rows = Vec::with_capacity(cursor.capacity_hint(n_rows, 4));
    for _ in 0..n_rows {
        let bytes = cursor.read_bytes(4)?;
        let code = u32::from_le_bytes(bytes.try_into().unwrap());
        let level = levels.get(code as usize).ok_or_else(|| {
            SnapError::InvalidData(format!("category code {code}, but there are {} levels", levels.len()))
        })?;
        rows.push(Value::String(Rc::new(level.clone())));
    }
    Ok(rows)
}

/// Check what every user of a CSR matrix relies on when it indexes: the row
/// offsets start at 0, never go down and end at the number of entries, and
/// every column is inside the matrix.
fn check_csr(row_offsets: &[usize], col_indices: &[usize], ncols: usize) -> Result<(), SnapError> {
    let nnz = col_indices.len();
    if row_offsets.first() != Some(&0)
        || row_offsets.last() != Some(&nnz)
        || row_offsets.windows(2).any(|w| w[0] > w[1])
    {
        return Err(SnapError::InvalidData(format!(
            "sparse row offsets must rise from 0 to the number of entries ({nnz})"
        )));
    }
    if let Some(col) = col_indices.iter().find(|&&c| c >= ncols) {
        return Err(SnapError::InvalidData(format!(
            "sparse column index {col}, but there are {ncols} columns"
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Public decoder
// ---------------------------------------------------------------------------

/// Decode a byte slice produced by [`snap_encode`](crate::snap_encode) back
/// into a CJC [`Value`] (v1 format).
///
/// Reads the tag byte at the start of `data` and recursively reconstructs
/// the value tree. All container types (arrays, structs, maps, etc.) are
/// decoded depth-first.
///
/// # Arguments
///
/// * `data` - A byte slice containing a v1-encoded snap payload.
///
/// # Errors
///
/// Returns [`SnapError::InvalidTag`] for unrecognized tag bytes,
/// [`SnapError::UnexpectedEof`] when the stream is truncated,
/// [`SnapError::Utf8Error`] for invalid string data, or
/// [`SnapError::InvalidData`] for category codes or sparse matrix indices
/// that point outside the data.
pub fn snap_decode(data: &[u8]) -> Result<Value, SnapError> {
    let mut cursor = Cursor::new(data);
    let value = decode_value(&mut cursor)?;
    Ok(value)
}

fn decode_value(cursor: &mut Cursor<'_>) -> Result<Value, SnapError> {
    let tag = cursor.read_byte()?;
    match tag {
        TAG_VOID => Ok(Value::Void),
        TAG_NA => Ok(Value::Na),

        TAG_INT => {
            let v = cursor.read_i64_le()?;
            Ok(Value::Int(v))
        }

        TAG_FLOAT => {
            let v = cursor.read_f64_le()?;
            Ok(Value::Float(v))
        }

        TAG_BOOL => {
            let b = cursor.read_byte()?;
            Ok(Value::Bool(b != 0))
        }

        TAG_STRING => {
            let s = cursor.read_string()?;
            Ok(Value::String(Rc::new(s)))
        }

        TAG_BYTES => {
            let data = cursor.read_raw_bytes()?;
            Ok(Value::Bytes(Rc::new(RefCell::new(data))))
        }

        TAG_BYTESLICE => {
            let data = cursor.read_raw_bytes()?;
            Ok(Value::ByteSlice(Rc::new(data)))
        }

        TAG_STRVIEW => {
            let data = cursor.read_raw_bytes()?;
            // Validate UTF-8
            if std::str::from_utf8(&data).is_err() {
                return Err(SnapError::Utf8Error);
            }
            Ok(Value::StrView(Rc::new(data)))
        }

        TAG_U8 => {
            let v = cursor.read_byte()?;
            Ok(Value::U8(v))
        }

        TAG_ARRAY => {
            let len = cursor.read_u64_le()? as usize;
            // Each element is at least its 1-byte tag.
            let mut elems = Vec::with_capacity(cursor.capacity_hint(len, 1));
            for _ in 0..len {
                elems.push(decode_value(cursor)?);
            }
            Ok(Value::Array(Rc::new(elems)))
        }

        TAG_TUPLE => {
            let len = cursor.read_u64_le()? as usize;
            let mut elems = Vec::with_capacity(cursor.capacity_hint(len, 1));
            for _ in 0..len {
                elems.push(decode_value(cursor)?);
            }
            Ok(Value::Tuple(Rc::new(elems)))
        }

        TAG_STRUCT => {
            let name = cursor.read_string()?;
            let count = cursor.read_u64_le()? as usize;
            let mut fields = BTreeMap::new();
            for _ in 0..count {
                let key = cursor.read_string()?;
                let val = decode_value(cursor)?;
                fields.insert(key, val);
            }
            Ok(Value::Struct { name, fields })
        }

        TAG_TENSOR => {
            let ndim = cursor.read_u64_le()? as usize;
            let mut shape = Vec::with_capacity(cursor.capacity_hint(ndim, 8));
            for _ in 0..ndim {
                shape.push(cursor.read_u64_le()? as usize);
            }
            let numel = checked_numel(&shape)?;
            let mut data = Vec::with_capacity(cursor.capacity_hint(numel, 8));
            for _ in 0..numel {
                data.push(cursor.read_f64_le()?);
            }
            let tensor = Tensor::from_vec(data, &shape)
                .map_err(|_| SnapError::UnexpectedEof)?;
            Ok(Value::Tensor(tensor))
        }

        TAG_ENUM => {
            let enum_name = cursor.read_string()?;
            let variant = cursor.read_string()?;
            let count = cursor.read_u64_le()? as usize;
            let mut fields = Vec::with_capacity(cursor.capacity_hint(count, 1));
            for _ in 0..count {
                fields.push(decode_value(cursor)?);
            }
            Ok(Value::Enum {
                enum_name,
                variant,
                fields,
            })
        }

        TAG_BF16 => {
            let bits = cursor.read_u16_le()?;
            Ok(Value::Bf16(Bf16(bits)))
        }

        TAG_F16 => {
            let bits = cursor.read_u16_le()?;
            Ok(Value::F16(F16(bits)))
        }

        TAG_COMPLEX => {
            let re = cursor.read_f64_le()?;
            let im = cursor.read_f64_le()?;
            Ok(Value::Complex(ComplexF64 { re, im }))
        }

        TAG_MAP => {
            let count = cursor.read_u64_le()? as usize;
            let map = cjc_runtime::DetMap::new();
            let map_ref = Rc::new(RefCell::new(map));
            for _ in 0..count {
                let key = decode_value(cursor)?;
                let val = decode_value(cursor)?;
                map_ref.borrow_mut().insert(key, val);
            }
            Ok(Value::Map(map_ref))
        }

        TAG_TYPED_TENSOR => {
            let dtype_tag = cursor.read_byte()?;
            let ndim = cursor.read_u64_le()? as usize;
            let mut shape = Vec::with_capacity(cursor.capacity_hint(ndim, 8));
            for _ in 0..ndim {
                shape.push(cursor.read_u64_le()? as usize);
            }
            let byte_len = cursor.read_u64_le()? as usize;
            let raw_bytes = cursor.read_bytes(byte_len)?;

            // Convert typed tensor back to f64 Tensor based on dtype_tag
            let numel = checked_numel(&shape)?;
            let data = typed_raw_to_f64(dtype_tag, raw_bytes, numel)?;
            let tensor = Tensor::from_vec(data, &shape)
                .map_err(|_| SnapError::UnexpectedEof)?;
            Ok(Value::Tensor(tensor))
        }

        TAG_SPARSE_CSR => {
            let _dtype_tag = cursor.read_byte()?;
            let nrows = cursor.read_u64_le()? as usize;
            let ncols = cursor.read_u64_le()? as usize;
            let nnz = cursor.read_u64_le()? as usize;
            // Read row_ptr
            let mut row_ptr = Vec::with_capacity(cursor.capacity_hint(nrows.saturating_add(1), 8));
            for _ in 0..=nrows {
                row_ptr.push(cursor.read_u64_le()? as usize);
            }
            // Read col_idx
            let mut col_idx = Vec::with_capacity(cursor.capacity_hint(nnz, 8));
            for _ in 0..nnz {
                col_idx.push(cursor.read_u64_le()? as usize);
            }
            // Read values
            let mut values = Vec::with_capacity(cursor.capacity_hint(nnz, 8));
            for _ in 0..nnz {
                values.push(cursor.read_f64_le()?);
            }
            check_csr(&row_ptr, &col_idx, ncols)?;
            let sparse = cjc_runtime::SparseCsr { nrows, ncols, row_offsets: row_ptr, col_indices: col_idx, values };
            Ok(Value::SparseTensor(Box::new(sparse)))
        }

        TAG_CATEGORICAL => {
            // Decode categorical as an array of strings (mapping codes back to levels)
            let levels = read_levels(cursor)?;
            let n_rows = cursor.read_u64_le()? as usize;
            let strings = read_coded_rows(cursor, &levels, n_rows)?;
            Ok(Value::Array(Rc::new(strings)))
        }

        TAG_SCHEMA => {
            // Decode schema as a struct with field descriptions
            let n_fields = {
                let bytes = cursor.read_bytes(4)?;
                u32::from_le_bytes(bytes.try_into().unwrap()) as usize
            };
            let mut fields = BTreeMap::new();
            for _ in 0..n_fields {
                let name = cursor.read_string()?;
                let type_tag = cursor.read_byte()?;
                fields.insert(name, Value::Int(type_tag as i64));
            }
            Ok(Value::Struct { name: "Schema".to_string(), fields })
        }

        TAG_CHUNKED_TENSOR => {
            let dtype_tag = cursor.read_byte()?;
            let ndim = cursor.read_u64_le()? as usize;
            let mut shape = Vec::with_capacity(cursor.capacity_hint(ndim, 8));
            for _ in 0..ndim {
                shape.push(cursor.read_u64_le()? as usize);
            }
            let _chunk_size = cursor.read_u64_le()? as usize;
            let n_chunks = cursor.read_u64_le()? as usize;

            // Reassemble raw bytes from chunks, verifying per-chunk hashes
            let mut raw_bytes = Vec::new();
            for _ in 0..n_chunks {
                let chunk_len = cursor.read_u64_le()? as usize;
                let expected_hash_bytes = cursor.read_bytes(32)?;
                let mut expected_hash = [0u8; 32];
                expected_hash.copy_from_slice(expected_hash_bytes);
                let chunk_data = cursor.read_bytes(chunk_len)?;

                // Verify chunk integrity
                let actual_hash = crate::sha256(chunk_data);
                if actual_hash != expected_hash {
                    return Err(SnapError::HashMismatch {
                        expected: expected_hash,
                        actual: actual_hash,
                    });
                }
                raw_bytes.extend_from_slice(chunk_data);
            }

            // Convert raw bytes to f64 Tensor (same logic as TAG_TYPED_TENSOR)
            let numel = checked_numel(&shape)?;
            let data = typed_raw_to_f64(dtype_tag, &raw_bytes, numel)?;
            let tensor = Tensor::from_vec(data, &shape)
                .map_err(|_| SnapError::UnexpectedEof)?;
            Ok(Value::Tensor(tensor))
        }

        TAG_DATAFRAME => {
            let n_cols = {
                let bytes = cursor.read_bytes(4)?;
                u32::from_le_bytes(bytes.try_into().unwrap()) as usize
            };
            let n_rows = cursor.read_u64_le()? as usize;

            // Decode each column into a Value::Array, then build a struct
            let mut col_entries = Vec::with_capacity(cursor.capacity_hint(n_cols, 9));
            for _ in 0..n_cols {
                let col_name = cursor.read_string()?;
                let col_type = cursor.read_byte()?;

                let col_value = match col_type {
                    0 => { // Int
                        let mut vals = Vec::with_capacity(cursor.capacity_hint(n_rows, 8));
                        for _ in 0..n_rows {
                            vals.push(Value::Int(cursor.read_i64_le()?));
                        }
                        Value::Array(Rc::new(vals))
                    }
                    1 => { // Float
                        let mut vals = Vec::with_capacity(cursor.capacity_hint(n_rows, 8));
                        for _ in 0..n_rows {
                            vals.push(Value::Float(cursor.read_f64_le()?));
                        }
                        Value::Array(Rc::new(vals))
                    }
                    2 => { // Str
                        let mut vals = Vec::with_capacity(cursor.capacity_hint(n_rows, 8));
                        for _ in 0..n_rows {
                            vals.push(Value::String(Rc::new(cursor.read_string()?)));
                        }
                        Value::Array(Rc::new(vals))
                    }
                    3 => { // Bool
                        let mut vals = Vec::with_capacity(cursor.capacity_hint(n_rows, 1));
                        for _ in 0..n_rows {
                            vals.push(Value::Bool(cursor.read_byte()? != 0));
                        }
                        Value::Array(Rc::new(vals))
                    }
                    4 => { // Categorical — decode back to string array
                        let levels = read_levels(cursor)?;
                        let vals = read_coded_rows(cursor, &levels, n_rows)?;
                        Value::Array(Rc::new(vals))
                    }
                    5 => { // DateTime (epoch millis)
                        let mut vals = Vec::with_capacity(cursor.capacity_hint(n_rows, 8));
                        for _ in 0..n_rows {
                            vals.push(Value::Int(cursor.read_i64_le()?));
                        }
                        Value::Array(Rc::new(vals))
                    }
                    _ => {
                        return Err(SnapError::InvalidTag(col_type));
                    }
                };

                col_entries.push((col_name, col_value));
            }

            // Build as a Struct with column names as fields
            let mut fields = BTreeMap::new();
            let mut col_names_arr = Vec::with_capacity(col_entries.len());
            for (name, data) in col_entries {
                col_names_arr.push(Value::String(Rc::new(name.clone())));
                fields.insert(name, data);
            }
            fields.insert("__columns".to_string(), Value::Array(Rc::new(col_names_arr)));
            fields.insert("__nrows".to_string(), Value::Int(n_rows as i64));
            Ok(Value::Struct { name: "DataFrame".to_string(), fields })
        }

        other => Err(SnapError::InvalidTag(other)),
    }
}

/// Decode a v2 snap payload (with magic header and version byte).
///
/// Inspects the first 4 bytes for the [`SNAP_MAGIC`] header. If present,
/// skips the 6-byte header and decodes the inner payload. Falls back to
/// [`snap_decode`] (v1) when the magic is absent, enabling transparent
/// handling of both format versions.
///
/// # Arguments
///
/// * `data` - A byte slice containing either a v1 or v2 snap payload.
///
/// # Errors
///
/// Returns a [`SnapError`](crate::SnapError) on malformed input or
/// hash mismatches in chunked tensors.
pub fn snap_decode_v2(data: &[u8]) -> Result<Value, SnapError> {
    if data.len() >= 6 && &data[0..4] == SNAP_MAGIC {
        let _version = data[4];
        let _flags = data[5];
        // Decode payload after header
        let mut cursor = Cursor::new(&data[6..]);
        decode_value(&mut cursor)
    } else {
        // Fall back to v1 format (no header)
        snap_decode(data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::snap_encode;

    /// Round-trip helper: encode then decode, verify no error.
    fn roundtrip(value: &Value) -> Value {
        let bytes = snap_encode(value);
        snap_decode(&bytes).expect("decode failed")
    }

    #[test]
    fn test_roundtrip_void() {
        let v = roundtrip(&Value::Void);
        assert!(matches!(v, Value::Void));
    }

    #[test]
    fn test_roundtrip_int() {
        let v = roundtrip(&Value::Int(42));
        assert!(matches!(v, Value::Int(42)));
    }

    #[test]
    fn test_roundtrip_negative_int() {
        let v = roundtrip(&Value::Int(-999));
        assert!(matches!(v, Value::Int(-999)));
    }

    #[test]
    fn test_roundtrip_float() {
        let v = roundtrip(&Value::Float(3.14));
        match v {
            Value::Float(f) => assert_eq!(f, 3.14),
            _ => panic!("expected Float"),
        }
    }

    #[test]
    fn test_roundtrip_nan() {
        let v = roundtrip(&Value::Float(f64::NAN));
        match v {
            Value::Float(f) => assert!(f.is_nan()),
            _ => panic!("expected Float"),
        }
    }

    #[test]
    fn test_roundtrip_bool() {
        assert!(matches!(roundtrip(&Value::Bool(true)), Value::Bool(true)));
        assert!(matches!(roundtrip(&Value::Bool(false)), Value::Bool(false)));
    }

    #[test]
    fn test_roundtrip_string() {
        let orig = Value::String(Rc::new("hello world".to_string()));
        let decoded = roundtrip(&orig);
        match decoded {
            Value::String(s) => assert_eq!(s.as_str(), "hello world"),
            _ => panic!("expected String"),
        }
    }

    #[test]
    fn test_roundtrip_array() {
        let orig = Value::Array(Rc::new(vec![
            Value::Int(1),
            Value::Float(2.0),
            Value::Bool(true),
        ]));
        let decoded = roundtrip(&orig);
        match decoded {
            Value::Array(arr) => {
                assert_eq!(arr.len(), 3);
                assert!(matches!(arr[0], Value::Int(1)));
            }
            _ => panic!("expected Array"),
        }
    }

    #[test]
    fn test_roundtrip_tuple() {
        let orig = Value::Tuple(Rc::new(vec![Value::Int(10), Value::Int(20)]));
        let decoded = roundtrip(&orig);
        match decoded {
            Value::Tuple(t) => assert_eq!(t.len(), 2),
            _ => panic!("expected Tuple"),
        }
    }

    #[test]
    fn test_roundtrip_struct() {
        let mut fields = BTreeMap::new();
        fields.insert("x".to_string(), Value::Int(1));
        fields.insert("y".to_string(), Value::Float(2.0));
        let orig = Value::Struct {
            name: "Point".to_string(),
            fields,
        };
        let decoded = roundtrip(&orig);
        match decoded {
            Value::Struct { name, fields } => {
                assert_eq!(name, "Point");
                assert_eq!(fields.len(), 2);
                assert!(matches!(fields.get("x"), Some(Value::Int(1))));
            }
            _ => panic!("expected Struct"),
        }
    }

    #[test]
    fn test_roundtrip_tensor() {
        let t = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
        let orig = Value::Tensor(t);
        let decoded = roundtrip(&orig);
        match decoded {
            Value::Tensor(t) => {
                assert_eq!(t.shape(), &[2, 3]);
                assert_eq!(t.to_vec(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
            }
            _ => panic!("expected Tensor"),
        }
    }

    #[test]
    fn test_roundtrip_enum() {
        let orig = Value::Enum {
            enum_name: "Option".to_string(),
            variant: "Some".to_string(),
            fields: vec![Value::Int(42)],
        };
        let decoded = roundtrip(&orig);
        match decoded {
            Value::Enum {
                enum_name,
                variant,
                fields,
            } => {
                assert_eq!(enum_name, "Option");
                assert_eq!(variant, "Some");
                assert_eq!(fields.len(), 1);
            }
            _ => panic!("expected Enum"),
        }
    }

    #[test]
    fn test_roundtrip_u8() {
        let v = roundtrip(&Value::U8(255));
        assert!(matches!(v, Value::U8(255)));
    }

    #[test]
    fn test_roundtrip_bytes() {
        let orig = Value::Bytes(Rc::new(RefCell::new(vec![0xDE, 0xAD, 0xBE, 0xEF])));
        let decoded = roundtrip(&orig);
        match decoded {
            Value::Bytes(b) => assert_eq!(*b.borrow(), vec![0xDE, 0xAD, 0xBE, 0xEF]),
            _ => panic!("expected Bytes"),
        }
    }

    #[test]
    fn test_roundtrip_bf16() {
        let orig = Value::Bf16(Bf16(0x4000));
        let decoded = roundtrip(&orig);
        match decoded {
            Value::Bf16(v) => assert_eq!(v.0, 0x4000),
            _ => panic!("expected Bf16"),
        }
    }

    #[test]
    fn test_roundtrip_complex() {
        let orig = Value::Complex(ComplexF64 { re: 1.0, im: -2.0 });
        let decoded = roundtrip(&orig);
        match decoded {
            Value::Complex(z) => {
                assert_eq!(z.re, 1.0);
                assert_eq!(z.im, -2.0);
            }
            _ => panic!("expected Complex"),
        }
    }

    #[test]
    fn test_invalid_tag() {
        let data = vec![0xFF];
        let result = snap_decode(&data);
        assert!(matches!(result, Err(SnapError::InvalidTag(0xFF))));
    }

    #[test]
    fn test_unexpected_eof() {
        let data = vec![TAG_INT, 0x01]; // Only 2 bytes, need 9
        let result = snap_decode(&data);
        assert!(matches!(result, Err(SnapError::UnexpectedEof)));
    }

    #[test]
    fn test_empty_input() {
        let result = snap_decode(&[]);
        assert!(matches!(result, Err(SnapError::UnexpectedEof)));
    }
}
