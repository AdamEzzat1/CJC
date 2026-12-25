//! ADR-0062: no CJC value is a signaling NaN.
//!
//! Arithmetic only makes quiet NaNs, so the only way in is decoding bytes.
//! Every decoder a program can reach quiets what it reads. Before this, a map
//! kept a signaling NaN and `x * 1.0` (its quieted copy) as two keys, so an
//! optimizer rewrite `x * 1.0 → x` could have changed a program's output.

use cjc_runtime::{Tensor, Value};

const SNAN: u64 = 0x7ff0_0000_0000_0001;
const QUIETED: u64 = 0x7ff8_0000_0000_0001;
const QNAN_PAYLOAD: u64 = 0x7ff8_0000_0000_0123;

fn run_all(src: &str) -> Vec<Vec<String>> {
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors(), "{src}");
    let mut eval = cjc_eval::Interpreter::new(1);
    eval.exec(&program).unwrap();
    let (_, mir) = cjc_mir_exec::run_program_with_executor(&program, 1).unwrap();
    let (_, opt) = cjc_mir_exec::run_program_optimized_with_executor(&program, 1).unwrap();
    vec![eval.output, mir.output, opt.output]
}

#[test]
fn a_program_cannot_tell_a_decoded_nan_from_its_arithmetic_copy() {
    let src = r#"
fn main() {
    let t = Tensor.from_bytes(b"\x01\x00\x00\x00\x00\x00\xf0\x7f", [1], "f64");
    let x = t.get([0]);
    let m = map_new();
    m = map_set(m, x, 1);
    m = map_set(m, x * 1.0, 2);
    m = map_set(m, x / 1.0, 3);
    m = map_set(m, x - 0.0, 4);
    print(len(map_keys(m)));
}
"#;
    for out in run_all(src) {
        assert_eq!(out, vec!["1".to_string()]);
    }
}

#[test]
fn tensor_from_bytes_quiets_and_keeps_everything_else() {
    let mut bytes = Vec::new();
    for bits in [SNAN, QNAN_PAYLOAD, (-0.0f64).to_bits(), f64::INFINITY.to_bits(), 1] {
        bytes.extend_from_slice(&bits.to_le_bytes());
    }
    let t = Tensor::from_bytes(&bytes, &[5], "f64").unwrap();
    let got: Vec<u64> = t.to_vec().iter().map(|x| x.to_bits()).collect();
    assert_eq!(got, vec![QUIETED, QNAN_PAYLOAD, (-0.0f64).to_bits(), f64::INFINITY.to_bits(), 1]);

    let f32_snan = 0x7f80_0001u32.to_le_bytes();
    let t = Tensor::from_bytes(&f32_snan, &[1], "f32").unwrap();
    let x = t.to_vec()[0];
    assert!(x.is_nan() && x.to_bits() & cjc_repro::nan::QUIET_BIT != 0);
}

/// Replace the 8 bytes of `old` in `bytes` (exactly one occurrence) with `new`.
fn patch(bytes: &mut [u8], old: u64, new: u64) {
    let o = old.to_le_bytes();
    let at: Vec<usize> = (0..=bytes.len() - 8).filter(|&i| bytes[i..i + 8] == o).collect();
    assert_eq!(at.len(), 1);
    bytes[at[0]..at[0] + 8].copy_from_slice(&new.to_le_bytes());
}

#[test]
fn snap_decode_quiets_a_crafted_signaling_nan() {
    let mut bytes = cjc_snap::snap_encode(&Value::Float(1.5));
    patch(&mut bytes, 1.5f64.to_bits(), SNAN);
    match cjc_snap::snap_decode(&bytes).unwrap() {
        Value::Float(x) => assert_eq!(x.to_bits(), QUIETED),
        other => panic!("{other:?}"),
    }
}

#[test]
fn tensor_snap_decode_quiets_a_crafted_signaling_nan() {
    // The format carries a content hash, so build the bits in Rust rather than patch bytes.
    let t = Tensor::from_vec(vec![f64::from_bits(SNAN)], &[1]).unwrap();
    let bytes = cjc_runtime::tensor_snap::encode_one(&t);
    let back = cjc_runtime::tensor_snap::decode_one(&bytes).unwrap();
    assert_eq!(back.to_vec()[0].to_bits(), QUIETED);
}

/// Every float decoder in the crates a program reaches goes through
/// `quiet_nan`. A new raw decode must be quieted or listed here with a reason.
#[test]
fn every_float_decoder_quiets() {
    let allowed = [
        // Inside `TypedStorage::get_as_f64`, whose whole result is quieted.
        "DType::F64 => f64::from_le_bytes(raw[off..off + 8].try_into().unwrap()),",
        "DType::F32 => f32::from_le_bytes(raw[off..off + 4].try_into().unwrap()) as f64,",
        "f64::from_le_bytes(raw[off..off + 8].try_into().unwrap()) // real part",
        // f32 storage stays f32; every conversion to f64 is quieted.
        "result.push(f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()));",
    ];
    let patterns = ["f64::from_le_bytes", "f64::from_be_bytes", "f64::from_bits(u64::from",
                    "f32::from_le_bytes", "f32::from_bits(u32::from"];
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut bad = Vec::new();
    for dir in ["crates/cjc-runtime/src", "crates/cjc-snap/src"] {
        let mut files: Vec<_> = std::fs::read_dir(root.join(dir)).unwrap().map(|e| e.unwrap().path()).collect();
        files.sort();
        for f in files.iter().filter(|p| p.extension().is_some_and(|e| e == "rs")) {
            let text = std::fs::read_to_string(f).unwrap();
            // Unit tests at the end of a file may build any bits they like.
            let code = text.split("#[cfg(test)]").next().unwrap();
            for (i, line) in code.lines().enumerate() {
                let t = line.trim();
                if t.starts_with("//") || !patterns.iter().any(|p| t.contains(p)) {
                    continue;
                }
                if !t.contains("quiet_nan") && !t.contains("f64_from_bits_quiet") && !allowed.contains(&t) {
                    bad.push(format!("{}:{}: {t}", f.display(), i + 1));
                }
            }
        }
    }
    assert!(bad.is_empty(), "raw float decodes that are not quieted:\n{}", bad.join("\n"));
}
