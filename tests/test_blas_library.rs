//! The library `blas`, on the files that ship in `lib/blas` (docs/program/BLAS-DESIGN.md, step B2).
//!
//! `tests/refs/blas.py` computed the results with plain Python floats, and compared their errors with
//! the proved bounds in exact fractions. So equal bits mean here: within the bound.

use std::path::{Path, PathBuf};

use cjc_cli::pkg::attest::{agree, outputs_of};
use cjc_cli::pkg::exports::open;
use cjc_cli::pkg::manifest::Trust;
use cjc_runtime::call_stack::with_deep_stack;

const TABLE: &str = include_str!("refs/blas.txt");

fn library() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("lib/blas")
}

/// The printed lines, the same in `cjc-eval`, MIR and optimized MIR; or the error.
fn run(program: &str) -> Result<Vec<String>, String> {
    with_deep_stack(|| agree(outputs_of(&library(), "test", &format!("import blas\n{program}"))?.runs))
}

fn floats(lines: &[String]) -> Vec<u64> {
    lines.iter().flat_map(|l| l.split(' ')).map(|w| w.parse::<f64>().unwrap().to_bits()).collect()
}

fn row(text: &str) -> Vec<f64> {
    text.split_whitespace().map(|w| f64::from_bits(u64::from_str_radix(w, 16).unwrap())).collect()
}

fn bits(l: &[f64]) -> Vec<u64> {
    l.iter().map(|x| x.to_bits()).collect()
}

fn tensor(l: &[f64], shape: &[usize]) -> String {
    format!("Tensor.from_vec({l:?}, {shape:?})")
}

/// The lines of one kind, split at the bars.
fn lines(kind: &str) -> Vec<Vec<&'static str>> {
    TABLE.lines().filter(|l| l.starts_with(kind)).map(|l| l.split('|').collect()).collect()
}

/// (x, y, vdot, entry)
fn products() -> Vec<(Vec<f64>, Vec<f64>, f64, f64)> {
    let read = |l: Vec<&str>| {
        let results = row(l[3]);
        (row(l[1]), row(l[2]), results[0], results[1])
    };
    let all: Vec<_> = lines("dot ").into_iter().map(read).collect();
    assert_eq!(all.len(), 51);
    all
}

#[test]
fn vdot_gemv_and_gemm_have_the_bits_of_the_reference() {
    let (mut program, mut want) = (String::new(), Vec::new());
    for (x, y, vdot, entry) in products() {
        let k = x.len();
        program += &format!(
            "print(vdot({0}, {1}), gemm({2}, {3}).get([0, 0]), gemv({2}, {1}).get([0]));\n",
            tensor(&x, &[k]), tensor(&y, &[k]), tensor(&x, &[1, k]), tensor(&y, &[k, 1])
        );
        want.extend(bits(&[vdot, entry, entry]));
    }
    assert_eq!(floats(&run(&program).unwrap()), want);
}

/// Different rows and columns: a mixed-up index or a transposed result shows here.
#[test]
fn every_entry_belongs_to_its_row_and_column() {
    let all = products();
    for k in [3, 65, 320] {
        let same: Vec<_> = all.iter().filter(|p| p.0.len() == k).collect();
        assert_eq!(same.len(), 3);
        let a: Vec<f64> = same.iter().flat_map(|p| p.0.clone()).collect();
        let b: Vec<f64> = (0..k).flat_map(|i| same.iter().map(move |p| p.1[i])).collect();
        let (a, b) = (tensor(&a, &[3, k]), tensor(&b, &[k, 3]));
        let mut program = format!("let a = {a};\nlet c = gemm(a, {b});\nprint(c.shape());\n");
        for (i, p) in same.iter().enumerate() {
            let y = tensor(&p.1, &[k]);
            program += &format!("let v = gemv(a, {y});\nprint(v.shape());\n");
            program += &format!("for j in 0..3 {{ print(v.get([j]), c.get([j, {i}])); }}\nprint(c.get([{i}, {i}]));\n");
        }
        let got = run(&program).unwrap();
        assert_eq!(got[0], "[3, 3]");
        for (i, part) in got[1..].chunks(5).enumerate() {
            assert_eq!(part[0], "[3]");
            assert!(floats(&part[1..4]).chunks(2).all(|c| c[0] == c[1]), "k = {k}, column {i}");
            assert_eq!(floats(&part[4..]), bits(&[same[i].3]), "k = {k}, entry {i} {i}");
        }
    }
}

#[test]
fn axpy_has_the_bits_of_the_reference() {
    let all = lines("axpy");
    assert_eq!(all.len(), 12);
    for l in all {
        let (x, y) = (row(l[2]), row(l[3]));
        let (x, y) = (tensor(&x, &[x.len()]), tensor(&y, &[y.len()]));
        let got = run(&format!("for v in axpy({:?}, {x}, {y}) {{ print(v); }}", row(l[1])[0])).unwrap();
        assert_eq!(floats(&got), bits(&row(l[4])));
    }
    let matrix = "print(axpy(2.0, Tensor.from_vec([1.0, 2.0], [1, 2]), Tensor.from_vec([0.5, 0.5], [1, 2])));";
    assert_eq!(run(matrix).unwrap(), ["Tensor(shape=[1, 2], data=[2.5, 4.5])"]);
}

#[test]
fn roundings_counts_what_one_product_meets() {
    let want: Vec<(&str, &str)> =
        TABLE.lines().filter_map(|l| l.strip_prefix("roundings ")?.split_once(' ')).collect();
    assert!(want.len() > 300);
    let program: String = want.iter().map(|(k, _)| format!("print(roundings({k}));\n")).collect();
    let got = run(&program).unwrap();
    for ((k, m), got) in want.iter().zip(&got) {
        assert_eq!(got, m, "k = {k}");
    }
    // The number in the theorem is the same one: Lean printed it from its own definition.
    let lean: Vec<&str> =
        include_str!("refs/lean_blas.txt").lines().filter(|l| l.starts_with("roundings ")).collect();
    assert_eq!(lean.len(), 407);
    for line in lean {
        assert!(TABLE.lines().any(|l| l == line), "{line}");
    }
}

#[test]
fn nothing_is_stretched_to_fit() {
    let (v1, v2, v3) = (tensor(&[1.0], &[1]), tensor(&[1.0, 2.0], &[2]), tensor(&[1.0, 2.0, 3.0], &[3]));
    let (m12, m21, m22) =
        (tensor(&[1.0, 2.0], &[1, 2]), tensor(&[1.0, 2.0], &[2, 1]), tensor(&[1.0, 2.0, 3.0, 4.0], &[2, 2]));
    for call in [
        format!("vdot({v2}, {v1})"),
        format!("vdot({m22}, {m22})"),
        "vdot([1.0], [1.0])".into(),
        format!("axpy(2.0, {v2}, {v1})"),
        format!("axpy(2.0, {v1}, {v2})"),
        format!("axpy(2.0, {m12}, {v2})"),
        format!("axpy(2.0, {m12}, {m21})"),
        format!("axpy(2, {v2}, {v2})"),
        format!("gemv({m22}, {v3})"),
        format!("gemv({m22}, {m21})"),
        format!("gemv({v2}, {v2})"),
        format!("gemm({m12}, {m12})"),
        format!("gemm({v2}, {m21})"),
        "roundings(-1)".into(),
    ] {
        let result = run(&format!("print({call});"));
        assert!(result.is_err(), "{call}: {result:?}");
    }
}

/// What the scopes in `cjc.toml` say about very large and very small products.
#[test]
fn overflow_and_underflow_are_as_described() {
    let program = "
        let big = Tensor.from_vec([1e308, 1e308, -1e308, -1e308], [1, 4]);
        let one = Tensor.from_vec([1.0, 1.0, 1.0, 1.0], [4]);
        print(gemv(big, one).get([0]), vdot(big.reshape([4]), one));
        let small = Tensor.from_vec([1e-200], [1]);
        print(vdot(small, small), gemv(small.reshape([1, 1]), small).get([0]));";
    let got = floats(&run(program).unwrap());
    let nan_or_inf = f64::from_bits(got[0]);
    assert!(!nan_or_inf.is_finite() && got[1..] == bits(&[0.0, 0.0, 0.0]), "{got:x?}");
}

#[test]
fn the_manifest_claims_what_is_shown() {
    let package = open(&library()).unwrap();
    assert_eq!(package.problems, Vec::<String>::new());
    assert_eq!(package.changed(), Vec::<&str>::new(), "run: cjcl pkg hash --write lib/blas");
    let claims: Vec<_> = package.manifest.exports.iter().map(|e| (e.name.as_str(), e.trust)).collect();
    let bounded = Trust::Bounded;
    let want = [("vdot", bounded), ("axpy", bounded), ("gemv", bounded), ("gemm", bounded), ("roundings", Trust::Tested)];
    assert_eq!(claims, want);
}

/// Without Lean, the four functions with a bound are worth Tested; the CI job "Library Evidence" has Lean.
#[test]
fn the_certificates_hold() {
    let exe = env!("CARGO_BIN_EXE_cjcl");
    let args = ["pkg", "verify", "--no-cache", library().to_str().unwrap()].map(str::to_string);
    let out = std::process::Command::new(exe).args(args).output().unwrap();
    let text = String::from_utf8(out.stdout).unwrap();
    let lean = cjc_cli::pkg::tools::lean().is_ok();
    let want = if lean { "5 functions, 0 worth less than declared" } else { "5 functions, 4 worth less than declared" };
    assert!(out.status.success() == lean && text.contains(want), "{text}");
    assert!(!text.contains("FAILED") && !text.contains("OLD"), "{text}");
}
