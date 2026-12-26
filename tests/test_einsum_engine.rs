//! Tensor-contraction engine (ADR-0056): `einsum`, `einsum_path`, pinned
//! paths, the pairwise kernel and the order optimiser.
//!
//! Oracles never come from the code under test:
//! * `tests/refs/einsum_oracle.txt`, written by `tests/refs/einsum_oracle.py`
//!   — exact `Fraction` arithmetic for values (bit-exact along a pinned path)
//!   and `opt_einsum` for path costs;
//! * an independent naive loop in this file (every index at once, exact
//!   accumulation), which is what `Tensor::einsum` computed before the
//!   engine, minus its strided-view bug.

use cjc_runtime::accumulator::BinnedAccumulatorF64;
use cjc_runtime::complex::ComplexF64;
use cjc_runtime::contraction::{
    self as c, contract_network, contract_pair, optimize_path, path_cost, DenseOperand, Label,
    NetworkShape,
};
use cjc_runtime::tensor::Tensor;
use std::collections::BTreeMap;

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

/// Operand `k`, element `i`: the generator in einsum_oracle.py.
fn gen(k: u64, n: usize) -> Vec<f64> {
    (0..n as u64)
        .map(|i| {
            let v = (i.wrapping_mul(2654435761) + k * 40503 + 12345) % 2001;
            (v as i64 - 1000) as f64 / 997.0
        })
        .collect()
}

fn labels(s: &str) -> Vec<Label> {
    s.chars().map(|c| c as Label).collect()
}

/// The pre-engine algorithm, done right: for each output element, loop over
/// every summed index at once and accumulate the full product exactly.
fn naive_einsum(notation: &str, inputs: &[&Tensor]) -> Tensor {
    let (lhs, out) = notation.split_once("->").unwrap();
    let specs: Vec<Vec<char>> = lhs.split(',').map(|s| s.chars().collect()).collect();
    let out: Vec<char> = out.chars().collect();
    let mut size = BTreeMap::new();
    for (s, t) in specs.iter().zip(inputs) {
        for (c, &n) in s.iter().zip(t.shape()) {
            size.insert(*c, n);
        }
    }
    let summed: Vec<char> = size.keys().copied().filter(|c| !out.contains(c)).collect();
    let datas: Vec<Vec<f64>> = inputs.iter().map(|t| t.to_vec()).collect();
    let strides: Vec<Vec<usize>> = inputs
        .iter()
        .map(|t| {
            let sh = t.shape();
            let mut st = vec![1usize; sh.len()];
            for d in (0..sh.len().saturating_sub(1)).rev() {
                st[d] = st[d + 1] * sh[d + 1];
            }
            st
        })
        .collect();
    let out_shape: Vec<usize> = out.iter().map(|c| size[c]).collect();
    let n_out: usize = out_shape.iter().product();
    let n_sum: usize = summed.iter().map(|c| size[c]).product();
    let mut result = Vec::with_capacity(n_out);
    for o in 0..n_out {
        let mut val = BTreeMap::new();
        let mut r = o;
        for (d, c) in out.iter().enumerate().rev() {
            val.insert(*c, r % out_shape[d]);
            r /= out_shape[d];
        }
        let mut acc = BinnedAccumulatorF64::new();
        for s in 0..n_sum {
            let mut r = s;
            for c in summed.iter().rev() {
                val.insert(*c, r % size[c]);
                r /= size[c];
            }
            let mut p = 1.0f64;
            for (k, sp) in specs.iter().enumerate() {
                let off: usize = sp.iter().enumerate().map(|(d, c)| val[c] * strides[k][d]).sum();
                p *= datas[k][off];
            }
            acc.add(p);
        }
        result.push(acc.finalize());
    }
    let shape = if out_shape.is_empty() { vec![1] } else { out_shape };
    Tensor::from_vec(result, &shape).unwrap()
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

// ---------------------------------------------------------------------------
// Oracle file
// ---------------------------------------------------------------------------

struct ValueCase {
    name: String,
    notation: String,
    shapes: Vec<Vec<usize>>,
    path: Vec<Vec<usize>>,
    out_shape: Vec<usize>,
    out: Vec<u64>,
}

struct PathCase {
    name: String,
    notation: String,
    shapes: Vec<Vec<usize>>,
    method: String,
    ref_macs: u128,
}

fn parse_dims(s: &str) -> Vec<usize> {
    if s.is_empty() {
        vec![]
    } else {
        s.split('x').map(|d| d.parse().unwrap()).collect()
    }
}

fn load_oracle() -> (Vec<ValueCase>, Vec<PathCase>) {
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/refs/einsum_oracle.txt"))
        .expect("tests/refs/einsum_oracle.txt (run tests/refs/einsum_oracle.py)");
    let mut values = Vec::new();
    let mut paths = Vec::new();
    let mut block: Vec<(String, String)> = Vec::new();
    let mut header: Option<(String, String)> = None;
    for line in text.lines() {
        if line.starts_with('#') || line.is_empty() {
            continue;
        }
        let (k, v) = line.split_once(' ').unwrap_or((line, ""));
        if k == "end" {
            let (kind, name) = header.take().unwrap();
            let get = |key: &str| block.iter().find(|e| e.0 == key).map(|e| e.1.clone()).unwrap();
            let shapes: Vec<Vec<usize>> = get("shapes").split(';').map(parse_dims).collect();
            if kind == "value" {
                values.push(ValueCase {
                    name,
                    notation: get("notation"),
                    shapes,
                    path: get("path")
                        .split('|')
                        .map(|st| st.split(',').map(|x| x.parse().unwrap()).collect())
                        .collect(),
                    out_shape: parse_dims(&get("out_shape")),
                    out: get("out")
                        .split(' ')
                        .map(|h| u64::from_str_radix(h, 16).unwrap())
                        .collect(),
                });
            } else {
                let r = get("ref");
                let (m, n) = r.split_once(' ').unwrap();
                paths.push(PathCase {
                    name,
                    notation: get("notation"),
                    shapes,
                    method: m.to_string(),
                    ref_macs: n.parse().unwrap(),
                });
            }
            block.clear();
        } else if k == "value" || k == "pathcase" {
            header = Some((k.to_string(), v.to_string()));
        } else {
            block.push((k.to_string(), v.to_string()));
        }
    }
    (values, paths)
}

fn case_tensors(case: &ValueCase) -> Vec<Tensor> {
    case.shapes
        .iter()
        .enumerate()
        .map(|(k, sh)| Tensor::from_vec(gen(k as u64, sh.iter().product()), sh).unwrap())
        .collect()
}

// ---------------------------------------------------------------------------
// Values
// ---------------------------------------------------------------------------

#[test]
fn oracle_values_bit_exact_along_pinned_path() {
    let (values, _) = load_oracle();
    assert!(values.len() >= 20, "oracle has {} value cases", values.len());
    for case in &values {
        let ts = case_tensors(case);
        let refs: Vec<&Tensor> = ts.iter().collect();
        let r = Tensor::einsum_with_path(&case.notation, &refs, &case.path)
            .unwrap_or_else(|e| panic!("{}: {e}", case.name));
        let want_shape = if case.out_shape.is_empty() { vec![1] } else { case.out_shape.clone() };
        assert_eq!(r.shape(), &want_shape[..], "{}: shape", case.name);
        assert_eq!(bits(&r.to_vec()), case.out, "{}: bits differ from the Fraction oracle", case.name);
    }
}

#[test]
fn oracle_values_with_chosen_path() {
    // With one or two operands there is only one path, so the bits must
    // match. With more, the engine may choose another order: the result must
    // agree to rounding, and be bit-equal whenever it chose the same path.
    let (values, _) = load_oracle();
    for case in &values {
        let ts = case_tensors(case);
        let refs: Vec<&Tensor> = ts.iter().collect();
        let got = Tensor::einsum(&case.notation, &refs).unwrap().to_vec();
        let info = Tensor::einsum_path(&case.notation, &case.shapes).unwrap();
        if refs.len() <= 2 || info.path == case.path {
            assert_eq!(bits(&got), case.out, "{}", case.name);
        } else {
            for (g, w) in got.iter().zip(&case.out) {
                let w = f64::from_bits(*w);
                assert!((g - w).abs() <= 1e-12 * w.abs().max(1.0), "{}: {g} vs {w}", case.name);
            }
        }
    }
}

#[test]
fn two_operands_bit_identical_to_naive_exact_loop() {
    // The engine's single step and the all-indices-at-once loop sum the same
    // products exactly, so they agree to the bit.
    let cases: &[(&str, &[&[usize]])] = &[
        ("ij,jk->ik", &[&[7, 9], &[9, 5]]),
        ("ij,jk->ki", &[&[7, 9], &[9, 5]]),
        ("bij,bjk->bik", &[&[3, 4, 6], &[3, 6, 2]]),
        ("ij,kl->jl", &[&[3, 2], &[4, 2]]),
        ("ijk,kji->", &[&[2, 3, 4], &[4, 3, 2]]),
        ("ii,ij->j", &[&[5, 5], &[5, 3]]),
        ("i,j->ji", &[&[6], &[4]]),
        ("ijk->kji", &[&[2, 3, 4]]),
        ("iij->j", &[&[3, 3, 4]]),
        ("ij->", &[&[30, 40]]),
    ];
    for (notation, shapes) in cases {
        let ts: Vec<Tensor> = shapes
            .iter()
            .enumerate()
            .map(|(k, sh)| Tensor::from_vec(gen(k as u64 + 7, sh.iter().product()), sh).unwrap())
            .collect();
        let refs: Vec<&Tensor> = ts.iter().collect();
        let got = Tensor::einsum(notation, &refs).unwrap();
        let want = naive_einsum(notation, &refs);
        assert_eq!(got.shape(), want.shape(), "{notation}");
        assert_eq!(bits(&got.to_vec()), bits(&want.to_vec()), "{notation}");
    }
}

#[test]
fn operand_order_does_not_change_two_operand_bits() {
    let a = Tensor::from_vec(gen(1, 8 * 6), &[8, 6]).unwrap();
    let b = Tensor::from_vec(gen(2, 6 * 5), &[6, 5]).unwrap();
    let x = Tensor::einsum("ij,jk->ik", &[&a, &b]).unwrap();
    let y = Tensor::einsum("jk,ij->ik", &[&b, &a]).unwrap();
    assert_eq!(bits(&x.to_vec()), bits(&y.to_vec()));
}

#[test]
fn strided_views_are_read_correctly() {
    // Regression: the pre-engine einsum indexed `to_vec()` (row-major
    // contents) with the view's own strides, so transposed views gave wrong
    // answers.
    let a = Tensor::from_vec(vec![1., 2., 3., 4., 5., 6.], &[2, 3]).unwrap();
    let at = a.transpose(); // [3, 2] view
    let r = Tensor::einsum("ij->ij", &[&at]).unwrap();
    assert_eq!(r.to_vec(), vec![1., 4., 2., 5., 3., 6.]);
    let b = Tensor::from_vec(gen(3, 2 * 4), &[2, 4]).unwrap();
    let viaview = Tensor::einsum("ij,jk->ik", &[&at, &b]).unwrap();
    let contiguous = Tensor::from_vec(at.to_vec(), &[3, 2]).unwrap();
    let viacopy = Tensor::einsum("ij,jk->ik", &[&contiguous, &b]).unwrap();
    assert_eq!(bits(&viaview.to_vec()), bits(&viacopy.to_vec()));
}

#[test]
fn errors_are_reported() {
    let a = Tensor::from_vec(gen(0, 6), &[2, 3]).unwrap();
    let b = Tensor::from_vec(gen(1, 8), &[4, 2]).unwrap();
    let e = |r: Result<Tensor, _>| format!("{}", r.err().expect("expected an error"));
    assert!(e(Tensor::einsum("ij,jk", &[&a, &b])).contains("->"));
    assert!(e(Tensor::einsum("ij,jk->ik", &[&a, &b])).contains("conflicting sizes"));
    assert!(e(Tensor::einsum("ij->iz", &[&a])).contains("unknown label"));
    assert!(e(Tensor::einsum("ij->ii", &[&a])).contains("twice"));
    assert!(e(Tensor::einsum("ijk->i", &[&a])).contains("dims"));
    assert!(e(Tensor::einsum("ij,jk->ik", &[&a])).contains("2 input specs but 1"));
    let c3 = Tensor::from_vec(gen(2, 9), &[3, 3]).unwrap();
    let bad = Tensor::einsum_with_path("ij,jk,kl->il", &[&c3, &c3, &c3], &[vec![0, 1]]);
    assert!(e(bad).contains("reduce them to one"));
}

// ---------------------------------------------------------------------------
// Paths
// ---------------------------------------------------------------------------

fn path_case_net(case: &PathCase) -> NetworkShape {
    let spec = c::parse_einsum(&case.notation).unwrap();
    NetworkShape::new(spec.inputs, &case.shapes, spec.output).unwrap()
}

#[test]
fn optimiser_meets_opt_einsum_reference() {
    let (_, paths) = load_oracle();
    assert!(paths.len() >= 15);
    for case in &paths {
        let net = path_case_net(case);
        let info = optimize_path(&net);
        let (macs, _) = path_cost(&net, &info.path).unwrap();
        assert_eq!(macs, info.macs, "{}: reported cost", case.name);
        match case.method.as_str() {
            "dp" => {
                assert_eq!(info.method, "optimal", "{}", case.name);
                assert!(
                    info.macs <= case.ref_macs,
                    "{}: {} MACs > opt_einsum dp {}",
                    case.name,
                    info.macs,
                    case.ref_macs
                );
            }
            "greedy" => {
                assert_eq!(info.method, "greedy", "{}", case.name);
                assert!(
                    info.macs <= 2 * case.ref_macs,
                    "{}: {} MACs > 2 × opt_einsum greedy {}",
                    case.name,
                    info.macs,
                    case.ref_macs
                );
            }
            m => panic!("unknown method {m}"),
        }
    }
}

#[test]
fn chosen_path_values_match_naive_to_rounding() {
    // Every oracle path network, filled with data, gives the naive answer to
    // rounding along the optimiser's path (catches label bookkeeping bugs).
    let (_, paths) = load_oracle();
    let mut checked = 0;
    for case in paths.iter().filter(|p| p.method == "dp") {
        // The naive loop costs the product of every label size; skip the
        // networks where that is too slow for a debug-build test.
        let net = path_case_net(case);
        let naive_cost: u128 = net.sizes.values().map(|&n| n as u128).product();
        if naive_cost > 2_000_000 {
            continue;
        }
        checked += 1;
        let ts: Vec<Tensor> = case
            .shapes
            .iter()
            .enumerate()
            .map(|(k, sh)| Tensor::from_vec(gen(k as u64, sh.iter().product()), sh).unwrap())
            .collect();
        let refs: Vec<&Tensor> = ts.iter().collect();
        let got = Tensor::einsum(&case.notation, &refs).unwrap().to_vec();
        let want = naive_einsum(&case.notation, &refs).to_vec();
        let scale = want.iter().fold(1.0f64, |m, x| m.max(x.abs()));
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() <= 1e-11 * scale, "{}: {g} vs {w}", case.name);
        }
    }
    assert!(checked >= 8, "only {checked} networks were small enough to check");
}

/// FNV-1a over the optimiser's paths for every oracle network. Changing the
/// optimiser changes results with three or more operands, so this golden may
/// only move together with `PATH_OPTIMIZER_VERSION` (ADR-0056, D1).
#[test]
fn path_golden_hash() {
    let (values, paths) = load_oracle();
    let mut text = format!("v{}\n", c::PATH_OPTIMIZER_VERSION);
    for case in &paths {
        let info = optimize_path(&path_case_net(case));
        text += &format!("{} {} {}\n", case.name, info.method, c::path_to_string(&info.path));
    }
    for case in &values {
        let info = Tensor::einsum_path(&case.notation, &case.shapes).unwrap();
        text += &format!("{} {}\n", case.name, c::path_to_string(&info.path));
    }
    let mut h: u64 = 0xcbf29ce484222325;
    for b in text.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    assert_eq!(c::PATH_OPTIMIZER_VERSION, 1);
    assert_eq!(h, PATH_GOLDEN, "path golden moved; paths:\n{text}");
}

const PATH_GOLDEN: u64 = 7007874651289816968;

#[test]
fn greedy_is_used_above_the_exact_limit_and_is_deterministic() {
    // A 1-D ring of 30 matrices: greedy, and the same path every time.
    let n = 30;
    let inputs: Vec<Vec<Label>> = (0..n).map(|i| vec![i as Label, ((i + 1) % n) as Label]).collect();
    let shapes = vec![vec![3, 3]; n];
    let net = NetworkShape::new(inputs, &shapes, vec![]).unwrap();
    let a = optimize_path(&net);
    let b = optimize_path(&net);
    assert_eq!(a.method, "greedy");
    assert_eq!(a, b);
    // A ring contracted well never holds more than a 3×3 intermediate.
    assert!(a.largest_intermediate <= 9, "largest {}", a.largest_intermediate);
}

// ---------------------------------------------------------------------------
// Complex kernel
// ---------------------------------------------------------------------------

#[test]
fn complex_pair_matches_exact_small_integers() {
    // Small integer parts: every product and sum is exact, so the result is
    // the exact complex matrix product.
    let m = 3;
    let k = 4;
    let n = 2;
    let za: Vec<ComplexF64> = (0..m * k)
        .map(|i| ComplexF64::new((i % 5) as f64 - 2.0, (i % 3) as f64 - 1.0))
        .collect();
    let zb: Vec<ComplexF64> = (0..k * n)
        .map(|i| ComplexF64::new((i % 4) as f64 - 1.0, (i % 7) as f64 - 3.0))
        .collect();
    let a = DenseOperand { data: za.clone(), shape: vec![m, k], labels: labels("ij") };
    let b = DenseOperand { data: zb.clone(), shape: vec![k, n], labels: labels("jk") };
    let r = contract_pair(&a, &b, &labels("ik")).unwrap();
    for i in 0..m {
        for j in 0..n {
            let (mut re, mut im) = (0.0, 0.0);
            for p in 0..k {
                let (x, y) = (za[i * k + p], zb[p * n + j]);
                re += x.re * y.re - x.im * y.im;
                im += x.re * y.im + x.im * y.re;
            }
            assert_eq!(r.data[i * n + j], ComplexF64::new(re, im));
        }
    }
}

#[test]
fn complex_network_is_deterministic_and_matches_real_embedding() {
    // A complex chain contracted by the engine equals the real-only engine on
    // the imaginary-free embedding (imaginary parts all zero).
    let shapes = [vec![3, 4], vec![4, 5], vec![5, 2]];
    let specs = ["ij", "jk", "kl"];
    let real: Vec<DenseOperand<f64>> = shapes
        .iter()
        .zip(specs)
        .enumerate()
        .map(|(k, (sh, s))| DenseOperand {
            data: gen(k as u64, sh.iter().product()),
            shape: sh.clone(),
            labels: labels(s),
        })
        .collect();
    let cplx: Vec<DenseOperand<ComplexF64>> = real
        .iter()
        .map(|o| DenseOperand {
            data: o.data.iter().map(|&x| ComplexF64::new(x, 0.0)).collect(),
            shape: o.shape.clone(),
            labels: o.labels.clone(),
        })
        .collect();
    let rr = contract_network(real, &labels("il"), None).unwrap();
    let rc = contract_network(cplx.clone(), &labels("il"), None).unwrap();
    let rc2 = contract_network(cplx, &labels("il"), None).unwrap();
    assert_eq!(rc, rc2);
    for (x, z) in rr.data.iter().zip(&rc.data) {
        assert_eq!(x.to_bits(), z.re.to_bits());
        assert_eq!(z.im, 0.0);
    }
}

// ---------------------------------------------------------------------------
// Both executors
// ---------------------------------------------------------------------------

fn run_eval(src: &str) -> Vec<String> {
    let (program, diag) = cjc_parser::parse_source(src);
    assert!(!diag.has_errors(), "parse errors: {:?}", diag.diagnostics);
    let mut interp = cjc_eval::Interpreter::new(42);
    interp.exec(&program).unwrap_or_else(|e| panic!("eval failed: {e:?}"));
    interp.output
}

fn run_mir(src: &str) -> Vec<String> {
    let (program, _) = cjc_parser::parse_source(src);
    let (_, ex) = cjc_mir_exec::run_program_with_executor(&program, 42)
        .unwrap_or_else(|e| panic!("MIR-exec failed: {e}"));
    ex.output
}

fn parity(src: &str) -> Vec<String> {
    let a = run_eval(src);
    let b = run_mir(src);
    assert_eq!(a, b, "executor parity");
    a
}

#[test]
fn cjcl_einsum_path_and_pinned_path_parity() {
    let src = r#"
let a = Tensor.from_vec([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]);
let b = Tensor.from_vec([1.0, 0.5, -1.0, 2.0, 0.25, 3.0, -2.0, 1.5, 1.0, 0.0, 2.0, -0.5], [3, 4]);
let c = Tensor.from_vec([2.0, -1.0, 0.5, 1.0, 3.0, 0.25, -1.5, 1.0], [4, 2]);
let info = einsum_path("ij,jk,kl->il", a, b, c);
print(info[0]);
print(info[1]);
print(info[2]);
let r1 = einsum("ij,jk,kl->il", a, b, c);
let r2 = einsum("ij,jk,kl->il", a, b, c, [[1, 2], [0, 1]]);
let r3 = einsum("ij,jk,kl->il", a, b, c, [[0, 1], [0, 1]]);
print(r1.to_vec());
print(r2.to_vec());
print(r3.to_vec());
print(einsum("ii->", Tensor.from_vec([1.0, 2.0, 3.0, 4.0], [2, 2])).to_vec());
print(einsum("ij->ji", a.transpose()).to_vec());
"#;
    let out = parity(src);
    // Dyadic data: every path is exact here, so all three orders agree.
    assert_eq!(out[3], out[4]);
    assert_eq!(out[3], out[5]);
    let nums = |line: &str| -> Vec<f64> {
        line.trim_matches(|c| c == '[' || c == ']')
            .split(',')
            .map(|x| x.trim().parse().unwrap())
            .collect()
    };
    assert_eq!(nums(&out[6]), vec![5.0]);
    assert_eq!(nums(&out[7]), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    // The path printed is the one the optimiser reports in Rust.
    let info = Tensor::einsum_path("ij,jk,kl->il", &[vec![2, 3], vec![3, 4], vec![4, 2]]).unwrap();
    let want: Vec<String> = info.path.iter().map(|s| format!("{s:?}")).collect();
    assert_eq!(out[0], format!("[{}]", want.join(", ")));
    assert_eq!(out[1], info.macs.to_string());
    assert_eq!(out[2], info.largest_intermediate.to_string());
}

#[test]
fn cjcl_bad_path_is_an_error_in_both_executors() {
    let src = r#"
let a = Tensor.from_vec([1.0, 2.0, 3.0, 4.0], [2, 2]);
let r = einsum("ij,jk,kl->il", a, a, a, [[0, 5], [0, 1]]);
print(r.to_vec());
"#;
    let (program, _) = cjc_parser::parse_source(src);
    let mut interp = cjc_eval::Interpreter::new(1);
    assert!(interp.exec(&program).is_err());
    assert!(cjc_mir_exec::run_program_with_executor(&program, 1).is_err());
}
