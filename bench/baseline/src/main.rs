//! Phase 0 baseline benchmark (DAPP program step 6).
//!
//! `baseline <case> <n>` runs one case and prints one line:
//!
//!     <seconds_per_call> <fnv1a_hash_of_output_bits> <allocs_per_call>
//!
//! The driver (`run.py`) interleaves processes, measures the harness noise floor with an A/A
//! test, and compares cases pairwise. Conventions follow the `cjc-ab-bench` skill and
//! `bench/interp_micro`:
//! - inputs come from SplitMix64 (same as cjc-repro), so every participant sees the same data;
//! - `std::hint::black_box` around inputs and outputs, so nothing is optimised away;
//! - each timing is the median of 9 batches, each batch sized to roughly 50 ms;
//! - allocations per call are counted with a counting global allocator (deterministic, so
//!   they are the noise-free instrument for memory work).
//!
//! Families (the same algorithm across participants unless the name says otherwise):
//! - `sum_*`     sum of n uniforms in [-1, 1):   cjc = exact binned (`Tensor::sum`),
//!                                             rust = `iter().sum()` (naive, left to right)
//! - `dot_*`     dot of two n-vectors:           cjc = the `dot` builtin (rounded products,
//!                                             exact sum), rust = naive loop
//! - `matmul_*`  n x n times n x n:              cjc = `Tensor::matmul` (path depends on n),
//!                                             rust = naive i-k-j triple loop
//! - `exp_*`     elementwise exp of n values in [-5, 5): cjc = dmath `det_exp`,
//!                                             rust = `f64::exp` (platform libm)
//! - `loop_*`    a CJC-Lang scalar loop (s += x * 0.5; x += 1.0) n times:
//!                                             lang_mir / lang_eval = interpreted,
//!                                             rust = the same loop compiled by rustc
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use cjc_repro::dmath::DetMath;
use cjc_runtime::value::Value;
use cjc_runtime::Tensor;

static ALLOCS: AtomicU64 = AtomicU64::new(0);
struct Counting;
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        System.realloc(p, l, n)
    }
}
#[global_allocator]
static GLOBAL: Counting = Counting;

fn splitmix(seed: u64, n: usize, lo: f64, hi: f64) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            lo + (hi - lo) * ((z >> 11) as f64 * (1.0 / (1u64 << 53) as f64))
        })
        .collect()
}

fn fnv(xs: &[f64]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for x in xs {
        for b in x.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// Median-of-9 batched timing; returns (seconds per call, output of the last call, allocs per call).
fn measure(mut f: impl FnMut() -> Vec<f64>) -> (f64, Vec<f64>, u64) {
    let a0 = ALLOCS.load(Ordering::Relaxed);
    let t0 = Instant::now();
    let mut out = f();
    let one = t0.elapsed().as_secs_f64().max(1e-9);
    let allocs = ALLOCS.load(Ordering::Relaxed) - a0;
    let iters = ((0.05 / one).ceil() as usize).clamp(1, 1_000_000);
    let mut batches = Vec::with_capacity(9);
    for _ in 0..9 {
        let t = Instant::now();
        for _ in 0..iters {
            out = black_box(f());
        }
        batches.push(t.elapsed().as_secs_f64() / iters as f64);
    }
    batches.sort_by(|a, b| a.total_cmp(b));
    (batches[4], out, allocs)
}

fn lang_loop_src(n: usize) -> String {
    format!(
        "fn main() -> f64 {{\n    let s = 0.0;\n    let x = 0.0;\n    let i = 0;\n    while i < {n} {{\n        s = s + x * 0.5;\n        x = x + 1.0;\n        i = i + 1;\n    }}\n    s\n}}\n"
    )
}

fn as_f64(v: &Value) -> f64 {
    match v {
        Value::Float(f) => *f,
        Value::Int(i) => *i as f64,
        other => panic!("expected a float result, got {}", other.type_name()),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: baseline <case> <n>");
        std::process::exit(2);
    }
    let case = args[1].as_str();
    let n: usize = args[2].parse().expect("n");
    let x = splitmix(0x5EED_0001, n, -1.0, 1.0);
    let y = splitmix(0x5EED_0002, n, -1.0, 1.0);
    let e = splitmix(0x5EED_0003, n, -5.0, 5.0);

    let (secs, out, allocs) = match case {
        "sum_cjc" => {
            let t = Tensor::from_vec(x.clone(), &[n]).unwrap();
            measure(|| vec![black_box(&t).sum()])
        }
        "sum_rust" => measure(|| vec![black_box(&x).iter().sum::<f64>()]),
        "dot_cjc" => {
            let a = Value::Tensor(Tensor::from_vec(x.clone(), &[n]).unwrap());
            let b = Value::Tensor(Tensor::from_vec(y.clone(), &[n]).unwrap());
            let args = [a, b];
            measure(|| {
                match cjc_runtime::builtins::dispatch_builtin("dot", black_box(&args)) {
                    Ok(Some(v)) => vec![as_f64(&v)],
                    other => panic!("dot builtin: {other:?}"),
                }
            })
        }
        "dot_rust" => measure(|| {
            let (a, b) = (black_box(&x), black_box(&y));
            let mut s = 0.0;
            for i in 0..a.len() {
                s += a[i] * b[i];
            }
            vec![s]
        }),
        "matmul_cjc" => {
            let a = Tensor::from_vec(splitmix(0x5EED_0004, n * n, -1.0, 1.0), &[n, n]).unwrap();
            let b = Tensor::from_vec(splitmix(0x5EED_0005, n * n, -1.0, 1.0), &[n, n]).unwrap();
            measure(|| black_box(&a).matmul(black_box(&b)).unwrap().to_vec())
        }
        "matmul_rust" => {
            let a = splitmix(0x5EED_0004, n * n, -1.0, 1.0);
            let b = splitmix(0x5EED_0005, n * n, -1.0, 1.0);
            measure(|| {
                let (a, b) = (black_box(&a), black_box(&b));
                let mut c = vec![0.0; n * n];
                for i in 0..n {
                    for k in 0..n {
                        let aik = a[i * n + k];
                        for j in 0..n {
                            c[i * n + j] += aik * b[k * n + j];
                        }
                    }
                }
                c
            })
        }
        "exp_cjc" => measure(|| black_box(&e).iter().map(|v| v.det_exp()).collect()),
        "exp_rust" => measure(|| black_box(&e).iter().map(|v| v.exp()).collect()),
        "loop_rust" => measure(|| {
            let (mut s, mut xv) = (0.0f64, 0.0f64);
            for _ in 0..black_box(n) {
                s += xv * 0.5;
                xv += 1.0;
            }
            vec![s]
        }),
        "loop_lang_mir" | "loop_lang_eval" => {
            let (program, diags) = cjc_parser::parse_source(&lang_loop_src(n));
            assert!(!diags.has_errors(), "lang loop failed to parse");
            let mir = case == "loop_lang_mir";
            measure(|| {
                let v = if mir {
                    cjc_mir_exec::run_program_with_executor(black_box(&program), 42).unwrap().0
                } else {
                    cjc_eval::Interpreter::new(42).exec(black_box(&program)).unwrap()
                };
                vec![as_f64(&v)]
            })
        }
        _ => {
            eprintln!("unknown case {case}");
            std::process::exit(2);
        }
    };
    println!("{secs:.6e} {:016x} {allocs}", fnv(&out));
}
