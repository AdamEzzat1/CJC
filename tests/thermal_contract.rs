//! The thermal-layer contract (DAPP Phase 1 step 3,
//! `docs/program/PHASE1-STEP3-DESIGN.md`): **partition is a function of the
//! problem, schedule is a function of the machine.** Thermal mode, thread cap
//! and the burst/sustain throttle may change how many units run at once, never
//! a unit's boundaries or the order units are combined in.
//!
//! 1. A source scan: only `schedule.rs` and `runtime_policy.rs` (plus a short
//!    allow-list that reports the cap) touch rayon or read the thread count.
//! 2. Bits: every parallel kernel gives the same bits under every thermal
//!    mode, thread cap, adaptive setting and injected throttle pattern.
//! 3. `reduce_units` combines in unit order on the fixed tree, under every
//!    schedule, even for a non-associative combine.

use std::path::{Path, PathBuf};

use cjc_quantum::kernels;
use cjc_runtime::complex::ComplexF64;
use cjc_runtime::fixed_tree::fixed_tree_reduce;
use cjc_runtime::runtime_policy::{self as rp, ThermalMode};
use cjc_runtime::schedule::{reduce_units, Partition};
use cjc_runtime::tensor::Tensor;

// ── 1. Source scan ───────────────────────────────────────────────────────────

/// Calls that choose parallelism or read the thread count.
const SCHEDULING_CALLS: &[&str] = &[
    "rayon::",
    "par_chunks",
    "par_iter",
    "into_par_iter",
    "current_num_threads",
    "current_effective_threads",
    "run_parallel",
];

/// Files allowed to use them, and why.
const ALLOWED: &[&str] = &[
    // The contract's two modules.
    "crates/cjc-runtime/src/schedule.rs",
    "crates/cjc-runtime/src/runtime_policy.rs",
    // Report the cap to users (`runtime_policy_*` builtins); sizes nothing.
    "crates/cjc-runtime/src/builtins.rs",
    // Applies `--threads` / thermal mode at startup.
    "crates/cjc-cli/src/lib.rs",
];

fn rust_sources(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            rust_sources(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

#[test]
fn only_the_schedule_layer_touches_parallelism() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    for krate in std::fs::read_dir(root.join("crates")).unwrap() {
        let src = krate.unwrap().path().join("src");
        if src.is_dir() {
            rust_sources(&src, &mut files);
        }
    }
    files.sort();
    assert!(files.len() > 100, "scan found only {} files", files.len());

    let mut offences = Vec::new();
    for file in &files {
        let rel = file.strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/");
        if ALLOWED.contains(&rel.as_str()) {
            continue;
        }
        let text = std::fs::read_to_string(file).unwrap();
        for (n, line) in text.lines().enumerate() {
            let code = line.trim_start();
            if code.starts_with("//") {
                continue; // comments and doc comments may name the rule
            }
            for call in SCHEDULING_CALLS {
                if code.contains(call) {
                    offences.push(format!("{rel}:{}: `{call}`: {}", n + 1, code));
                }
            }
        }
    }
    assert!(
        offences.is_empty(),
        "parallelism outside cjc_runtime::schedule (use Partition + for_each_unit / reduce_units, \
         or schedule::max_concurrency for crates with their own threads):\n{}",
        offences.join("\n")
    );
}

// ── 2. Bits under every machine setting ──────────────────────────────────────

fn splitmix(seed: u64, n: usize) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        })
        .collect()
}

/// FNV-1a over the bits of every parallel kernel's output.
fn kernels_fingerprint() -> Vec<(&'static str, u64)> {
    fn fnv(xs: impl IntoIterator<Item = f64>) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for x in xs {
            for b in x.to_bits().to_le_bytes() {
                h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
            }
        }
        h
    }
    let mut out = Vec::new();

    // matmul above the threading threshold (300^3 >= 2^24) and below it.
    for &(m, n, k, name) in &[(300, 260, 220, "matmul banded"), (90, 70, 130, "matmul serial")] {
        let a = Tensor::from_vec(splitmix(1, m * k), &[m, k]).unwrap();
        let b = Tensor::from_vec(splitmix(2, k * n), &[k, n]).unwrap();
        out.push((name, fnv(a.matmul(&b).unwrap().to_vec())));
    }

    // bmm over batches (m * k >= 4096).
    let a = Tensor::from_vec(splitmix(3, 6 * 64 * 96), &[6, 64, 96]).unwrap();
    let b = Tensor::from_vec(splitmix(4, 6 * 96 * 50), &[6, 96, 50]).unwrap();
    out.push(("bmm", fnv(a.bmm(&b).unwrap().to_vec())));

    // Element-wise SIMD binop above its parallel threshold (100 000).
    let x = Tensor::from_vec(splitmix(5, 300_001), &[300_001]).unwrap();
    let y = Tensor::from_vec(splitmix(6, 300_001), &[300_001]).unwrap();
    out.push(("simd add", fnv(x.add(&y).unwrap().to_vec())));

    // Quantum: 2^18 amplitudes = 4 units of single-qubit pairs.
    let re = splitmix(7, 1 << 18);
    let im = splitmix(8, 1 << 18);
    let mut amps: Vec<ComplexF64> = re.iter().zip(&im).map(|(&r, &i)| ComplexF64::new(r, i)).collect();
    let h = std::f64::consts::FRAC_1_SQRT_2;
    let u = [
        [ComplexF64::new(h, 0.0), ComplexF64::new(h, 0.0)],
        [ComplexF64::new(h, 0.0), ComplexF64::new(-h, 0.0)],
    ];
    for q in [0, 9, 17] {
        kernels::apply_single_qubit(&mut amps, q, u);
    }
    kernels::apply_cnot(&mut amps, 3, 16);
    out.push(("quantum amps", fnv(amps.iter().flat_map(|c| [c.re, c.im]))));
    out.push(("quantum probs", fnv(kernels::probabilities(&amps))));

    out
}

/// Throttle patterns injected into the burst/sustain decision.
fn patterns() -> Vec<(&'static str, Option<Vec<bool>>)> {
    vec![
        ("clock", None),
        ("always", Some(vec![true])),
        ("never", Some(vec![false])),
        ("alternate", Some(vec![true, false])),
        ("burst then sustain", Some(vec![false, false, false, true, true])),
    ]
}

fn with_policy<R>(mode: ThermalMode, threads: usize, adaptive: bool, pattern: Option<Vec<bool>>, f: impl FnOnce() -> R) -> R {
    rp::reset();
    rp::set_thermal_mode(mode);
    rp::set_threads(threads);
    rp::set_adaptive(adaptive);
    rp::force_throttle_pattern(pattern);
    let r = f();
    rp::force_throttle_pattern(None);
    rp::reset();
    r
}

#[test]
fn kernels_bits_do_not_depend_on_thermal_policy() {
    let want = with_policy(ThermalMode::MaxPerf, 1, false, None, kernels_fingerprint);
    for mode in [ThermalMode::Cool, ThermalMode::Balanced, ThermalMode::MaxPerf] {
        for threads in [0, 1, 2, 3, 8] {
            for adaptive in [true, false] {
                for (pname, pattern) in patterns() {
                    let got = with_policy(mode, threads, adaptive, pattern, kernels_fingerprint);
                    assert_eq!(
                        got, want,
                        "mode {mode:?}, threads {threads}, adaptive {adaptive}, throttle {pname}"
                    );
                }
            }
        }
    }
}

// ── 3. reduce_units: unit order on the fixed tree, under every schedule ─────

#[test]
fn reduce_units_is_the_fixed_tree_in_unit_order() {
    // A non-associative combine that records its shape.
    for (len, unit) in [(1, 1), (5, 1), (6, 1), (9, 1), (1000, 7), (4096, 64)] {
        let p = Partition::new(len, unit);
        let leaves: Vec<String> = (0..p.units()).map(|u| u.to_string()).collect();
        let want = fixed_tree_reduce(&leaves, &|l: &String, r: &String| format!("({l} {r})"));
        for (pname, pattern) in patterns() {
            for threads in [1, 2, 8] {
                let got = with_policy(ThermalMode::Balanced, threads, true, pattern.clone(), || {
                    reduce_units(&p, |u| u.to_string(), |l: &String, r: &String| format!("({l} {r})"))
                });
                assert_eq!(got, want, "len {len} unit {unit} threads {threads} throttle {pname}");
            }
        }
    }
    assert_eq!(reduce_units(&Partition::new(0, 4), |u| u, |a, b| a + b), None);
}

#[test]
fn reduce_units_float_sum_is_schedule_invariant() {
    // Each unit sums its slice left to right; units combine on the tree.
    let xs: Vec<f64> = splitmix(9, 1 << 20).iter().map(|x| x * 1e8f64.powf(x.abs())).collect();
    let p = Partition::new(xs.len(), 4096);
    let unit_sum = |u: usize| xs[p.range(u)].iter().fold(0.0, |s, x| s + x);
    let leaves: Vec<f64> = (0..p.units()).map(unit_sum).collect();
    let want = fixed_tree_reduce(&leaves, &|a: &f64, b: &f64| a + b).unwrap().to_bits();
    for mode in [ThermalMode::Cool, ThermalMode::MaxPerf] {
        for (pname, pattern) in patterns() {
            for threads in [0, 1, 3, 8] {
                let got = with_policy(mode, threads, true, pattern.clone(), || {
                    reduce_units(&p, unit_sum, |a: &f64, b: &f64| a + b).unwrap()
                });
                assert_eq!(got.to_bits(), want, "{mode:?} threads {threads} throttle {pname}");
            }
        }
    }
}
