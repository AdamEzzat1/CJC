//! Philox keys (Phase 1 step 5, D1-D4, D6;
//! `docs/program/PHASE1-STEP5-DESIGN.md`).
//!
//! The point of a counter-based generator with explicit keys: element `i`
//! of a draw is a pure function of `(key, i)`, so any partition of the
//! index range across any number of workers, in any order, gives the same
//! bits. The Random123 known-answer vectors live with the generator
//! (`crates/cjc-repro/src/philox.rs`); these tests cover the key API, the
//! parallel property, coarse statistics and the `.cjcl` builtins.

use cjc_repro::philox::Key;
use cjc_runtime::{Tensor, Value};
use std::rc::Rc;

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn fnv(v: &[f64]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for x in v {
        for b in x.to_bits().to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
        }
    }
    h
}

/// Fill `n` values on `threads` workers. Blocks of uneven sizes are dealt
/// to workers round-robin, and each worker walks its blocks in reverse, so
/// the order of computation differs from the serial one in every way.
fn parallel_fill(key: Key, n: usize, threads: usize, normal: bool) -> Vec<f64> {
    let mut out = vec![0.0; n];
    let mut blocks: Vec<(usize, &mut [f64])> = Vec::new();
    let mut rest: &mut [f64] = &mut out;
    let mut start = 0;
    let mut size = 1;
    while !rest.is_empty() {
        let take = size.min(rest.len());
        let (head, tail) = rest.split_at_mut(take);
        blocks.push((start, head));
        start += take;
        rest = tail;
        size = size * 3 % 997 + 1;
    }
    let mut per_worker: Vec<Vec<(usize, &mut [f64])>> = (0..threads).map(|_| Vec::new()).collect();
    for (i, b) in blocks.into_iter().enumerate() {
        per_worker[i % threads].push(b);
    }
    std::thread::scope(|s| {
        for work in per_worker {
            s.spawn(move || {
                for (start, chunk) in work.into_iter().rev() {
                    if normal {
                        key.fill_normal_f64(start as u64, chunk);
                    } else {
                        key.fill_uniform_f64(start as u64, chunk);
                    }
                }
            });
        }
    });
    out
}

#[test]
fn parallel_fill_is_bitwise_serial_for_any_thread_count() {
    let key = Key::from_seed(42).fold_in(7);
    let n = 100_003;
    let serial_u = key.uniform_f64(n);
    let serial_n = key.normal_f64(n);
    for threads in [1, 2, 3, 4, 8] {
        assert_eq!(bits(&parallel_fill(key, n, threads, false)), bits(&serial_u), "uniform, {threads} threads");
        assert_eq!(bits(&parallel_fill(key, n, threads, true)), bits(&serial_n), "normal, {threads} threads");
    }
}

#[test]
fn per_worker_keys_reproduce_regardless_of_who_draws_first() {
    // The JAX pattern: split once, give worker j key j. Each worker's
    // stream does not depend on the others or on timing.
    let root = Key::from_seed(2026);
    let keys = root.split(8);
    let expected: Vec<Vec<f64>> = keys.iter().map(|k| k.uniform_f64(1000)).collect();
    let got: Vec<Vec<f64>> = std::thread::scope(|s| {
        let hs: Vec<_> = keys.iter().rev().map(|k| s.spawn(move || k.uniform_f64(1000))).collect();
        let mut v: Vec<Vec<f64>> = hs.into_iter().map(|h| h.join().unwrap()).collect();
        v.reverse();
        v
    });
    for (j, (a, b)) in expected.iter().zip(&got).enumerate() {
        assert_eq!(bits(a), bits(b), "worker {j}");
    }
}

#[test]
fn derived_keys_are_distinct() {
    let root = Key::from_seed(0);
    let mut seen = std::collections::BTreeSet::new();
    seen.insert(root);
    for k in root.split(4096) {
        assert!(seen.insert(k), "split child repeated: {k:?}");
    }
    for d in 0..4096u64 {
        assert!(seen.insert(root.fold_in(d)), "fold_in({d}) collided");
    }
    // Different parents, same child index: different children.
    assert_ne!(Key::from_seed(1).child(0), Key::from_seed(2).child(0));
    // Splitting is a pure function.
    assert_eq!(root.split(16), root.split(16));
    assert_eq!(root.fold_in(99), root.fold_in(99));
}

#[test]
fn uniform_and_normal_moments_are_plausible() {
    // Coarse: mean and variance within 5 standard errors over 10^6 draws.
    // Statistical quality proper is Random123's (BigCrush-clean, SC'11).
    let n = 1_000_000usize;
    let k = Key::from_seed(123);
    let u = k.uniform_f64(n);
    let z = k.fold_in(1).normal_f64(n);
    let mean = |v: &[f64]| cjc_repro::kahan_sum_f64(v) / v.len() as f64;
    let var = |v: &[f64], m: f64| {
        let d: Vec<f64> = v.iter().map(|x| (x - m) * (x - m)).collect();
        cjc_repro::kahan_sum_f64(&d) / v.len() as f64
    };
    let (mu, mz) = (mean(&u), mean(&z));
    let (vu, vz) = (var(&u, mu), var(&z, mz));
    let nf = n as f64;
    assert!((mu - 0.5).abs() < 5.0 * (1.0 / 12.0 / nf).sqrt(), "uniform mean {mu}");
    assert!((vu - 1.0 / 12.0).abs() < 5.0 * (1.0 / 180.0 / nf).sqrt(), "uniform var {vu}");
    assert!(mz.abs() < 5.0 / nf.sqrt(), "normal mean {mz}");
    assert!((vz - 1.0).abs() < 5.0 * (2.0 / nf).sqrt(), "normal var {vz}");

    // 64-bin chi-square on the uniforms: 63 degrees of freedom, the 99.99%
    // quantile is about 116.
    let mut bins = [0u64; 64];
    for x in &u {
        bins[(x * 64.0) as usize] += 1;
    }
    let e = nf / 64.0;
    let chi2: f64 = bins.iter().map(|&o| (o as f64 - e) * (o as f64 - e) / e).sum();
    assert!(chi2 < 116.0, "chi-square {chi2}");
}

#[test]
fn stream_is_pinned() {
    // Locks the bits of the new stream: Philox4x32-10 + the domain tags +
    // the 53-bit and Box-Muller mappings. Changing any of them moves every
    // keyed draw in every program, so it must be a deliberate, documented
    // change (and this value re-locked with the old one kept here).
    let k = Key::from_seed(42);
    assert_eq!(fnv(&k.uniform_f64(1024)), 0x9221_7f1e_350a_d3ba, "uniform stream moved");
    assert_eq!(fnv(&k.normal_f64(1024)), 0x91b0_3464_617c_54fe, "normal stream moved");
}

// ── .cjcl builtins ───────────────────────────────────────────────────────

type Outcome = Result<Vec<String>, String>;

fn parse(src: &str) -> cjc_ast::Program {
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors(), "parse errors in {src:?}");
    program
}

fn run_eval(src: &str, seed: u64) -> Outcome {
    let mut interp = cjc_eval::Interpreter::new(seed);
    interp.exec(&parse(src)).map(|_| interp.output.clone()).map_err(|e| format!("{e:?}"))
}

fn run_mir(src: &str, seed: u64) -> Outcome {
    cjc_mir_exec::run_program_with_executor(&parse(src), seed)
        .map(|(_, e)| e.output)
        .map_err(|e| format!("{e:?}"))
}

fn run_opt(src: &str, seed: u64) -> Outcome {
    cjc_mir_exec::run_program_optimized_with_executor(&parse(src), seed)
        .map(|(_, e)| e.output)
        .map_err(|e| format!("{e:?}"))
}

/// Every executor, under two different `--seed`s, prints `want`. Keyed
/// draws depend on the key only, never on the executor's own stream.
fn assert_everywhere(src: &str, want: &[String]) {
    let want: Outcome = Ok(want.to_vec());
    for seed in [42, 7] {
        assert_eq!(run_eval(src, seed), want, "eval seed {seed}:\n{src}");
        assert_eq!(run_mir(src, seed), want, "mir seed {seed}:\n{src}");
        assert_eq!(run_opt(src, seed), want, "--mir-opt seed {seed}:\n{src}");
    }
}

fn shown(v: Value) -> String {
    format!("{v}")
}

#[test]
fn builtins_match_the_rust_api_in_every_executor() {
    let k = Key::from_seed(42);
    let ks = k.split(3);
    let uni = Tensor::from_vec(ks[0].uniform_f64(6), &[2, 3]).unwrap();
    let nor = Tensor::from_vec(ks[1].normal_f64(5), &[5]).unwrap();
    let src = r#"
let k = rng_key(42);
let ks = rng_split(k, 3);
print(k);
print(ks);
print(rng_fold_in(k, 7));
print(rng_uniform(ks[0], [2, 3]));
print(rng_normal(ks[1], [5]));
"#;
    let want = vec![
        shown(Value::Int(k.to_i64())),
        shown(Value::Array(Rc::new(ks.iter().map(|c| Value::Int(c.to_i64())).collect()))),
        shown(Value::Int(k.fold_in(7).to_i64())),
        shown(Value::Tensor(uni)),
        shown(Value::Tensor(nor)),
    ];
    assert_everywhere(src, &want);
}

#[test]
fn builtins_do_not_touch_the_executor_stream() {
    // Tensor.randn after keyed draws must give what it gives without them.
    let plain = "print(Tensor.randn([3]));";
    let mixed = "let a = rng_uniform(rng_key(1), [100]);\nprint(Tensor.randn([3]));";
    assert_eq!(run_eval(plain, 42), run_eval(mixed, 42));
    assert_eq!(run_mir(plain, 42), run_mir(mixed, 42));
}

#[test]
fn builtins_reject_bad_arguments() {
    for (src, needle) in [
        ("print(rng_key(1.5));", "seed must be Int"),
        ("print(rng_uniform(2.0, [3]));", "key must be Int"),
        ("print(rng_split(rng_key(1), -1));", ""),
        ("print(rng_fold_in(rng_key(1), 0.5));", "data must be Int"),
        ("print(rng_normal(rng_key(1)));", "requires 2 arguments"),
    ] {
        for (name, r) in [("eval", run_eval(src, 42)), ("mir", run_mir(src, 42))] {
            let e = r.expect_err(&format!("{name} accepted {src}"));
            assert!(e.contains(needle), "{name}: {src} -> {e}");
        }
    }
}
