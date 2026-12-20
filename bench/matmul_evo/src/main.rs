//! mmevo: evolutionary A/B harness for the fixed-tree matmul (ADR-0059).
//!
//! Usage: mmevo <rounds> <cases> <variants>
//!   cases:    comma list of `s<n>` (n×n×n, 1 thread), `t<T>:<n>` (T threads, BAND-row bands),
//!             `r<m>x<n>x<k>` (rectangular, 1 thread) or `t<T>:r<m>x<n>x<k>`
//!   variants: comma list of names from kernels::VARIANTS; the champion `c0` and its A/A
//!             copy `c0-aa` are always run (A/A not noise => the case is void).
//!   `mmevo peak`: GFLOP/s of the 4x16 no-FMA inner loop on L1-resident data.
//!
//! Gate: every variant must give the champion's bits on the gate shapes (ragged included),
//! serially and banded, before anything is timed. Timing: rounds of one ~40 ms batch per
//! variant, order rotated each round; per round the ratio variant/c0. Reported: median
//! time, GFLOP/s, median ratio and a distribution-free 95% CI for the median ratio
//! (binomial order statistics). Verdict: better (CI < 1), worse (CI > 1), else noise.
use std::hint::black_box;
use std::time::Instant;

mod kernels;
use kernels::{Kernel, VARIANTS};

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

#[derive(Clone, Copy)]
struct Case { m: usize, n: usize, k: usize, threads: usize }

fn parse_case(s: &str) -> Case {
    if let Some(r) = s.strip_prefix('s') {
        let n = r.parse().unwrap();
        Case { m: n, n, k: n, threads: 1 }
    } else if let Some(r) = s.strip_prefix('t') {
        // t<T>:<n> square, or t<T>:r<m>x<n>x<k> rectangular, on T threads
        let (t, rest) = r.split_once(':').unwrap();
        let mut c = parse_case(&if rest.starts_with('r') { rest.to_string() } else { format!("s{rest}") });
        c.threads = t.parse().unwrap();
        c
    } else if let Some(r) = s.strip_prefix('r') {
        let d: Vec<usize> = r.split('x').map(|x| x.parse().unwrap()).collect();
        Case { m: d[0], n: d[1], k: d[2], threads: 1 }
    } else {
        panic!("bad case {s}")
    }
}

fn pool(t: usize) -> &'static rayon::ThreadPool {
    use std::sync::OnceLock;
    static P: [OnceLock<rayon::ThreadPool>; 65] = [const { OnceLock::new() }; 65];
    P[t].get_or_init(|| rayon::ThreadPoolBuilder::new().num_threads(t).build().unwrap())
}

/// Run `kern` over fixed `band`-row bands on `t` threads (t = 1: one call).
fn run(kern: Kernel, band: usize, t: usize, a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    if t <= 1 {
        return kern(a, b, m, n, k);
    }
    use rayon::prelude::*;
    let mut c = vec![0.0f64; m * n];
    if m == 0 || n == 0 || k == 0 {
        return c;
    }
    pool(t).install(|| {
        c.par_chunks_mut(band * n).enumerate().for_each(|(bi, cb)| {
            let rows = cb.len() / n;
            let r0 = bi * band;
            cb.copy_from_slice(&kern(&a[r0 * k..(r0 + rows) * k], b, rows, n, k));
        });
    });
    c
}

fn time_batch(kern: Kernel, band: usize, c: Case, a: &[f64], b: &[f64]) -> f64 {
    let t = Instant::now();
    black_box(run(kern, band, c.threads, black_box(a), black_box(b), c.m, c.n, c.k));
    let one = t.elapsed().as_secs_f64().max(1e-7);
    let iters = ((0.04 / one) as usize).clamp(1, 200_000);
    let t = Instant::now();
    for _ in 0..iters {
        black_box(run(kern, band, c.threads, black_box(a), black_box(b), c.m, c.n, c.k));
    }
    t.elapsed().as_secs_f64() / iters as f64
}

/// 0-based (lo, hi) indices of a ≥95% distribution-free CI for the median of `n` sorted values.
fn median_ci(n: usize) -> (usize, usize) {
    // largest j with 2 * P(Bin(n, 1/2) <= j - 1) <= 0.05; CI = [x_(j), x_(n+1-j)] 1-based
    let mut pmf = vec![0.0f64; n + 1];
    pmf[0] = 0.5f64.powi(n as i32);
    for i in 1..=n {
        pmf[i] = pmf[i - 1] * (n + 1 - i) as f64 / i as f64;
    }
    let mut j = 0;
    let mut cdf = 0.0;
    for i in 0..n {
        cdf += pmf[i];
        if 2.0 * cdf <= 0.05 { j = i + 1; } else { break; }
    }
    // CI = [x_(j), x_(n+1-j)] 1-based = indices j-1 .. n-j (0-based); coverage 1 - 2*P(Bin <= j-1)
    if j == 0 { (0, n - 1) } else { (j - 1, n - j) }
}

fn bits_equal(x: &[f64], y: &[f64]) -> bool {
    x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(|s| s.as_str()) == Some("peak") {
        for _ in 0..3 {
            println!("peak 4x16 no-FMA, L1-resident: {:.2} GFLOP/s", kernels::peak());
        }
        return;
    }
    let rounds: usize = args.get(1).map(|s| s.parse().unwrap()).unwrap_or(9);
    let cases: Vec<(String, Case)> = args.get(2).map(|s| s.as_str()).unwrap_or("s32,s64,s128,s256,s512,t8:256,t8:512")
        .split(',').map(|x| (x.to_string(), parse_case(x))).collect();
    let pick: Option<Vec<String>> = args.get(3).map(|s| s.split(',').map(String::from).collect());
    let vars: Vec<&(&str, Kernel, usize)> = VARIANTS.iter()
        .filter(|v| v.0 == "c0" || v.0 == "c0-aa" || pick.as_ref().map_or(true, |p| p.iter().any(|q| q == v.0)))
        .collect();
    assert_eq!(vars[0].0, "c0");
    assert_eq!(vars[1].0, "c0-aa");

    // ---- correctness gate (hard constraint) ----
    let mut gate: Vec<Case> = [(1, 1, 1), (3, 5, 7), (4, 16, 64), (5, 17, 65), (65, 63, 129), (70, 130, 200),
        (64, 64, 64), (100, 37, 1000), (33, 48, 1), (130, 9, 333)]
        .iter().map(|&(m, n, k)| Case { m, n, k, threads: 1 }).collect();
    gate.extend(cases.iter().map(|x| Case { threads: 1, ..x.1 }));
    for v in &vars {
        for g in &gate {
            let a = splitmix(1, g.m * g.k);
            let b = splitmix(2, g.k * g.n);
            let want = cjc_runtime::fixed_tree::matmul_fixed_tree(&a, &b, g.m, g.n, g.k);
            for t in [1usize, 3] {
                let got = run(v.1, v.2, t, &a, &b, g.m, g.n, g.k);
                if !bits_equal(&want, &got) {
                    println!("GATE FAIL {} at {}x{}x{} threads={} -- rejected, not timed", v.0, g.m, g.n, g.k, t);
                    std::process::exit(1);
                }
            }
        }
    }
    println!("gate: {} variants bit-identical to the library kernel (serial and banded)", vars.len());
    let (lo, hi) = median_ci(rounds);
    println!("rounds={rounds}; median CI = order statistics {}..{} (1-based)", lo + 1, hi + 1);
    println!("{:<10} {:<14} {:>11} {:>8} {:>7} {:>15}  verdict", "case", "variant", "median", "GFLOP/s", "ratio", "95% CI");

    for (label, c) in &cases {
        let a = splitmix(3, c.m * c.k);
        let b = splitmix(4, c.k * c.n);
        for v in &vars { black_box(run(v.1, v.2, c.threads, &a, &b, c.m, c.n, c.k)); } // warm-up
        let mut times: Vec<Vec<f64>> = vec![Vec::new(); vars.len()];
        for r in 0..rounds {
            for j in 0..vars.len() {
                let i = (j + r) % vars.len();
                times[i].push(time_batch(vars[i].1, vars[i].2, *c, &a, &b));
            }
        }
        // A/A control (index 1): if c0 vs itself is not noise, this case's verdicts are void.
        let aa_void = {
            let mut r: Vec<f64> = times[1].iter().zip(&times[0]).map(|(x, y)| x / y).collect();
            r.sort_by(|x, y| x.partial_cmp(y).unwrap());
            r[lo] > 1.0 || r[hi] < 1.0
        };
        for (vi, v) in vars.iter().enumerate() {
            let mut ratios: Vec<f64> = times[vi].iter().zip(&times[0]).map(|(x, y)| x / y).collect();
            ratios.sort_by(|x, y| x.partial_cmp(y).unwrap());
            let mut ts = times[vi].clone();
            ts.sort_by(|x, y| x.partial_cmp(y).unwrap());
            let med_t = ts[rounds / 2];
            let gf = 2.0 * (c.m * c.n * c.k) as f64 / med_t / 1e9;
            let (cl, ch) = (ratios[lo], ratios[hi]);
            let verdict = if vi == 0 { "champion" } else if vi == 1 { if aa_void { "A/A FAIL: case VOID" } else { "A/A ok" } }
                else if aa_void { "void" } else if ch < 1.0 { "BETTER" } else if cl > 1.0 { "worse" } else { "noise" };
            let tstr = if med_t < 1e-3 { format!("{:.2}us", med_t * 1e6) } else { format!("{:.3}ms", med_t * 1e3) };
            println!("{:<10} {:<14} {:>11} {:>8.2} {:>7.3} {:>7.3}-{:<7.3}  {}", label, v.0, tstr, gf, ratios[rounds / 2], cl, ch, verdict);
        }
    }
}
