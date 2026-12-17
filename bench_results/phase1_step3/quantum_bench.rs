use cjc_quantum::kernels;
use cjc_runtime::complex::ComplexF64;
use std::hint::black_box;
use std::time::Instant;
fn main() {
    let nq: usize = std::env::args().nth(1).unwrap().parse().unwrap();
    let n = 1usize << nq;
    let mut s = 1u64;
    let mut amps: Vec<ComplexF64> = (0..n).map(|_| { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ComplexF64::new((s >> 11) as f64 / 9.0e15, 0.25) }).collect();
    let h = std::f64::consts::FRAC_1_SQRT_2;
    let u = [[ComplexF64::new(h, 0.0), ComplexF64::new(h, 0.0)], [ComplexF64::new(h, 0.0), ComplexF64::new(-h, 0.0)]];
    let mut step = |a: &mut Vec<ComplexF64>| -> Vec<f64> {
        for q in 0..nq { kernels::apply_single_qubit(a, q, u); }
        kernels::apply_cnot(a, 0, nq - 1);
        kernels::probabilities(a)
    };
    let init = amps.clone();
    let mut fresh = init.clone(); let check = step(&mut fresh);
    let t = Instant::now(); let mut out = step(&mut amps); let one = t.elapsed().as_secs_f64();
    let iters = ((0.1 / one).ceil() as usize).clamp(1, 1000);
    let mut b = Vec::new();
    for _ in 0..9 { let t = Instant::now(); for _ in 0..iters { out = black_box(step(black_box(&mut amps))); } b.push(t.elapsed().as_secs_f64() / iters as f64); }
    b.sort_by(|x, y| x.total_cmp(y));
    let mut hsh = 0xcbf29ce484222325u64; let _ = &out; for x in &check { for by in x.to_bits().to_le_bytes() { hsh = (hsh ^ by as u64).wrapping_mul(0x100000001b3); } }
    println!("{:.6e} {:016x} 0", b[4], hsh);
}
