// Step 4 A/B: reductions and fast paths touched by patch 0003 and the len() trims.
use cjc_runtime::Tensor;
use std::hint::black_box;
use std::time::Instant;
fn data(n: usize) -> Vec<f64> {
    let mut s = 7u64;
    (0..n).map(|_| { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((s >> 11) as f64 / 9.0e15) - 0.5 }).collect()
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let case = a[1].as_str();
    let n: usize = a[2].parse().unwrap();
    let is_flat = matches!(case, "sum" | "mean" | "add");
    let (m, k) = if is_flat { (1, n) } else { (n, 1) };
    let sq = Tensor::from_vec(data(m * m), &[m, m]).unwrap();
    let flat = Tensor::from_vec(data(k), &[k]).unwrap();
    let flat2 = Tensor::from_vec(data(k).iter().map(|x| x * 0.5).collect(), &[k]).unwrap();
    let f = |sq: &Tensor, flat: &Tensor, flat2: &Tensor| -> Vec<f64> {
        match case {
            "sum" => vec![flat.sum()],
            "mean" => vec![flat.mean()],
            "sum_axis1" => sq.sum_axis(1).unwrap().to_vec(),
            "sum_axis0" => sq.sum_axis(0).unwrap().to_vec(),
            "var_axis1" => sq.var_axis(1, false).unwrap().to_vec(),
            "softmax" => sq.softmax().unwrap().to_vec(),
            "add" => flat.add(flat2).unwrap().to_vec(),
            "sort_axis1" => sq.sort_axis(1, false).unwrap().to_vec(),
            _ => panic!("case"),
        }
    };
    let check = f(&sq, &flat, &flat2);
    let t = Instant::now(); black_box(f(black_box(&sq), black_box(&flat), black_box(&flat2))); let one = t.elapsed().as_secs_f64();
    let iters = ((0.05 / one.max(1e-9)).ceil() as usize).clamp(1, 100000);
    let mut b = Vec::new();
    for _ in 0..9 { let t = Instant::now(); for _ in 0..iters { black_box(f(black_box(&sq), black_box(&flat), black_box(&flat2))); } b.push(t.elapsed().as_secs_f64() / iters as f64); }
    b.sort_by(|x, y| x.total_cmp(y));
    let mut h = 0xcbf29ce484222325u64; for x in &check { for by in x.to_bits().to_le_bytes() { h = (h ^ by as u64).wrapping_mul(0x100000001b3); } }
    println!("{:.6e} {:016x} 0", b[4], h);
}
