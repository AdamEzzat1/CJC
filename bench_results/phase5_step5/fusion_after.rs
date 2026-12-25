//! After step 5: a chain of tensor operations with temporaries reused, against one fused pass.
use cjc_runtime::{schedule::{for_each_unit, Partition}, tensor::Tensor, tensor_arith::tensors, tensor_simd::BinOp};
use std::{hint::black_box, time::Instant};
macro_rules! lp { ($x:expr,$y:expr,$o:tt) => { for (x, y) in $x.iter_mut().zip($y) { *x = *x $o *y } } }
#[target_feature(enable = "avx2")]
unsafe fn upd(x: &mut [f64], y: &[f64], op: BinOp) { match op { BinOp::Add => lp!(x,y,+), BinOp::Sub => lp!(x,y,-), BinOp::Mul => lp!(x,y,*), BinOp::Div => lp!(x,y,/) } }
fn step(k: usize) -> (usize, BinOp) { (1 + k % 3, [BinOp::Mul, BinOp::Add, BinOp::Sub][k % 3]) }
fn fused(t: &[Tensor], ops: usize) -> Tensor {
    let n = t[0].len(); let l: Vec<_> = t.iter().map(|t| t.buffer.borrow_data()).collect(); let l: Vec<&[f64]> = l.iter().map(|l| &l[..]).collect();
    let block = |r: std::ops::Range<usize>, out: &mut [f64]| { out.copy_from_slice(&l[0][r.clone()]); for k in 0..ops { let (y, op) = step(k); unsafe { upd(out, &l[y][r.clone()], op) } } };
    let mut out = vec![0.0; n];
    if n >= 100_000 { let p = Partition::new(n, 4096); for_each_unit(&p, &mut out, |u, o| block(p.range(u), o)); }
    else { for (i, o) in out.chunks_mut(512).enumerate() { block(i * 512..i * 512 + o.len(), o) } }
    Tensor::from_vec(out, &[n]).unwrap()
}
fn chain(t: &[Tensor], ops: usize) -> Tensor { let mut x = t[0].clone(); for k in 0..ops { let (y, op) = step(k); x = tensors(x, t[y].clone(), op).unwrap(); } x }
fn main() {
    println!("ns per element, median of 21, and the median of the paired ratios\n{:>4} {:>9} {:>9} {:>8} {:>14}", "ops", "n", "step 5", "fused", "fused/step 5");
    for ops in [2, 3, 8] { for n in [4usize, 64, 1000, 10_000, 99_000, 100_000, 300_000, 1_000_000, 3_000_000] {
        let t: Vec<Tensor> = (0..4).map(|k| Tensor::from_vec((0..n).map(|i| ((i * 7919 + k * 104729) % 1000) as f64 / 7.0 + 0.1).collect(), &[n]).unwrap()).collect();
        assert!(chain(&t, ops).to_vec().iter().map(|x| x.to_bits()).eq(fused(&t, ops).to_vec().iter().map(|x| x.to_bits())));
        let it = (1_000_000 / n).clamp(2, 20_000);
        let go = |f: &dyn Fn() -> Tensor| { let s = Instant::now(); for _ in 0..it { black_box(f()); } s.elapsed().as_nanos() as f64 / (it * n) as f64 };
        let (mut a, mut b, mut q) = (vec![], vec![], vec![]);
        for r in 0..21 { let (x, y); if r % 2 == 0 { x = go(&|| chain(&t, ops)); y = go(&|| fused(&t, ops)); } else { y = go(&|| fused(&t, ops)); x = go(&|| chain(&t, ops)); } a.push(x); b.push(y); q.push(y / x); }
        for v in [&mut a, &mut b, &mut q] { v.sort_by(f64::total_cmp); }
        println!("{ops:>4} {n:>9} {:>9.2} {:>8.2} {:>14.2}", a[10], b[10], q[10]);
    } }
}
