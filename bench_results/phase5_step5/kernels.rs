//! a * b + c - d, four ways. All give the same bits.
use cjc_runtime::tensor::Tensor;
use std::{hint::black_box, time::Instant};
#[derive(Clone, Copy)]
enum Op { Add, Sub, Mul, Div }
#[derive(Clone, Copy)]
enum Code { Load(usize), Bin(Op) } // postfix; Load of the right operand is folded into the operation
macro_rules! lp { ($x:expr,$y:expr,$o:tt) => { for (x, y) in $x.iter_mut().zip($y) { *x = *x $o *y } } }
#[target_feature(enable = "avx2")]
unsafe fn upd(x: &mut [f64], y: &[f64], op: Op) { match op { Op::Add => lp!(x,y,+), Op::Sub => lp!(x,y,-), Op::Mul => lp!(x,y,*), Op::Div => lp!(x,y,/) } }
#[target_feature(enable = "avx2")]
unsafe fn hand(o: &mut [f64], a: &[f64], b: &[f64], c: &[f64], d: &[f64]) { let n = o.len(); let (a,b,c,d) = (&a[..n],&b[..n],&c[..n],&d[..n]); for i in 0..n { o[i] = a[i]*b[i]+c[i]-d[i] } }
fn blocks(leaves: &[Vec<f64>], code: &[Code], block: usize) -> Vec<f64> {
    let n = leaves[0].len(); let mut out = Vec::with_capacity(n); let mut i = 0;
    while i < n {
        let e = (i + block).min(n); let mut k = 1;
        let Code::Load(first) = code[0] else { unreachable!() };
        out.extend_from_slice(&leaves[first][i..e]);
        while k < code.len() { let (Code::Load(l), Code::Bin(op)) = (code[k], code[k+1]) else { unreachable!() }; unsafe { upd(&mut out[i..e], &leaves[l][i..e], op) }; k += 2; }
        i = e;
    }
    out
}
fn inplace(l: &[Vec<f64>]) -> Vec<f64> {
    let mut t: Vec<f64> = cjc_runtime::tensor_simd::simd_binop(&l[0], &l[1], cjc_runtime::tensor_simd::BinOp::Mul);
    unsafe { upd(&mut t, &l[2], Op::Add); upd(&mut t, &l[3], Op::Sub); } t
}
fn main() {
    println!("ns per element, median of 15\n{:>9} {:>8} {:>9} {:>8} {:>8} {:>8} {:>8} {:>8}", "n", "today", "in-place", "b=128", "b=512", "b=2048", "b=8192", "by hand");
    let code = [Code::Load(0), Code::Load(1), Code::Bin(Op::Mul), Code::Load(2), Code::Bin(Op::Add), Code::Load(3), Code::Bin(Op::Sub)];
    let _ = Op::Div;
    for n in [4usize, 16, 64, 256, 1000, 4000, 10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000] {
        let l: Vec<Vec<f64>> = (0..4).map(|k| (0..n).map(|i| ((i * 7919 + k * 104729) % 1000) as f64 / 7.0 + 0.1).collect()).collect();
        let t: Vec<Tensor> = l.iter().map(|v| Tensor::from_vec(v.clone(), &[n]).unwrap()).collect();
        let iters = (2_000_000 / n).clamp(1, 20_000);
        let f: Vec<Box<dyn Fn() -> Vec<f64>>> = vec![
            Box::new(|| inplace(&l)),
            Box::new(|| blocks(&l, &code, 128)), Box::new(|| blocks(&l, &code, 512)), Box::new(|| blocks(&l, &code, 2048)), Box::new(|| blocks(&l, &code, 8192)),
            Box::new(|| { let mut o = vec![0.0; n]; unsafe { hand(&mut o, &l[0], &l[1], &l[2], &l[3]) }; o })];
        let today = || t[0].mul_elem(&t[1]).unwrap().add(&t[2]).unwrap().sub(&t[3]).unwrap();
        let want: Vec<u64> = today().to_vec().iter().map(|x| x.to_bits()).collect();
        for g in &f { assert!(g().iter().map(|x| x.to_bits()).eq(want.iter().copied())); }
        let mut times = vec![vec![]; 7];
        for r in 0..15 { for j in 0..7 { let j = (j + r) % 7; let s = Instant::now();
            for _ in 0..iters { if j == 0 { black_box(today()); } else { black_box(f[j-1]()); } }
            times[j].push(s.elapsed().as_nanos() as f64 / (iters * n) as f64); } }
        print!("{n:>9}"); for v in &mut times { v.sort_by(f64::total_cmp); print!(" {:>8.2}", v[7]); } println!();
    }
}
