use std::{alloc::{GlobalAlloc, Layout, System}, sync::atomic::{AtomicU64, Ordering::Relaxed}, time::Instant};
struct C; static N: AtomicU64 = AtomicU64::new(0); static B: AtomicU64 = AtomicU64::new(0);
unsafe impl GlobalAlloc for C {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 { N.fetch_add(1, Relaxed); B.fetch_add(l.size() as u64, Relaxed); System.alloc(l) }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) { System.dealloc(p, l) }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, s: usize) -> *mut u8 { N.fetch_add(1, Relaxed); B.fetch_add(s as u64, Relaxed); System.realloc(p, l, s) }
}
#[global_allocator] static A: C = C;
fn run(n: usize, body: &str, iters: usize) -> (f64, f64, f64) {
    let src = format!("fn main() {{ let a: Any = Tensor.ones([{n}]); let b: Any = Tensor.ones([{n}]); let c: Any = Tensor.ones([{n}]); let d: Any = Tensor.ones([{n}]); let mut r: Any = a; let mut x: Any = 1.5; let mut i = 0; while i < {iters} {{ {body} i = i + 1; }} print(r.sum()); print(d.sum()); print(c.sum()); print(b.sum()); print(a.sum()); print(x); }}");
    let (p, d) = cjc_parser::parse_source(&src); assert!(!d.has_errors());
    let (n0, b0, t) = (N.load(Relaxed), B.load(Relaxed), Instant::now());
    cjc_mir_exec::run_program_optimized(&p, 1).unwrap();
    ((N.load(Relaxed) - n0) as f64, (B.load(Relaxed) - b0) as f64, t.elapsed().as_nanos() as f64)
}
fn main() {
    println!("{:26} {:>6} {:>8} {:>10} {:>9}", "per iteration", "n", "allocs", "bytes", "ns");
    for n in [4, 1000] {
        for body in ["", "x = x * 1.5;", "r = a;", "r = a * b;", "r = a * b + c;", "r = a * b + c - d;", "r = a * 2.0;"] {
            let k = 20_000; let go = || { let (h, l) = (run(n, body, 2 * k), run(n, body, k)); ((h.0 - l.0) / k as f64, (h.1 - l.1) / k as f64, (h.2 - l.2) / k as f64) };
            let mut v: Vec<_> = (0..7).map(|_| go()).collect(); v.sort_by(|a, b| a.2.total_cmp(&b.2));
            println!("{:26} {n:>6} {:>8.1} {:>10.0} {:>9.0}", if body.is_empty() { "(loop only)" } else { body }, v[3].0, v[3].1, v[3].2);
        }
    }
    let t = cjc_runtime::tensor::Tensor::from_vec(vec![1.0; 4], &[4]).unwrap();
    let mut v: Vec<f64> = (0..9).map(|_| { let s = Instant::now(); for _ in 0..200_000 { std::hint::black_box(t.clone()); } s.elapsed().as_nanos() as f64 / 2e5 }).collect(); v.sort_by(f64::total_cmp);
    println!("Tensor::clone alone: {:.0} ns; size of Tensor {} bytes, of Value {} bytes", v[4], std::mem::size_of::<cjc_runtime::tensor::Tensor>(), std::mem::size_of::<cjc_runtime::value::Value>());
}
