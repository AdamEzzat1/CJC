//! Memory of whole programs: allocations, bytes, peak, by size, and time spent in the allocator.
use std::{alloc::{GlobalAlloc, Layout, System}, sync::atomic::{AtomicI64, AtomicU64, Ordering::Relaxed as R}, time::Instant};
struct C; static N: AtomicU64 = AtomicU64::new(0); static B: AtomicU64 = AtomicU64::new(0); static LIVE: AtomicI64 = AtomicI64::new(0); static PEAK: AtomicI64 = AtomicI64::new(0);
static H: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4]; static HB: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
fn note(s: usize) { N.fetch_add(1, R); B.fetch_add(s as u64, R); let k = match s { 0..=128 => 0, 129..=4096 => 1, 4097..=262_144 => 2, _ => 3 }; H[k].fetch_add(1, R); HB[k].fetch_add(s as u64, R); live(s as i64) }
fn live(d: i64) { let v = LIVE.fetch_add(d, R) + d; PEAK.fetch_max(v, R); }
unsafe impl GlobalAlloc for C {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 { note(l.size()); System.alloc(l) }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) { live(-(l.size() as i64)); System.dealloc(p, l) }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, s: usize) -> *mut u8 { live(-(l.size() as i64)); note(s); System.realloc(p, l, s) }
}
#[global_allocator] static A: C = C;
fn main() {
    let f = std::env::args().nth(1).unwrap(); let src = std::fs::read_to_string(&f).unwrap(); let (p, _) = cjc_parser::parse_source(&src);
    let (n0, b0, l0) = (N.load(R), B.load(R), LIVE.load(R)); PEAK.store(l0, R); let h0: Vec<u64> = H.iter().map(|h| h.load(R)).collect(); let hb0: Vec<u64> = HB.iter().map(|h| h.load(R)).collect();
    let t = Instant::now(); let ok = cjc_mir_exec::run_program_optimized(&p, 42).is_ok(); let ms = t.elapsed().as_secs_f64() * 1e3;
    let mb = |b: u64| b as f64 / 1048576.0; let n = N.load(R) - n0;
    let (b, peak) = (B.load(R) - b0, PEAK.load(R) - l0); let h: Vec<u64> = (0..4).map(|k| H[k].load(R) - h0[k]).collect(); let hb: Vec<f64> = (0..4).map(|k| (mb(HB[k].load(R) - hb0[k]) * 10.0).round() / 10.0).collect();
    // Everything above is a snapshot. The price of an allocation with its release, at a typical size of each class:
    let mut cost = 0.0; for (k, s) in [48usize, 1024, 32_768, 1 << 20].into_iter().enumerate() { let it = 20_000 >> (2 * k); let t = Instant::now(); for _ in 0..it { std::hint::black_box(Vec::<u8>::with_capacity(s)); } cost += t.elapsed().as_secs_f64() * 1e3 / it as f64 * h[k] as f64; }
    eprintln!("{:<40} ok {ok} {ms:>7.1} ms {n:>9} allocs {:>7.1} MB  peak {:>6.2} MB  allocator about {:>3.0}%  count {h:?} MB {hb:?}", &f[f.len().saturating_sub(40)..], mb(b), mb(peak as u64), cost / ms * 100.0);
}
