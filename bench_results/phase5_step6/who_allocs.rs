//! Who allocates: a call stack for every K-th allocation, summed by the innermost functions of our own crates.
use std::{alloc::{GlobalAlloc, Layout, System}, backtrace::Backtrace, cell::{Cell, RefCell}, collections::BTreeMap};
struct C; thread_local! { static ON: Cell<bool> = const { Cell::new(false) }; static N: Cell<u64> = const { Cell::new(0) }; static S: RefCell<Vec<Backtrace>> = const { RefCell::new(Vec::new()) }; static K: Cell<u64> = const { Cell::new(1) }; }
fn hit() { if ON.get() { N.set(N.get() + 1); if N.get() % K.get() == 0 { ON.set(false); let b = Backtrace::force_capture(); S.with(|s| s.borrow_mut().push(b)); ON.set(true); } } }
unsafe impl GlobalAlloc for C {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 { hit(); System.alloc(l) }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) { System.dealloc(p, l) }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, s: usize) -> *mut u8 { hit(); System.realloc(p, l, s) }
}
#[global_allocator] static A: C = C;
fn main() {
    let f = std::env::args().nth(1).unwrap(); K.set(std::env::args().nth(2).unwrap().parse().unwrap());
    let (p, _) = cjc_parser::parse_source(&std::fs::read_to_string(&f).unwrap());
    ON.set(true); let _ = cjc_mir_exec::run_program_optimized(&p, 42); ON.set(false);
    let s = S.take(); let mut m: BTreeMap<String, usize> = BTreeMap::new();
    for b in &s { let t = b.to_string(); let l: Vec<&str> = t.lines().collect(); let mut out = vec![];
        for i in 0..l.len() { if let Some((_, n)) = l[i].trim().split_once(": ") { if n.starts_with("cjc_") || n.starts_with("impl$") || n.contains("cjc_") && !n.contains("who_allocs") {
            let at = l.get(i + 1).map(|x| x.trim().rsplit(['\\', '/']).next().unwrap_or("").split(':').take(2).collect::<Vec<_>>().join(":")).unwrap_or_default();
            out.push(format!("{} [{at}]", n.split('<').next().unwrap_or(n).rsplit("::").next().unwrap_or(n))); if out.len() == 2 { break } } } }
        *m.entry(out.join(" < ")).or_default() += 1; }
    let mut v: Vec<_> = m.into_iter().collect(); v.sort_by_key(|x| std::cmp::Reverse(x.1));
    eprintln!("\n== {f}: {} allocations, {} samples", N.get(), s.len()); for (k, c) in v.iter().take(11) { eprintln!("{:>5.1}%  {k}", *c as f64 / s.len() as f64 * 100.0); }
}
