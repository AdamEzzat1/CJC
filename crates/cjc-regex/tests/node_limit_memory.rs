//! RGX-1: the node limit must hold while a pattern is compiled.
//!
//! The limit used to be checked after the whole pattern was built, so
//! `a{99999999999}` asked for memory until the process was aborted.
//!
//! This file has its own allocator that counts, so it holds one test only.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

struct Counting;
static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        PEAK.fetch_max(CURRENT.fetch_add(l.size(), Relaxed) + l.size(), Relaxed);
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        CURRENT.fetch_sub(l.size(), Relaxed);
        System.dealloc(p, l)
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[test]
fn rgx1_compiling_never_needs_much_memory() {
    // The first pattern took about 120 MB on the old code: enough to fail this
    // test, too little to harm the machine. It must stay first.
    for pattern in [
        "((a{100}){100}){100}",
        "(((a{0,100}){0,100}){0,100})",
        "(((a{100,}){100,}){100,})",
        "((a{1000}){1000}){1000}",
        "a{99999999999}",
        "a{0,99999999999}",
        "a{99999999999,}",
        "a{99999999999999999999999999}",
    ] {
        let before = CURRENT.load(Relaxed);
        PEAK.store(before, Relaxed);
        let result = cjc_regex::regex_explain(pattern, "");
        let used = PEAK.load(Relaxed) - before;
        assert!(result.is_err(), "{pattern} was accepted");
        assert!(result.unwrap_err().contains("too large"), "{pattern}: wrong error");
        // 65,536 nodes of 40 bytes, twice while the list grows and is copied.
        assert!(used < 16 << 20, "{pattern} used {used} bytes");
    }
}
