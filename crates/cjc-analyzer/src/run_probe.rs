//! Probed runs for `postulate/runReport` with `"profile": true` (Postulate
//! Phase 5 run panel).
//!
//! A probed run is an ordinary `cjc-mir-exec` run of the document with a
//! [`cjc_runtime::probe`] session open on this thread. Its log becomes a
//! polytrace [`Trace`], saved as a `.horus` file; the HUD computes the run
//! panel from that file, so a past run reopens exactly.
//!
//! # Trace layout (the contract with the HUD)
//!
//! Every frame is `FrameKind::Native` (polytrace has no CJC-Lang kind; the
//! names below say what each frame is).
//!
//! | Frame | name | file | line |
//! |---|---|---|---|
//! | A call site | the call's source text (first line, at most 60 chars) | the document's file name | 1-based line of the call |
//! | A copy at a call site | the copy's kind (`CopyKind::label`) | the document's file name | 1-based line of the call |
//! | No call site: operators, literals and statements between calls | `outside any call` | the document's file name | 0 |
//! | A user function | `fn NAME` | empty | 0 |
//! | No user function running | `outside any function` | empty | 0 |
//!
//! - **Alloc / Free** events (domain `RustHeap`) are the executor thread's
//!   heap allocations, attributed to the innermost call running when they
//!   were made. A free is charged to the site that made the allocation;
//!   frees of memory allocated before the run are dropped.
//! - **Copy** edges: `Tensor → Tensor` for buffers (copy-on-write and
//!   materialized views), `RustHeap → RustHeap` for arrays.
//! - **Samples** stand for time: one per `quantum` ns of the run, carrying
//!   the user-function stack at that moment (`[outside any function]`
//!   before `main` is entered and after it returns). The quantum is `max(10 µs, wall / 20 000)`. Times are
//!   measured on the probed run, so the shares include the probes' own cost.
//! - **Zones**: a zero-length zone named `backward pass` at the end of each
//!   backward pass (and likewise for any other probe mark), so allocations
//!   per pass can be computed from the file.
//! - `wall_ns_total` is the probed run's length (advisory, outside the
//!   content hash); `run_id` is the seed.
//!
//! Copies, allocations and frees are the same on every run of the same
//! source, seed and build. Samples are not: they are times.

use std::collections::BTreeMap;

use cjc_runtime::probe::{CopyKind, ProbeLog, RawEvent, NO_SITE};
use polytrace::{FrameId, FrameKind, OwnershipDomain, Trace, TraceBuilder};

/// The smallest time quantum, in ns.
pub const MIN_QUANTUM_NS: u64 = 10_000;
/// At most about this many time samples per trace.
pub const MAX_SAMPLES: u64 = 20_000;

/// 1-based line of byte offset `b`.
fn line_of(src: &str, b: usize) -> u32 {
    let b = b.min(src.len());
    1 + src.as_bytes()[..b].iter().filter(|&&c| c == b'\n').count() as u32
}

fn call_text(src: &str, start: usize, end: usize) -> String {
    let t = src.get(start..end.min(src.len())).unwrap_or("");
    let first = t.lines().next().unwrap_or("").trim();
    if first.chars().count() > 60 {
        first.chars().take(59).collect::<String>() + "…"
    } else {
        first.to_owned()
    }
}

/// The time quantum for a run of `wall_ns`.
pub fn quantum_ns(wall_ns: u64) -> u64 {
    MIN_QUANTUM_NS.max(wall_ns / MAX_SAMPLES)
}

/// Build the `.horus` trace of a probe log (see the module docs).
pub fn trace_of(log: &ProbeLog, src: &str, file: &str, seed: u64) -> Trace {
    let mut b = TraceBuilder::new(seed);
    let mut site_frames: BTreeMap<(u32, u32), FrameId> = BTreeMap::new();
    let mut copy_frames: BTreeMap<(CopyKind, u32), FrameId> = BTreeMap::new();
    let top = b.intern_frame(FrameKind::Native, "outside any call", file, 0);
    let no_fn = b.intern_frame(FrameKind::Native, "outside any function", "", 0);
    // Function frames, made on first entry (the names table holds marks too).
    let mut fn_frames: BTreeMap<u32, FrameId> = BTreeMap::new();

    let mut site_frame = |b: &mut TraceBuilder, site: (u32, u32)| -> FrameId {
        if site == NO_SITE {
            return top;
        }
        *site_frames.entry(site).or_insert_with(|| {
            let (s, e) = (site.0 as usize, site.1 as usize);
            b.intern_frame(FrameKind::Native, &call_text(src, s, e), file, line_of(src, s))
        })
    };

    let quantum = quantum_ns(log.wall_ns);
    let mut stack: Vec<FrameId> = Vec::new();
    let mut last_ns = 0u64;
    let mut carry = 0u64;
    let mut emit_time = |b: &mut TraceBuilder, stack: &[FrameId], ns: u64| {
        carry += ns.saturating_sub(last_ns);
        last_ns = last_ns.max(ns);
        let n = carry / quantum;
        carry %= quantum;
        let at: Vec<FrameId> = if stack.is_empty() { vec![no_fn] } else { stack.to_vec() };
        for _ in 0..n {
            b.sample_running(&at);
        }
    };

    // Live allocations made during the run: ptr → (frame, bytes).
    let mut live: BTreeMap<usize, (FrameId, u64)> = BTreeMap::new();
    for e in &log.events {
        match *e {
            RawEvent::Alloc { ptr, bytes, site } => {
                let f = site_frame(&mut b, site);
                live.insert(ptr, (f, bytes));
                b.alloc(OwnershipDomain::RustHeap, bytes, f);
            }
            RawEvent::Free { ptr, .. } => {
                if let Some((f, bytes)) = live.remove(&ptr) {
                    b.free(OwnershipDomain::RustHeap, bytes, f);
                }
            }
            RawEvent::Copy { kind, bytes, site } => {
                let line = if site == NO_SITE { 0 } else { line_of(src, site.0 as usize) };
                let f = *copy_frames
                    .entry((kind, line))
                    .or_insert_with(|| b.intern_frame(FrameKind::Native, kind.label(), file, line));
                let d = match kind {
                    CopyKind::SharedArray => OwnershipDomain::RustHeap,
                    CopyKind::SharedBuffer | CopyKind::ViewMaterialized => OwnershipDomain::Tensor,
                };
                b.copy(d, d, bytes, f);
            }
            RawEvent::Enter { name, ns } => {
                emit_time(&mut b, &stack, ns);
                let f = *fn_frames.entry(name).or_insert_with(|| {
                    let n = log.names.get(name as usize).map_or("?", String::as_str);
                    b.intern_frame(FrameKind::Native, &format!("fn {n}"), "", 0)
                });
                stack.push(f);
            }
            RawEvent::Exit { ns } => {
                emit_time(&mut b, &stack, ns);
                stack.pop();
            }
            RawEvent::Mark { name } => {
                let n = log.names.get(name as usize).map_or("mark", String::as_str);
                let h = b.zone_start(n);
                b.zone_stop(h);
            }
        }
    }
    emit_time(&mut b, &stack, log.wall_ns);
    b.set_wall_ns(log.wall_ns);
    b.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use polytrace::{CausalEdge, Event};

    #[test]
    fn copies_land_on_their_line_and_frees_on_their_alloc_site() {
        let src = "let a = f(1);\nlet b = g(a);\n";
        let log = ProbeLog {
            events: vec![
                RawEvent::Alloc { ptr: 8, bytes: 64, site: (8, 12) },
                RawEvent::Copy { kind: CopyKind::SharedArray, bytes: 32, site: (22, 26) },
                RawEvent::Free { ptr: 8, bytes: 64 },
                RawEvent::Free { ptr: 99, bytes: 1 }, // allocated before the run: dropped
            ],
            names: vec![],
            wall_ns: 0,
        };
        let t = trace_of(&log, src, "x.cjcl", 42);
        let ev = t.events();
        assert_eq!(ev.len(), 3);
        let Event::Alloc { frame: fa, .. } = ev[0] else { panic!() };
        assert_eq!(t.frame_label(fa), "native:f(1) (x.cjcl:1)");
        let Event::Edge(CausalEdge::Copy { frame: fc, bytes: 32, .. }) = ev[1] else { panic!() };
        assert_eq!(t.frame_label(fc), "native:shared array copied on write (x.cjcl:2)");
        let Event::Free { frame: ff, bytes: 64, .. } = ev[2] else { panic!() };
        assert_eq!(ff, fa);
    }

    #[test]
    fn time_is_cut_into_quanta_of_the_function_stack() {
        let log = ProbeLog {
            events: vec![RawEvent::Enter { name: 0, ns: 25_000 }, RawEvent::Exit { ns: 65_000 }],
            names: vec!["train".into()],
            wall_ns: 70_000,
        };
        let t = trace_of(&log, "", "x.cjcl", 0);
        let labels: Vec<String> = t
            .events()
            .iter()
            .map(|e| match e {
                Event::Sample { stack, .. } => t.frame_label(*stack.last().unwrap()),
                _ => unreachable!(),
            })
            .collect();
        // 25 µs outside (2 quanta, 5 µs carried), 40 µs in train
        // (45 → 4 quanta, 5 carried), 5 µs outside (10 → 1 quantum).
        assert_eq!(labels, ["native:outside any function (:0)", "native:outside any function (:0)",
            "native:fn train (:0)", "native:fn train (:0)", "native:fn train (:0)", "native:fn train (:0)",
            "native:outside any function (:0)"]);
    }
}
