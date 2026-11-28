//! Postulate Phase 5 run panel, CJC side: what the run probes record.
//!
//! The gate fixture (`tests/postulate/run_gate.cjcl`, a copy of Postulate's
//! `fixtures/run_gate.cjcl`) trains a small MLP with two planted problems: an
//! alias that makes `array_push` copy the whole array on every step, and a
//! 1 MiB scratch tensor allocated once. These tests check that the probes
//! charge each to its line, on both executors, the same on every run, and
//! that a probed run computes exactly what an unprobed one does.
//!
//! This binary installs the analyzer's counting allocator, as the
//! `cjc-analyzer` binary does, so allocations reach the probes.

#[global_allocator]
static ALLOC: cjc_analyzer::alloc_meter::CountingAlloc = cjc_analyzer::alloc_meter::CountingAlloc;

use std::collections::BTreeMap;

use cjc_analyzer::postulate::{probed_run, run_eval, run_mir};
use cjc_analyzer::run_probe::trace_of;
use cjc_runtime::probe::{self, CopyKind, ProbeLog, RawEvent};
use polytrace::{CausalEdge, Event, Trace};

const GATE: &str = include_str!("../../../tests/postulate/run_gate.cjcl");

/// 1-based line of the only line of `src` containing `needle`.
fn line_of(src: &str, needle: &str) -> u32 {
    let hits: Vec<usize> = src.lines().enumerate().filter(|(_, l)| l.contains(needle)).map(|(i, _)| i).collect();
    assert_eq!(hits.len(), 1, "expected exactly one line containing {needle:?}");
    hits[0] as u32 + 1
}

/// Copies by (frame label): (count, bytes).
fn copies(t: &Trace) -> BTreeMap<String, (u64, u64)> {
    let mut out = BTreeMap::<String, (u64, u64)>::new();
    for e in t.events() {
        if let Event::Edge(CausalEdge::Copy { frame, bytes, .. }) = e {
            let c = out.entry(t.frame_label(*frame)).or_default();
            c.0 += 1;
            c.1 += bytes;
        }
    }
    out
}

fn probed_eval(src: &str, seed: u64) -> ProbeLog {
    probe::start();
    let r = run_eval(src, seed, None);
    let log = probe::stop();
    assert!(r.error.is_none(), "{:?}", r.error);
    log
}

fn gate_trace() -> Trace {
    let (r, log, _) = probed_run(GATE, 42);
    assert!(r.error.is_none(), "{:?}", r.error);
    trace_of(&log, GATE, "run_gate.cjcl", 42)
}

#[test]
fn the_planted_copy_is_charged_to_its_line_and_nothing_else_copies() {
    let t = gate_trace();
    let push = line_of(GATE, "losses = array_push(");
    let slot = std::mem::size_of::<cjc_runtime::Value>() as u64;
    // Step k copies the k slots the array already holds: 0 + 1 + … + 199.
    let expected_bytes = (0..200u64).sum::<u64>() * slot;
    let got = copies(&t);
    assert_eq!(
        got,
        BTreeMap::from([(format!("native:shared array copied on write (run_gate.cjcl:{push})"), (200, expected_bytes))]),
        "the gate fixture's only copies are the planted push, once per step"
    );
}

#[test]
fn without_the_alias_the_same_push_copies_nothing() {
    // The control: the same program with the alias (and its check) removed.
    let clean = GATE.replace("        let before = losses;\n", "").replace(
        "        if len(losses) != len(before) + 1 {\n            print(\"lost a step\");\n        }\n",
        "",
    );
    assert!(!clean.contains("let before") && !clean.contains("len(before)"), "the alias must be gone");
    let (r, log, _) = probed_run(&clean, 42);
    assert!(r.error.is_none(), "{:?}", r.error);
    let t = trace_of(&log, &clean, "run_gate.cjcl", 42);
    assert_eq!(copies(&t), BTreeMap::new(), "move-on-last-use: the push grows the array in place");
}

#[test]
fn the_planted_spike_is_the_peak_and_names_its_line() {
    let t = gate_trace();
    let peak = polytrace::analyze::peak(&t);
    let top = peak.contributors.first().expect("a peak");
    let line = line_of(GATE, "Tensor.zeros([256, 512])");
    assert_eq!(top.frame, format!("native:Tensor.zeros([256, 512]) (run_gate.cjcl:{line})"));
    // 256 × 512 f64s, plus the tensor's own small allocations at that call.
    assert!(top.bytes >= 256 * 512 * 8, "{} bytes", top.bytes);
    assert!(top.bytes < 256 * 512 * 8 + 4096, "{} bytes", top.bytes);
    assert!(top.bytes * 2 > peak.peak_bytes, "the spike is most of the peak: {} of {}", top.bytes, peak.peak_bytes);
}

#[test]
fn every_backward_pass_is_marked_in_the_trace() {
    let t = gate_trace();
    let passes = t
        .events()
        .iter()
        .filter(|e| matches!(e, Event::ZoneStart { name, .. } if t.string(*name) == probe::BACKWARD_PASS))
        .count();
    assert_eq!(passes, 200, "one per training step");
}

#[test]
fn both_executors_record_the_same_copies() {
    let mir = copies(&gate_trace());
    let eval = copies(&trace_of(&probed_eval(GATE, 42), GATE, "run_gate.cjcl", 42));
    assert_eq!(eval, mir);
}

#[test]
fn a_materialized_view_is_a_copy_sharing_cannot_avoid() {
    let src = "fn main() {\n    let t = Tensor.randn([3, 4]);\n    let r = t.transpose().reshape([12]);\n    print(to_string(r.sum()));\n}\n";
    let (r, log, _) = probed_run(src, 1);
    assert!(r.error.is_none(), "{:?}", r.error);
    let views: Vec<_> = log.events.iter().filter(|e| matches!(e, RawEvent::Copy { .. })).collect();
    assert_eq!(views.len(), 1, "{views:?}");
    let RawEvent::Copy { kind, bytes, site } = views[0] else { unreachable!() };
    assert_eq!((*kind, *bytes), (CopyKind::ViewMaterialized, 12 * 8));
    assert!(!kind.avoidable());
    assert_eq!(&src[site.0 as usize..site.1 as usize], "t.transpose().reshape([12])");
}

/// Everything in a trace except the time samples.
fn untimed(t: &Trace) -> Vec<String> {
    t.events()
        .iter()
        .filter(|e| !matches!(e, Event::Sample { .. }))
        .map(|e| match e {
            Event::Alloc { bytes, frame, .. } => format!("alloc {bytes} {}", t.frame_label(*frame)),
            Event::Free { bytes, frame, .. } => format!("free {bytes} {}", t.frame_label(*frame)),
            Event::Edge(CausalEdge::Copy { bytes, frame, .. }) => format!("copy {bytes} {}", t.frame_label(*frame)),
            other => format!("{other:?}"),
        })
        .collect()
}

#[test]
fn copies_and_allocations_are_the_same_on_every_run() {
    let _warm = gate_trace(); // first-use statics and caches
    let a = untimed(&gate_trace());
    let b = untimed(&gate_trace());
    assert!(a.len() > 1000, "{} events", a.len());
    assert_eq!(a.len(), b.len());
    assert!(a == b, "first difference at {}", a.iter().zip(&b).position(|(x, y)| x != y).unwrap_or(0));
}

#[test]
fn probes_change_no_value() {
    let plain = run_mir(GATE, 42, None);
    let (probed, _, _) = probed_run(GATE, 42);
    assert_eq!(plain.output, probed.output);
    assert_eq!(plain.state, probed.state, "every bit of the last tape");
    assert!(plain.output.iter().any(|l| l.starts_with("checkpoint ")), "{:?}", plain.output);
}

#[test]
fn without_a_session_nothing_is_logged() {
    let _ = run_mir(GATE, 42, None);
    assert!(probe::stop().events.is_empty());
}

#[test]
fn the_trace_reopens_to_the_same_report() {
    let t = gate_trace();
    let bytes = polytrace::serialize(&t);
    let back = polytrace::replay(&bytes).expect("a valid .horus trace");
    assert_eq!(back.content_hash(), t.content_hash());
    assert_eq!(polytrace::analyze_trace(&back).content_hash(), polytrace::analyze_trace(&t).content_hash());
    assert_eq!(untimed(&back), untimed(&t));
}

