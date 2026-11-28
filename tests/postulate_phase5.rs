//! Postulate Phase 5, CJC side: what the network view reads from a run.
//!
//! - Node value stats (range, histogram, saturated and dead units) and value
//!   hashes in `GraphExport`.
//! - The NaN/Inf tracer: `Tracker::non_finite_origin` names the op and the
//!   call that first produced a non-finite value, on the step it happened.
//! - The network gate's CJC link: for the Postulate MLP fixture, the export
//!   has `GradGraph::len()` nodes, and each parameter's `grad_norm` is the
//!   Kahan L2 norm of the gradient the program itself read with `g.grad()`
//!   and printed, to the last bit.

use cjc_ad::export::{GraphExport, NonFiniteOrigin};

/// Postulate's network-gate fixture (`postulate/fixtures/mlp_gate.cjcl`), kept
/// here so CJC's tests do not reach into the Postulate checkout.
const MLP: &str = include_str!("postulate/mlp_gate.cjcl");

struct Run {
    export: Option<GraphExport>,
    graph_len: Option<usize>,
    origin: Option<NonFiniteOrigin>,
    output: Vec<String>,
}

fn eval_run(src: &str, seed: u64) -> Run {
    let (program, _diag) = cjc_parser::parse_source(src);
    let mut it = cjc_eval::Interpreter::new(seed);
    it.echo = false;
    it.ad.enabled = true;
    it.exec(&program).unwrap_or_else(|e| panic!("eval failed: {e:?}"));
    Run { export: it.ad.export(), graph_len: it.ad.graph_len(), origin: it.ad.non_finite_origin().cloned(), output: it.output.clone() }
}

fn mir_run(src: &str, seed: u64) -> Run {
    let (program, _diag) = cjc_parser::parse_source(src);
    let (_, ex) = cjc_mir_exec::run_program_with_ad(&program, seed).unwrap_or_else(|e| panic!("mir-exec failed: {e}"));
    Run { export: ex.ad.export(), graph_len: ex.ad.graph_len(), origin: ex.ad.non_finite_origin().cloned(), output: ex.output.clone() }
}

/// 1-based line of the first occurrence of `needle` in `src`.
fn line_of(src: &str, needle: &str) -> usize {
    let at = src.find(needle).unwrap_or_else(|| panic!("{needle:?} not in source"));
    1 + src[..at].matches('\n').count()
}

fn line_at(src: &str, byte: u32) -> usize {
    1 + src[..byte as usize].matches('\n').count()
}

// ── the network gate's CJC link ─────────────────────────────────────────

/// `grad <name> <value>` lines → name → elements, parsed back exactly (CJC
/// prints floats in shortest round-trip form).
fn printed_grads(output: &[String]) -> std::collections::BTreeMap<String, Vec<f64>> {
    let mut m = std::collections::BTreeMap::<String, Vec<f64>>::new();
    for l in output {
        let mut w = l.split(' ');
        if w.next() == Some("grad") {
            let name = w.next().unwrap().to_owned();
            let v: f64 = w.next().unwrap().parse().unwrap();
            m.entry(name).or_default().push(v);
        }
    }
    m
}

/// The oracle norm: Kahan sum of squares (CJC's determinism rule), sqrt.
fn kahan_l2(v: &[f64]) -> f64 {
    let sq: Vec<f64> = v.iter().map(|x| x * x).collect();
    cjc_repro::kahan_sum_f64(&sq).sqrt()
}

fn check_mlp(run: &Run) -> Result<(), String> {
    let e = run.export.as_ref().ok_or("no graph exported")?;
    let len = run.graph_len.ok_or("no graph")?;
    if e.nodes.len() != len {
        return Err(format!("export has {} nodes, GradGraph::len() is {len}", e.nodes.len()));
    }
    let grads = printed_grads(&run.output);
    if grads.len() != 4 {
        return Err(format!("expected 4 printed gradients, got {:?}", grads.keys()));
    }
    // Parameters are registered W1, b1, W2, b2, in that order.
    let params: Vec<_> = e.nodes.iter().filter(|n| n.op == "Parameter").collect();
    for (name, node) in ["W1", "b1", "W2", "b2"].iter().zip(&params) {
        let want = kahan_l2(&grads[*name]);
        let got = node.grad_norm.ok_or(format!("{name}: no grad_norm"))?;
        if got.to_bits() != want.to_bits() {
            return Err(format!("{name}: export ‖∇‖ {got:e}, grad() gives {want:e}"));
        }
    }
    Ok(())
}

#[test]
fn gate_mlp_export_matches_the_tape_and_grad_eval() {
    let r = eval_run(MLP, 42);
    check_mlp(&r).unwrap();
    // The fixture's tape, counted by hand: 2 inputs, 4 parameters, then
    // matmul, add, sigmoid twice, and sub, mul, mean. `mean(mul(d, d))` with
    // `d` a `sub` is fused, but in place: the mean node is recorded as
    // `MseMean` and `sub` and `mul` stay on the tape, so the count is 15.
    assert_eq!(r.graph_len, Some(15));
}

#[test]
fn gate_mlp_export_matches_the_tape_and_grad_mir() {
    check_mlp(&mir_run(MLP, 42)).unwrap();
}

#[test]
fn mlp_export_agrees_across_executors_byte_for_byte() {
    let (a, b) = (eval_run(MLP, 42), mir_run(MLP, 42));
    assert_eq!(a.export.unwrap().to_json(), b.export.unwrap().to_json());
}

#[test]
fn poison_a_norm_one_ulp_off_fails_the_check() {
    let mut r = eval_run(MLP, 42);
    let e = r.export.as_mut().unwrap();
    let p = e.nodes.iter_mut().find(|n| n.op == "Parameter").unwrap();
    p.grad_norm = p.grad_norm.map(|v| f64::from_bits(v.to_bits() + 1));
    assert!(check_mlp(&r).unwrap_err().contains("W1"));
}

// ── node stats ──────────────────────────────────────────────────────────

#[test]
fn stats_count_saturated_sigmoids_and_dead_relus() {
    let src = r#"
fn main() {
    let g = GradGraph.new();
    let x = g.input(Tensor.from_vec([-20.0, -1.0, 0.0, 1.0, 20.0, -3.0], [1, 6]));
    let s = g.sigmoid(x);
    let r = g.relu(x);
    let t = g.tanh(x);
    g.backward(g.sum(g.add(g.add(s, r), t)));
}
"#;
    let e = eval_run(src, 1).export.unwrap();
    let by_op = |op: &str| e.nodes.iter().find(|n| n.op == op).unwrap().stats.clone();
    let s = by_op("Sigmoid");
    // σ(±20) has slope ~2e-9; σ(±3), σ(±1), σ(0) do not (0.045, 0.197, 0.25).
    assert_eq!((s.saturated, s.dead), (Some(2), None));
    let r = by_op("Relu");
    // relu(-20), relu(-1), relu(0), relu(-3) are exactly 0.
    assert_eq!((r.saturated, r.dead), (None, Some(4)));
    let t = by_op("TanhAct");
    // 1 − tanh² < 0.01 for |x| = 20 and 3 (0.0099), not for 1 or 0.
    assert_eq!(t.saturated, Some(3));
    for n in &e.nodes {
        assert_eq!(n.stats.hist.iter().sum::<u64>(), n.stats.count - n.stats.non_finite, "node {}", n.id);
    }
    let x = &e.nodes[0].stats;
    assert_eq!((x.min, x.max, x.hist[0], x.hist[15]), (Some(-20.0), Some(20.0), 1, 1));
}

#[test]
fn value_hashes_are_equal_across_runs_and_move_with_the_seed() {
    let a = eval_run(MLP, 42).export.unwrap();
    let b = eval_run(MLP, 42).export.unwrap();
    let c = eval_run(MLP, 43).export.unwrap();
    let hashes = |e: &GraphExport| e.nodes.iter().map(|n| n.hash).collect::<Vec<_>>();
    assert_eq!(hashes(&a), hashes(&b));
    // Inputs are the same data under any seed; the parameters are randn.
    assert_eq!(a.nodes[0].hash, c.nodes[0].hash);
    let w1 = a.nodes.iter().position(|n| n.op == "Parameter").unwrap();
    assert_ne!(a.nodes[w1].hash, c.nodes[w1].hash);
}

// ── NaN/Inf tracer ──────────────────────────────────────────────────────

const PLANTED_LOG0: &str = r#"
fn main() {
    let X = Tensor.from_vec([1.0, 2.0, 3.0, 4.0], [4, 1]);
    let W = Tensor.from_vec([0.5], [1, 1]);
    let step = 0;
    while step < 5 {
        let g = GradGraph.new();
        let x = g.input(X);
        let w = g.parameter(W);
        let h = g.matmul(x, w);
        let z = g.input(Tensor.zeros([4, 1]));
        let bad = g.ln(z); // planted: log(0)
        let loss = g.mean(g.mul(h, bad));
        g.backward(loss);
        W = W - g.grad(w) * 0.1;
        step = step + 1;
    }
}
"#;

fn check_origin(src: &str, o: Option<&NonFiniteOrigin>, op: &str, step: u64, marker: &str, in_gradient: bool) -> Result<(), String> {
    let o = o.ok_or("no origin recorded")?;
    let line = o.span.map(|s| line_at(src, s.start)).ok_or("origin has no span")?;
    let want = line_of(src, marker);
    if (o.op.as_str(), o.step, line, o.in_gradient) != (op, step, want, in_gradient) {
        return Err(format!("origin {} at step {} line {line} (gradient: {}), want {op} at step {step} line {want}", o.op, o.step, o.in_gradient));
    }
    Ok(())
}

#[test]
fn gate_planted_log0_is_traced_to_its_line_both_executors() {
    for r in [eval_run(PLANTED_LOG0, 7), mir_run(PLANTED_LOG0, 7)] {
        check_origin(PLANTED_LOG0, r.origin.as_ref(), "Ln", 0, "g.ln(z)", false).unwrap();
        assert_eq!(r.origin.as_ref().unwrap().count, 4);
    }
}

#[test]
fn poison_the_last_tapes_first_non_finite_node_is_not_the_origin() {
    // What a tracer that only looked at the exported (last) tape would say:
    // step 0's gradient through mul(h, -inf) is infinite, so from step 1 on W
    // itself is non-finite and the last tape's first bad node is the parameter.
    let r = eval_run(PLANTED_LOG0, 7);
    let e = r.export.unwrap();
    let first_bad = e.nodes.iter().find(|n| n.stats.non_finite > 0).unwrap();
    let wrong = NonFiniteOrigin {
        step: 4,
        node: first_bad.id,
        op: first_bad.op.clone(),
        span: first_bad.span,
        in_gradient: false,
        count: first_bad.stats.non_finite,
    };
    let err = check_origin(PLANTED_LOG0, Some(&wrong), "Ln", 0, "g.ln(z)", false).unwrap_err();
    assert!(err.contains("Parameter"), "{err}");
}

#[test]
fn a_finite_forward_with_an_infinite_gradient_is_traced_to_the_parameter() {
    // sqrt is finite at 0, its derivative is not.
    let src = r#"
fn main() {
    let g = GradGraph.new();
    let w = g.parameter(Tensor.zeros([2, 1])); // the parameter
    let r = g.sqrt(w);
    g.backward(g.sum(r));
}
"#;
    let r = eval_run(src, 1);
    check_origin(src, r.origin.as_ref(), "Parameter", 0, "g.parameter", true).unwrap();
}

#[test]
fn a_finite_run_has_no_origin() {
    assert!(eval_run(MLP, 42).origin.is_none());
}
