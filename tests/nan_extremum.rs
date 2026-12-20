//! `max`, `min` and `relu` let NaN through (owner decision T3, docs/journal/0020).

use cjc_ad::{pinn::Activation, GradGraph};
use cjc_runtime::{tensor::Tensor, tensor_simd::UnaryOp};

/// What both executors print. They must agree.
fn run(src: &str) -> Vec<String> {
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors(), "{src}");
    let mut eval = cjc_eval::Interpreter::new(0);
    eval.exec(&program).unwrap();
    let (_, mir) = cjc_mir_exec::run_program_with_executor(&program, 0).unwrap();
    assert_eq!(eval.output, mir.output);
    eval.output
}

#[test]
fn scripts_see_nan_wherever_it_stands() {
    let out = run(r#"
let nan = 0.0 / 0.0;
let a = Tensor.from_vec([nan, 5.0, 2.0, 3.0, nan, 9.0, 4.0, 1.0, nan], [3, 3]);
let b = Tensor.from_vec([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, nan, 1.0, 1.0], [3, 3]);
print(a.max(), a.min(), max(nan, 1.0), max(1.0, nan), min(nan, 1.0), min(1, nan), relu(nan));
print(a.max_axis(0)); print(a.max_axis(1)); print(a.min_axis(0)); print(a.min_axis(1));
print(broadcast2("max", a, b)); print(broadcast2("min", a, b));
print(a.relu()); print(relu(a)); print(broadcast("relu", a)); print(tensor_elementwise_relu(a));
"#);
    assert_eq!(out[0], ["NaN"; 7].join(" "));
    for line in &out[1..] {
        assert!(line.contains("NaN"), "{line}");
    }
}

#[test]
fn numbers_keep_their_results() {
    let out = run(r#"
let a = Tensor.from_vec([-1.0, 5.0, 2.0, 3.0], [2, 2]);
print(a.max(), a.min(), max(2, 1.5), min(2, 1.5), relu(-2.0), relu(3), relu(-3));
"#);
    assert_eq!(out, ["5 -1 2 1.5 0 3 0"]);
}

#[test]
fn axis_reductions_point_at_the_first_nan() {
    let n = f64::NAN;
    let t = Tensor::from_vec(vec![1.0, n, 7.0, n, 2.0, 8.0, 8.0, 3.0], &[2, 4]).unwrap();
    for (values, at) in [t.max_axis(1, false).unwrap(), t.min_axis(1, false).unwrap()] {
        assert!(values.to_vec()[0].is_nan());
        assert_eq!(at.to_vec()[0], 1.0);
        assert!(!values.to_vec()[1].is_nan());
    }
    assert_eq!(t.max_axis(1, false).unwrap().1.to_vec()[1], 1.0);
}

/// Every `relu` gives the same bits, in the four lanes of AVX2 and in the rest.
#[test]
fn every_relu_is_the_same_function() {
    let special = [f64::NAN, -0.0, 0.0, -f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 5e-324, -5e-324, 1.5];
    for shift in 0..special.len() {
        let x: Vec<f64> = (0..11).map(|i| special[(i + shift) % special.len()]).collect();
        let want: Vec<u64> = x.iter().map(|&v| if v > 0.0 || v.is_nan() { v.to_bits() } else { 0 }).collect();
        let bits = |v: Vec<f64>| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let t = Tensor::from_vec(x.clone(), &[11]).unwrap();
        assert_eq!(bits(t.relu().to_vec()), want);
        assert_eq!(bits(t.map_simd(UnaryOp::Relu).to_vec()), want);
        let mut out = vec![0.0; 11];
        cjc_runtime::kernel::relu_raw(&x, &mut out);
        assert_eq!(bits(out), want);
        let mut g = GradGraph::new();
        let p = g.parameter(t);
        let y = g.relu(p);
        assert_eq!(bits(g.tensor(y).to_vec()), want);
        g.reforward(p, y).unwrap();
        assert_eq!(bits(g.tensor(y).to_vec()), want);
    }
}

/// The fused layer of the gradient graph has its own copy of the forward pass.
#[test]
fn a_dense_layer_with_relu_shows_nan() {
    let mut g = GradGraph::new();
    let x = g.parameter(Tensor::from_vec(vec![f64::NAN], &[1, 1]).unwrap());
    let w = g.parameter(Tensor::from_vec(vec![1.0], &[1, 1]).unwrap());
    let b = g.parameter(Tensor::from_vec(vec![0.0], &[1]).unwrap());
    let y = g.mlp_layer(x, w, b, Activation::Relu);
    assert!(g.tensor(y).to_vec()[0].is_nan());
    g.reforward(x, y).unwrap();
    assert!(g.tensor(y).to_vec()[0].is_nan());
}

#[test]
fn searches_clamps_and_windows_show_nan() {
    let out = run(r#"
let nan = 0.0 / 0.0;
let t = Tensor.from_vec([3.0, nan, 1.0, nan], [4]);
print(argmax(t), argmin(t), argmax(Tensor.from_vec([1.0, 5.0, 5.0], [3])));
print(clamp(t, 0.0, 2.0));
print(clip_grad(nan, -1.0, 1.0), clip_grad(5.0, -1.0, 1.0));
let a = [3.0, nan, 1.0, 4.0, 2.0];
print(cummax(a)); print(cummin(a));
print(window_max(a, 2)); print(window_min(a, 2));
"#);
    assert_eq!(out, [
        "1 1 1", "Tensor(shape=[4], data=[2.0, NaN, 1.0, NaN])", "NaN 1",
        "[3, NaN, NaN, NaN, NaN]", "[3, NaN, NaN, NaN, NaN]", "[NaN, NaN, 4, 4]", "[NaN, NaN, 1, 2]",
    ]);
}

#[test]
fn clamp_in_the_gradient_graph_shows_nan() {
    let mut g = GradGraph::new();
    let x = g.parameter(Tensor::from_vec(vec![f64::NAN, 5.0, 0.5], &[3]).unwrap());
    let y = g.clamp(x, 0.0, 1.0);
    for _ in 0..2 {
        let v = g.tensor(y).to_vec();
        assert!(v[0].is_nan() && v[1..] == [1.0, 0.5]);
        g.reforward(x, y).unwrap();
    }
}

/// The data-frame verbs, against the definition: the extremum of each window.
#[test]
fn data_frame_extrema_show_nan() {
    use cjc_data::{AggFunc, Column, DExpr, DataFrame, Pipeline, TidyView};
    let n = f64::NAN;
    let x = vec![3.0, n, 1.0, 4.0, 2.0, 2.0, n, 0.0, 7.0];
    let df = || DataFrame::from_columns(vec![
        ("g".into(), Column::Str(vec!["a".into(); x.len()])),
        ("x".into(), Column::Float(x.clone())),
    ]).unwrap();
    let col = || Box::new(DExpr::Col("x".into()));
    let floats = |d: &DataFrame, name: &str| match d.get_column(name) {
        Some(Column::Float(v)) => v.clone(),
        other => panic!("{name}: {other:?}"),
    };
    let out = TidyView::from_df(df()).mutate(&[
        ("up", DExpr::CumMax(col())),
        ("down", DExpr::CumMin(col())),
        ("high", DExpr::RollingMax("x".into(), 3)),
        ("low", DExpr::RollingMin("x".into(), 3)),
    ]).unwrap();
    let out = out.borrow();
    for i in 0..x.len() {
        let fold = |from: usize, f: fn(f64, f64) -> f64| x[from..=i].iter().copied().reduce(|a, b| if a.is_nan() || b.is_nan() { n } else { f(a, b) }).unwrap();
        let last = i.saturating_sub(2);
        for (name, want) in [("up", fold(0, f64::max)), ("down", fold(0, f64::min)), ("high", fold(last, f64::max)), ("low", fold(last, f64::min))] {
            let got = floats(&out, name)[i];
            assert!(got == want || got.is_nan() && want.is_nan(), "{name}[{i}]: {got}, want {want}");
        }
    }
    let sum = Pipeline::scan(df()).summarize(
        vec!["g".into()],
        vec![("lo".into(), DExpr::Agg(AggFunc::Min, col())), ("hi".into(), DExpr::Agg(AggFunc::Max, col()))],
    ).collect().unwrap();
    assert!(floats(&sum, "lo")[0].is_nan() && floats(&sum, "hi")[0].is_nan());
}
