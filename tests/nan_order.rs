//! One place for NaN in every sort and rank, whatever its sign, and NaN out of every statistic
//! with a NaN in it (docs/journal/0032).

use cjc_repro::Rng;

/// Run an expression in both executors, with each sign for `n` and the other one for `p`, and
/// return the printed value, which must be the same four times.
fn run(expr: &str) -> String {
    let outputs = ["let p = 0.0 / 0.0; let n = -p;", "let n = 0.0 / 0.0; let p = -n;"].map(|nans| {
        let src = format!("{nans}\nfn id(x: Any) -> Any {{ x }}\nprint({expr});\n");
        let (program, diags) = cjc_parser::parse_source(&src);
        assert!(!diags.has_errors(), "{src}");
        let mut eval = cjc_eval::Interpreter::new(1);
        let a = eval.exec(&program).map(|_| eval.output.join("\n")).unwrap_or("error".into());
        let b = cjc_mir_exec::run_program_with_executor(&program, 1).map(|(_, m)| m.output.join("\n"));
        assert_eq!(a, b.unwrap_or("error".into()), "{src}");
        a
    });
    assert_eq!(outputs[0], outputs[1], "{expr}");
    outputs[0].clone()
}

#[test]
fn nan_is_the_largest_value() {
    for (expr, want) in [
        ("sort([3.0, n, 1.0, p, 2.0])", "[1, 2, 3, NaN, NaN]"),
        ("sort([n, 3, 1, 2.0])", "[1, 2, 3, NaN]"),
        ("array_sort_by([3.0, n, 1.0, p], id)", "[1, 3, NaN, NaN]"),
        ("rank([n, 5.0, p, 1.0])", "[3.5, 2, 3.5, 1]"),
        ("dense_rank([n, 5.0, p, 1.0])", "[3, 2, 3, 1]"),
        ("row_number([n, 5.0, p, 1.0])", "[3, 2, 4, 1]"),
        ("ntile([n, 5.0, p, 1.0], 2)", "[2, 1, 2, 1]"),
        ("cume_dist([n, 5.0, p, 1.0])", "[1, 0.5, 1, 0.25]"),
        ("nth_element([n, 5.0, 1.0], 0)", "1"),
        ("nth_element([n, 5.0, 1.0], 2)", "NaN"),
        ("argsort(Tensor.from_vec([n, 5.0, p, 1.0], [4])).to_vec()", "[3, 1, 0, 2]"),
        ("topk(Tensor.from_vec([1.0, n, 5.0], [3]), 2)", "(Tensor(shape=[2], data=[NaN, 5.0]), [1, 2])"),
        ("tensor_sort(Tensor.from_vec([2.0, n, 1.0], [3]), 0, false).to_vec()", "[1, 2, NaN]"),
        ("tensor_sort(Tensor.from_vec([2.0, n, 1.0], [3]), 0, true).to_vec()", "[NaN, 2, 1]"),
        ("tensor_argsort_axis(Tensor.from_vec([2.0, n, 1.0], [3]), 0, false).to_vec()", "[2, 0, 1]"),
        ("mode([n, p, 2.0])", "NaN"),
        ("mode([n, 1.0, p, 2.0, 2.0])", "2"),
        ("fdr_bh([n, 0.01, 0.04])", "[NaN, 0.02, 0.04]"),
        // Zeros are tied and keep their order, as in `row_number`.
        ("argsort(Tensor.from_vec([0.0, -0.0, -1.0], [3])).to_vec()", "[2, 0, 1]"),
    ] {
        assert_eq!(run(expr), want, "{expr}");
    }
}

#[test]
fn a_statistic_of_a_nan_is_nan() {
    for nan in ["n", "p"] {
        let x = format!("[{nan}, 1.0, 2.0, 4.0, 5.0, 7.0, 9.0, 11.0]");
        let y = "[2.0, 1.0, 5.0, 4.0, 9.0, 7.0, 8.0, 3.0]";
        for call in [
            format!("median({x})"),
            format!("median_fast({x})"),
            format!("quantile({x}, 0.0)"),
            format!("quantile_fast({x}, 0.0)"),
            format!("iqr({x})"),
            format!("mad({x})"),
            format!("trimmed_mean({x}, 0.2)"),
            format!("percentile_rank({x}, 2.0)"),
            format!("percentile_rank({y}, {nan})"),
            format!("spearman_cor({x}, {y})"),
            format!("kendall_cor({y}, {x})"),
            format!("auc_roc({x}, [1, 0, 1, 0, 1, 0, 1, 0])"),
            format!("mann_whitney({x}, {y}).p_value"),
            format!("mann_whitney({x}, {y}).u_statistic"),
            format!("kruskal_wallis({y}, {x}).p_value"),
            format!("kruskal_wallis({y}, {x}).h_statistic"),
            format!("wilcoxon_signed_rank({x}, {y}).p_value"),
            format!("wilcoxon_signed_rank({x}, {y}).w_statistic"),
        ] {
            assert_eq!(run(&call), "NaN", "{call}");
        }
        assert_eq!(run(&format!("winsorize([{nan}, 1.0, 2.0], 0.1)")), "[NaN, NaN, NaN]");
        assert_eq!(run(&format!("qcut([{nan}, 1.0, 2.0], 2)")), "error");
    }
}

#[test]
fn tests_and_bootstrap_do_not_hide_a_nan() {
    use cjc_runtime::{hypothesis as h, ml};
    for nan in [f64::NAN, -f64::NAN] {
        let x = [nan, 1.0, 2.0, 4.0, 5.0, 7.0, 9.0, 11.0];
        let y = [2.0, 1.0, 5.0, 4.0, 9.0, 7.0, 8.0, 3.0];
        let (ks, ad) = (h::ks_test_normal(&x).unwrap(), h::anderson_darling(&x).unwrap());
        let (f, p) = h::levene_test(&[&x, &y]).unwrap();
        let (a, b, c, d) = ml::bootstrap(&x, 50, 1, 7).unwrap();
        let all = [ks.statistic, ks.p_value, ad.statistic, ad.p_value, f, p, a, b, c, d];
        assert!(all.iter().all(|v| v.is_nan()), "{all:?}");
    }
}

#[test]
fn the_optimizer_leaves_a_nan() {
    // NaN left of 1: the search must not take it for a minimum.
    for nan in [f64::NAN, -f64::NAN] {
        let f = |x: &[f64]| if x[0] < 1.0 { nan } else { (x[0] - 2.0).powi(2) };
        let r = cjc_runtime::optimize::minimize_nelder_mead(&f, &[0.96], 1e-12, 500);
        assert!((r.x[0] - 2.0).abs() < 1e-3, "{r:?}");
    }
}

#[test]
fn sorted_output_is_sorted_and_complete() {
    let mut rng = Rng::seeded(32);
    let mut below = |n: u64| rng.next_u64() % n;
    for _ in 0..2000 {
        let n = 1 + below(60) as usize;
        let data: Vec<f64> =
            (0..n).map(|_| [f64::NAN, -f64::NAN, -0.0, below(5) as f64 - 2.0][below(4) as usize]).collect();
        let array = cjc_runtime::Value::Array(std::rc::Rc::new(data.iter().map(|&x| cjc_runtime::Value::Float(x)).collect()));
        let Ok(Some(cjc_runtime::Value::Array(out))) = cjc_runtime::builtins::dispatch_builtin("sort", &[array]) else {
            panic!()
        };
        let sorted: Vec<f64> =
            out.iter().map(|v| match v { cjc_runtime::Value::Float(x) => *x, _ => panic!() }).collect();
        assert!(sorted.windows(2).all(|w| w[0] <= w[1] || w[1].is_nan()), "{data:?} {sorted:?}");
        let bits = |v: &[f64]| { let mut b: Vec<u64> = v.iter().map(|x| x.to_bits()).collect(); b.sort(); b };
        assert_eq!(bits(&data), bits(&sorted));
        let t = cjc_runtime::Tensor::from_vec(data.clone(), &[n]).unwrap();
        let order = t.argsort().to_vec();
        assert!(order.windows(2).all(|w| {
            let (a, b) = (data[w[0] as usize], data[w[1] as usize]);
            a < b || (b.is_nan() && !a.is_nan()) || ((a == b || a.is_nan() && b.is_nan()) && w[0] < w[1])
        }));
    }
}
