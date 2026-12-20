//! Results that changed by decision of the owner (T1, T2, T5 and T6 in
//! `docs/journal/0011-teachers.md`; the changes are in journal 0012).

use cjc_data::{ArrangeKey, Column, DataFrame, TidyView};
use cjc_runtime::Value;

fn every_executor(expr: &str) -> i64 {
    // Literal operands are folded by the optimizer, parameters are not.
    let (a, b) = expr.split_once("**").unwrap();
    let sources = [
        format!("fn main() -> i64 {{ {expr} }}"),
        format!("fn p(a: i64, b: i64) -> i64 {{ a ** b }}\nfn main() -> i64 {{ p({a}, {b}) }}"),
    ];
    let mut seen = Vec::new();
    for src in &sources {
        let (program, diags) = cjc_parser::parse_source(src);
        assert!(!diags.has_errors(), "{src}");
        for v in [
            cjc_eval::Interpreter::new(42).exec(&program).expect("eval"),
            cjc_mir_exec::run_program(&program, 42).expect("mir"),
            cjc_mir_exec::run_program_optimized(&program, 42).expect("mir-opt"),
        ] {
            let Value::Int(i) = v else { panic!("{src}: {v:?}") };
            seen.push(i);
        }
    }
    assert!(seen.iter().all(|&i| i == seen[0]), "{expr}: {seen:?}");
    seen[0]
}

#[test]
fn integer_power_is_exact_and_wraps() {
    assert_eq!(every_executor("(-2197) ** 5"), -51185893014090757);
    assert_eq!(every_executor("3 ** 39"), 4052555153018976267);
    assert_eq!(every_executor("2 ** 62"), 1 << 62);
    assert_eq!(every_executor("2 ** 63"), i64::MIN);
    assert_eq!(every_executor("65536 ** 5"), 0);
    assert_eq!(every_executor("3 ** 41"), 3i64.wrapping_pow(41));
    assert_eq!(every_executor("7 ** 0"), 1);
    assert_eq!(every_executor("0 ** 0"), 1);
}

/// Exponents above 2^53 lost their parity in an f64.
#[test]
fn integer_power_handles_huge_and_negative_exponents() {
    assert_eq!(every_executor("(-1) ** 9007199254740993"), -1);
    assert_eq!(every_executor("(-1) ** (-9007199254740993)"), -1);
    assert_eq!(every_executor("2 ** (-1)"), 0);
    assert_eq!(every_executor("1 ** (-3)"), 1);
    assert_eq!(every_executor("0 ** (-1)"), i64::MAX); // unchanged
}

#[test]
fn int_pow_matches_repeated_multiplication() {
    for a in -20i64..=20 {
        let mut want = 1i64;
        for b in 0..200 {
            assert_eq!(cjc_repro::dmath::int_pow(a, b), want, "{a} ** {b}");
            want = want.wrapping_mul(a);
        }
    }
}

fn strs(v: &[&str]) -> Column {
    Column::Str(v.iter().map(|x| x.to_string()).collect())
}

fn view(cols: Vec<(&str, Column)>) -> TidyView {
    TidyView::from_df(DataFrame::from_columns(cols.into_iter().map(|(n, c)| (n.to_string(), c)).collect()).unwrap())
}

/// Left join keys x, y, z with a right side that has x (and its categorical c).
fn joined(levels: &[&str], codes: Vec<u32>, keys: &[&str]) -> (TidyView, Vec<String>) {
    let c = Column::Categorical { levels: levels.iter().map(|l| l.to_string()).collect(), codes };
    let left = view(vec![("k", strs(&["y", "x", "z"]))]);
    let right = view(vec![("k", strs(keys)), ("c", c)]);
    let out = left.left_join(&right, &[("k", "k")]).unwrap().view();
    let cells = cells(&out, "c");
    (out, cells)
}

fn cells(v: &TidyView, name: &str) -> Vec<String> {
    let df = v.materialize().unwrap();
    let col = df.get_column(name).unwrap();
    (0..df.nrows()).map(|i| col.get_display(i)).collect()
}

#[test]
fn a_left_join_never_invents_a_category() {
    assert_eq!(joined(&["blue", "red"], vec![1], &["x"]).1, ["", "red", ""]);
    // Levels that are not sorted, levels that already hold "", and no levels at all.
    assert_eq!(joined(&["red", "blue"], vec![1], &["x"]).1, ["", "blue", ""]);
    assert_eq!(joined(&["red", "", "blue"], vec![2], &["x"]).1, ["", "blue", ""]);
    assert_eq!(joined(&[], vec![], &[]).1, ["", "", ""]);
}

#[test]
fn a_join_without_missing_rows_keeps_its_levels() {
    let (out, got) = joined(&["blue", "red"], vec![1, 0, 1], &["x", "y", "z"]);
    assert_eq!(got, ["blue", "red", "red"]);
    let df = out.materialize().unwrap();
    let Column::Categorical { levels, .. } = df.get_column("c").unwrap() else { panic!() };
    assert_eq!(levels, &["blue", "red"]);
}

/// `arrange` compares codes when the levels are sorted, so "" must be the first level.
#[test]
fn joined_categories_still_sort() {
    let (out, _) = joined(&["blue", "red"], vec![1, 0], &["x", "y"]);
    assert_eq!(cells(&out.arrange(&[ArrangeKey::asc("c")]).unwrap(), "c"), ["", "blue", "red"]);
    assert_eq!(cells(&out.arrange(&[ArrangeKey::desc("c")]).unwrap(), "c"), ["red", "blue", ""]);
}

#[test]
fn nan_sorts_last_in_both_directions() {
    let v = view(vec![
        ("x", Column::Float(vec![f64::NAN, 1.0, f64::INFINITY, f64::NAN, 2.0])),
        ("id", Column::Int(vec![0, 1, 2, 3, 4])),
    ]);
    let ids = |keys: &[ArrangeKey]| cells(&v.arrange(keys).unwrap(), "id");
    assert_eq!(ids(&[ArrangeKey::asc("x")]), ["1", "4", "2", "0", "3"]);
    assert_eq!(ids(&[ArrangeKey::desc("x")]), ["2", "4", "1", "0", "3"]);
    // Two NaN are equal, so the next key decides between them.
    assert_eq!(ids(&[ArrangeKey::desc("x"), ArrangeKey::desc("id")]), ["2", "4", "1", "3", "0"]);
}
