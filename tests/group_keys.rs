//! Group keys keep the type of their column (docs/journal/0025).

use cjc_data::{Column, DataFrame, StreamingAgg, TidyAgg, TidyView};

fn frame() -> TidyView {
    let cols = vec![
        ("f", Column::Float(vec![0.1 + 0.2, f64::NAN, 1e300, 0.1 + 0.2, f64::NAN, -2.5])),
        ("i", Column::Int(vec![i64::MIN, 1, 2, i64::MIN, 1, 3])),
        ("b", Column::Bool(vec![true, false, true, true, false, false])),
        ("d", Column::DateTime(vec![-5, 0, 7, -5, 0, 9])),
        ("s", Column::Str(vec!["1".into(), "".into(), "x".into(), "1".into(), "".into(), "NaN".into()])),
        ("c", Column::Categorical { levels: vec!["p".into(), "q".into(), "r".into(), "t".into()], codes: vec![0, 1, 2, 0, 1, 3] }),
    ];
    TidyView::from_df(DataFrame::from_columns(cols.into_iter().map(|(n, c)| (n.into(), c)).collect()).unwrap())
}

fn show(c: &Column) -> String {
    match c {
        Column::Int(v) => format!("Int {v:?}"),
        Column::Float(v) => format!("Float {v:?}"),
        Column::Bool(v) => format!("Bool {v:?}"),
        Column::Str(v) => format!("Str {v:?}"),
        Column::DateTime(v) => format!("DateTime {v:?}"),
        _ => "other".into(),
    }
}

#[test]
fn summarise_keeps_the_type_of_every_key() {
    for (key, want) in [
        ("f", "Float [0.30000000000000004, NaN, 1e300, -2.5]"),
        ("i", "Int [-9223372036854775808, 1, 2, 3]"),
        ("b", "Bool [true, false]"),
        ("d", "DateTime [-5, 0, 7, 9]"),
        ("s", r#"Str ["1", "", "x", "NaN"]"#),
        ("c", r#"Str ["p", "q", "r", "t"]"#),
    ] {
        let groups = frame().group_by(&[key]).unwrap();
        let out = groups.summarise(&[("n", TidyAgg::Count)]).unwrap().view().materialize().unwrap();
        assert_eq!(show(out.get_column(key).unwrap()), want);
        let across = groups.summarise_across(&[]).unwrap().view().materialize().unwrap();
        assert_eq!(show(across.get_column(key).unwrap()), want);
    }
}

#[test]
fn the_streaming_version_keeps_them_too() {
    // Its groups are in the order of the keys as text.
    let out = frame().summarise_streaming(&["f", "i"], &[("n", StreamingAgg::Count)]).unwrap().view().materialize().unwrap();
    assert_eq!(show(out.get_column("f").unwrap()), "Float [-2.5, 0.30000000000000004, 1e300, NaN]");
    assert_eq!(show(out.get_column("i").unwrap()), "Int [3, -9223372036854775808, 2, 1]");
}

#[test]
fn a_script_can_compute_with_a_decimal_key() {
    let src = r#"
let l = Csv.parse("id,x\n1,10\n2,20\n3,30\n").view();
let r = Csv.parse("id,z\n1,4\n3,6\n").view();
let g = l.left_join(r, "id", "id").group_by(["z"]).summarise("n", tidy_count());
print(g.dtypes().z, g.column("z"), g.filter(dexpr_binop(">", col("z"), 5.0)).nrows());
"#;
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors());
    let mut eval = cjc_eval::Interpreter::new(0);
    eval.exec(&program).unwrap();
    let (_, mir) = cjc_mir_exec::run_program_with_executor(&program, 0).unwrap();
    assert_eq!(eval.output, mir.output);
    assert_eq!(eval.output, ["Float [4, NaN, 6] 1"]);
}
