//! -0 and 0 are one key (docs/journal/0026).

use cjc_data::{Column, DataFrame, JoinSuffix, Pipeline, StreamingAgg, TidyAgg, TidyView};

fn frame(value: &str) -> DataFrame {
    DataFrame::from_columns(vec![
        ("f".into(), Column::Float(vec![-0.0, 0.0, 2.5])),
        (value.into(), Column::Int(vec![1, 2, 3])),
    ])
    .unwrap()
}

fn col(v: &TidyView, name: &str) -> String {
    match v.materialize().unwrap().get_column(name).unwrap() {
        Column::Float(v) => format!("{v:?}"),
        Column::Int(v) => format!("{v:?}"),
        other => other.type_name().into(),
    }
}

#[test]
fn groups_distinct_and_pivot() {
    let v = TidyView::from_df(frame("n"));
    let g = v.group_by(&["f"]).unwrap();
    let out = g.summarise(&[("rows", TidyAgg::Count), ("d", TidyAgg::NDistinct("f".into()))]).unwrap().view();
    assert_eq!([col(&out, "f"), col(&out, "rows"), col(&out, "d")], ["[0.0, 2.5]", "[2, 1]", "[1.0, 1.0]"]);
    let out = v.summarise_streaming(&["f"], &[("rows", StreamingAgg::Count)]).unwrap().view();
    assert_eq!(out.nrows(), 2);
    // The kept row is unchanged.
    assert_eq!(col(&v.distinct(&["f"]).unwrap(), "f"), "[-0.0, 2.5]");
    // Both zeros are one id, so one row.
    let long = TidyView::from_df(DataFrame::from_columns(vec![
        ("id".into(), Column::Float(vec![0.0, -0.0])),
        ("name".into(), Column::Str(vec!["a".into(), "b".into()])),
        ("v".into(), Column::Int(vec![5, 6])),
    ]).unwrap());
    let wide = long.pivot_wider(&["id"], "name", "v").unwrap().try_to_tidy_view_filled().unwrap();
    assert_eq!([col(&wide, "a"), col(&wide, "b")], ["[5]", "[6]"]);
}

#[test]
fn every_join() {
    let (l, r) = (TidyView::from_df(frame("n")), TidyView::from_df(frame("m")));
    let (on, sfx) = ([("f", "f")], JoinSuffix::default());
    // Two zeros on each side give four pairs, 2.5 gives one.
    assert_eq!(l.inner_join(&r, &on).unwrap().view().nrows(), 5);
    assert_eq!(l.left_join(&r, &on).unwrap().view().nrows(), 5);
    assert_eq!(l.left_join_typed(&r, &on, &sfx).unwrap().view().nrows(), 5);
    assert_eq!(l.right_join(&r, &on, &sfx).unwrap().nrows(), 5);
    assert_eq!(l.full_join(&r, &on, &sfx).unwrap().nrows(), 5);
    let one = TidyView::from_df(DataFrame::from_columns(vec![("f".into(), Column::Float(vec![0.0]))]).unwrap());
    assert_eq!(l.semi_join(&one, &on).unwrap().nrows(), 2);
    assert_eq!(l.anti_join(&one, &on).unwrap().nrows(), 1);
    // An integer zero, and the older DataFrame joins.
    let int = TidyView::from_df(DataFrame::from_columns(vec![("f".into(), Column::Int(vec![0]))]).unwrap());
    assert_eq!(l.semi_join(&int, &on).unwrap().nrows(), 2);
    assert_eq!(Pipeline::scan(frame("n")).inner_join(frame("m"), "f", "f").collect().unwrap().nrows(), 5);
    assert_eq!(Pipeline::scan(frame("n")).left_join(frame("m"), "f", "f").collect().unwrap().nrows(), 5);
}

#[test]
fn counting_distinct_values() {
    let n = cjc_runtime::stats::n_distinct;
    assert_eq!(n(&[0.0, -0.0, 2.5]), 2);
    assert_eq!(n(&[f64::NAN, -f64::NAN, 1.0]), 2);
    assert_eq!(n(&[]), 0);
    // Neighbours stay apart, also next to zero.
    assert_eq!(n(&[5e-324, -5e-324, 0.0, 1.0, 1.0 + f64::EPSILON, f64::INFINITY, f64::NEG_INFINITY]), 7);
}

#[test]
fn scripts() {
    let src = r#"
let v = Csv.parse("f,n\n0.0,1\n-0.0,2\n2.5,3\n").view();
print(v.group_by(["f"]).summarise("n", tidy_count()).column("n"), v.distinct(["f"]).nrows());
print(v.inner_join(v.select(["f"]), "f", "f").nrows(), n_distinct([0.0, -0.0, 2.5]));
"#;
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors());
    let mut eval = cjc_eval::Interpreter::new(0);
    eval.exec(&program).unwrap();
    let (_, mir) = cjc_mir_exec::run_program_with_executor(&program, 0).unwrap();
    assert_eq!(eval.output, mir.output);
    assert_eq!(eval.output, ["[2, 1] 2", "5 2"]);
}
