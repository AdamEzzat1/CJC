//! Missing cells in joins (owner decision, docs/journal/0023).

use cjc_data::{Column, DataFrame, JoinSuffix, TidyError, TidyView};

fn view(columns: Vec<(&str, Column)>) -> TidyView {
    TidyView::from_df(DataFrame::from_columns(columns.into_iter().map(|(n, c)| (n.into(), c)).collect()).unwrap())
}

/// The type and the cells, so that 1, 1.0 and true differ.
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
fn every_join_marks_missing_cells_the_same_way() {
    let l = view(vec![("id", Column::Int(vec![1, 2]))]);
    let right = |ids: Vec<i64>| view(vec![
        ("id", Column::Int(ids)),
        ("n", Column::Int(vec![7, 8])),
        ("b", Column::Bool(vec![true, false])),
        ("d", Column::DateTime(vec![1000, 2000])),
        ("s", Column::Str(vec!["x".into(), "y".into()])),
    ]);
    let on = [("id", "id")];
    let cells = |v: TidyView| ["n", "b", "d", "s"].map(|c| show(v.materialize().unwrap().get_column(c).unwrap()));
    // With a missing cell, and without one.
    let some = ["Float [7.0, NaN]", "Float [1.0, NaN]", "Float [1000.0, NaN]", r#"Str ["x", ""]"#];
    let none = ["Int [7, 8]", "Bool [true, false]", "DateTime [1000, 2000]", r#"Str ["x", "y"]"#];
    for (ids, want) in [(vec![1, 9], some), (vec![1, 2], none)] {
        let r = right(ids.clone());
        assert_eq!(cells(l.left_join(&r, &on).unwrap().view()), want);
        assert_eq!(cells(l.left_join_typed(&r, &on, &JoinSuffix::default()).unwrap().view()), want);
        let df = |v: &TidyView| v.materialize().unwrap();
        let old = cjc_data::Pipeline::scan(df(&l)).left_join(df(&r), "id", "id").collect().unwrap();
        assert_eq!(cells(TidyView::from_df(old)), want);
    }
    // The other direction: the left side has the missing cells.
    let back = right(vec![1, 9]).right_join(&l, &on, &JoinSuffix::default()).unwrap();
    assert_eq!(cells(back.try_to_tidy_view_filled().unwrap()), some);
}

#[test]
fn a_join_never_rounds_an_integer() {
    let big = 9_007_199_254_740_993; // 2^53 + 1
    let l = view(vec![("id", Column::Int(vec![1, 2]))]);
    let r = |v| view(vec![("id", Column::Int(vec![1])), ("n", Column::Int(vec![v]))]);
    let on = [("id", "id")];
    let want = TidyError::InexactInteger { column: "n".into(), value: big };
    assert_eq!(l.left_join(&r(big), &on).err(), Some(want.clone()));
    assert_eq!(l.full_join(&r(big), &on, &JoinSuffix::default()).unwrap().try_to_tidy_view_filled().err(), Some(want));
    assert!(l.left_join(&r(1 << 60), &on).is_ok());
    assert!(l.left_join(&r(i64::MAX), &on).is_err());
}
