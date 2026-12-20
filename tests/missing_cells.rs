//! Missing cells in joins and CSV files (owner decisions, docs/journal/0023 and 0024).

use cjc_data::{Column, CsvConfig, CsvReader, DataFrame, JoinSuffix, TidyError, TidyView};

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
fn scripts_can_find_fill_and_drop_a_missing_cell() {
    let out = run(r#"
let l = Csv.parse("id,x\n1,10\n2,20\n3,30\n").view();
let r = Csv.parse("id,score,ok,name\n1,40,true,ann\n3,60,false,cy\n").view();
let j = l.left_join(r, "id", "id");
print(j.column("id"), j.column("score"), j.column("ok"), j.column("name"));
print(l.full_join(r, "id", "id").column("score"));
print(df_fill_na(j, "score", 99).column("score"));
print(df_drop_na(j, ["score"]).column("id"));
let w = Csv.parse("id,name,v\n1,a,5\n1,b,6\n2,a,7\n").view().pivot_wider(["id"], "name", "v");
print(w.column("a"), w.column("b"));
"#);
    assert_eq!(out, [
        "[1, 2, 3] [40, NaN, 60] [1, NaN, 0] [ann, , cy]", "[40, NaN, 60]", "[40, 99, 60]", "[1, 3]", "[5, 7] [6, NaN]",
    ]);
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

#[test]
fn the_whole_csv_column_decides_its_type() {
    for (cells, want) in [
        ("1 2 3", "Int [1, 2, 3]"),
        ("0 1 0", "Int [0, 1, 0]"),
        ("3 2.5 4.25", "Float [3.0, 2.5, 4.25]"),
        ("1 2 x", r#"Str ["1", "2", "x"]"#),
        ("true false true", "Bool [true, false, true]"),
        ("true 1 false", r#"Str ["true", "1", "false"]"#),
        ("7 _ 9", "Float [7.0, NaN, 9.0]"),
        ("_ 2.5 1e3", "Float [NaN, 2.5, 1000.0]"),
        ("true _ false", "Float [1.0, NaN, 0.0]"),
        ("a _ c", r#"Str ["a", "", "c"]"#),
        ("_ _ _", r#"Str ["", "", ""]"#),
        ("- -5 +5", r#"Str ["-", "-5", "+5"]"#),
        // Text rather than a rounded number.
        ("9007199254740993 _ 1", r#"Str ["9007199254740993", "", "1"]"#),
        ("99999999999999999999 1 2", r#"Str ["99999999999999999999", "1", "2"]"#),
        ("9007199254740993 1 2", "Int [9007199254740993, 1, 2]"),
    ] {
        let rows: Vec<String> = cells.split(' ').map(|c| format!("k,{}\n", c.replace('_', ""))).collect();
        let csv = format!("a,v\n{}", rows.concat());
        let df = CsvReader::new(CsvConfig::default()).parse(csv.as_bytes()).unwrap();
        assert_eq!(show(df.get_column("v").unwrap()), want, "{cells}");
    }
    // Kept white space is text.
    let keep = CsvConfig { trim_whitespace: false, ..CsvConfig::default() };
    let df = CsvReader::new(keep).parse(b"a,v\n1, 5\n2,6\n").unwrap();
    assert_eq!(show(df.get_column("v").unwrap()), r#"Str [" 5", "6"]"#);
    // A short row ends in missing cells.
    let df = CsvReader::new(CsvConfig::default()).parse(b"a,v\n1,2\n3\n").unwrap();
    assert_eq!(show(df.get_column("v").unwrap()), "Float [2.0, NaN]");
}
