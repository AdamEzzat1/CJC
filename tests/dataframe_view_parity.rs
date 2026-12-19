//! Data frames must mean the same in both executors (found by `cjc-difffuzz`,
//! `docs/journal/0011-teachers.md`).

use cjc_runtime::Value;

fn run(src: &str) -> [String; 3] {
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors(), "{src}");
    let show = |v: Value| format!("{v:?}");
    [
        show(cjc_eval::Interpreter::new(42).exec(&program).expect("eval")),
        show(cjc_mir_exec::run_program(&program, 42).expect("mir")),
        show(cjc_mir_exec::run_program_optimized(&program, 42).expect("mir-opt")),
    ]
}

/// MIR turned every integer column into floats, so 2^53 + 1 lost its last digit.
#[test]
fn view_keeps_integer_columns() {
    let [eval, mir, opt] = run(r#"fn main() -> Any {
        let v = Csv.parse("n,x\n9007199254740993,1.5\n-7,2.5\n").view();
        [v.column("n"), v.column("x")]
    }"#);
    assert!(eval.contains("Int(9007199254740993)") && eval.contains("Float(1.5)"), "{eval}");
    assert_eq!(eval, mir);
    assert_eq!(eval, opt);
}
