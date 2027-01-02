//! A literal is the number that stands there, or an error; never silently 0 (audit A-01, journal 0113).

use cjc_eval::Interpreter;
use cjc_parser::parse_source;

/// What a program prints, equal in both executors and with the optimizer.
fn printed(source: &str) -> Vec<String> {
    let (program, diagnostics) = parse_source(source);
    assert!(!diagnostics.has_errors(), "{}", diagnostics.render_all(source, "test"));
    let mut eval = Interpreter::new(1);
    eval.exec(&program).unwrap();
    let (_, mir) = cjc_mir_exec::run_program_with_executor(&program, 1).unwrap();
    let (_, optimized) = cjc_mir_exec::run_program_optimized_with_executor(&program, 1).unwrap();
    assert_eq!(eval.output, mir.output);
    assert_eq!(eval.output, optimized.output);
    eval.output
}

/// The codes and messages of the errors in `print(literal);`.
fn errors(literal: &str) -> Vec<(String, String)> {
    let (_, diagnostics) = parse_source(&format!("print({literal});"));
    diagnostics.diagnostics.iter().map(|d| (d.code.to_string(), d.message.clone())).collect()
}

#[test]
fn a_literal_is_the_number_that_stands_there() {
    let table = [
        ("1000f64", "1000"),
        ("1_000f64", "1000"),
        ("1.5f64", "1.5"),
        ("1e3f64", "1000"),
        ("2.5e-1f64", "0.25"),
        ("5f32", "5"),
        ("0.1f32", "0.1"),
        ("-2.5f64", "-2.5"),
        ("7i64", "7"),
        ("7i32 + 1", "8"),
        ("-7i64", "-7"),
        ("5f64 / 2f64", "2.5"),
        ("2147483647i32", "2147483647"),
        ("-2147483648i32", "-2147483648"),
        ("9223372036854775807", "9223372036854775807"),
        ("-9223372036854775808", "-9223372036854775808"),
        ("-9_223_372_036_854_775_808i64 + 1", "-9223372036854775807"),
        ("0x7FFF_FFFF_FFFF_FFFF", "9223372036854775807"),
        ("-0x8000000000000000", "-9223372036854775808"),
        ("0x10f32", "69426"),
        ("0b101 + 0o17", "20"),
        ("1.0E-3", "0.001"),
    ];
    let program: String = table.iter().map(|(literal, _)| format!("print({literal});\n")).collect();
    assert_eq!(printed(&program), table.map(|(_, value)| value));
}

/// Every power of two and its neighbours, against the text from Rust.
#[test]
fn whole_numbers_keep_every_digit() {
    let numbers: Vec<i64> = (0..63)
        .flat_map(|e| [(1i64 << e) - 1, 1 << e, (1 << e) + 1])
        .chain([i64::MAX])
        .flat_map(|n| [n, -n])
        .chain([i64::MIN])
        .collect();
    let program: String = numbers.iter().map(|n| format!("print({n}, {n}i64);\n")).collect();
    let want: Vec<String> = numbers.iter().map(|n| format!("{n} {n}")).collect();
    assert_eq!(printed(&program), want);
}

/// All of them were 0 before, except `5f16`, `5f` and `0x`.
#[test]
fn a_number_without_a_value_is_an_error() {
    for (literal, code, message) in [
        ("9223372036854775808", "E0003", "`9223372036854775808` is too large for `i64`; the largest value is 9223372036854775807"),
        ("99999999999999999999999", "E0003", "too large for `i64`"),
        ("-9223372036854775809", "E0003", "too large for `i64`"),
        ("0xFFFFFFFFFFFFFFFF", "E0003", "too large for `i64`"),
        ("3000000000i32", "E0003", "`3000000000i32` is too large for `i32`; the largest value is 2147483647"),
        ("-2147483649i32", "E0003", "too large for `i32`"),
        ("1e", "E0003", "expected digits after the exponent"),
        ("3e+", "E0003", "expected digits after the exponent"),
        ("1.5e", "E0003", "expected digits after the exponent"),
        ("1ef64", "E0003", "expected digits after the exponent"),
        ("1.5i64", "E0008", "a number with a point or an exponent cannot have the suffix `i64`"),
        ("1e3i32", "E0008", "cannot have the suffix `i32`"),
        ("5f16", "E0008", "invalid numeric suffix `f16`"),
        ("5f", "E0008", "invalid numeric suffix `f`"),
        ("0x", "E0007", "expected hex digits after `0x`"),
        ("0x_", "E0007", "expected hex digits after `0x`"),
        ("0b_", "E0007", "expected binary digits after `0b`"),
        ("0o_", "E0007", "expected octal digits after `0o`"),
    ] {
        let found = errors(literal);
        assert!(!found.is_empty(), "{literal} is accepted");
        assert!(found[0].0 == code && found[0].1.contains(message), "{literal}: {found:?}");
    }
    // `5 - n` is not `-n`.
    assert_eq!(errors("5 - 9223372036854775808").len(), 1);
}

#[test]
fn patterns_read_numbers_in_the_same_way() {
    let program = "fn f(x: i64) -> i64 { match x { 7i64 => 1, -7i64 => 2, -9223372036854775808 => 3, _ => 4 } }\n\
                   fn g(x: f64) -> i64 { match x { 2.5f64 => 1, -2.5f64 => 2, _ => 4 } }\n\
                   print(f(7), f(-7), f(-9223372036854775807 - 1), f(0), g(2.5), g(-2.5), g(0.0));\n";
    assert_eq!(printed(program), ["1 2 3 4 1 2 4"]);
    for pattern in ["9223372036854775808", "-9223372036854775809", "1e"] {
        let source = format!("fn f(x: i64) -> i64 {{ match x {{ {pattern} => 1, _ => 2 }} }}");
        assert!(parse_source(&source).1.has_errors(), "{pattern}");
    }
}

/// The largest floats, and what is too large for one.
#[test]
fn floats_are_rounded_to_the_nearest_one() {
    assert_eq!(printed("print(1e400, -1e400, 1e-400);\n"), ["inf -inf 0"]);
    assert_eq!(printed("print(1.7976931348623157e308f64 == 1.7976931348623157e308);\n"), ["true"]);
}
