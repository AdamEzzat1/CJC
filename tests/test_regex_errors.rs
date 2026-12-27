//! A regex pattern that does not compile is an error, not "no match" (journal 0091).

use cjc_regex::Regex;

fn eval(src: &str) -> Result<String, String> {
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors(), "{src}: does not parse");
    let mut it = cjc_eval::Interpreter::new(1);
    it.exec(&program).map_err(|e| e.to_string())?;
    Ok(it.output.join("\n"))
}

fn mir(src: &str) -> Result<String, String> {
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors(), "{src}: does not parse");
    let (_, it) = cjc_mir_exec::run_program_with_executor(&program, 1).map_err(|e| e.to_string())?;
    Ok(it.output.join("\n"))
}

fn both(src: &str) -> Result<String, String> {
    let (e, m) = (eval(src), mir(src));
    assert_eq!(e, m, "{src}: the executors differ");
    e
}

fn quoted(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

/// Pattern and part of the reason.
const BROKEN: &[(&str, &str)] = &[
    ("(abc", "unclosed group `(`"),
    ("(?:abc", "unclosed non-capturing group"),
    ("(?P<n>a", "unclosed named group"),
    ("(?i:a", "unclosed flag-scoped group"),
    ("[abc", "unclosed character class"),
    ("[[:foo:]]", "unknown POSIX class `[:foo:]`"),
    ("a{3,1}", "n=3 > m=1"),
    ("a{2", "expected `}`"),
    ("*a", "unexpected character in regex at position 0"),
    ("a**", "unexpected character in regex at position 2"),
    ("a|*", "unexpected character in regex at position 2"),
    ("a\\", "unexpected end of escape"),
    ("(?=a)", "unsupported group syntax"),
    ("(?<=a)b", "invalid character `=` in group name"),
    ("a{70000}", "NFA too large"),
    // These compiled before, and did not mean what they say.
    (")", "`)` without `(` at position 0"),
    ("a)zzz", "`)` without `(` at position 1"),
    ("(a))b", "`)` without `(` at position 3"),
    ("a|b)", "`)` without `(` at position 3"),
    ("[z-a]", "range in the wrong order"),
    ("[^0-9z-a]", "range in the wrong order"),
    ("(?i)[z-a]", "range in the wrong order"),
];

#[test]
fn every_builtin_reports_a_broken_pattern() {
    for (pattern, reason) in BROKEN {
        let p = quoted(pattern);
        for (name, args) in [
            ("str_detect", format!("\"abc\", {p}")),
            ("str_extract", format!("\"abc\", {p}")),
            ("str_extract_all", format!("\"abc\", {p}")),
            ("str_replace_all", format!("\"abc\", {p}, \"-\"")),
            ("str_count", format!("\"abc\", {p}")),
            ("regex_captures", format!("{p}, \"\", \"abc\"")),
            ("regex_named_capture", format!("{p}, \"\", \"abc\", \"n\"")),
            ("regex_capture_count", format!("{p}, \"\"")),
            ("regex_explain", format!("{p}, \"\"")),
        ] {
            let src = format!("print({name}({args}));");
            let err = both(&src).expect_err(&src);
            assert!(err.contains(&format!("{name}: ")) && err.contains(reason), "{src}: {err}");
        }
    }
}

#[test]
fn a_broken_literal_is_a_compile_error() {
    for (pattern, reason) in BROKEN.iter().filter(|(p, _)| {
        // `/*` starts a comment, and `\/` does not end a literal.
        !p.starts_with('*') && !p.ends_with('\\')
    }) {
        // Also in a function that nothing calls.
        for src in [
            format!("print(\"abc\" ~= /{pattern}/);"),
            format!("fn unused(s: String) -> bool {{ s !~ /{pattern}/i }}\nprint(1);"),
        ] {
            let (_, diags) = cjc_parser::parse_source(&src);
            let errors: Vec<_> = diags.diagnostics.iter().map(|d| (d.code.clone(), d.message.clone(), d.span)).collect();
            assert_eq!(errors.len(), 1, "{src}: {errors:?}");
            let (code, message, span) = &errors[0];
            assert_eq!(code.as_str(), "E0006", "{src}");
            assert!(message.starts_with("invalid regex literal: ") && message.contains(reason), "{src}: {message}");
            assert!(src[span.start..span.end].starts_with(&format!("/{pattern}/")), "{src}: {span:?}");
        }
    }
}

/// The parser checks a literal with its own flags: only `x` makes `# )` a comment.
#[test]
fn a_literal_is_checked_with_its_flags() {
    assert_eq!(both("print(\"ab\" ~= /(a) b # )/x);").as_deref(), Ok("true"));
    let (_, diags) = cjc_parser::parse_source("print(\"ab\" ~= /(a) b # )/);");
    assert!(diags.has_errors());
}

/// Rust code can build a `Value::Regex` without the parser. Both operators check it again.
#[test]
fn the_operators_report_a_broken_pattern() {
    use cjc_ast::{Expr, ExprKind, StmtKind};
    fn break_literals(e: &mut Expr) {
        match &mut e.kind {
            ExprKind::RegexLit { pattern, .. } => *pattern = "(abc".into(),
            ExprKind::Binary { left, right, .. } => {
                break_literals(left);
                break_literals(right);
            }
            _ => {}
        }
    }
    for op in ["~=", "!~"] {
        let (mut program, _) = cjc_parser::parse_source(&format!("fn main() -> bool {{ return \"abc\" {op} /abc/; }}"));
        let mut found = false;
        for d in &mut program.declarations {
            if let cjc_ast::DeclKind::Fn(f) = &mut d.kind {
                for s in &mut f.body.stmts {
                    if let StmtKind::Return(Some(e)) = &mut s.kind {
                        break_literals(e);
                        found = true;
                    }
                }
            }
        }
        assert!(found);
        let e = cjc_eval::Interpreter::new(1).exec(&program).unwrap_err().to_string();
        let m = cjc_mir_exec::run_program_with_executor(&program, 1).map(|_| ()).unwrap_err().to_string();
        assert_eq!(e, m);
        assert!(e.contains(&format!("`{op}`: unclosed group `(`")), "{e}");
    }
}

#[test]
fn an_unknown_flag_is_an_error() {
    // The text and the flags are swapped.
    let err = both(r#"print(regex_captures("b", "abc", ""));"#).unwrap_err();
    assert!(err.contains("regex_captures: unknown flag `a`"), "{err}");
    for flags in ["i", "g", "m", "s", "x", "igmsx", "ii", ""] {
        assert!(Regex::new("a", flags).is_ok(), "{flags}");
    }
    for flags in ["I", "u", "i ", "é", "\n"] {
        assert!(Regex::new("a", flags).is_err(), "{flags}");
    }
}

#[test]
fn no_match_is_still_not_an_error() {
    for (src, want) in [
        (r#"print("abc" ~= /x/, "abc" !~ /x/);"#, "false true"),
        (r#"print(str_detect("abc", "x"), str_count("abc", "x"));"#, "false 0"),
        (r#"print(str_extract("abc", "x"), str_extract_all("abc", "x"));"#, " []"),
        (r#"print(str_replace_all("abc", "x", "-"));"#, "abc"),
        (r#"print(regex_captures("(x)", "", "abc"));"#, "[]"),
        (r#"print(regex_named_capture("(?P<n>x)", "", "abc", "n"));"#, ""),
        (r#"print(regex_capture_count("abc", ""));"#, "0"),
    ] {
        assert_eq!(both(src).as_deref(), Ok(want), "{src}");
    }
}

#[test]
fn an_escaped_parenthesis_and_plain_ranges_match() {
    for (pattern, text, want) in [
        ("\\)", "a)", Some((1, 2))),
        ("[)]", "a)", Some((1, 2))),
        ("(a)\\)", "a)", Some((0, 2))),
        ("[a-a]", "a", Some((0, 1))),
        ("[z-]", "-", Some((0, 1))),
        ("[-a]", "-", Some((0, 1))),
        ("", "a", Some((0, 0))),
        ("()", "a", Some((0, 0))),
        ("a|", "b", Some((0, 0))),
    ] {
        assert_eq!(Regex::new(pattern, "").unwrap().find(text.as_bytes()), want, "{pattern}");
    }
}

/// These did not compile, which nobody saw: a blank before `)`, `|`, a quantifier or the end.
#[test]
fn extended_mode_allows_blanks_everywhere() {
    for (pattern, plain) in [
        ("(a) # )", "(a)"),
        ("a b ", "ab"),
        (" a | b ", "a|b"),
        ("( a ) b", "(a)b"),
        ("a + b", "a+b"),
        ("a {2}? b", "a{2}?b"),
        ("[ ] a", "[ ]a"),
        ("\\  a", "\\ a"),
        (" # only a comment", ""),
        ("a # one\n b # two\n", "ab"),
        ("(?: a )", "(?:a)"),
    ] {
        let (x, p) = (Regex::new(pattern, "x"), Regex::new(plain, ""));
        let (x, p) = (x.unwrap_or_else(|e| panic!("{pattern}: {e}")), p.unwrap());
        for text in ["", "a", "b", "ab", "aab", " a", "xaab b", "a b"] {
            assert_eq!(x.find_all(text.as_bytes()), p.find_all(text.as_bytes()), "{pattern} on {text:?}");
        }
    }
    // A group's own flags end with the group.
    assert_eq!(Regex::new("(?x: a ) b", "").unwrap().find(b"a b"), Some((0, 3)));
    assert!(Regex::new("(a) )", "x").unwrap_err().contains("`)` without `(`"));
}

/// `str_replace` and `str_split` take plain text, so no pattern is broken for them.
#[test]
fn plain_text_functions_do_not_change() {
    assert_eq!(both(r#"print(str_split("a(b", "("), str_replace("a(b", "(", "-"));"#).as_deref(), Ok("[a, b] a-b"));
}
