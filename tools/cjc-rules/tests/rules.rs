//! The rule search: its evaluator is CJC, it finds the rules we have, and it knows when a rule needs
//! a condition.

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use cjc_rules::search::*;
use cjc_rules::term::*;
use cjc_rules::uses::{count, Uses};
use cjc_runtime::Value as V;

fn rule(text: &str) -> Rule {
    Rule::parse(text).unwrap_or_else(|e| panic!("{text}: {e}"))
}

fn term(text: &str) -> Rc<Term> {
    Term::parse(text).unwrap_or_else(|e| panic!("{text}: {e}"))
}

/// Every operator with every kind of operand, applied to variables.
fn operators() -> Vec<Rc<Term>> {
    let kinds = [Kind::Int, Kind::Float, Kind::Bool];
    let var = |k, i| Term::new(Op::Var(k, i), vec![]);
    let mut out = Vec::new();
    for a in kinds {
        out.extend(UNOPS.iter().filter_map(|u| Op::un(u.0, a)).map(|op| Term::new(op, vec![var(a, 0)])));
        for b in kinds {
            let ops = BINOPS.iter().filter_map(|x| Op::bin(x.0, a, b));
            out.extend(ops.map(|op| Term::new(op, vec![var(a, 0), var(b, u8::from(a == b))])));
        }
    }
    assert_eq!(out.len(), 4 + 5 * 4 + 6 * 4 + 2 + 2 + 5);
    out
}

/// CJC source of a value.
fn source(v: Value) -> String {
    match v {
        Value::Int(i64::MIN) => "((-9223372036854775807) - 1)".into(),
        Value::Int(i) if i < 0 => format!("(-{})", i.unsigned_abs()),
        Value::Int(i) => i.to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Float(b) => {
            let x = f64::from_bits(b);
            let size = if x.is_nan() {
                return "(0.0 / 0.0)".into();
            } else if x.is_infinite() {
                "(1.0 / 0.0)".into()
            } else {
                // Without an exponent, which `{:?}` would print; the digits are exact.
                let s = format!("{:.1100}", x.abs());
                let s = s.trim_end_matches('0');
                if s.ends_with('.') { format!("{s}0") } else { s.to_string() }
            };
            if x.is_sign_negative() { format!("(-{size})") } else { size }
        }
        _ => unreachable!("no input is an error"),
    }
}

/// The result and the printed lines of a program, in both executors.
fn run(src: &str) -> [(Result<V, String>, Vec<String>); 2] {
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors(), "{src}");
    let mut eval = cjc_eval::Interpreter::new(0);
    let e = eval.exec(&program).map_err(|e| e.to_string());
    let m = match cjc_mir_exec::run_program_with_executor(&program, 0) {
        Ok((v, exec)) => (Ok(v), exec.output),
        Err(e) => (Err(e.to_string()), vec![]),
    };
    [(e, eval.output), m]
}

fn same(v: &V, w: Value) -> bool {
    match (v, w) {
        (V::Int(a), Value::Int(b)) => *a == b,
        (V::Bool(a), Value::Bool(b)) => *a == b,
        (V::Float(a), Value::Float(_)) => Value::float(*a) == w,
        _ => false,
    }
}

#[test]
fn every_operator_gives_the_value_of_both_executors() {
    let all = samples(1);
    // Every seventh sample: each has all special values and some random ones.
    let picked: Vec<&Sample> = all.iter().step_by(7).collect();
    let (mut values, mut errors) = (0, BTreeSet::new());
    for t in operators() {
        let (mut cells, mut expected) = (Vec::new(), Vec::new());
        for s in &picked {
            let env = |v| s[VARS.iter().position(|&x| x == v).unwrap()];
            let want = t.run(&env, &mut vec![]);
            let mut src = t.to_string();
            for (&v, &x) in VARS.iter().zip(s.iter()) {
                src = src.replace(&Term { op: v, kids: vec![] }.to_string(), &source(x));
            }
            if want.failed() {
                if errors.insert((t.to_string(), src.clone())) {
                    let text = match want {
                        Value::DivError => "division by zero",
                        Value::ModError => "modulo by zero",
                        _ => "integer overflow",
                    };
                    for (got, _) in run(&format!("fn main() -> Any {{ {src} }}")) {
                        assert!(got.as_ref().is_err_and(|e| e.contains(text)), "{src}: {got:?}");
                    }
                }
            } else {
                cells.push(src);
                expected.push(want);
            }
        }
        for (got, _) in run(&format!("fn main() -> Any {{ [{}] }}", cells.join(", "))) {
            let Ok(V::Array(got)) = got else { panic!("{t}: {got:?}") };
            assert_eq!(got.len(), expected.len());
            for ((g, w), src) in got.iter().zip(&expected).zip(&cells) {
                assert!(same(g, *w), "{src} is {g:?}, here {w:?}");
                values += 1;
            }
        }
    }
    assert!(values > 15_000 && errors.len() > 10, "{values} values, {} errors", errors.len());
}

#[test]
fn operands_are_read_in_the_order_of_both_executors() {
    // Every operand prints its name.
    let head = "fn i(s: String, v: i64) -> i64 { print(s); v }\nfn f(s: String, v: f64) -> f64 { print(s); v }\nfn b(s: String, v: bool) -> bool { print(s); v }\n";
    let texts = operators().into_iter().map(|t| t.to_string()).chain(
        ["((xb && yb) || xb)", "((xb || yb) && (yb || xb))", "((xi / yi) + xi)", "((xi % yi) == (yi - xi))", "(!(xb && (xi < yi)))"].map(String::from),
    );
    for text in texts {
        let t = term(&text);
        for (xb, yb, yi) in [(true, true, 0), (true, false, 2), (false, true, 0), (false, false, 2)] {
            let env = |v: Op| match v {
                Op::Var(Kind::Int, i) => Value::Int([7, yi][i as usize]),
                Op::Var(Kind::Float, i) => Value::float([1.5, 0.0][i as usize]),
                Op::Var(_, i) => Value::Bool([xb, yb][i as usize]),
                _ => unreachable!(),
            };
            let mut read = vec![];
            let failed = t.run(&env, &mut read).failed();
            let read: Vec<String> = read.iter().map(|&op| Term { op, kids: vec![] }.to_string()).collect();
            let mut src = text.clone();
            for v in VARS {
                let name = Term { op: v, kids: vec![] }.to_string();
                src = src.replace(&name, &format!("{}(\"@{}\", {})", &name[1..], &name[..1], source(env(v))));
            }
            for (v, k) in [("x", "i"), ("y", "i"), ("x", "f"), ("y", "f"), ("x", "b"), ("y", "b")] {
                src = src.replace(&format!("{k}(\"@{v}\""), &format!("{k}(\"{v}{k}\""));
            }
            let [eval, mir] = run(&format!("{head}fn main() -> Any {{ {src} }}"));
            assert_eq!((eval.0.is_err(), &eval.1), (failed, &read), "{src}");
            // A failed MIR run does not hand out what it printed.
            assert!(mir.0.is_err() == failed && (failed || mir.1 == read), "{src}: {:?}", mir.1);
        }
    }
}

#[test]
fn a_term_and_a_rule_read_back() {
    for t in enumerate(3, &literals(), &samples(1)).groups.iter().flatten() {
        assert_eq!(term(&t.to_string()), *t);
    }
    let r = rule("((-xi) % (yi << 2)) -> (xi && true) | pure xi yi".replace("(xi && true)", "(~xi)").as_str());
    assert_eq!(rule(&r.to_string()), r);
    for bad in ["(xi + xb) -> xi", "(xi +) -> xi", "(xi + yi -> xi", "xi", "(xi ? yi) -> xi", "(!xi) -> xi", "xi yi -> xi", "z -> xi"] {
        assert!(Rule::parse(bad).is_err(), "{bad} was read");
    }
}

/// The rules of the `egraph` pass, one line per kind that its condition admits.
const KNOWN: [(&str, &str); 26] = [
    ("R1 x+0", "(xi + 0) -> xi"),
    ("R1 0+x", "(0 + xi) -> xi"),
    ("R2 x-0", "(xi - 0) -> xi"),
    ("R2 x-0", "(xf - 0) -> xf"),
    ("R3 x-0.0", "(xf - 0.0) -> xf"),
    ("R4 x*1", "(xi * 1) -> xi"),
    ("R4 x*1", "(xf * 1) -> xf"),
    ("R4 1*x", "(1 * xi) -> xi"),
    ("R4 1*x", "(1 * xf) -> xf"),
    ("R5 x*1.0", "(xf * 1.0) -> xf"),
    ("R5 1.0*x", "(1.0 * xf) -> xf"),
    ("R6 x/1", "(xi / 1) -> xi"),
    ("R6 x/1", "(xf / 1) -> xf"),
    ("R7 x/1.0", "(xf / 1.0) -> xf"),
    ("R8 x*0", "(xi * 0) -> 0 | pure xi"),
    ("R8 0*x", "(0 * xi) -> 0 | pure xi"),
    ("R9 x*2", "(xi * 2) -> (xi + xi) | pure xi"),
    ("R9 x*2", "(xf * 2) -> (xf + xf) | pure xf"),
    ("R10 true&&x", "(true && xb) -> xb"),
    ("R10 x&&true", "(xb && true) -> xb"),
    ("R11 false&&x", "(false && xb) -> false"),
    ("R12 false||x", "(false || xb) -> xb"),
    ("R12 x||false", "(xb || false) -> xb"),
    ("R13 true||x", "(true || xb) -> true"),
    ("R14 --x", "(-(-xf)) -> xf"),
    ("R15 !!x", "(!(!xb)) -> xb"),
];

fn found(nodes: usize) -> Vec<Rule> {
    let s = samples(1);
    select(&candidates(&enumerate(nodes, &literals(), &s), 3, &s))
}

#[test]
fn the_search_finds_every_rule_of_the_egraph_pass() {
    // The search never sees them. The table has to keep up with the pass.
    let listed: BTreeSet<String> = KNOWN.iter().map(|k| k.0.to_string()).collect();
    let pass: BTreeSet<String> = cjc_mir::egraph_pass::rules().iter().map(|r| r.name.clone()).collect();
    assert_eq!(listed, pass);
    let found = found(3);
    for (name, text) in KNOWN {
        assert!(follows(&rule(text), &found), "{name}: {text}");
        assert!(!follows(&rule(text), &[]), "{name}: {text} must need a rule");
    }
}

#[test]
fn what_was_found_is_what_was_proved() {
    // `tests/certified.txt` is the output of `oracles/rule_cert.py` for `search --nodes 3`.
    let mut verdicts: BTreeMap<String, &str> = BTreeMap::new();
    for l in include_str!("certified.txt").lines().filter(|l| !l.starts_with('#')) {
        let (verdict, rule) = l.split_once(" | ").unwrap();
        verdicts.insert(rule.into(), verdict);
    }
    let found: BTreeSet<String> = found(3).iter().map(|r| r.to_string()).collect();
    assert_eq!(found, verdicts.keys().cloned().collect::<BTreeSet<_>>(), "run oracles/rule_cert.py again");
    // Z3 has no truncated remainder for floats. Nothing else may stay open.
    for (rule, verdict) in verdicts {
        assert!(verdict == "proved" || verdict == "unknown" && rule.contains('%') && rule.contains(['f', '.']), "{verdict} {rule}");
    }
}

#[test]
fn a_rule_says_which_operands_must_be_pure() {
    let s = samples(1);
    let need = |l: &str, r: &str| {
        purity(&term(l), &term(r), &s).map(|p| p.iter().map(|&op| Term { op, kids: vec![] }.to_string()).collect::<Vec<_>>().join(" "))
    };
    for (l, r, want) in [
        ("(xi * 1)", "xi", Some("")),
        ("(xi * 0)", "0", Some("xi")),              // lost
        ("(xi * 2)", "(xi + xi)", Some("xi")),      // twice
        ("(xi + yi)", "(yi + xi)", Some("xi")),     // in another order: enough that one is pure
        ("(false && xb)", "false", Some("")),       // never read
        ("(xb && false)", "false", Some("xb")),
        ("(xb && yb)", "(yb && xb)", Some("xb yb")),
        ("(xb && (xb && yb))", "(xb && yb)", Some("xb")),
        ("(xf + 0.0)", "xf", None),                 // -0.0
        ("(xf - xf)", "0.0", None),                 // NaN
        ("(xi / xi)", "1", None),                   // 0
        ("(xi * 1.0)", "xi", None),                 // a Float
        ("(xi == xf)", "false", None),
        ("(-(-xi))", "xi", None),                   // i64::MIN
        ("((xi + 1) - 1)", "xi", None),             // i64::MAX
    ] {
        assert_eq!(need(l, r).as_deref(), want, "{l} -> {r}");
    }
}

#[test]
fn a_rule_follows_only_under_its_condition() {
    let r = |t: &[&str]| t.iter().map(|x| rule(x)).collect::<Vec<_>>();
    let zero = r(&["(xi * 0) -> 0 | pure xi"]);
    assert!(follows(&rule("((xi & yi) * 0) -> 0 | pure xi yi"), &zero));
    assert!(!follows(&rule("((xi & yi) * 0) -> 0 | pure xi"), &zero), "y may fail");
    assert!(!follows(&rule("((xi + yi) * 0) -> 0 | pure xi yi"), &zero), "a sum may overflow");
    assert!(!follows(&rule("(xi * 0) -> 0"), &zero));
    assert!(!follows(&rule("((xi / yi) * 0) -> 0 | pure xi yi"), &zero), "a division may fail");
    assert!(!follows(&rule("((xi % 2) * 0) -> 0 | pure xi"), &zero), "it only looks at the operator");
    let swap = r(&["(xi + yi) -> (yi + xi) | pure xi", "(xi + 0) -> xi"]);
    assert!(follows(&rule("(0 + xi) -> xi"), &swap), "a literal is pure");
    assert!(!follows(&rule("(0 + xf) -> xf"), &swap), "of another kind");
    assert!(follows(&rule("((xi + 1) + (-1)) -> xi"), &r(&["((xi + 1) + yi) -> (xi + (1 + yi))", "(xi + 0) -> xi"])), "with arithmetic");
}

#[test]
fn a_counterexample_becomes_a_sample() {
    let text = "# z3\nproved | (xi + 0) -> xi\nrefuted | (xi < yf) -> (xi == 9) | xi=-4 yf=0x3ff8000000000000 yb=true\nrefuted | (xf == xf) -> true | pure xf | xf=nan\n";
    let got = counterexamples(text);
    assert_eq!(got.len(), 2);
    assert_eq!((got[0][0], got[0][3], got[0][5]), (Value::Int(-4), Value::float(1.5), Value::Bool(true)));
    assert_eq!(got[1][2], Value::float(f64::NAN));
    // It parts what the other samples do not.
    let (l, r) = (term("(xi == 123457)"), term("false"));
    assert!(purity(&l, &r, &samples(1)).is_some());
    let mut more = samples(1);
    more.extend(counterexamples("refuted | (xi == 123457) -> false | pure xi | xi=123457"));
    assert!(purity(&l, &r, &more).is_none());
}

#[test]
fn the_samples_have_the_values_where_rules_break() {
    let s = samples(1);
    let int = |v: Value| if let Value::Int(i) = v { i as f64 } else { unreachable!() };
    let float = |v: Value| if let Value::Float(b) = v { f64::from_bits(b) } else { unreachable!() };
    for (x, y) in [(2, 0), (3, 1)] {
        for special in [f64::NAN, -0.0, 0.0, f64::INFINITY, f64::NEG_INFINITY, 5e-324, 1.0] {
            assert!(s.iter().any(|s| s[x] == Value::float(special)), "{special}");
        }
        assert!([i64::MIN, i64::MAX, 0, -1].iter().all(|&i| s.iter().any(|s| s[y] == Value::Int(i))));
    }
    // An Int and a Float with the same value, beyond the few that small numbers give.
    assert!(s.iter().filter(|s| int(s[0]) == float(s[2]) && int(s[0]).abs() > 100.0).count() > 50);
}

#[test]
fn costs_are_those_of_the_egraph_pass() {
    for (text, cost) in [("xi", 1), ("(xi + 2)", 3), ("(xi * 2)", 4), ("(xf / yf)", 4), ("(xi % yi)", 4), ("(-(xi << 1))", 4)] {
        assert_eq!(term(text).cost(), cost, "{text}");
    }
    assert_eq!(rule("(xi * 2) -> (xi + xi) | pure xi").saves(), 1);
}

#[test]
fn uses_are_counted_with_and_without_kinds() {
    let rules = [rule("(xi * 1) -> xi"), rule("(xi - xi) -> 0 | pure xi"), rule("(-(-xi)) -> xi"), rule("(xi * 0) -> 0 | pure xi")];
    let src = "fn f(a: i64) -> i64 { let b = a * 1; let c = (2 + 3) * 1; let d = \"s\" == \"t\"; 1.5 * 1; b - b + (c - a) + (g() - g()) - (-(-7)) + g() * 0 + a * 0 }";
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors());
    let mut uses = Uses::default();
    count(&program, &rules, &mut uses);
    // `a * 1` and `b - b` could be of any kind; `g() - g()` calls twice; `g() * 0` must call; `1.5 * 1` is a Float.
    assert_eq!(uses.rules, [(1, 2), (0, 1), (1, 1), (0, 1)]);
    assert_eq!(uses.places, (2, 5));
    assert_eq!(uses.operators, 17);
}
