//! `m[i][j] = v`, `s.items[0] = v`, `a[0].x op= v`: assignment to a part at any depth (journal 0094).

/// The output, or the error and the output before it; the same in `cjc-eval`, MIR and `--mir-opt`.
fn run(src: &str) -> Result<String, String> {
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors(), "{src}: {:?}", diags.diagnostics);
    let mut it = cjc_eval::Interpreter::new(1);
    let eval = it.exec(&program).map(|_| it.output.join("\n")).map_err(|e| e.to_string());
    let mir = cjc_mir_exec::run_program_with_executor(&program, 1);
    let mir = mir.map(|(_, it)| it.output.join("\n")).map_err(|e| e.to_string());
    let opt = cjc_mir_exec::run_program_optimized_with_executor(&program, 1);
    let opt = opt.map(|(_, it)| it.output.join("\n")).map_err(|e| e.to_string());
    assert_eq!(eval, mir, "{src}");
    assert_eq!(eval, opt, "{src}: --mir-opt");
    eval
}

const TYPES: &str = "struct P { x: Any, y: Any } record R { x: Any } fn say(i: Any) -> Any { print(\"say\", i); i }\n";

/// At the top level and in a function, where variables live in slots.
fn both(body: &str, want: Result<&str, &str>) {
    for src in [format!("{TYPES}{body}"), format!("{TYPES}fn go() -> i64 {{ {body} 0 }} go();")] {
        match (run(&src), want) {
            (Ok(out), Ok(want)) => assert_eq!(out.replace('\n', "; "), want, "{body}"),
            (Err(err), Err(want)) => assert!(err.contains(want), "{body}: {err}"),
            (got, _) => panic!("{body}: {got:?}, expected {want:?}"),
        }
    }
}

#[test]
fn any_mix_of_indices_and_fields() {
    both("let mut m = [[1, 2], [3, 4]]; m[1][0] = 9; print(m);", Ok("[[1, 2], [9, 4]]"));
    both("let mut m = [[[1], [2]]]; m[0][1][0] = 9; print(m);", Ok("[[[1], [9]]]"));
    both("let mut s = P { x: [1, 2], y: 0 }; s.x[1] = 9; print(s.x, s.y);", Ok("[1, 9] 0"));
    both("let mut a = [P { x: 1, y: 2 }]; a[0].y = 9; print(a[0].x, a[0].y);", Ok("1 9"));
    both("let mut s = P { x: P { x: 1, y: [2] }, y: 0 }; s.x.y[0] = 9; print(s.x.x, s.x.y);", Ok("1 [9]"));
    both("let mut m = [[1, 2]]; m[0][1] *= 5; m[0][0] -= 3; print(m);", Ok("[[-2, 10]]"));
    // more than four levels
    both("let mut m = [[[[[[1, 2]]]]]]; m[0][0][0][0][0][1] = 9; m[0][0][0][0][0][0] += 4; print(m);", Ok("[[[[[[5, 9]]]]]]"));
    both("let mut m = [[[[[1, 2]]]]]; m[0][0][0][0][1] = 9; print(m);", Ok("[[[[[1, 9]]]]]"));
    // a whole part, of any type
    both("let mut m = [[1], [2]]; m[0] = [3, 4]; m[0][1] = \"a\"; print(m);", Ok("[[3, a], [2]]"));
    // a part of the same variable, read before the write
    both("let mut m = [[1], [2]]; m[1][0] = m; print(m);", Ok("[[1], [[[1], [2]]]]"));
}

#[test]
fn values_stay_values() {
    both("let mut m = [[1, 2], [3]]; let r = m[0]; let old = m; m[0][1] = 9; print(m, r, old);", Ok("[[1, 9], [3]] [1, 2] [[1, 2], [3]]"));
    both("let r = [0, 0]; let mut m = [r, r]; m[0][1] = 9; print(m, r);", Ok("[[0, 9], [0, 0]] [0, 0]"));
    both("let mut a = [P { x: [1], y: 0 }]; let b = a; a[0].x[0] = 9; print(a[0].x, b[0].x);", Ok("[9] [1]"));
    let src = "fn f(m: Any) -> Any { let mut m = m; m[0][0] = 9; m } let m = [[1]]; print(f(m), m);";
    assert_eq!(run(src).as_deref(), Ok("[[9]] [[1]]"));
}

#[test]
fn order_of_evaluation() {
    // first the value, then the indices
    both("let mut m = [[1, 2], [3, 4]]; m[say(1)][say(0)] = say(5); print(m);", Ok("say 5; say 1; say 0; [[1, 2], [5, 4]]"));
    // `op=`: each index once, then the value
    both("let mut m = [[1, 2], [3, 4]]; m[say(1)][say(0)] += say(5); print(m);", Ok("say 1; say 0; say 5; [[1, 2], [8, 4]]"));
    both("let mut a = [1, 2]; a[say(1)] += 5; print(a);", Ok("say 1; [1, 7]"));
    both("let mut a = [P { x: 1, y: 2 }]; a[say(0)].y += 5; print(a[0].y);", Ok("say 0; 7"));
    // the right side cannot change which part is written
    both("let mut a = [1, 2]; let mut i = 0; a[i] += { i = 1; 5 }; print(a, i);", Ok("[6, 2] 1"));
    both("let mut a = [1, 2]; let mut i = 0; a[i + 0] += if true { i = 1; 5 } else { 0 }; print(a, i);", Ok("[6, 2] 1"));
    let src = "let mut i = 0; let mut a = [1, 2]; fn g() -> i64 { i = 1; 5 } a[i] += g(); print(a, i);";
    assert_eq!(run(src).as_deref(), Ok("[6, 2] 1"));
    // `op=` reads the part before the right side, which may write it
    both("let mut a = [1, 2]; let mut i = 0; a[i] += { a[0] = 100; 5 }; print(a);", Ok("[6, 2]"));
    both("let mut m = [[1, 2]]; m[say(0)][1] += { m[0] = [7, 8]; 5 }; print(m);", Ok("say 0; [[7, 7]]"));
    // in a closure, and in a loop
    both("let f = |i: i64| { let mut b = [[1, 2]]; b[0][say(i)] *= 5; b }; print(f(1));", Ok("say 1; [[1, 10]]"));
    both("let mut a = [0, 0]; for i in 0..2 { a[say(i)] += i + 1; } print(a);", Ok("say 0; say 1; [1, 2]"));
}

#[test]
fn errors() {
    for (body, want) in [
        ("let mut a = [1, 2]; a[2] = 1;", "index 2 out of bounds for array of length 2"),
        ("let mut m = [[1, 2]]; m[0][2] = 1;", "index 2 out of bounds for array of length 2"),
        ("let mut m = [[1, 2]]; m[1][0] = 1;", "index 1 out of bounds for array of length 1"),
        ("let mut m = [[1, 2]]; m[0][1.5] = 1;", "index must be Int"),
        ("let mut m = [[1, 2]]; m[0][1][0] = 1;", "cannot index-assign on Int"),
        ("let mut m = [[1, 2]]; m[0].x = 1;", "cannot assign field on Array"),
        ("let mut s = P { x: 1, y: 2 }; s.z.x = 1;", "no field `z` on struct `P`"),
        ("let mut r = R { x: [1] }; r.x = 1;", "cannot assign to field `x` of record `R`"),
        ("let mut r = R { x: [1] }; r.x[0] = 1;", "cannot assign to field `x` of record `R`"),
        ("let mut a = [R { x: 1 }]; a[0].x = 1;", "cannot assign to field `x` of record `R`"),
        ("let mut a = [R { x: 1 }]; a[0].x += say(1);", "cannot assign to field `x` of record `R`"),
        ("let mut s = P { x: R { x: P { x: 1, y: 1 } }, y: 0 }; s.x.x.y = 1;", "cannot assign to field `x` of record `R`"),
        ("[1][0] = 1;", "invalid assignment target"),
        ("let mut t = Tensor.zeros([2, 2]); t[0, 1] = 1.0;", "invalid assignment target"),
        ("nothing[0][1] = 1;", "undefined variable `nothing`"),
        ("let mut a = [1]; a[say(3)] += 1;", "index 3 out of bounds for array of length 1"),
    ] {
        both(body, Err(want));
    }
    // A record can be replaced as a whole.
    both("let mut a = [R { x: 1 }]; a[0] = R { x: 2 }; print(a[0].x);", Ok("2"));
}

/// A failed write changes nothing, also not the sharing: checked on the shared runtime functions.
#[test]
fn a_failed_write_changes_nothing() {
    use cjc_runtime::place::{assign, Path, Step};
    use cjc_runtime::value::Value;
    use std::rc::Rc;
    let path = |steps: &[usize]| {
        let mut path = Path::new();
        steps.iter().for_each(|i| path.push(Step::Index(*i)));
        path
    };
    let write = |m: &mut Value, steps: &[usize], v| assign(m, &path(steps), Value::Int(v), |_| false);
    let row = Rc::new(vec![Value::Int(1), Value::Int(2)]);
    let mut m = Value::Array(Rc::new(vec![Value::Array(row.clone())]));
    assert!(write(&mut m, &[0, 2], 9).is_err());
    assert_eq!(Rc::strong_count(&row), 2);
    // Only the shared level is copied.
    let Value::Array(outer) = &m else { panic!() };
    let outer = Rc::as_ptr(outer);
    assert!(write(&mut m, &[0, 1], 9).is_ok());
    assert_eq!(Rc::strong_count(&row), 1);
    let Value::Array(items) = &m else { panic!() };
    assert_eq!(Rc::as_ptr(items), outer);
    let Value::Array(copy) = &items[0] else { panic!() };
    let copy = Rc::as_ptr(copy);
    // The second write copies nothing.
    assert!(write(&mut m, &[0, 1], 10).is_ok());
    let Value::Array(items) = &m else { panic!() };
    let Value::Array(again) = &items[0] else { panic!() };
    assert_eq!((Rc::as_ptr(again), format!("{m}")), (copy, "[[1, 10]]".to_string()));
}

#[test]
fn check_finds_records_on_the_way() {
    let start = "record R { x: [i64] } fn main() -> i64 { let mut r = R { x: [1] }; let mut a = [r];";
    for (stmt, bad) in [
        ("r.x = [2];", true),
        ("r.x[0] = 2;", true),
        ("r.x[0] += 2;", true),
        ("a[0].x = [2];", true),
        ("a[0].x[0] = 2;", true),
        ("a[0] = r;", false),
        ("r = a[0];", false),
    ] {
        let (program, _) = cjc_parser::parse_source(&format!("{start} {stmt} 0 }}"));
        let mut checker = cjc_types::TypeChecker::new();
        checker.check_program(&program);
        let found = checker.diagnostics.diagnostics.iter().filter(|d| d.code == "E0160").count();
        assert_eq!(found, bad as usize, "{stmt}: {:?}", checker.diagnostics.diagnostics);
    }
}

#[test]
fn nogc_functions_are_accepted_as_before() {
    for (stmt, arg) in [
        ("m[i] = 3;", "[1, 2]"),
        ("m[abs(i)] += 3;", "[1, 2]"),
        ("m[i] += abs(i);", "[1, 2]"),
        ("m[0][abs(i)] += 3;", "[[1, 2]]"),
    ] {
        let src = format!("nogc fn f(m: Any, i: i64) -> i64 {{ {stmt} 1 }} print(f({arg}, 1));");
        let (program, _) = cjc_parser::parse_source(&src);
        assert_eq!(cjc_mir_exec::verify_nogc(&program), Ok(()), "{stmt}");
        assert_eq!(run(&src).as_deref(), Ok("1"), "{stmt}");
    }
}

// ----- random programs -----------------------------------------------------------------------

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) % n
    }
}

/// `depth` levels: an array of 2 or a struct with `x` and `y`, by the bits of `shape`.
fn literal(shape: u64, depth: u32, n: &mut i64) -> String {
    if depth == 0 {
        *n += 1;
        return n.to_string();
    }
    let (a, b) = (literal(shape >> 1, depth - 1, n), literal(shape >> 1, depth - 1, n));
    if shape & 1 == 0 { format!("[{a}, {b}]") } else { format!("P {{ x: {a}, y: {b} }}") }
}

fn leaves(shape: u64, depth: u32, at: String, out: &mut Vec<String>) {
    if depth == 0 {
        return out.push(at);
    }
    for part in if shape & 1 == 0 { ["[0]", "[1]"] } else { [".x", ".y"] } {
        leaves(shape >> 1, depth - 1, format!("{at}{part}"), out);
    }
}

/// The same program twice: with nested assignments, and with each level read, changed and written
/// back by hand, which worked before.
fn random_program(rng: &mut Rng) -> [String; 2] {
    let depth = 2 + rng.below(3) as u32;
    let shape = rng.below(1 << depth);
    let mut start = String::from("let mut i = 0; let mut j = 1; ");
    for v in ["a", "b"] {
        start += &format!("let mut {v} = {}; ", literal(shape, depth, &mut (rng.below(50) as i64)));
    }
    let mut out = [start.clone(), start];
    for k in 0..4 + rng.below(8) {
        let (v, w) = if rng.below(2) == 0 { ("a", "b") } else { ("b", "a") };
        let both = |out: &mut [String; 2], s: String| out.iter_mut().for_each(|o| *o += &s);
        match rng.below(8) {
            0 => both(&mut out, format!("{v} = {w}; ")),
            1 => both(&mut out, "i = 1 - i; ".into()),
            2 => both(&mut out, "j = 1 - j; ".into()),
            _ => {
                let steps = 1 + rng.below(depth as u64) as u32;
                // Each index is pure, or a call; `op=` must then compute it once.
                let path: Vec<(String, String)> = (0..steps)
                    .map(|d| {
                        if shape >> d & 1 == 1 {
                            let f = [".x", ".y"][rng.below(2) as usize];
                            return (f.into(), String::new());
                        }
                        let ix = ["0", "1", "i", "j", "1 - i", "tick(i)", "tick(j)"][rng.below(7) as usize];
                        (format!("[{ix}]"), ix.into())
                    })
                    .collect();
                let nested: String = path.iter().map(|p| p.0.as_str()).collect();
                let leaf = steps == depth;
                let op = if leaf { ["=", "+=", "*=", "-="][rng.below(4) as usize] } else { "=" };
                let rhs = if leaf {
                    ["i + 7", "tick(3)", "i * 10 + j", "2"][rng.below(4) as usize].to_string()
                } else {
                    literal(shape >> steps, depth - steps, &mut 100)
                };
                out[0] += &format!("{v}{nested} {op} {rhs}; ");
                // By hand. The value comes first for `=`, last for `op=`.
                let o = &mut out[1];
                if op == "=" {
                    *o += &format!("let r{k} = {rhs}; ");
                }
                let mut at = vec![v.to_string()];
                for (d, (text, ix)) in path.iter().enumerate() {
                    let part = if ix.is_empty() { text.clone() } else {
                        *o += &format!("let i{k}_{d} = {ix}; ");
                        format!("[i{k}_{d}]")
                    };
                    at.push(part);
                }
                for d in 1..at.len() {
                    let from = if d == 1 { v.to_string() } else { format!("t{k}_{}", d - 1) };
                    *o += &format!("let mut t{k}_{d} = {from}{}; ", at[d]);
                }
                let last = format!("t{k}_{steps}");
                *o += &if op == "=" { format!("{last} = r{k}; ") } else { format!("{last} = {last} {} ({rhs}); ", &op[..1]) };
                for d in (1..at.len()).rev() {
                    let to = if d == 1 { v.to_string() } else { format!("t{k}_{}", d - 1) };
                    *o += &format!("{to}{} = t{k}_{d}; ", at[d]);
                }
            }
        }
    }
    let mut names = Vec::new();
    leaves(shape, depth, "a".into(), &mut names);
    leaves(shape, depth, "b".into(), &mut names);
    let print = format!("print({}, i, j, n); ", names.join(", "));
    let in_function = rng.below(2) == 0;
    out.map(|body| {
        let head = "struct P { x: Any, y: Any } let mut n = 0; fn tick(k: i64) -> i64 { n += 1; k }\n";
        if in_function { format!("{head}fn go() -> i64 {{ {body}{print} 0 }} go();") } else { format!("{head}{body}{print}") }
    })
}

#[test]
fn random_programs_match_the_form_written_out_by_hand() {
    let mut rng = Rng(94);
    for _ in 0..600 {
        let [nested, by_hand] = random_program(&mut rng);
        let want = run(&by_hand);
        assert!(want.is_ok(), "{by_hand}\n{want:?}");
        assert_eq!(run(&nested), want, "{nested}\n{by_hand}");
    }
}
