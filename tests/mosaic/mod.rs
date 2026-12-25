//! DAPP Phase 5 step 2: the memory mosaic's rules (`docs/MEMORY-MOSAIC.md` section 3) as tests.
//!
//! - rule 2, visibility: random programs that share and write arrays, tensors and structs must
//!   print what plain value semantics (a Rust `Vec` per variable) gives;
//! - rule 3, in place only when unique: bytes allocated by n writes grow like n, not n * n, and
//!   a shared value is copied once;
//! - rule 1, free points: a program leaves nothing behind when its executor is dropped;
//! - rule 7, no strong cycles: an insert that would create one is an error, and only that one;
//! - rule 8: eval, MIR and optimized MIR agree on all of it, error text included.
//!
//! Rules 4 to 6 (`@nogc`, escape analysis, allocator layout) are covered by `tests/memory_model`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use proptest::prelude::*;

// ---- Per-thread heap counters (tests run in parallel) ----------------------

thread_local! {
    static BYTES: Cell<u64> = const { Cell::new(0) };
    static LIVE: Cell<i64> = const { Cell::new(0) };
}

struct Counting;

fn count(allocated: usize, freed: usize) {
    let _ = BYTES.try_with(|b| b.set(b.get() + allocated as u64));
    let _ = LIVE.try_with(|l| l.set(l.get() + allocated as i64 - freed as i64));
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        count(l.size(), 0);
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        count(0, l.size());
        System.dealloc(p, l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        count(n, l.size());
        System.realloc(p, l, n)
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

// ---- Executors -------------------------------------------------------------

const EXECUTORS: [&str; 3] = ["eval", "mir", "mir-opt"];

/// Printed lines, or the error message without the executor's own error type.
fn run(exec: &str, src: &str) -> Result<Vec<String>, String> {
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors(), "parse: {:?}\n{src}", diags.diagnostics);
    match exec {
        "eval" => {
            let mut i = cjc_eval::Interpreter::new(42);
            i.exec(&program).map(|_| i.output.clone()).map_err(|e| e.to_string())
        }
        "mir" => cjc_mir_exec::run_program_with_executor(&program, 42)
            .map(|(_, ex)| ex.output)
            .map_err(|e| e.to_string()),
        _ => cjc_mir_exec::run_program_optimized_with_executor(&program, 42)
            .map(|(_, ex)| ex.output)
            .map_err(|e| e.to_string()),
    }
}

/// Bytes allocated by, and still live after, one run.
fn heap(exec: &str, src: &str) -> (u64, i64) {
    let _ = run(exec, src).unwrap(); // fill caches that live for the whole process
    let (b, l) = (BYTES.get(), LIVE.get());
    run(exec, src).unwrap();
    (BYTES.get() - b, LIVE.get() - l)
}

// ---- Rule 2: writes are never visible through another variable ---------------

const N: usize = 4;
const VARS: usize = 3;

#[derive(Clone, Debug)]
enum Op {
    /// `x = y`
    Share(usize, usize),
    /// `x[i] = v`
    Write(usize, usize, i64),
    /// `x[i] = y[j]`
    Copy(usize, usize, usize, usize),
    /// `x = poke(y)`: the callee writes to its parameter
    Call(usize, usize),
    /// `x = array_push(x, v)`, moved into the call (ADR-0048)
    Push(usize, i64),
    /// a closure captures x, x is written, the closure still sees the old value
    Capture(usize, i64),
}

fn op() -> impl Strategy<Value = Op> {
    let (x, i, v) = (0..VARS, 0..N, 10i64..99);
    prop_oneof![
        3 => (x.clone(), x.clone()).prop_map(|(a, b)| Op::Share(a, b)),
        4 => (x.clone(), i.clone(), v.clone()).prop_map(|(a, i, v)| Op::Write(a, i, v)),
        2 => (x.clone(), i.clone(), x.clone(), i).prop_map(|(a, i, b, j)| Op::Copy(a, i, b, j)),
        2 => (x.clone(), x.clone()).prop_map(|(a, b)| Op::Call(a, b)),
        1 => (x.clone(), v.clone()).prop_map(|(a, v)| Op::Push(a, v)),
        1 => (x, v).prop_map(|(a, v)| Op::Capture(a, v)),
    ]
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Array,
    Tensor,
    Struct,
}

const NAMES: [&str; VARS] = ["a", "b", "c"];

/// The program and the lines it must print.
fn program(kind: Kind, in_function: bool, ops: &[Op]) -> (String, Vec<String>) {
    let mut model: Vec<Vec<i64>> = (0..VARS).map(|x| (0..N).map(|i| (x * N + i) as i64).collect()).collect();
    let mut want = Vec::new();
    let mut body = String::new();
    let mut line = |s: String| body.push_str(&format!("    {s}\n"));

    let read = |x: usize, i: usize| match kind {
        Kind::Array => format!("{}[{i}]", NAMES[x]),
        Kind::Tensor => format!("int({}.get([{i}]))", NAMES[x]),
        Kind::Struct => format!("{}.f{i}", NAMES[x]),
    };
    let write = |x: &str, i: usize, v: &str| match kind {
        Kind::Array => format!("{x}[{i}] = {v};"),
        Kind::Tensor => format!("{x} = {x}.set([{i}], {v});"),
        Kind::Struct => format!("{x}.f{i} = {v};"),
    };

    for (x, vals) in model.iter().enumerate() {
        let init = match kind {
            Kind::Array => format!("{vals:?}"),
            Kind::Tensor => format!("Tensor.from_vec({:?}, [{N}])", vals.iter().map(|&v| v as f64).collect::<Vec<_>>()),
            Kind::Struct => {
                let fields: Vec<String> = vals.iter().enumerate().map(|(i, v)| format!("f{i}: {v}")).collect();
                format!("S {{ {} }}", fields.join(", "))
            }
        };
        line(format!("let mut {} = {init};", NAMES[x]));
    }
    for (k, op) in ops.iter().enumerate() {
        match *op {
            Op::Share(x, y) => {
                line(format!("{} = {};", NAMES[x], NAMES[y]));
                model[x] = model[y].clone();
            }
            Op::Write(x, i, v) => {
                line(write(NAMES[x], i, &v.to_string()));
                model[x][i] = v;
            }
            Op::Copy(x, i, y, j) => {
                line(write(NAMES[x], i, &read(y, j)));
                model[x][i] = model[y][j];
            }
            Op::Call(x, y) => {
                line(format!("{} = poke({});", NAMES[x], NAMES[y]));
                let mut v = model[y].clone();
                v[0] = 77;
                model[x] = v;
            }
            Op::Push(x, v) if kind == Kind::Array => {
                line(format!("{0} = array_push({0}, {v});", NAMES[x]));
                model[x].push(v);
            }
            Op::Push(..) => {}
            Op::Capture(x, v) => {
                line(format!("let k{k} = |z: i64| {} + z;", read(x, 0)));
                line(write(NAMES[x], 0, &v.to_string()));
                line(format!("print(k{k}(1));"));
                want.push((model[x][0] + 1).to_string());
                model[x][0] = v;
            }
        }
    }
    for (x, vals) in model.iter().enumerate() {
        for i in 0..N {
            line(format!("print({});", read(x, i)));
            want.push(vals[i].to_string());
        }
        if kind == Kind::Array {
            line(format!("print(len({}));", NAMES[x]));
            want.push(vals.len().to_string());
        }
    }
    let fields: Vec<String> = (0..N).map(|i| format!("f{i}: i64")).collect();
    let head = format!(
        "struct S {{ {} }}\nfn poke(p: Any) -> Any {{\n    let mut q = p;\n    {}\n    q\n}}\n",
        fields.join(", "),
        write("q", 0, "77")
    );
    let src = if in_function {
        format!("{head}fn go() -> i64 {{\n{body}    0\n}}\ngo();\n")
    } else {
        format!("{head}{body}")
    };
    (src, want)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn a_write_is_never_visible_through_another_variable(
        ops in prop::collection::vec(op(), 1..14),
        kind in prop_oneof![Just(Kind::Array), Just(Kind::Tensor), Just(Kind::Struct)],
        in_function in any::<bool>(),
    ) {
        let (src, want) = program(kind, in_function, &ops);
        for exec in EXECUTORS {
            prop_assert_eq!(run(exec, &src), Ok(want.clone()), "[{}]\n{}", exec, src);
        }
    }
}

#[test]
fn a_value_stored_inside_another_is_not_changed_by_a_write() {
    let src = "fn go() -> i64 {
    let mut a = [1, 2];
    let outer = [a, a];
    a[0] = 9;
    print(outer); print(a);
    a[1] = a;
    print(a);
    let m = Map.new();
    m.insert(\"k\", a);
    a[0] = 5;
    print(m.get(\"k\")); print(a);
    0
}
go();
";
    for exec in EXECUTORS {
        let want = ["[[1, 2], [1, 2]]", "[9, 2]", "[9, [9, 2]]", "[9, [9, 2]]", "[5, [9, 2]]"];
        assert_eq!(run(exec, src).unwrap(), want, "[{exec}]");
    }
}

// ---- Rule 3: in place when unique ------------------------------------------

/// Fills an n-element value, then writes every element once. `shared` keeps a second handle.
fn writes(kind: Kind, n: usize, shared: bool) -> String {
    let (init, write) = match kind {
        Kind::Array => ("let mut a = []; while i < N { a = array_push(a, 0.5); i = i + 1; }", "a[i] = a[i] + 1.0;"),
        Kind::Tensor => ("let mut a = Tensor.ones([N]);", "a = a.set([i], a.get([i]) + 1.0);"),
        Kind::Struct => unreachable!(),
    };
    // `b` is read at the end, or the optimizer would rightly drop it.
    let (keep, use_it) = if shared { ("let b = a;", if kind == Kind::Array { "print(b[0]);" } else { "print(b.get([0]));" }) } else { ("", "") };
    format!("fn go() -> i64 {{\n    let mut i = 0;\n    {init}\n    {keep}\n    i = 0;\n    while i < N {{ {write} i = i + 1; }}\n    {use_it}\n    0\n}}\ngo();\n")
        .replace('N', &n.to_string())
}

#[test]
fn n_writes_allocate_order_n_bytes() {
    for kind in [Kind::Array, Kind::Tensor] {
        for exec in EXECUTORS {
            let (small, _) = heap(exec, &writes(kind, 500, false));
            let (large, _) = heap(exec, &writes(kind, 2000, false));
            // 4x the writes: 4x the bytes when in place, 16x when each write copies.
            assert!(large < 6 * small, "{kind:?} [{exec}]: {small} bytes at 500, {large} at 2000");
        }
    }
}

#[test]
fn a_shared_value_is_copied_once() {
    let n = 2000;
    for (kind, element) in [(Kind::Array, std::mem::size_of::<cjc_runtime::Value>()), (Kind::Tensor, 8)] {
        for exec in EXECUTORS {
            let (alone, _) = heap(exec, &writes(kind, n, false));
            let (shared, _) = heap(exec, &writes(kind, n, true));
            let copy = (n * element) as u64;
            let extra = shared.saturating_sub(alone);
            assert!(
                extra >= copy && extra < 2 * copy,
                "{kind:?} [{exec}]: sharing cost {extra} bytes; one copy is {copy}"
            );
        }
    }
}

#[test]
fn set_reads_the_tensor_after_its_arguments() {
    // Method arguments run before the receiver is read, so an argument may assign the variable.
    let src = "fn go() -> i64 {
    let mut t = Tensor.ones([2]);
    let old = t;
    t = t.set([0], { t = t.set([1], 5.0); 7.0 });
    print(t); print(old);
    let mut u = Tensor.ones([2]);
    u = u.set([0], { u = Tensor.from_vec([3.0], [1]); 7.0 });
    print(u);
    0
}
go();
";
    for exec in EXECUTORS {
        let want = ["Tensor(shape=[2], data=[7.0, 5.0])", "Tensor(shape=[2], data=[1.0, 1.0])", "Tensor(shape=[1], data=[7.0])"];
        assert_eq!(run(exec, src).unwrap(), want, "[{exec}]");
    }
}

#[test]
fn dot_reads_its_inputs_in_place() {
    use cjc_runtime::{builtins::dispatch_builtin, Tensor, Value};
    let n = 10_000;
    let data = |k: usize| (0..n).map(|i| ((i * k) % 97) as f64 - 48.0).collect::<Vec<_>>();
    let args = [7, 13].map(|k| Value::Tensor(Tensor::from_vec(data(k), &[n]).unwrap()));
    let before = BYTES.get();
    let got = dispatch_builtin("dot", &args).unwrap();
    assert!(BYTES.get() - before < 1000, "{} bytes", BYTES.get() - before);
    let want: f64 = data(7).iter().zip(data(13)).map(|(a, b)| a * b).sum(); // integers: exact
    assert!(matches!(got, Some(Value::Float(x)) if x == want), "{got:?} != {want}");

    // A strided view (every row of a transpose) still goes through its own strides.
    let m = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap().transpose();
    m.with_slice(|s| assert_eq!(s, [1.0, 3.0, 2.0, 4.0]));
}

#[test]
fn a_failed_write_leaves_the_variable_as_it_was() {
    for (write, message) in [
        ("a[7] = 1;", "index 7 out of bounds for array of length 2"),
        ("a[\"x\"] = 1;", "index must be Int"),
        ("t[0] = 1.0;", "cannot index-assign on Tensor"),
        ("t = t.set([5], 1.0);", ""),
        ("t = t.set([0], \"x\");", "set value must be a number"),
        ("t = t.set([0]);", "set requires 2 arguments: indices and value"),
        ("a = a.set([0], 1);", ""),
        ("a.f = 1;", "cannot assign field on Array"),
        ("nope[0] = 1;", "undefined variable `nope`"),
    ] {
        let src = format!("let mut a = [1, 2];\nlet mut t = Tensor.ones([2]);\n{write}\n");
        let errors: Vec<String> = EXECUTORS.iter().map(|e| run(e, &src).expect_err(write)).collect();
        assert!(errors.iter().all(|e| e == &errors[0]), "{write}: {errors:?}");
        assert!(errors[0].contains(message), "{write}: {}", errors[0]);

        let (program, _) = cjc_parser::parse_source(&src);
        let mut interp = cjc_eval::Interpreter::new(42);
        assert!(interp.exec(&program).is_err());
        let shown: Vec<String> = interp.list_bindings().into_iter().map(|(n, _, v)| format!("{n}={v}")).collect();
        assert!(shown.contains(&"a=[1, 2]".to_string()), "{write}: {shown:?}");
        assert!(shown.iter().any(|s| s.starts_with("t=") && s.contains("1.0, 1.0")), "{write}: {shown:?}");
    }
}

// ---- Rules 1 and 7: free points and cycles -----------------------------------

#[test]
fn a_finished_program_leaves_nothing_on_the_heap() {
    let src = "struct P { v: Any }
fn go(n: i64) -> i64 {
    let mut i = 0;
    while i < n {
        let m = Map.new();
        let inner = Map.new();
        inner.insert(\"t\", Tensor.zeros([100]));
        m.insert(\"a\", [inner, inner]);
        m.insert(\"p\", P { v: inner });
        let mut p = P { v: m };
        p.v = [m, 1];
        i = i + 1;
    }
    i
}
go(50);
";
    for exec in EXECUTORS {
        let (_, left) = heap(exec, src);
        assert!(left.abs() < 1000, "[{exec}]: {left} bytes left (one tensor is 800, 50 were made)");
    }
}

const CYCLE: &str = "would create a cycle";

#[test]
fn an_insert_that_closes_a_cycle_is_an_error() {
    for body in [
        "m.insert(\"self\", m);",
        "m.insert(m, 1);",
        "m.insert(\"a\", [1, [2, m]]);",
        "m.insert(\"t\", (1, m));",
        "m.insert(\"p\", P { v: m });",
        "m.insert(\"o\", Some(m));",
        "let o = Map.new(); o.insert(\"m\", m); m.insert(\"o\", o);",
        "let o = Map.new(); let q = Map.new(); o.insert(\"m\", [m]); q.insert(\"o\", o); m.insert(\"q\", q);",
        "let f = |x: i64| m.len() + x; m.insert(\"f\", f);",
        "let s = Set.new(); s.add([s]);",
    ] {
        let src = format!("struct P {{ v: Any }}\nfn go() -> i64 {{\n    let m = Map.new();\n    {body}\n    0\n}}\ngo();\n");
        for exec in EXECUTORS {
            let got = run(exec, &src);
            assert!(matches!(&got, Err(e) if e.contains(CYCLE)), "[{exec}] {body}: {got:?}");
        }
    }
}

#[test]
fn sharing_without_a_cycle_is_allowed() {
    // `d` holds 2^40 paths to `leaf`: the check must visit each map once, not each path.
    let src = "fn go() -> i64 {
    let leaf = Map.new();
    leaf.insert(\"x\", 1);
    let mut d = leaf;
    let mut i = 0;
    while i < 40 {
        let up = Map.new();
        up.insert(\"l\", [d, d]);
        up.insert(\"r\", d);
        d = up;
        i = i + 1;
    }
    leaf.insert(\"y\", 2);
    let a = Map.new();
    let b = Map.new();
    a.insert(\"b\", b);
    a.remove(\"b\");
    b.insert(\"a\", a);
    a.insert(\"copy\", map_set(a, \"k\", 1));
    print(leaf.len()); print(b.len()); print(a.len());
    0
}
go();
";
    for exec in EXECUTORS {
        assert_eq!(run(exec, src).unwrap(), ["2", "1", "1"], "[{exec}]");
    }
}
