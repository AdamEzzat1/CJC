//! The library `blas`, on the files that ship in `lib/blas` (docs/program/BLAS-DESIGN.md, step B2).
//!
//! `tests/refs/blas.py` computed the results with plain Python floats, and compared their errors with
//! the proved bounds in exact fractions. So equal bits mean here: within the bound.

use std::path::{Path, PathBuf};

use cjc_cli::pkg::attest::{agree, outputs_of};
use cjc_cli::pkg::exports::open;
use cjc_cli::pkg::manifest::Trust;
use cjc_runtime::call_stack::with_deep_stack;

const TABLE: &str = include_str!("refs/blas.txt");

fn library() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("lib/blas")
}

/// The printed lines, the same in `cjc-eval`, MIR and optimized MIR; or the error.
fn run(program: &str) -> Result<Vec<String>, String> {
    with_deep_stack(|| agree(outputs_of(&library(), "test", &format!("import blas\n{program}"))?.runs))
}

fn floats(lines: &[String]) -> Vec<u64> {
    lines.iter().flat_map(|l| l.split(' ')).map(|w| w.parse::<f64>().unwrap().to_bits()).collect()
}

fn row(text: &str) -> Vec<f64> {
    text.split_whitespace().map(|w| f64::from_bits(u64::from_str_radix(w, 16).unwrap())).collect()
}

fn bits(l: &[f64]) -> Vec<u64> {
    l.iter().map(|x| x.to_bits()).collect()
}

fn tensor(l: &[f64], shape: &[usize]) -> String {
    format!("Tensor.from_vec({l:?}, {shape:?})")
}

/// The lines of one kind, split at the bars.
fn lines(kind: &str) -> Vec<Vec<&'static str>> {
    TABLE.lines().filter(|l| l.starts_with(kind)).map(|l| l.split('|').collect()).collect()
}

/// (x, y, vdot, entry)
fn products() -> Vec<(Vec<f64>, Vec<f64>, f64, f64)> {
    let read = |l: Vec<&str>| {
        let results = row(l[3]);
        (row(l[1]), row(l[2]), results[0], results[1])
    };
    let all: Vec<_> = lines("dot ").into_iter().map(read).collect();
    assert_eq!(all.len(), 51);
    all
}

#[test]
fn vdot_gemv_and_gemm_have_the_bits_of_the_reference() {
    let (mut program, mut want) = (String::new(), Vec::new());
    for (x, y, vdot, entry) in products() {
        let k = x.len();
        program += &format!(
            "print(vdot({0}, {1}), gemm({2}, {3}).get([0, 0]), gemv({2}, {1}).get([0]));\n",
            tensor(&x, &[k]), tensor(&y, &[k]), tensor(&x, &[1, k]), tensor(&y, &[k, 1])
        );
        want.extend(bits(&[vdot, entry, entry]));
    }
    assert_eq!(floats(&run(&program).unwrap()), want);
}

/// Different rows and columns: a mixed-up index or a transposed result shows here.
#[test]
fn every_entry_belongs_to_its_row_and_column() {
    let all = products();
    for k in [3, 65, 320] {
        let same: Vec<_> = all.iter().filter(|p| p.0.len() == k).collect();
        assert_eq!(same.len(), 3);
        let a: Vec<f64> = same.iter().flat_map(|p| p.0.clone()).collect();
        let b: Vec<f64> = (0..k).flat_map(|i| same.iter().map(move |p| p.1[i])).collect();
        let (a, b) = (tensor(&a, &[3, k]), tensor(&b, &[k, 3]));
        let mut program = format!("let a = {a};\nlet c = gemm(a, {b});\nprint(c.shape());\n");
        for (i, p) in same.iter().enumerate() {
            let y = tensor(&p.1, &[k]);
            program += &format!("let v = gemv(a, {y});\nprint(v.shape());\n");
            program += &format!("for j in 0..3 {{ print(v.get([j]), c.get([j, {i}])); }}\nprint(c.get([{i}, {i}]));\n");
        }
        let got = run(&program).unwrap();
        assert_eq!(got[0], "[3, 3]");
        for (i, part) in got[1..].chunks(5).enumerate() {
            assert_eq!(part[0], "[3]");
            assert!(floats(&part[1..4]).chunks(2).all(|c| c[0] == c[1]), "k = {k}, column {i}");
            assert_eq!(floats(&part[4..]), bits(&[same[i].3]), "k = {k}, entry {i} {i}");
        }
    }
}

#[test]
fn axpy_has_the_bits_of_the_reference() {
    let all = lines("axpy");
    assert_eq!(all.len(), 12);
    for l in all {
        let (x, y) = (row(l[2]), row(l[3]));
        let (x, y) = (tensor(&x, &[x.len()]), tensor(&y, &[y.len()]));
        let got = run(&format!("for v in axpy({:?}, {x}, {y}) {{ print(v); }}", row(l[1])[0])).unwrap();
        assert_eq!(floats(&got), bits(&row(l[4])));
    }
    let matrix = "print(axpy(2.0, Tensor.from_vec([1.0, 2.0], [1, 2]), Tensor.from_vec([0.5, 0.5], [1, 2])));";
    assert_eq!(run(matrix).unwrap(), ["Tensor(shape=[1, 2], data=[2.5, 4.5])"]);
}

#[test]
fn spmv_has_the_bits_of_the_reference() {
    let all = lines("csr ");
    assert_eq!(all.len(), 3);
    for l in all {
        let (values, x) = (row(l[1]), row(l[4]));
        let whole = |text: &str| format!("[{}]", text.split_whitespace().collect::<Vec<_>>().join(", "));
        let (v, x) = (tensor(&values, &[values.len()]), tensor(&x, &[x.len()]));
        let a = format!("Csr {{ values: {v}, columns: {}, starts: {}, cols: 90 }}", whole(l[2]), whole(l[3]));
        for a in [a.clone(), format!("compact({a})")] {
            let got = run(&format!("let y = spmv({a}, {x});\nfor v in y {{ print(v); }}")).unwrap();
            assert_eq!(floats(&got), bits(&row(l[5])), "{}", l[0]);
        }
    }
}

/// The definition: a row of `spmv` is `gemv` with the stored entries and their part of `x`.
#[test]
fn a_row_of_spmv_is_gemv_of_its_stored_entries() {
    let program = "
        let x = Tensor.randn([40]);
        let values = Tensor.randn([1830]);
        let columns = [];
        let starts = [0];
        for i in 0..61 {
            for j in 0..i { columns = array_push(columns, (j * 7 + i * 3) % 40); }
            starts = array_push(starts, len(columns));
        }
        let y = spmv(Csr { values: values, columns: columns, starts: starts, cols: 40 }, x);
        print(y.shape());
        for i in 0..61 {
            let v = [];
            let picked = [];
            for e in starts[i]..starts[i + 1] {
                v = array_push(v, values.get([e]));
                picked = array_push(picked, x.get([columns[e]]));
            }
            print(y.get([i]), gemv(Tensor.from_vec(v, [1, i]), Tensor.from_vec(picked, [i])).get([0]));
        }";
    let got = run(program).unwrap();
    assert!(got[0] == "[61]" && got.len() == 62);
    assert!(floats(&got[1..]).chunks(2).all(|c| c[0] == c[1]));
    assert_eq!(floats(&got[1..2]), [0, 0], "the first row is empty");
}

/// Both executors read a field where the record is, without a copy of the record. What a program sees
/// stays the same: each read gives an own value, the innermost variable counts, and a wrong name is an error.
#[test]
fn a_field_read_gives_an_own_value() {
    let program = "
        struct Inner { list: Any, n: i64 }
        struct Outer { inner: Inner, name: str }
        fn change(o: Outer) -> i64 {
            o.inner.n = o.inner.n + 1;
            let list = array_push(o.inner.list, 4);
            return o.inner.n * 100 + len(list) * 10 + len(o.inner.list);
        }
        let o = Outer { inner: Inner { list: [1, 2, 3], n: 5 }, name: \"outer\" };
        let before = o.inner;
        print(change(o), o.inner.n, len(o.inner.list));
        o.inner.n = 9;
        print(before.n, o.inner.n, o.name);
        if true { let o = Inner { list: [7], n: 1 }; print(o.n, o.list); }
        print([o.inner.list, before.list], o.inner.list[2]);
        let f = |k: i64| o.inner.n + k;
        o.inner.n = 20;
        print(f(1), o.inner.n);";
    let wrong = ["o.nothing", "o.inner.nothing", "o.inner.nothing.n", "o.name.n", "missing.n", "o.inner.list.n"];
    let head = "struct Inner { list: Any, n: i64 }\nstruct Outer { inner: Inner, name: str }\nlet o = Outer { inner: Inner { list: [1], n: 5 }, name: \"x\" };\n";
    let in_both = |text: &str| {
        let (program, diags) = cjc_parser::parse_source(text);
        assert!(!diags.has_errors(), "{text}");
        let mut eval = cjc_eval::Interpreter::new(1);
        let a = eval.exec(&program).map(|_| eval.output.clone()).map_err(|e| e.to_string());
        let b = cjc_mir_exec::run_program_with_executor(&program, 1).map(|(_, e)| e.output).map_err(|e| e.to_string());
        (a, b)
    };
    let (a, b) = in_both(program);
    assert_eq!(a.as_ref().unwrap(), &["643 5 3", "5 9 outer", "1 [7]", "[[1, 2, 3], [1, 2, 3]] 3", "10 20"]);
    assert_eq!(a, b);
    for e in wrong {
        let (a, b) = in_both(&format!("{head}print({e});"));
        assert!(a.is_err() && b.is_err(), "{e}: {a:?} {b:?}");
    }
}

#[test]
fn a_damaged_sparse_matrix_is_an_error() {
    let x = "Tensor.from_vec([1.0, 1.0, 1.0], [3])";
    let call = |values: &str, columns: &str, starts: &str, cols: &str, x: &str| {
        run(&format!("print(spmv(Csr {{ values: {values}, columns: {columns}, starts: {starts}, cols: {cols} }}, {x}));"))
    };
    let v = "Tensor.from_vec([1.0, 2.0, 3.0], [3])";
    assert_eq!(call(v, "[0, 2, 1]", "[0, 2, 3]", "3", x).unwrap(), ["Tensor(shape=[2], data=[3.0, 3.0])"]);
    assert_eq!(call(v, "[1, 1, 1]", "[0, 3]", "3", x).unwrap(), ["Tensor(shape=[1], data=[6.0])"]);
    let none = "Tensor.from_vec([], [0])";
    assert_eq!(call(none, "[]", "[0, 0]", "3", x).unwrap(), ["Tensor(shape=[1], data=[0.0])"]);
    for (values, columns, starts, cols, x, want) in [
        (v, "[0, 3, 1]", "[0, 2, 3]", "3", x, "column 3 is outside a vector of length 3"),
        (v, "[0, -1, 1]", "[0, 2, 3]", "3", x, "columns must be whole numbers from 0"),
        (v, "[0, 1.0, 1]", "[0, 2, 3]", "3", x, "columns must be whole numbers from 0"),
        (v, "3", "[0, 2, 3]", "3", x, "columns must be an array or the result of pack_positions"),
        (v, "[0, 1]", "[0, 2]", "3", x, "3 values but 2 columns"),
        (v, "[0, 2, 1, 0]", "[0, 2, 3]", "3", x, "3 values but 4 columns"),
        (v, "[0, 2, 1]", "[]", "3", x, "must begin with 0 and end with 3"),
        (v, "[0, 2, 1]", "[1, 3]", "3", x, "must begin with 0 and end with 3"),
        (v, "[0, 2, 1]", "[0, 2]", "3", x, "must begin with 0 and end with 3"),
        (v, "[0, 2, 1]", "[0, 4]", "3", x, "must begin with 0 and end with 3"),
        (v, "[0, 2, 1]", "[0, 9, 3]", "3", x, "row 1 ends before it starts"),
        (v, "[0, 2, 1]", "[0, 2, 1, 3]", "3", x, "row 1 ends before it starts"),
        (v, "[0, 2, 1]", "[0, -2, 3]", "3", x, "row starts must be whole numbers from 0"),
        (v, "[0, 2, 1]", "[0, 2, 3]", "4", x, "assertion failed"),
        (v, "[0, 2, 1]", "[0, 2, 3]", "3", "Tensor.from_vec([1.0, 1.0, 1.0, 1.0], [4])", "assertion failed"),
        (v, "[0, 2, 1]", "[0, 2, 3]", "3", "Tensor.from_vec([1.0, 1.0, 1.0], [3, 1])", "x must be a tensor with one dimension"),
        ("Tensor.from_vec([1.0, 2.0, 3.0], [1, 3])", "[0, 2, 1]", "[0, 2, 3]", "3", x, "values must be a tensor"),
    ] {
        let result = call(values, columns, starts, cols, x);
        assert!(result.as_ref().is_err_and(|e| e.contains(want)), "{columns} {starts}: {result:?}");
    }
    // Packed positions, as `compact` makes them: the same rules.
    for (columns, starts, want) in [
        ("[0, 3, 1]", "[0, 2, 3]", "column 3 is outside a vector of length 3"),
        ("[0, 4294967295, 1]", "[0, 2, 3]", "column 4294967295 is outside"),
        ("[0, 4294967296, 1]", "[0, 2, 3]", "every position must be a whole number from 0 to 4294967295"),
        ("[0, -1, 1]", "[0, 2, 3]", "every position must be a whole number from 0"),
        ("[0, 1.0, 1]", "[0, 2, 3]", "every position must be a whole number from 0"),
        ("3", "[0, 2, 3]", "pack_positions requires an array"),
        ("[0, 2, 1]", "[0, 4, 3]", "row 1 ends before it starts"),
        ("[0, 2, 1]", "[0, 1, 2]", "must begin with 0 and end with 3"),
        ("[0, 2, 1]", "[]", "must begin with 0 and end with 3"),
        ("[0, 2]", "[0, 2]", "3 values but 2 columns"),
    ] {
        let result = call(v, &format!("pack_positions({columns})"), &format!("pack_positions({starts})"), "3", x);
        assert!(result.as_ref().is_err_and(|e| e.contains(want)), "{columns} {starts}: {result:?}");
    }
    // Bytes that did not come from `pack_positions`, and positions in tensors.
    let odd = "Tensor.from_vec([0.0, 2.0, 1.0], [3])";
    assert!(call(v, odd, "[0, 2, 3]", "3", x).unwrap_err().contains("an array or the result of pack_positions"));
    assert!(call(v, "[0, 2, 1]", odd, "3", x).unwrap_err().contains("row starts must be whole numbers from 0"));
    let twice = format!("compact(compact(Csr {{ values: {v}, columns: [0, 2, 1], starts: [0, 2, 3], cols: 3 }}))");
    assert!(run(&format!("{twice};")).unwrap_err().contains("pack_positions requires an array"));
    assert!(run("print(csr_matvec(1, 2));").unwrap_err().contains("requires 4 arguments"));
}

#[test]
fn roundings_counts_what_one_product_meets() {
    let want: Vec<(&str, &str)> =
        TABLE.lines().filter_map(|l| l.strip_prefix("roundings ")?.split_once(' ')).collect();
    assert!(want.len() > 300);
    let program: String = want.iter().map(|(k, _)| format!("print(roundings({k}));\n")).collect();
    let got = run(&program).unwrap();
    for ((k, m), got) in want.iter().zip(&got) {
        assert_eq!(got, m, "k = {k}");
    }
    // The number in the theorem is the same one: Lean printed it from its own definition.
    let lean: Vec<&str> =
        include_str!("refs/lean_blas.txt").lines().filter(|l| l.starts_with("roundings ")).collect();
    assert_eq!(lean.len(), 407);
    for line in lean {
        assert!(TABLE.lines().any(|l| l == line), "{line}");
    }
}

#[test]
fn nothing_is_stretched_to_fit() {
    let (v1, v2, v3) = (tensor(&[1.0], &[1]), tensor(&[1.0, 2.0], &[2]), tensor(&[1.0, 2.0, 3.0], &[3]));
    let (m12, m21, m22) =
        (tensor(&[1.0, 2.0], &[1, 2]), tensor(&[1.0, 2.0], &[2, 1]), tensor(&[1.0, 2.0, 3.0, 4.0], &[2, 2]));
    for call in [
        format!("vdot({v2}, {v1})"),
        format!("vdot({m22}, {m22})"),
        "vdot([1.0], [1.0])".into(),
        format!("axpy(2.0, {v2}, {v1})"),
        format!("axpy(2.0, {v1}, {v2})"),
        format!("axpy(2.0, {m12}, {v2})"),
        format!("axpy(2.0, {m12}, {m21})"),
        format!("axpy(2, {v2}, {v2})"),
        format!("gemv({m22}, {v3})"),
        format!("gemv({m22}, {m21})"),
        format!("gemv({v2}, {v2})"),
        format!("gemm({m12}, {m12})"),
        format!("gemm({v2}, {m21})"),
        "roundings(-1)".into(),
    ] {
        let result = run(&format!("print({call});"));
        assert!(result.is_err(), "{call}: {result:?}");
    }
}

/// What the scopes in `cjc.toml` say about very large and very small products.
#[test]
fn overflow_and_underflow_are_as_described() {
    let program = "
        let big = Tensor.from_vec([1e308, 1e308, -1e308, -1e308], [1, 4]);
        let one = Tensor.from_vec([1.0, 1.0, 1.0, 1.0], [4]);
        print(gemv(big, one).get([0]), vdot(big.reshape([4]), one));
        let small = Tensor.from_vec([1e-200], [1]);
        print(vdot(small, small), gemv(small.reshape([1, 1]), small).get([0]));";
    let got = floats(&run(program).unwrap());
    let nan_or_inf = f64::from_bits(got[0]);
    assert!(!nan_or_inf.is_finite() && got[1..] == bits(&[0.0, 0.0, 0.0]), "{got:x?}");
}

#[test]
fn the_manifest_claims_what_is_shown() {
    let package = open(&library()).unwrap();
    assert_eq!(package.problems, Vec::<String>::new());
    assert_eq!(package.changed(), Vec::<&str>::new(), "run: cjcl pkg hash --write lib/blas");
    let claims: Vec<_> = package.manifest.exports.iter().map(|e| (e.name.as_str(), e.trust)).collect();
    let bounded = Trust::Bounded;
    let want = [("vdot", bounded), ("axpy", bounded), ("gemv", bounded), ("gemm", bounded), ("compact", Trust::Tested), ("spmv", bounded), ("roundings", Trust::Tested)];
    assert_eq!(claims, want);
}

/// Without Lean, the four functions with a bound are worth Tested; the CI job "Library Evidence" has Lean.
#[test]
fn the_certificates_hold() {
    let exe = env!("CARGO_BIN_EXE_cjcl");
    let args = ["pkg", "verify", "--no-cache", library().to_str().unwrap()].map(str::to_string);
    let out = std::process::Command::new(exe).args(args).output().unwrap();
    let text = String::from_utf8(out.stdout).unwrap();
    let lean = cjc_cli::pkg::tools::lean().is_ok();
    let want = if lean { "7 functions, 0 worth less than declared" } else { "7 functions, 5 worth less than declared" };
    assert!(out.status.success() == lean && text.contains(want), "{text}");
    assert!(!text.contains("FAILED") && !text.contains("OLD"), "{text}");
}
