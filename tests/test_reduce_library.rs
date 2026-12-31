//! The library `reduce`, on the files that ship in `lib/reduce` (journal 0108).

use std::path::{Path, PathBuf};

use cjc_cli::pkg::attest::{agree, outputs_of};
use cjc_cli::pkg::exports::open;
use cjc_cli::pkg::manifest::Trust;
use cjc_runtime::call_stack::with_deep_stack;
use cjc_runtime::fixed_tree::fixed_tree_reduce;

fn library() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("lib/reduce")
}

/// The printed lines, the same in `cjc-eval`, MIR and optimized MIR; or the error.
fn run(program: &str) -> Result<Vec<String>, String> {
    // A tree that never ends is an error then, and does not crash the tests.
    with_deep_stack(|| agree(outputs_of(&library(), "test", &format!("import reduce\n{program}"))?.runs))
}

fn floats(lines: &[String]) -> Vec<u64> {
    lines.iter().flat_map(|l| l.split(' ')).map(|w| w.parse::<f64>().unwrap().to_bits()).collect()
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 11
    }

    /// From 1e-15 to 1e15 in size, with both signs.
    fn value(&mut self) -> f64 {
        let size = 10f64.powi((self.next() % 31) as i32 - 15);
        (self.next() % 2_000_001) as f64 / 1e6 * size - size
    }

    fn list(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.value()).collect()
    }
}

/// tests/refs/exact_mean.py: the bits of the sum, of the mean, and of the values, by `math.fsum`.
#[test]
fn sum_exact_and_mean_exact_have_the_bits_of_math_fsum() {
    let mut program = String::new();
    let mut want = Vec::new();
    for line in include_str!("refs/exact_mean.txt").lines() {
        let bits: Vec<u64> = line.split(' ').map(|b| u64::from_str_radix(b, 16).unwrap()).collect();
        let xs: Vec<f64> = bits[2..].iter().map(|b| f64::from_bits(*b)).collect();
        program += &format!("print(sum_exact({xs:?}), mean_exact({xs:?}));\n");
        want.extend(&bits[..2]);
    }
    assert_eq!(want.len(), 400);
    assert_eq!(floats(&run(&program).unwrap()), want);
}

#[test]
fn sum_exact_does_not_depend_on_the_order_but_sum_tree_does() {
    let mut rng = Rng(3);
    let mut moved = 0;
    for n in [3, 10, 100, 300] {
        let mut xs = rng.list(n);
        let mut program = String::new();
        for _ in 0..20 {
            program += &format!("print(sum_exact({xs:?}), sum_tree({xs:?}));\n");
            for i in (1..n).rev() {
                xs.swap(i, rng.next() as usize % (i + 1));
            }
        }
        let got = floats(&run(&program).unwrap());
        assert!(got.chunks(2).all(|c| c[0] == got[0]), "n = {n}");
        moved += got.chunks(2).filter(|c| c[1] != got[1]).count();
    }
    assert!(moved > 20, "the lists are too easy: {moved}");
}

const SHAPE: &str = "fn shape(a: Any, b: Any) -> Any { return f\"({a} {b})\"; }\nlet xs = [];\n";

#[test]
fn reduce_tree_builds_the_trees_that_lean_printed() {
    let program = format!("{SHAPE}for n in 0..64 {{ xs = array_push(xs, n); print(n + 1, reduce_tree(xs, shape)); }}");
    let lean: Vec<&str> = include_str!("refs/lean_tree_shapes.txt").lines().map(str::trim).collect();
    assert_eq!(lean.len(), 64);
    assert_eq!(run(&program).unwrap(), lean);
}

#[test]
fn reduce_tree_builds_the_trees_of_the_runtime() {
    let sizes = [65, 95, 96, 97, 127, 128, 129, 255, 256, 257, 511, 512, 513, 700];
    let program = format!(
        "{SHAPE}for n in 0..700 {{ xs = array_push(xs, n); if array_contains({sizes:?}, n + 1) {{ print(reduce_tree(xs, shape)); }} }}"
    );
    let want: Vec<String> = sizes
        .iter()
        .map(|n| {
            let leaves: Vec<String> = (0..*n).map(|i: usize| i.to_string()).collect();
            fixed_tree_reduce(&leaves, &|a: &String, b: &String| format!("({a} {b})")).unwrap()
        })
        .collect();
    assert_eq!(run(&program).unwrap(), want);
}

#[test]
fn reduce_tree_with_other_functions_and_one_value() {
    let program = "print(reduce_tree([7], |a: Any, b: Any| 0), reduce_tree([\"x\", \"y\", \"z\"], |a: Any, b: Any| b));\n\
                   print(reduce_tree([3.0, 9.0, 4.0], |a: f64, b: f64| if a > b { a } else { b }));";
    assert_eq!(run(program).unwrap(), ["7 z", "9"]);
    let empty = run("print(reduce_tree([], |a: Any, b: Any| a));").unwrap_err();
    assert!(empty.contains("assertion failed"), "{empty}");
}

/// A row times a column of ones: each product is the value itself.
#[test]
fn sum_tree_has_the_bits_of_a_matmul_entry() {
    let mut rng = Rng(8);
    let mut program = String::new();
    let sizes = [1, 2, 63, 64, 65, 127, 128, 129, 191, 192, 193, 320, 500, 1000];
    for n in sizes {
        let xs = rng.list(n);
        program += &format!(
            "let xs = {xs:?};\nlet row = Tensor.from_vec(xs, [1, {n}]);\n\
             print(sum_tree(xs), matmul(row, Tensor.ones([{n}, 1])).get([0, 0]), sum_exact(xs));\n"
        );
    }
    let got = floats(&run(&program).unwrap());
    let rows: Vec<&[u64]> = got.chunks(3).collect();
    for (n, row) in sizes.iter().zip(&rows) {
        assert_eq!(row[0], row[1], "n = {n}");
    }
    assert!(rows.iter().filter(|r| r[0] != r[2]).count() > 5, "the lists are too easy");
}

#[test]
fn special_values_follow_the_manifest() {
    let program = "let inf = 1e308 * 10.0;\nlet nan = inf - inf;\n\
        print(sum_exact([nan, 1.0]), sum_exact([inf, -inf]), sum_exact([inf, 1.0]), sum_exact([1.0, -inf]));\n\
        print(sum_exact([]), sum_exact([-0.0, -0.0]), 1.0 / sum_exact([-0.0]), mean_exact([]), sum_tree([]));\n\
        print(sum_exact([1e308, 1e308]), mean_exact([1e308, 1e308]), sum_exact([1e308, 1e308, -1e308]) == 1e308);\n\
        print(sum_exact([9223372036854775807, 1]) == 9223372036854775808.0, mean_exact([1, 2]), sum_tree([1, 2]));";
    let want = ["NaN NaN inf -inf", "0 0 inf NaN 0", "inf inf true", "true 1.5 3"];
    assert_eq!(run(program).unwrap(), want);
}

/// A missing value must not be skipped without a word, as the builtin `mean` does.
#[test]
fn values_that_are_no_numbers_are_errors() {
    for f in ["sum_exact", "mean_exact", "sum_tree"] {
        for xs in ["[NA, 1.0]", "[1.0, \"2\"]", "[[1.0]]", "5.0"] {
            assert!(run(&format!("print({f}({xs}));")).is_err(), "{f}({xs})");
        }
    }
}

#[test]
fn the_manifest_claims_what_is_shown() {
    let package = open(&library()).unwrap();
    assert_eq!(package.problems, Vec::<String>::new());
    assert_eq!(package.changed(), Vec::<&str>::new(), "run: cjcl pkg hash --write lib/reduce");
    let claims: Vec<_> = package.manifest.exports.iter().map(|e| (e.name.as_str(), e.trust)).collect();
    let (tested, proven) = (Trust::Tested, Trust::ProvenModel);
    let want = [("sum_exact", proven), ("mean_exact", tested), ("reduce_tree", proven), ("sum_tree", tested)];
    assert_eq!(claims, want);
}

/// The evidence in `certs/` still gives the recorded results. Without Lean, the two functions with a
/// proof are worth Tested; the CI job "Library Evidence" has Lean.
#[test]
fn the_certificates_hold() {
    let exe = env!("CARGO_BIN_EXE_cjcl");
    let args = ["pkg", "verify", "--no-cache", library().to_str().unwrap()].map(str::to_string);
    let out = std::process::Command::new(exe).args(args).output().unwrap();
    let text = String::from_utf8(out.stdout).unwrap();
    let lean = cjc_cli::pkg::tools::lean().is_ok();
    let want = if lean { "4 functions, 0 worth less than declared" } else { "4 functions, 2 worth less than declared" };
    assert!(out.status.success() == lean && text.contains(want), "{text}");
    assert!(!text.contains("FAILED") && !text.contains("OLD"), "{text}");
}
