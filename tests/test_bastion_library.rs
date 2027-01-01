//! Integration tests for the Bastion library, on the files that ship in `lib/bastion`.
//!
//! `mir_output` imports the library the way a program does. `cohens_d`, `diff`, `ewma` and `acf`
//! were in Bastion until 2026-12 and are builtins; their tests stay and check the builtins.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

const MODULES: [&str; 8] =
    ["descriptive", "dist", "infer", "resampling", "robust", "rolling", "transform", "tsa"];

fn library() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("lib/bastion")
}

fn source(module: &str) -> String {
    std::fs::read_to_string(library().join(format!("{module}.cjcl"))).unwrap()
}

/// Runs `src` with the shipped library next to it.
fn run_with_library(src: &str) -> Result<Vec<String>, String> {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join("bastion")).unwrap();
    for file in std::fs::read_dir(library()).unwrap() {
        let file = file.unwrap();
        if file.path().is_dir() {
            continue; // `certs`, which is no part of the library
        }
        std::fs::copy(file.path(), dir.path().join("bastion").join(file.file_name())).unwrap();
    }
    let entry = dir.path().join("main.cjcl");
    std::fs::write(&entry, src).unwrap();
    cjc_mir_exec::run_program_with_modules_executor(&entry, 42)
        .map(|(_, exec)| exec.output)
        .map_err(|e| e.to_string())
}

fn mir_output(src: &str) -> Vec<String> {
    run_with_library(src).unwrap_or_else(|e| panic!("{e}\n{src}"))
}

fn assert_close(actual: &str, expected: f64, tol: f64) {
    let v: f64 = actual.parse().unwrap_or_else(|_| panic!("Cannot parse '{actual}' as f64"));
    assert!(
        (v - expected).abs() < tol,
        "Expected ~{expected}, got {v} (tol={tol})"
    );
}

// ═══════════════════════════════════════════════════════════════
// descriptive.cjcl tests
// ═══════════════════════════════════════════════════════════════

#[test]
fn bastion_lib_cummean() {
    let out = mir_output(r#"
import bastion.descriptive
let data = [2.0, 4.0, 6.0, 8.0];
let cm = cummean(data);
print(cm[0]);
print(cm[1]);
print(cm[2]);
print(cm[3]);
"#);
    assert_close(&out[0], 2.0, 1e-10);
    assert_close(&out[1], 3.0, 1e-10);
    assert_close(&out[2], 4.0, 1e-10);
    assert_close(&out[3], 5.0, 1e-10);
}

#[test]
fn bastion_lib_diff() {
    let out = mir_output(r#"
let data = [1.0, 3.0, 6.0, 10.0, 15.0];
let d = diff(data, 1);
print(d[0]);
print(d[1]);
print(d[2]);
print(d[3]);
"#);
    assert_close(&out[0], 2.0, 1e-10);
    assert_close(&out[1], 3.0, 1e-10);
    assert_close(&out[2], 4.0, 1e-10);
    assert_close(&out[3], 5.0, 1e-10);
}

#[test]
fn bastion_lib_pct_change() {
    let out = mir_output(r#"
import bastion.descriptive
let data = [100.0, 110.0, 99.0];
let pc = pct_change(data, 1);
print(pc[0]);
print(pc[1]);
"#);
    assert_close(&out[0], 0.1, 1e-10);   // 110/100 - 1 = 0.1
    assert_close(&out[1], -0.1, 1e-10);  // 99/110 - 1 = -0.1
}

// ═══════════════════════════════════════════════════════════════
// rolling.cjcl tests
// ═══════════════════════════════════════════════════════════════

#[test]
fn bastion_lib_ewma() {
    let out = mir_output(r#"
let data = [1.0, 2.0, 3.0, 4.0, 5.0];
let e = ewma(data, 0.5);
print(e[0]);
print(e[1]);
print(e[2]);
"#);
    assert_close(&out[0], 1.0, 1e-10);    // first = 1.0
    assert_close(&out[1], 1.5, 1e-10);    // 0.5*2 + 0.5*1 = 1.5
    assert_close(&out[2], 2.25, 1e-10);   // 0.5*3 + 0.5*1.5 = 2.25
}

#[test]
fn bastion_lib_rolling_var() {
    let out = mir_output(r#"
import bastion.rolling
let data = [1.0, 2.0, 3.0, 4.0, 5.0];
let rv = rolling_var(data, 3);
print(rv[0]);
print(rv[1]);
print(rv[2]);
"#);
    // Window [1,2,3]: mean=2, var = (1+4+9)/3 - 4 = 14/3 - 4 = 2/3
    assert_close(&out[0], 2.0/3.0, 1e-10);
    // Window [2,3,4]: mean=3, var = (4+9+16)/3 - 9 = 29/3 - 9 = 2/3
    assert_close(&out[1], 2.0/3.0, 1e-10);
}

// ═══════════════════════════════════════════════════════════════
// robust.cjcl tests
// ═══════════════════════════════════════════════════════════════

#[test]
fn bastion_lib_mad_std() {
    let out = mir_output(r#"
import bastion.robust
let data = [1.0, 2.0, 3.0, 4.0, 5.0];
print(mad_std(data));
"#);
    // median=3, deviations=[2,1,0,1,2], median_dev=1, MAD=1
    // mad_std = 1.4826
    assert_close(&out[0], 1.4826, 1e-3);
}

#[test]
fn bastion_lib_huber_location() {
    let out = mir_output(r#"
import bastion.robust
let data = [1.0, 2.0, 3.0, 4.0, 100.0];
let h = huber_location(data, 1.5, 1e-6);
print(h);
"#);
    // With outlier 100, Huber should give robust location near 2.5-3.5
    let v: f64 = out[0].parse().unwrap();
    assert!(v > 1.5 && v < 5.0, "Huber location should be robust: got {v}");
}

#[test]
fn bastion_lib_biweight_midvariance() {
    let out = mir_output(r#"
import bastion.robust
let data = [1.0, 2.0, 3.0, 4.0, 5.0];
let bv = biweight_midvariance(data);
print(bv);
"#);
    let v: f64 = out[0].parse().unwrap();
    assert!(v > 0.0, "Biweight midvariance should be positive: got {v}");
    assert!(v < 10.0, "Biweight midvariance for small data should be bounded: got {v}");
}

// ═══════════════════════════════════════════════════════════════
// resampling.cjcl tests
// ═══════════════════════════════════════════════════════════════

#[test]
fn bastion_lib_bootstrap_mean() {
    let out = mir_output(r#"
import bastion.resampling
let data = [1.0, 2.0, 3.0, 4.0, 5.0];
let bm = bootstrap_mean(data, 100, 42);
print(bm);
"#);
    // Bootstrap mean should be near population mean (3.0) with some noise
    assert_close(&out[0], 3.0, 0.5);
}

#[test]
fn bastion_lib_jackknife_mean() {
    let out = mir_output(r#"
import bastion.resampling
let data = [1.0, 2.0, 3.0, 4.0, 5.0];
let jk = jackknife_mean(data);
print(jk[0]);
print(jk[1]);
"#);
    assert_close(&out[0], 3.0, 1e-10);  // Jackknife mean should equal sample mean
    assert_close(&out[1], 0.0, 1e-10);  // Bias should be 0 for linear statistic
}

// ═══════════════════════════════════════════════════════════════
// tsa.cjcl tests
// ═══════════════════════════════════════════════════════════════

#[test]
fn bastion_lib_acf() {
    let out = mir_output(r#"
let data = [1.0, 2.0, 3.0, 4.0, 5.0, 4.0, 3.0, 2.0, 1.0, 2.0];
let r = acf(data, 3);
print(r[0]);
"#);
    assert_close(&out[0], 1.0, 1e-10); // ACF at lag 0 is always 1.0
}

#[test]
fn bastion_lib_durbin_watson() {
    let out = mir_output(r#"
import bastion.tsa
let residuals = [0.5, -0.3, 0.2, -0.1, 0.4, -0.5, 0.1];
let dw = durbin_watson(residuals);
print(dw);
"#);
    // DW should be between 0 and 4, near 2 for no autocorrelation
    let v: f64 = out[0].parse().unwrap();
    assert!(v > 0.0 && v < 4.0, "Durbin-Watson should be in [0,4]: got {v}");
}

// ═══════════════════════════════════════════════════════════════
// infer.cjcl tests
// ═══════════════════════════════════════════════════════════════

#[test]
fn bastion_lib_cohens_d() {
    let out = mir_output(r#"
let xs = [1.0, 2.0, 3.0, 4.0, 5.0];
let ys = [3.0, 4.0, 5.0, 6.0, 7.0];
let d = cohens_d(xs, ys);
print(d);
"#);
    // Both have same variance, means differ by 2.0, sd ~ 1.58
    // d = -2.0 / 1.58 ~ -1.26
    assert_close(&out[0], -2.0 / (10.0_f64 / 4.0).sqrt(), 0.01);
}

#[test]
fn bastion_lib_odds_ratio() {
    let out = mir_output(r#"
import bastion.infer
let result = odds_ratio(20.0, 10.0, 5.0, 15.0);
print(result[0]);
"#);
    // OR = (20*15)/(10*5) = 300/50 = 6.0
    assert_close(&out[0], 6.0, 1e-10);
}

// ═══════════════════════════════════════════════════════════════
// dist.cjcl tests
// ═══════════════════════════════════════════════════════════════

#[test]
fn bastion_lib_unif_cdf() {
    let out = mir_output(r#"
import bastion.dist
print(unif_cdf(0.5, 0.0, 1.0));
print(unif_cdf(-0.5, 0.0, 1.0));
print(unif_cdf(1.5, 0.0, 1.0));
"#);
    assert_close(&out[0], 0.5, 1e-10);
    assert_close(&out[1], 0.0, 1e-10);
    assert_close(&out[2], 1.0, 1e-10);
}

#[test]
fn bastion_lib_norm_sf() {
    let out = mir_output(r#"
import bastion.dist
print(norm_sf(0.0));
"#);
    assert_close(&out[0], 0.5, 1e-6);
}

#[test]
fn bastion_lib_exp_ppf() {
    let out = mir_output(r#"
import bastion.dist
print(exp_ppf(0.5, 1.0));
"#);
    // exp_ppf(0.5, 1) = -ln(0.5) = ln(2) ~ 0.6931
    assert_close(&out[0], 2.0_f64.ln(), 1e-6);
}

// ═══════════════════════════════════════════════════════════════
// transform.cjcl tests
// ═══════════════════════════════════════════════════════════════

#[test]
fn bastion_lib_minmax_scale() {
    let out = mir_output(r#"
import bastion.transform
let data = [0.0, 5.0, 10.0];
let s = minmax_scale(data);
print(s[0]);
print(s[1]);
print(s[2]);
"#);
    assert_close(&out[0], 0.0, 1e-10);
    assert_close(&out[1], 0.5, 1e-10);
    assert_close(&out[2], 1.0, 1e-10);
}

#[test]
fn bastion_lib_demean() {
    let out = mir_output(r#"
import bastion.transform
let data = [2.0, 4.0, 6.0];
let d = demean(data);
print(d[0]);
print(d[1]);
print(d[2]);
"#);
    assert_close(&out[0], -2.0, 1e-10);
    assert_close(&out[1], 0.0, 1e-10);
    assert_close(&out[2], 2.0, 1e-10);
}

// ═══════════════════════════════════════════════════════════════
// Spectral analysis tests
// ═══════════════════════════════════════════════════════════════

#[test]
fn bastion_lib_spectral_entropy() {
    let out = mir_output(r#"
import bastion.tsa
// Uniform PSD (maximum entropy)
let psd = [1.0, 1.0, 1.0, 1.0];
print(spectral_entropy(psd));
"#);
    // Uniform distribution should have entropy = 1.0 (normalized)
    assert_close(&out[0], 1.0, 1e-10);
}

#[test]
fn bastion_lib_fractional_diff() {
    let out = mir_output(r#"
import bastion.tsa
let data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
let fd = fractional_diff(data, 0.5, 1e-4);
print(len(fd));
"#);
    let n: i64 = out[0].parse().unwrap();
    assert!(n > 0, "Fractional diff should produce output");
}

// ═══════════════════════════════════════════════════════════════
// The whole library
// ═══════════════════════════════════════════════════════════════

struct Row {
    module: String,
    call: String,
    want: Vec<f64>,
    tol: f64,
    /// The tolerance is relative also for numbers below 1.
    rel: bool,
}

/// `lib/bastion/certs/references.txt`, written by `tests/refs/bastion.py` (numpy, scipy, statsmodels).
fn references() -> Vec<Row> {
    include_str!("../lib/bastion/certs/references.txt")
        .lines()
        .map(|line| {
            let f: Vec<&str> = line.split(" ; ").collect();
            Row {
                module: f[0].into(),
                call: f[1].into(),
                want: f[2].split(',').map(|v| v.parse().unwrap()).collect(),
                tol: f[3].trim_end_matches(" rel").parse().unwrap(),
                rel: f[3].ends_with(" rel"),
            }
        })
        .collect()
}

fn function_of(call: &str) -> &str {
    call.split('(').next().unwrap()
}

/// The names of the functions of a module, and whether each is `pub`.
fn functions(module: &str) -> Vec<(String, bool)> {
    source(module)
        .lines()
        .filter_map(|l| {
            let (rest, public) = match l.strip_prefix("pub ") {
                Some(r) => (r, true),
                None => (l, false),
            };
            Some((rest.strip_prefix("fn ")?.split('(').next()?.to_string(), public))
        })
        .collect()
}

fn matches(printed: &str, row: &Row) -> bool {
    let got: Vec<f64> = printed
        .split(|c| matches!(c, '[' | ']' | ',' | ' '))
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap())
        .collect();
    got.len() == row.want.len()
        && got.iter().zip(&row.want).all(|(g, w)| {
            g == w || (g.is_nan() && w.is_nan()) || (g - w).abs() <= row.tol * w.abs().max(if row.rel { 0.0 } else { 1.0 })
        })
}

#[test]
fn every_function_agrees_with_its_reference() {
    let mut wrong = Vec::new();
    for row in references() {
        let printed = mir_output(&format!("import bastion.{}\nprint({});", row.module, row.call));
        if !matches(&printed[0], &row) {
            wrong.push(format!("{}: got {}, want {:?}", row.call, printed[0], row.want));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn every_function_has_a_reference_and_can_be_imported() {
    let tested: BTreeSet<String> =
        references().iter().map(|r| function_of(&r.call).to_string()).collect();
    let mut shipped = BTreeSet::new();
    for module in MODULES {
        for (name, public) in functions(module) {
            assert!(public, "bastion.{module}.{name} is private: nobody can call it");
            assert!(shipped.insert(name.clone()), "{name} is in two modules");
        }
    }
    assert_eq!(shipped, tested);
    let is_module = |f: &std::fs::DirEntry| f.path().extension().is_some_and(|e| e == "cjcl");
    let files = std::fs::read_dir(library()).unwrap().filter(|f| is_module(f.as_ref().unwrap())).count();
    assert_eq!(files, MODULES.len() + 1, "MODULES and mod.cjcl cover every file");
}

/// An imported function wins over a builtin, so a shared name would change what a program computes.
#[test]
fn no_function_has_the_name_of_a_builtin() {
    for module in MODULES {
        for (name, _) in functions(module) {
            let missing = format!("undefined function `{name}`");
            let e = run_with_library(&format!("print({name}());")).expect_err(&name);
            assert!(e.contains(&missing), "bastion.{module}.{name} is also a builtin: {e}");
        }
    }
}

/// Both executors, on the text of the shipped file followed by the call.
#[test]
fn both_executors_print_the_same_bits() {
    for row in references() {
        let src = format!("{}\nprint({});", source(&row.module), row.call);
        let (program, diags) = cjc_parser::parse_source(&src);
        assert!(!diags.has_errors(), "{}: {:?}", row.module, diags.diagnostics);
        let mut eval = cjc_eval::Interpreter::new(42);
        eval.exec(&program).unwrap();
        let (_, mir) = cjc_mir_exec::run_program_with_executor(&program, 42).unwrap();
        assert_eq!(eval.output, mir.output, "{}", row.call);
        assert_eq!(eval.output.len(), 1);
    }
}

/// Audit probe BAS-1 (2026-12).
#[test]
fn bas1_bastion_is_importable() {
    let out = mir_output(
        "import bastion.rolling\nlet xs = [1.0, 2.0, 3.0, 4.0];\nprint(rolling_var(xs, 2));\n",
    );
    assert_eq!(out, ["[0.25, 0.25, 0.25]"]);
}

/// Audit probe BAS-2 (2026-12): near 1e8, `E[X^2] - E[X]^2` has no digits left.
#[test]
fn bas2_rolling_var_of_large_values() {
    let out = mir_output("import bastion.rolling\nprint(rolling_var([1e8, 100000001.0, 100000003.0, 100000002.0], 3));\n");
    let v: Vec<f64> = out[0].trim_matches(['[', ']']).split(", ").map(|x| x.parse().unwrap()).collect();
    assert!(v.len() == 2 && (v[0] - 14.0 / 9.0).abs() < 1e-14 && (v[1] - 2.0 / 3.0).abs() < 1e-14, "{v:?}");
}

/// Audit probe BAS-3 (2026-12). `1 - normal_cdf(10)` is exactly 0.
#[test]
fn bas3_norm_sf_keeps_upper_tail() {
    let out = mir_output("import bastion.dist\nprint(norm_sf(10.0));\n");
    let v: f64 = out[0].parse().unwrap();
    let want = 7.619853024160593e-24;
    assert!(((v - want) / want).abs() < 1e-10, "norm_sf(10) = {v}");
}
