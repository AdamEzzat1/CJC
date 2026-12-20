//! Source guards for two determinism rules (Phase 1 step 5, D5).
//!
//! 1. **No FMA.** A fused multiply-add rounds once where `a * b + c` rounds
//!    twice, so the same source gives different bits on machines with and
//!    without FMA. `rustc` never fuses on its own; this guard makes sure no
//!    one asks for it (`mul_add`, an FMA intrinsic, an `fma` target feature,
//!    or rustflags such as `target-cpu` in a Cargo config).
//! 2. **No platform libm.** `f64::exp`, `sin`, `powf` and the rest call the
//!    platform's C math library, whose last bit differs between Windows,
//!    Linux and macOS. Library code calls `cjc_repro::dmath` instead
//!    (ADR-0046), whose results are bit-identical everywhere.
//!
//! The scan covers `crates/*/src/**/*.rs` and `src/`, skipping `#[cfg(test)]`
//! modules (tests may use libm as an oracle) and `cjc-repro/src/dmath.rs`
//! (which implements the functions). CI's clippy only warns; this test
//! fails. `clippy.toml` lists the same methods for editors.

use std::fs;
use std::path::{Path, PathBuf};

/// Zero-argument `f64`/`f32` methods that call libm.
const LIBM_NOARG: &[&str] = &[
    "exp", "exp2", "exp_m1", "ln", "ln_1p", "log2", "log10", "sin", "cos", "tan", "sin_cos",
    "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "cbrt", "gamma",
    "ln_gamma",
];
/// Methods with arguments that call libm.
const LIBM_ARGS: &[&str] = &["powf", "powi", "atan2", "hypot", "log"];

const FMA_INTRINSICS: &[&str] = &["fmadd", "fmsub", "fnmadd", "fnmsub", "fmaddsub", "fmsubadd"];

/// Files the libm rule does not apply to, with the reason.
const LIBM_EXEMPT: &[(&str, &str)] = &[(
    "crates/cjc-repro/src/dmath.rs",
    "implements the deterministic functions; its tests compare against libm",
)];

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            rust_files(&p, out);
        } else if p.extension().is_some_and(|e| e == "rs") {
            out.push(p);
        }
    }
}

/// Library sources: every crate's `src/` plus the root binary's `src/`.
fn library_sources() -> Vec<PathBuf> {
    let r = root();
    let mut files = Vec::new();
    rust_files(&r.join("src"), &mut files);
    let mut crates: Vec<PathBuf> = fs::read_dir(r.join("crates"))
        .expect("crates/")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    crates.sort();
    for c in crates {
        rust_files(&c.join("src"), &mut files);
    }
    files
}

fn rel(p: &Path) -> String {
    p.strip_prefix(root()).unwrap_or(p).to_string_lossy().replace('\\', "/")
}

/// Source lines outside `#[cfg(test)]` items, with comments removed:
/// `(line_number, code)`.
fn non_test_code(src: &str) -> Vec<(usize, String)> {
    let lines: Vec<&str> = src.lines().collect();
    let mut out = Vec::new();
    let mut i = 0;
    let mut in_block_comment = false;
    while i < lines.len() {
        let t = lines[i].trim_start();
        if !in_block_comment && t.starts_with("#[cfg(test)]") {
            // Skip the attributed item: up to the end of its first brace
            // block, or to the `;` of a one-line item (`mod tests;`).
            let mut depth = 0i64;
            let mut opened = false;
            let mut j = i + 1;
            while j < lines.len() {
                for ch in lines[j].chars() {
                    match ch {
                        '{' => { depth += 1; opened = true; }
                        '}' => depth -= 1,
                        _ => {}
                    }
                }
                if (opened && depth <= 0) || (!opened && lines[j].trim_end().ends_with(';')) {
                    break;
                }
                j += 1;
            }
            i = j + 1;
            continue;
        }
        let mut code = String::new();
        let mut rest = lines[i];
        loop {
            if in_block_comment {
                match rest.find("*/") {
                    Some(e) => { rest = &rest[e + 2..]; in_block_comment = false; }
                    None => break,
                }
            } else {
                let lc = rest.find("//");
                let bc = rest.find("/*");
                match (lc, bc) {
                    (Some(l), b) if b.map_or(true, |b| l < b) => { code.push_str(&rest[..l]); break; }
                    (_, Some(b)) => { code.push_str(&rest[..b]); rest = &rest[b + 2..]; in_block_comment = true; }
                    _ => { code.push_str(rest); break; }
                }
            }
        }
        out.push((i + 1, code));
        i += 1;
    }
    out
}

fn is_ident(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// A call of `name` as an `f64`/`f32` method (`x.name(`) or path
/// (`f64::name(`). For `noarg` names the method form must be `name()`,
/// so a different type's `graph.exp(a)` is not flagged.
fn calls(code: &str, name: &str, noarg: bool) -> bool {
    let pat = format!("{name}(");
    let mut from = 0;
    while let Some(off) = code[from..].find(&pat) {
        let at = from + off;
        let before = &code[..at];
        let after = &code[at + pat.len()..];
        let method = before.ends_with('.');
        let path = before.ends_with("f64::") || before.ends_with("f32::");
        // `x.exp()` takes no arguments as a method; as a path call
        // (`f64::exp(x)`) the receiver becomes the first argument.
        let ok_args = !noarg || after.trim_start().starts_with(')');
        if (method && ok_args) || path {
            return true;
        }
        from = at + pat.len();
    }
    false
}

fn has_word(code: &str, word: &str) -> bool {
    let mut from = 0;
    while let Some(off) = code[from..].find(word) {
        let at = from + off;
        let end = at + word.len();
        let pre_ok = code[..at].chars().next_back().map_or(true, |c| !c.is_ascii_alphanumeric());
        let post_ok = code[end..].chars().next().map_or(true, |c| !is_ident(c));
        if pre_ok && post_ok {
            return true;
        }
        from = end;
    }
    false
}

/// FMA findings in one file's code lines.
fn fma_findings(file: &str, code: &[(usize, String)]) -> Vec<String> {
    let mut v = Vec::new();
    for (n, c) in code {
        if calls(c, "mul_add", false) {
            v.push(format!("{file}:{n}: mul_add (fused multiply-add)"));
        }
        for f in FMA_INTRINSICS {
            // `_mm256_fmadd_pd`, `vfmaddq_f64`, ...: the intrinsic name
            // contains the mnemonic between underscores.
            if c.contains(&format!("_{f}_")) || c.contains(&format!("v{f}q")) {
                v.push(format!("{file}:{n}: FMA intrinsic `{f}`"));
            }
        }
        if c.contains("target_feature") && c.contains("enable") && has_word(c, "fma") {
            v.push(format!("{file}:{n}: enables the `fma` target feature"));
        }
    }
    v
}

/// Platform-libm findings in one file's code lines.
fn libm_findings(file: &str, code: &[(usize, String)]) -> Vec<String> {
    let mut v = Vec::new();
    for (n, c) in code {
        for f in LIBM_NOARG {
            if calls(c, f, true) {
                v.push(format!("{file}:{n}: `{f}()` is platform libm; use cjc_repro::dmath"));
            }
        }
        for f in LIBM_ARGS {
            if calls(c, f, false) {
                v.push(format!("{file}:{n}: `{f}(..)` is platform libm; use cjc_repro::dmath"));
            }
        }
    }
    v
}

#[test]
fn no_fma_in_library_code() {
    let mut found = Vec::new();
    for p in library_sources() {
        let src = fs::read_to_string(&p).unwrap();
        found.extend(fma_findings(&rel(&p), &non_test_code(&src)));
    }
    assert!(found.is_empty(), "FMA in library code:\n{}", found.join("\n"));
}

#[test]
fn no_fma_rustflags_in_cargo_config() {
    let r = root();
    let mut configs = vec![r.join(".cargo/config.toml"), r.join(".cargo/config")];
    for e in fs::read_dir(r.join("crates")).unwrap().flatten() {
        configs.push(e.path().join(".cargo/config.toml"));
        configs.push(e.path().join(".cargo/config"));
    }
    let mut found = Vec::new();
    for c in configs {
        if let Ok(s) = fs::read_to_string(&c) {
            for (i, l) in s.lines().enumerate() {
                let l = l.split('#').next().unwrap_or("");
                for bad in ["target-cpu", "target-feature", "fp-contract", "fast-math"] {
                    if l.contains(bad) {
                        found.push(format!("{}:{}: `{bad}`", rel(&c), i + 1));
                    }
                }
            }
        }
    }
    let manifest = fs::read_to_string(r.join("Cargo.toml")).unwrap();
    for (i, l) in manifest.lines().enumerate() {
        let l = l.split('#').next().unwrap_or("");
        if l.contains("rustflags") {
            found.push(format!("Cargo.toml:{}: `rustflags`", i + 1));
        }
    }
    assert!(found.is_empty(), "codegen flags that could enable FMA:\n{}", found.join("\n"));
}

#[test]
fn no_platform_libm_in_library_code() {
    let mut found = Vec::new();
    for p in library_sources() {
        let file = rel(&p);
        if LIBM_EXEMPT.iter().any(|(f, _)| *f == file) {
            continue;
        }
        let src = fs::read_to_string(&p).unwrap();
        found.extend(libm_findings(&file, &non_test_code(&src)));
    }
    assert!(found.is_empty(), "platform libm in library code:\n{}", found.join("\n"));
}

// ── The guards catch what they claim to (fixtures, not the tree) ─────────

#[test]
fn guard_detects_fma_forms() {
    let src = "fn f(a: f64, b: f64, c: f64) -> f64 { a.mul_add(b, c) }\n\
               fn g() { let _ = f64::mul_add(1.0, 2.0, 3.0); }\n\
               fn h() { unsafe { _mm256_fmadd_pd(a, b, c) }; }\n\
               #[target_feature(enable = \"avx2,fma\")]\n\
               fn k() {}\n";
    let f = fma_findings("x.rs", &non_test_code(src));
    assert_eq!(f.len(), 4, "{f:?}");
}

#[test]
fn guard_ignores_software_fused_mul_add_and_comments() {
    let src = "fn f(t: &T) { t.fused_mul_add(a, b); } // a.mul_add(b, c)\n\
               /* x.exp() */ fn g() {}\n\
               #[target_feature(enable = \"avx2\")]\n\
               fn k() {}\n";
    let code = non_test_code(src);
    assert!(fma_findings("x.rs", &code).is_empty());
    assert!(libm_findings("x.rs", &code).is_empty());
}

#[test]
fn guard_detects_libm_forms_and_skips_test_modules() {
    let src = "fn f(x: f64) -> f64 { x.exp() + f64::ln(x) + x.powf(2.0) + x.atan2(1.0) }\n\
               fn g(graph: &mut G, a: usize) { graph.exp(a); }\n\
               #[cfg(test)]\n\
               mod tests {\n\
                   fn t(x: f64) -> f64 { x.sin() }\n\
               }\n\
               fn h(x: f64) -> f64 { x.tanh() }\n";
    let f = libm_findings("x.rs", &non_test_code(src));
    // exp(), ln (path form), powf, atan2 on line 1; tanh on line 7.
    // graph.exp(a) takes an argument, so it is not the f64 method.
    assert_eq!(f.len(), 5, "{f:?}");
    assert!(f.iter().all(|s| !s.contains(":5:")), "test module must be skipped: {f:?}");
    assert!(f.iter().any(|s| s.starts_with("x.rs:7:")), "{f:?}");
}
