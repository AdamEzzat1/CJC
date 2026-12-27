//! EFF-1: every builtin that a program can call has known effects.
//!
//! The effect check of `fn f() / pure` used to skip a builtin that it did not know, so a pure
//! function could read an environment variable. 466 of 782 builtins were unknown.
//!
//! The names are read from the source of the dispatchers, because a list of names here could
//! be out of date in the same way as the registry was.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use cjc_types::effect_registry::{builtin_effects, effects_of, is_nondeterministic, listed_twice, lookup};
use cjc_types::EffectSet;

/// Every function that turns a name into a call: its file and its name.
const DISPATCHERS: &[(&str, &str)] = &[
    ("crates/cjc-eval/src/lib.rs", "dispatch_builtin_call"),
    ("crates/cjc-mir-exec/src/lib.rs", "dispatch_builtin_call"),
    ("crates/cjc-runtime/src/builtins.rs", "dispatch_builtin"),
    ("crates/cjc-runtime/src/state_space.rs", "dispatch_state_space"),
    ("crates/cjc-quantum/src/dispatch.rs", "dispatch_quantum"),
    ("crates/cjc-ad/src/dispatch.rs", "dispatch_grad_graph"),
    ("crates/cjc-abng/src/dispatch.rs", "dispatch_abng"),
    ("crates/cjc-locke/src/dispatch.rs", "dispatch_locke"),
    ("crates/horus/src/dispatch.rs", "dispatch_seshat"),
    ("crates/cjc-data/src/tidy_dispatch.rs", "dispatch_tidy_builtin"),
    ("crates/cjc-vizor/src/dispatch.rs", "dispatch_vizor_builtin"),
];

fn read(path: &str) -> String {
    std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(path)).unwrap()
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Str(String),
    Word(String),
    Sym(char),
    Arrow,
}

/// Enough of a Rust lexer to find match arms: it skips comments, and knows strings and chars.
fn lex(src: &str) -> Vec<Tok> {
    let c: Vec<char> = src.chars().collect();
    let (mut out, mut i) = (Vec::new(), 0);
    while i < c.len() {
        if c[i] == '/' && c.get(i + 1) == Some(&'/') {
            while i < c.len() && c[i] != '\n' {
                i += 1;
            }
        } else if c[i] == '"' {
            let mut s = String::new();
            i += 1;
            while c[i] != '"' {
                if c[i] == '\\' {
                    i += 1;
                }
                s.push(c[i]);
                i += 1;
            }
            i += 1;
            out.push(Tok::Str(s));
        } else if c[i] == '\'' && (c.get(i + 1) == Some(&'\\') || c.get(i + 2) == Some(&'\'')) {
            i += 2;
            while c[i] != '\'' {
                i += 1;
            }
            i += 1;
        } else if c[i].is_alphanumeric() || c[i] == '_' {
            let start = i;
            while i < c.len() && (c[i].is_alphanumeric() || c[i] == '_') {
                i += 1;
            }
            out.push(Tok::Word(c[start..i].iter().collect()));
        } else if c[i] == '=' && c.get(i + 1) == Some(&'>') {
            out.push(Tok::Arrow);
            i += 2;
        } else {
            if !c[i].is_whitespace() {
                out.push(Tok::Sym(c[i]));
            }
            i += 1;
        }
    }
    out
}

/// The tokens of the body of `fn name`.
fn body<'a>(toks: &'a [Tok], name: &str) -> &'a [Tok] {
    let word = |w: &str| Tok::Word(w.to_string());
    let at = toks
        .windows(2)
        .position(|w| w[0] == word("fn") && w[1] == word(name))
        .unwrap_or_else(|| panic!("no `fn {name}`"));
    let open = at + toks[at..].iter().position(|t| *t == Tok::Sym('{')).unwrap();
    let mut depth = 0;
    for (i, t) in toks[open..].iter().enumerate() {
        match t {
            Tok::Sym('{') => depth += 1,
            Tok::Sym('}') => depth -= 1,
            _ => {}
        }
        if depth == 0 {
            return &toks[open..=open + i];
        }
    }
    panic!("`fn {name}` has no end");
}

/// The strings that are patterns of a `match name { .. }` in `toks`, also in nested ones.
fn arms(toks: &[Tok]) -> BTreeSet<String> {
    let (mut names, mut pending, mut stack) = (BTreeSet::new(), Vec::new(), Vec::new());
    for (i, t) in toks.iter().enumerate() {
        match t {
            Tok::Sym('{') => {
                let on_name = i >= 2
                    && toks[i - 1] == Tok::Word("name".into())
                    && toks[i - 2] == Tok::Word("match".into());
                stack.push(on_name);
            }
            Tok::Sym('(' | '[') => stack.push(false),
            Tok::Sym('}' | ')' | ']') => {
                stack.pop();
            }
            _ if stack.last() != Some(&true) => {}
            Tok::Str(s) => pending.push(s.clone()),
            Tok::Arrow => names.extend(pending.drain(..)),
            Tok::Sym(',') => pending.clear(),
            _ => {}
        }
    }
    names
}

fn all_builtins() -> BTreeMap<String, &'static str> {
    let mut all = BTreeMap::new();
    for (path, function) in DISPATCHERS {
        let found = arms(body(&lex(&read(path)), function));
        // The smallest dispatcher has 8 names. Fewer means that the search is broken.
        assert!(found.len() >= 8, "only {} names in {function}", found.len());
        all.extend(found.into_iter().map(|name| (name, *function)));
    }
    all
}

#[test]
fn eff1_every_builtin_has_known_effects() {
    let all = all_builtins();
    assert!(all.len() >= 782, "only {} builtins found", all.len());
    let missing: Vec<_> = all.iter().filter(|(name, _)| effects_of(name).is_none()).collect();
    assert!(
        missing.is_empty(),
        "add these to `OTHER_BUILTINS` in crates/cjc-types/src/effect_registry.rs: {missing:?}"
    );
}

/// A new `dispatch_x(name, ..)` in an executor must be added to `DISPATCHERS`.
#[test]
fn eff1_no_dispatcher_is_forgotten() {
    for path in ["crates/cjc-eval/src/lib.rs", "crates/cjc-mir-exec/src/lib.rs"] {
        let toks = lex(&read(path));
        let mut called = BTreeSet::new();
        for w in body(&toks, "dispatch_builtin_call").windows(3) {
            if let [Tok::Word(f), Tok::Sym('('), Tok::Word(arg)] = w {
                if f.starts_with("dispatch_") && arg == "name" {
                    called.insert(f.clone());
                }
            }
        }
        assert!(called.len() >= 8, "{path}: only {called:?}");
        for f in called {
            assert!(DISPATCHERS.iter().any(|(_, name)| *name == f), "{path} calls `{f}`");
        }
    }
}

#[test]
fn eff1_one_place_for_each_builtin() {
    assert_eq!(listed_twice(), Vec::<&str>::new());
}

/// The new entries say nothing about `@nogc` or captured arguments.
#[test]
fn eff1_nogc_and_escape_analysis_do_not_change() {
    use cjc_types::effect_registry::{is_safe_builtin, may_capture};
    for name in ["getenv", "svd", "relu", "q_h", "grad_graph_add", "df_full_join", "is_na"] {
        assert!(effects_of(name).is_some());
        assert!(lookup(name).is_none() && !is_safe_builtin(name) && may_capture(name), "{name}");
    }
    for (name, effects) in builtin_effects() {
        assert_eq!(effects_of(name), Some(effects), "{name}");
    }
}

#[test]
fn eff1_the_outside_world_is_not_pure() {
    for name in ["getenv", "dir_list", "peak_rss", "profile_zone_start", "now", "args", "runtime_policy_threads"] {
        assert!(is_nondeterministic(name), "{name}");
    }
    let io = ["getenv", "read_csv", "write_csv", "file_append", "tensor_save", "tensor_load",
        "tensor_list_save", "tensor_list_load", "df_read_csv", "seshat_dump_trace", "profile_dump"];
    for name in io {
        assert!(effects_of(name).unwrap().has(EffectSet::IO), "{name}");
    }
    for name in ["stabilizer_h", "density_gate", "mps_cnot", "grad_graph_param", "abng_observe",
        "state_space_step", "locke_table_new", "seshat_reset", "runtime_policy_reset"] {
        assert!(effects_of(name).unwrap().has(EffectSet::MUTATES), "{name}");
    }
    // Nothing is known about a name that is no builtin.
    assert!(is_nondeterministic("no_such_builtin"));
    assert!(!is_nondeterministic("sqrt") && !is_nondeterministic("svd"));
}

fn effect_errors(src: &str) -> Vec<String> {
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors(), "{:?}", diags.diagnostics);
    let mut checker = cjc_types::TypeChecker::new();
    checker.check_program(&program);
    let found = checker.diagnostics.diagnostics.iter().filter(|d| d.code == "E4002");
    found.map(|d| d.message.clone()).collect()
}

#[test]
fn eff1_a_pure_function_cannot_call_them() {
    for call in ["getenv(\"HOME\")", "now()", "svd(x)", "grad_graph_len()", "q_h(x, 0)", "read_csv(\"a\")"] {
        let errors = effect_errors(&format!("fn f(x: Any) -> Any / pure {{ {call} }}"));
        assert_eq!(errors.len(), 1, "{call}: {errors:?}");
    }
    assert!(effect_errors("fn f(x: Any) -> Any / pure { is_na(x) }").is_empty());
    // The right annotation is accepted, also for a quantum gate that changes its argument.
    assert!(effect_errors("fn f() -> Any / io + nondet + alloc { getenv(\"HOME\") }").is_empty());
    assert!(effect_errors("fn f(x: Any) -> Any / alloc { q_h(x, 0) }").is_empty());
    assert_eq!(effect_errors("fn f(x: Any) -> Any / alloc { stabilizer_h(x, 0) }").len(), 1);
}

#[test]
fn eff1_user_functions_and_methods_are_not_mistaken_for_builtins() {
    // At run time the user's `svd` wins, so its own annotation counts.
    let own = "fn svd(x: i64) -> i64 / pure { x + 1 }\nfn f(x: i64) -> i64 / pure { svd(x) }";
    assert_eq!(effect_errors(own), Vec::<String>::new());
    // The type of `x` is unknown, so `x.svd()` may be anything.
    assert!(effect_errors("fn f(x: Any) -> Any / pure { x.svd() }").is_empty());
}
