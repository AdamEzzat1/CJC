//! `cjc-eval` and MIR have the same methods and casts. `cjc-difffuzz sweep` compares more.

use std::path::Path;

use cjc_difffuzz::sweep::{casts, compare, method_calls, methods, Program};
use cjc_runtime::call_stack::with_deep_stack;

fn root() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
}

fn check(programs: &[Program]) -> usize {
    with_deep_stack(|| {
        let results: Vec<_> = programs.iter().map(|p| (p, compare(&p.source))).collect();
        let different: Vec<String> = results
            .iter()
            .filter_map(|(p, r)| Some(format!("{}\n{}", p.origin, r.as_ref()?.as_ref().err()?)))
            .collect();
        assert!(different.is_empty(), "{} differ:\n{}", different.len(), different[..different.len().min(20)].join("\n"));
        results.iter().filter(|(_, r)| r.is_some()).count()
    })
}

#[test]
fn both_executors_have_the_same_methods() {
    // Names that a search for them has missed before
    let names = methods(root()).unwrap();
    for name in ["unwrap", "and_then", "trim", "first", "matmul", "filter", "title"] {
        assert!(names.contains(name), "`{name}` is not found");
    }
    let programs = method_calls(root(), &["", "\"a\""]).unwrap();
    assert_eq!(check(&programs), programs.len(), "some calls were not compared");
}

#[test]
fn both_executors_cast_alike() {
    let programs = casts();
    assert_eq!(check(&programs), programs.len(), "some casts were not compared");
}
