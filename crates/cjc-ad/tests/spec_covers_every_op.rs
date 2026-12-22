//! `docs/AUTODIFF-SPEC.md` has a row for every `GradOp` variant (journal 0051).
//!
//! Adding an op without saying how its rule is checked fails here.

const LIB: &str = include_str!("../src/lib.rs");
const SPEC: &str = include_str!("../../../docs/AUTODIFF-SPEC.md");

/// The variant names of `pub enum GradOp`, in declaration order.
fn grad_op_variants() -> Vec<String> {
    let body = LIB
        .split("pub enum GradOp {")
        .nth(1)
        .expect("pub enum GradOp in src/lib.rs")
        .split("\n}")
        .next()
        .unwrap();
    body.lines()
        .filter(|l| l.starts_with("    ") && !l.starts_with("     "))
        .map(str::trim)
        .filter(|l| l.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
        .map(|l| l.split(|c: char| !c.is_ascii_alphanumeric()).next().unwrap().to_string())
        .collect()
}

#[test]
fn every_grad_op_has_a_row() {
    let ops = grad_op_variants();
    assert!(ops.len() >= 40, "found only {} variants: {ops:?}", ops.len());
    let missing: Vec<_> =
        ops.iter().filter(|op| !SPEC.contains(&format!("\n| `{op}` |"))).collect();
    assert!(missing.is_empty(), "docs/AUTODIFF-SPEC.md has no row for {missing:?}");
}

#[test]
fn the_spec_has_no_row_for_an_op_that_does_not_exist() {
    let ops = grad_op_variants();
    let table = SPEC.split("| `GradOp` |").nth(1).expect("the ops table").split("\n\n").next().unwrap();
    for line in table.lines().filter(|l| l.starts_with("| `")) {
        let name = line[3..].split('`').next().unwrap();
        assert!(ops.iter().any(|op| op == name), "row for `{name}`, which is not a GradOp variant");
    }
}
