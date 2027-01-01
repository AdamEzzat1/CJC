// Regression: Pauli expectations with an odd number of Y had the wrong sign.
//
// `FermionicHamiltonian::expectation` (behind `q_expect_pauli` and
// `q_fermion_expectation`) and its pure-backend mirror summed
// conj(ψ_k)·phase_k·ψ_k' where P|k⟩ = phase_k|k'⟩. That is ⟨ψ|Pᵀ|ψ⟩, and
// Yᵀ = −Y, so every string with an odd number of Y came out negated
// (ADR-0056, "Finding: odd-Y sign in the statevector Pauli expectation").
//
// Closed forms used below, with character k of a Pauli string acting on qubit k:
//   Rx(π/2)|0⟩ = (|0⟩ − i|1⟩)/√2           ⟨X⟩ = 0, ⟨Y⟩ = −1, ⟨Z⟩ = 0
//   H|0⟩ ⊗ Rx(π/2)|0⟩ (qubit 0 ⊗ qubit 1)   ⟨XY⟩ = −1, ⟨YX⟩ = 0, ⟨XZ⟩ = 0
//   Rx(π/2)^⊗3|000⟩                         ⟨YY I⟩ = +1, ⟨YYY⟩ = −1

use cjc_quantum::dispatch_quantum;
use cjc_runtime::value::Value;

const TOL: f64 = 1e-12;

fn call(name: &str, args: &[Value]) -> Value {
    dispatch_quantum(name, args)
        .unwrap_or_else(|e| panic!("{name}: {e}"))
        .unwrap_or_else(|| panic!("{name}: not a quantum builtin"))
}

fn s(x: &str) -> Value {
    Value::String(std::rc::Rc::new(x.to_string()))
}

fn f(v: &Value) -> f64 {
    match v {
        Value::Float(x) => *x,
        other => panic!("expected Float, got {other}"),
    }
}

fn rx_half_pi(c: Value, q: i64) -> Value {
    call("q_rx", &[c, Value::Int(q), Value::Float(std::f64::consts::FRAC_PI_2)])
}

/// H on qubit 0, Rx(π/2) on qubit 1.
fn plus_rx(backend: Option<&str>) -> Value {
    let c = match backend {
        Some(b) => call("qubits", &[Value::Int(2), s(b)]),
        None => call("qubits", &[Value::Int(2)]),
    };
    let c = call("q_h", &[c, Value::Int(0)]);
    rx_half_pi(c, 1)
}

fn expect(state: &Value, p: &str) -> f64 {
    f(&call("q_expect_pauli", &[state.clone(), s(p)]))
}

#[test]
fn single_qubit_y_of_rx_half_pi_is_minus_one() {
    let c = rx_half_pi(call("qubits", &[Value::Int(1)]), 0);
    assert!((expect(&c, "Y") + 1.0).abs() < TOL, "<Y> = {}", expect(&c, "Y"));
    assert!(expect(&c, "X").abs() < TOL);
    assert!(expect(&c, "Z").abs() < TOL);
    // A statevector argument gives the same bits as the circuit (ADR-0045).
    let psi = call("q_run", &[c.clone()]);
    assert_eq!(expect(&psi, "Y").to_bits(), expect(&c, "Y").to_bits());
}

#[test]
fn multi_qubit_odd_y_strings() {
    let c = plus_rx(None);
    assert!((expect(&c, "XY") + 1.0).abs() < TOL, "<XY> = {}", expect(&c, "XY"));
    assert!(expect(&c, "YX").abs() < TOL, "<YX> = {}", expect(&c, "YX"));
    assert!(expect(&c, "XZ").abs() < TOL);

    let mut c3 = call("qubits", &[Value::Int(3)]);
    for q in 0..3 {
        c3 = rx_half_pi(c3, q);
    }
    assert!((expect(&c3, "YYI") - 1.0).abs() < TOL, "even Y unchanged");
    assert!((expect(&c3, "YYY") + 1.0).abs() < TOL, "<YYY> = {}", expect(&c3, "YYY"));
}

#[test]
fn hamiltonian_with_odd_y_term_matches_closed_form() {
    // H = 2·XY − 0.5·XZ on |+⟩ ⊗ Rx(π/2)|0⟩: ⟨H⟩ = 2·(−1) − 0.5·0 = −2.
    let h = call("q_fermion_new", &[Value::Int(2)]);
    let h = call("q_fermion_add_term", &[h, s("XY"), Value::Float(2.0)]);
    let h = call("q_fermion_add_term", &[h, s("XZ"), Value::Float(-0.5)]);
    let e = f(&call("q_fermion_expectation", &[h, plus_rx(None)]));
    assert!((e + 2.0).abs() < TOL, "<H> = {e}");
}

#[test]
fn pure_backend_has_the_same_sign() {
    // The pure Hamiltonian mirrors the Rust one; the extra XY term isolates
    // the odd-Y contribution: <H2 + XY> − <H2> = <XY> = −1.
    let state = plus_rx(Some("pure"));
    let h2 = call("q_fermion_h2", &[s("pure")]);
    let with_xy = call("q_fermion_add_term", &[h2.clone(), s("XY"), Value::Float(1.0)]);
    let base = f(&call("q_fermion_expectation", &[h2, state.clone()]));
    let both = f(&call("q_fermion_expectation", &[with_xy, state.clone()]));
    assert!((both - base + 1.0).abs() < TOL, "pure <XY> = {}", both - base);
    // And q_expect_pauli on the pure-backend circuit agrees with the Rust one.
    assert!((expect(&state, "XY") - expect(&plus_rx(None), "XY")).abs() < TOL);
}

const PARITY_SRC: &str = r#"
    fn main() -> Any {
        let a = qubits(1);
        a = q_rx(a, 0, 1.5707963267948966);
        let b = qubits(2);
        b = q_h(b, 0);
        b = q_rx(b, 1, 1.5707963267948966);
        let h = q_fermion_new(2);
        h = q_fermion_add_term(h, "XY", 2.0);
        [q_expect_pauli(a, "Y"), q_expect_pauli(b, "XY"), q_expect_pauli(b, "YX"),
         q_expect_pauli(q_run(b), "XY"), q_fermion_expectation(h, b)]
    }
"#;

fn run_both(seed: u64) -> (Value, Value) {
    let (program, diags) = cjc_parser::parse_source(PARITY_SRC);
    assert!(!diags.has_errors(), "parse errors");
    let a = cjc_eval::Interpreter::new(seed).exec(&program).expect("eval");
    let (b, _) = cjc_mir_exec::run_program_with_executor(&program, seed).expect("mir");
    (a, b)
}

#[test]
fn odd_y_expectations_agree_in_both_executors() {
    let (a, b) = run_both(7);
    let items = match &a {
        Value::Array(items) => items.clone(),
        other => panic!("expected array, got {other}"),
    };
    let want = [-1.0, -1.0, 0.0, -1.0, -2.0];
    for (got, w) in items.iter().zip(want) {
        assert!((f(got) - w).abs() < TOL, "{a}");
    }
    // Bit-identical across executors.
    let bits = |v: &Value| match v {
        Value::Array(xs) => xs.iter().map(|x| f(x).to_bits()).collect::<Vec<_>>(),
        other => panic!("expected array, got {other}"),
    };
    assert_eq!(bits(&a), bits(&b));
}

#[test]
fn odd_y_expectations_are_deterministic() {
    let (a1, _) = run_both(7);
    let (a2, b2) = run_both(7);
    assert_eq!(a1.to_string(), a2.to_string());
    assert_eq!(a2.to_string(), b2.to_string());
}
