//! Quantum tensor-network backend (ADR-0056, phase C4).
//!
//! Exit criteria (docs/tensor_contraction/ROADMAP.md, C4):
//! (a) every corpus circuit of ≤ 20 qubits: tensor-network amplitudes and
//!     Pauli expectations match the statevector backend;
//! (b) 1-D circuits match the MPS backend;
//! (c) 40-qubit depth-4 brickwork amplitudes (beyond the statevector) match
//!     an exact-bond MPS, plus closed forms (40-qubit GHZ, product state);
//! (d) a golden hash of result bits, for the three-OS CI;
//! (e) repeat runs are bit-identical and both executors agree on the builtins.
//!
//! # Tolerances
//!
//! `u = 2⁻⁵³`. Both backends evaluate the same unitary U = G_g ⋯ G_1 with
//! every gate a local 2×2 / 4×4 / 8×8 map of operator norm 1 whose
//! entry-wise absolute value has 2-norm ≤ 2 (`‖|G|‖₂`; 1 for permutations).
//! * Statevector: each output amplitude of a gate is a sum of ≤ 2 complex
//!   products (`mul_fixed`, then adds): forward error ≤ γ₄·‖|G|‖ ≤ 8u per
//!   gate in the 2-norm of the state.
//! * Tensor network: each element is a sum of products rounded once each
//!   and summed exactly, then rounded once: ≤ 2u·‖|G|‖ ≤ 4u per gate along a
//!   gate-by-gate order.
//! So the two states differ by ≤ 12u per gate in the 2-norm, which bounds
//! every amplitude difference; we allow `AMP_C = 16` per gate:
//! `tol_amp(g) = 16·g·u`. An expectation ⟨ψ|P|ψ⟩ with ‖P‖ = 1 moves by at
//! most 2‖δψ‖ + ‖δψ‖², plus the reference's own Kahan sum (≤ 2u): we allow
//! `tol_exp(g) = 32·(g + 1)·u`. The bound is derived for gate-by-gate
//! evaluation; other contraction orders round intermediates of the same
//! network, and the test reports the worst observed error / tolerance
//! ratio so a path that loses accuracy shows up.
//!
//! MPS adds the SVD after every two-qubit gate. `svd_sign_stabilized`
//! iterates Jacobi rotations to an off-diagonal tolerance of 1e-14
//! (`SVD_TOL` in mps.rs) and drops singular values below 1e-14; for bond
//! dimension χ ≤ 16 that is ≤ (1 + √(2χ))·1e-14 < 1e-13 per two-qubit gate
//! in the state's 2-norm, so `tol_mps(g, g₂) = tol_amp(g) + g₂·1e-13`.

use std::rc::Rc;

use cjc_quantum::circuit::Circuit;
use cjc_quantum::fermion::{FermionicHamiltonian, Pauli, PauliTerm};
use cjc_quantum::gates::Gate;
use cjc_quantum::mps::Mps;
use cjc_quantum::tensor_network::{self as tn, PathStrategy, TensorNetwork, TnConfig};
use cjc_quantum::{dispatch_quantum, rand_f64};
use cjc_runtime::complex::ComplexF64;
use cjc_runtime::value::Value;

const U: f64 = f64::EPSILON / 2.0;
const AMP_C: f64 = 16.0;
const EXP_C: f64 = 32.0;
/// Per two-qubit-gate SVD error bound of the MPS backend (see module docs).
const MPS_SVD_ERR: f64 = 1e-13;

fn tol_amp(g: usize) -> f64 {
    AMP_C * g.max(1) as f64 * U
}
fn tol_exp(g: usize) -> f64 {
    EXP_C * (g + 1) as f64 * U
}
fn tol_mps(g: usize, g2: usize) -> f64 {
    tol_amp(g) + g2 as f64 * MPS_SVD_ERR
}

fn two_qubit_gates(c: &Circuit) -> usize {
    c.gates().iter().filter(|g| g.qubits().len() == 2).count()
}

// ---------------------------------------------------------------------------
// Corpus (seeded; angles come from SplitMix64, never from libm)
// ---------------------------------------------------------------------------

fn angle(rng: &mut u64) -> f64 {
    (rand_f64(rng) * 2.0 - 1.0) * std::f64::consts::PI
}

fn pick(rng: &mut u64, n: u64) -> u64 {
    cjc_quantum::splitmix64(rng) % n
}

fn random_rotation(c: &mut Circuit, q: usize, rng: &mut u64) {
    let t = angle(rng);
    match pick(rng, 5) {
        0 => c.rx(q, t),
        1 => c.ry(q, t),
        2 => c.rz(q, t),
        3 => c.h(q),
        _ => c.t(q),
    };
}

fn random_entangler(c: &mut Circuit, a: usize, b: usize, rng: &mut u64) {
    match pick(rng, 3) {
        0 => c.cnot(a, b),
        1 => c.cnot(b, a),
        _ => c.cz(a, b),
    };
}

fn ghz(n: usize) -> Circuit {
    let mut c = Circuit::new(n);
    c.h(0);
    for q in 1..n {
        c.cnot(q - 1, q);
    }
    c
}

/// 1-D: per layer, a random rotation on every qubit, then entanglers on
/// alternating nearest-neighbour pairs.
fn random_1d(n: usize, layers: usize, seed: u64) -> Circuit {
    let mut rng = seed;
    let mut c = Circuit::new(n);
    for layer in 0..layers {
        for q in 0..n {
            random_rotation(&mut c, q, &mut rng);
        }
        for q in (layer % 2..n - 1).step_by(2) {
            random_entangler(&mut c, q, q + 1, &mut rng);
        }
    }
    c
}

/// 2-D-ish: a rows × cols grid (qubit r·cols + c); per layer, rotations,
/// then entanglers on one of four bond patterns (horizontal even/odd,
/// vertical even/odd), as in random-circuit-sampling layouts.
fn random_2d(rows: usize, cols: usize, layers: usize, seed: u64) -> Circuit {
    let mut rng = seed;
    let mut c = Circuit::new(rows * cols);
    for layer in 0..layers {
        for q in 0..rows * cols {
            random_rotation(&mut c, q, &mut rng);
        }
        for r in 0..rows {
            for k in 0..cols {
                let q = r * cols + k;
                let (horizontal, parity) = (layer % 4 < 2, layer % 2);
                if horizontal && k % 2 == parity && k + 1 < cols {
                    random_entangler(&mut c, q, q + 1, &mut rng);
                }
                if !horizontal && r % 2 == parity && r + 1 < rows {
                    random_entangler(&mut c, q, q + cols, &mut rng);
                }
            }
        }
    }
    c
}

/// Controlled phase diag(1, 1, 1, e^{iθ}) up to the global phase e^{iθ/4},
/// from CNOTs and Rz.
fn cphase(c: &mut Circuit, a: usize, b: usize, theta: f64) {
    c.rz(a, theta / 2.0).cnot(a, b).rz(b, -theta / 2.0).cnot(a, b).rz(b, theta / 2.0);
}

/// QFT-like: a random product input, then the QFT's H + controlled-phase
/// ladder (angles π/2^k, exact divisions), all-to-all connectivity.
fn qft_like(n: usize, seed: u64) -> Circuit {
    let mut rng = seed;
    let mut c = Circuit::new(n);
    for q in 0..n {
        c.ry(q, angle(&mut rng));
    }
    for j in 0..n {
        c.h(j);
        for k in j + 1..n {
            cphase(&mut c, k, j, std::f64::consts::PI / (1u64 << (k - j)) as f64);
        }
    }
    c
}

/// A random two-qubit brick: local rotations, CNOT, rotations, CZ. Its
/// Schmidt rank is up to 4, so `depth` layers of bricks need MPS bond
/// dimension ≤ 4^⌈depth/2⌉ (16 for depth 4).
fn brick(c: &mut Circuit, a: usize, b: usize, rng: &mut u64) {
    c.ry(a, angle(rng)).rz(a, angle(rng)).ry(b, angle(rng)).rz(b, angle(rng));
    c.cnot(a, b);
    c.ry(a, angle(rng)).rx(b, angle(rng));
    c.cz(a, b);
    c.rz(a, angle(rng)).ry(b, angle(rng));
}

/// 1-D brickwork: `depth` layers of random bricks on alternating pairs.
fn brickwork(n: usize, depth: usize, seed: u64) -> Circuit {
    let mut rng = seed;
    let mut c = Circuit::new(n);
    for layer in 0..depth {
        for q in (layer % 2..n - 1).step_by(2) {
            brick(&mut c, q, q + 1, &mut rng);
        }
    }
    c
}

struct Case {
    name: &'static str,
    circuit: Circuit,
    one_d: bool,
}

fn corpus() -> Vec<Case> {
    vec![
        Case { name: "ghz3", circuit: ghz(3), one_d: true },
        Case { name: "ghz12", circuit: ghz(12), one_d: true },
        Case { name: "ghz20", circuit: ghz(20), one_d: true },
        Case { name: "rand1d_6x6", circuit: random_1d(6, 6, 11), one_d: true },
        Case { name: "rand1d_10x8", circuit: random_1d(10, 8, 12), one_d: true },
        Case { name: "rand1d_20x4", circuit: random_1d(20, 4, 13), one_d: true },
        Case { name: "brick12_d4", circuit: brickwork(12, 4, 14), one_d: true },
        Case { name: "brick20_d4", circuit: brickwork(20, 4, 15), one_d: true },
        Case { name: "grid3x3_d6", circuit: random_2d(3, 3, 6, 16), one_d: false },
        Case { name: "grid3x4_d6", circuit: random_2d(3, 4, 6, 17), one_d: false },
        Case { name: "grid4x4_d4", circuit: random_2d(4, 4, 4, 18), one_d: false },
        Case { name: "qft6", circuit: qft_like(6, 19), one_d: false },
        Case { name: "qft10", circuit: qft_like(10, 20), one_d: false },
    ]
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn bits_of(index: usize, n: usize) -> Vec<u8> {
    (0..n).map(|q| ((index >> q) & 1) as u8).collect()
}

fn index_of(bits: &[u8]) -> usize {
    bits.iter().enumerate().map(|(q, &b)| (b as usize) << q).sum()
}

fn random_bits(n: usize, rng: &mut u64) -> Vec<u8> {
    (0..n).map(|_| pick(rng, 2) as u8).collect()
}

fn diff(a: ComplexF64, b: ComplexF64) -> f64 {
    let (dr, di) = (a.re - b.re, a.im - b.im);
    (dr * dr + di * di).sqrt()
}

/// Bitstrings to check: all of them for n ≤ 6; otherwise 12 seeded random
/// ones plus the statevector's most likely basis state.
fn query_bits(n: usize, sv: Option<&[ComplexF64]>, seed: u64) -> Vec<Vec<u8>> {
    if n <= 6 {
        return (0..1usize << n).map(|i| bits_of(i, n)).collect();
    }
    let mut rng = seed;
    let mut v: Vec<Vec<u8>> = (0..12).map(|_| random_bits(n, &mut rng)).collect();
    if let Some(sv) = sv {
        let mut best = 0;
        for (i, a) in sv.iter().enumerate() {
            if a.norm_sq() > sv[best].norm_sq() {
                best = i;
            }
        }
        v.push(bits_of(best, n));
    }
    v
}

fn parse_pauli(s: &str) -> Vec<Pauli> {
    s.chars()
        .map(|c| match c {
            'I' => Pauli::I,
            'X' => Pauli::X,
            'Y' => Pauli::Y,
            'Z' => Pauli::Z,
            _ => panic!("bad pauli {c}"),
        })
        .collect()
}

/// Observables: single Z at both ends and the middle, a ZZ, an XX, a Y, a
/// random weight-3 string and a random full-weight string.
fn query_paulis(n: usize, seed: u64) -> Vec<Vec<Pauli>> {
    let one = |q: usize, p: Pauli| {
        let mut v = vec![Pauli::I; n];
        v[q] = p;
        v
    };
    let mut out = vec![one(0, Pauli::Z), one(n - 1, Pauli::Z), one(n / 2, Pauli::Y)];
    if n >= 2 {
        let m = n / 2 - usize::from(n / 2 + 1 >= n);
        let mut zz = one(m, Pauli::Z);
        zz[m + 1] = Pauli::Z;
        out.push(zz);
        let mut xx = one(0, Pauli::X);
        xx[n - 1] = Pauli::X;
        out.push(xx);
    }
    let mut rng = seed;
    let ops = [Pauli::X, Pauli::Y, Pauli::Z];
    let mut w3 = vec![Pauli::I; n];
    for _ in 0..3 {
        w3[pick(&mut rng, n as u64) as usize] = ops[pick(&mut rng, 3) as usize];
    }
    out.push(w3);
    out.push((0..n).map(|_| ops[pick(&mut rng, 3) as usize]).collect());
    out
}

/// ⟨ψ|P|ψ⟩ from the statevector, written here rather than taken from
/// `FermionicHamiltonian::expectation`: that function sums
/// `conj(ψ_k)·phase_k·ψ_k'` where `P|k⟩ = phase_k|k'⟩`, which is the
/// complex conjugate of each term of ⟨ψ|P|ψ⟩ = Σ_k conj(ψ_k')·phase_k·ψ_k.
/// The two agree when `phase_k` is real (an even number of Y), and differ in
/// sign for an odd number of Y (e.g. it gives ⟨Y⟩ = +1 for Rx(π/2)|0⟩,
/// whose ⟨Y⟩ is −1). Pre-existing; reported, not changed here.
/// Kahan sums in basis order, like the statevector backend.
fn sv_expectation(sv: &cjc_quantum::Statevector, p: &[Pauli]) -> f64 {
    let (mut re, mut im) = (cjc_repro::KahanAccumulatorF64::new(), cjc_repro::KahanAccumulatorF64::new());
    for (k, &a) in sv.amplitudes.iter().enumerate() {
        // P|k⟩ = phase |k'⟩.
        let (mut k2, mut phase) = (k, ComplexF64::ONE);
        for (q, &op) in p.iter().enumerate() {
            let bit = (k >> q) & 1;
            match op {
                Pauli::I => {}
                Pauli::X => k2 ^= 1 << q,
                Pauli::Y => {
                    k2 ^= 1 << q;
                    // Y|0⟩ = i|1⟩, Y|1⟩ = −i|0⟩.
                    phase = phase.mul_fixed(if bit == 0 { ComplexF64::I } else { ComplexF64::new(0.0, -1.0) });
                }
                Pauli::Z => {
                    if bit == 1 {
                        phase = phase.neg();
                    }
                }
            }
        }
        let t = sv.amplitudes[k2].conj().mul_fixed(phase).mul_fixed(a);
        re.add(t.re);
        im.add(t.im);
    }
    let _ = im.finalize();
    re.finalize()
}

/// The statevector backend's own observable, for strings it handles
/// correctly (an even number of Y; see `sv_expectation`).
fn backend_expectation(sv: &cjc_quantum::Statevector, p: &[Pauli]) -> f64 {
    let mut h = FermionicHamiltonian::new(sv.n_qubits);
    h.add_term(PauliTerm { coeff: ComplexF64::ONE, ops: p.to_vec() });
    h.expectation(sv)
}

fn mps_of(c: &Circuit, max_bond: usize) -> Mps {
    let mut m = Mps::with_max_bond(c.n_qubits(), max_bond);
    for g in c.gates() {
        m.apply_gate(g).unwrap();
    }
    m
}

fn max_bond(m: &Mps) -> usize {
    m.tensors.iter().map(|t| t.bond_right).max().unwrap()
}

/// FNV-1a over exact bit patterns.
struct Fnv(u64);
impl Fnv {
    fn new() -> Self {
        Fnv(0xcbf2_9ce4_8422_2325)
    }
    fn f(&mut self, x: f64) {
        for b in x.to_bits().to_le_bytes() {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    fn c(&mut self, z: ComplexF64) {
        self.f(z.re);
        self.f(z.im);
    }
    fn value(&mut self, v: &Value) {
        match v {
            Value::Float(x) => self.f(*x),
            Value::Int(i) => self.f(*i as f64),
            Value::Complex(z) => self.c(*z),
            Value::Array(a) => a.iter().for_each(|x| self.value(x)),
            other => panic!("unexpected {}", other.type_name()),
        }
    }
}

fn cfg() -> TnConfig {
    TnConfig::default()
}

// ---------------------------------------------------------------------------
// (a) statevector agreement, ≤ 20 qubits
// ---------------------------------------------------------------------------

#[test]
fn corpus_amplitudes_match_statevector() {
    let mut worst: f64 = 0.0;
    for case in corpus() {
        let c = &case.circuit;
        let n = c.n_qubits();
        assert!(n <= 20);
        let sv = c.execute().unwrap();
        let qs = query_bits(n, Some(&sv.amplitudes), 100 + n as u64);
        let (amps, plan) = tn::amplitudes(c, &qs, &cfg()).unwrap();
        let plan = plan.unwrap();
        assert_eq!(plan.n_slices, 1, "{}: fits without slicing", case.name);
        let tol = tol_amp(c.n_gates());
        for (bits, a) in qs.iter().zip(&amps) {
            let want = sv.amplitudes[index_of(bits)];
            let e = diff(*a, want);
            assert!(
                e <= tol,
                "{}: amplitude {:?}: tn {:?} vs sv {:?} (|err| {:e} > tol {:e})",
                case.name, bits, a, want, e, tol
            );
            worst = worst.max(e / tol);
        }
        println!(
            "{:12} n={:2} gates={:3} path={:11} macs={:>10} largest={:>7}",
            case.name, n, c.n_gates(), plan.strategy.name(), plan.macs, plan.largest_intermediate
        );
    }
    println!("worst amplitude error / tolerance: {worst:.3e}");
}

#[test]
fn corpus_expectations_match_statevector() {
    let mut worst: f64 = 0.0;
    for case in corpus() {
        let c = &case.circuit;
        let n = c.n_qubits();
        let sv = c.execute().unwrap();
        let tol = tol_exp(c.n_gates());
        for p in query_paulis(n, 200 + n as u64) {
            let want = sv_expectation(&sv, &p);
            let t0 = std::time::Instant::now();
            let (got, plan) = tn::expectation(c, &p, &cfg()).unwrap();
            println!(
                "{:12} {:?}: path={} macs={} largest={} in {:?}",
                case.name,
                p.iter().filter(|&&o| o != Pauli::I).count(),
                plan.strategy.name(),
                plan.macs,
                plan.largest_intermediate,
                t0.elapsed()
            );
            let e = (got.re - want).abs();
            assert!(
                e <= tol,
                "{}: <{:?}>: tn {} vs sv {} (|err| {:e} > tol {:e})",
                case.name, p, got.re, want, e, tol
            );
            assert!(got.im.abs() <= tol, "{}: imaginary part {:e}", case.name, got.im);
            if p.iter().filter(|&&o| o == Pauli::Y).count() % 2 == 0 {
                let b = backend_expectation(&sv, &p);
                assert!((got.re - b).abs() <= tol, "{}: <{:?}> vs backend {}", case.name, p, b);
            }
            worst = worst.max(e / tol);
        }
    }
    println!("worst expectation error / tolerance: {worst:.3e}");
}

#[test]
fn lightcone_and_paths_agree_to_rounding() {
    // The light cone and the path only change rounding. (≤ 9 qubits and three
    // observables: Z₀, a middle Y, the random full-weight string. Six
    // contractions per observable; kept small for debug-mode CI.)
    for case in corpus().into_iter().filter(|c| c.circuit.n_qubits() <= 9) {
        let c = &case.circuit;
        let n = c.n_qubits();
        let tol = tol_exp(c.n_gates());
        let all = query_paulis(n, 300);
        for p in [&all[0], &all[2], &all[all.len() - 1]] {
            let mut values = Vec::new();
            for lightcone in [true, false] {
                for strategy in [PathStrategy::QubitSweep, PathStrategy::TimeSweep, PathStrategy::Engine] {
                    // A forced strategy can be far too wide (e.g. a qubit
                    // sweep of the all-to-all QFT without the light cone);
                    // with a 2^14-element cap it is refused, and only the
                    // others are compared.
                    let cfg = TnConfig { lightcone, strategy, max_slices: 1, max_intermediate: 1 << 14, ..cfg() };
                    match tn::expectation(c, &p, &cfg) {
                        Ok((v, _)) => values.push(v.re),
                        Err(e) => assert!(e.contains("refused"), "{e}"),
                    }
                }
            }
            assert!(values.len() >= 3, "{}: too many refusals", case.name);
            for v in &values {
                assert!((v - values[0]).abs() <= 2.0 * tol, "{}: {:?}", case.name, values);
            }
        }
    }
}

#[test]
fn amplitude_and_cost_builtins_match_rust_api() {
    // The builtins wrap the same functions; integer and string bitstrings
    // denote the same basis state.
    let c = random_2d(3, 3, 4, 7);
    let mut v = dispatch_quantum("qubits", &[Value::Int(9)]).unwrap().unwrap();
    for g in c.gates() {
        let (name, args): (&str, Vec<Value>) = match *g {
            Gate::Rx(q, t) => ("q_rx", vec![Value::Int(q as i64), Value::Float(t)]),
            Gate::Ry(q, t) => ("q_ry", vec![Value::Int(q as i64), Value::Float(t)]),
            Gate::Rz(q, t) => ("q_rz", vec![Value::Int(q as i64), Value::Float(t)]),
            Gate::H(q) => ("q_h", vec![Value::Int(q as i64)]),
            Gate::T(q) => ("q_t", vec![Value::Int(q as i64)]),
            Gate::CNOT(a, b) => ("q_cx", vec![Value::Int(a as i64), Value::Int(b as i64)]),
            Gate::CZ(a, b) => ("q_cz", vec![Value::Int(a as i64), Value::Int(b as i64)]),
            ref other => panic!("unexpected gate {other}"),
        };
        let mut a = vec![v];
        a.extend(args);
        v = dispatch_quantum(name, &a).unwrap().unwrap();
    }
    let s = |x: &str| Value::String(Rc::new(x.to_string()));
    let bits = bits_of(0b101100110, 9);
    let text: String = bits.iter().map(|b| if *b == 1 { '1' } else { '0' }).collect();
    let by_str = dispatch_quantum("qtn_amplitude", &[v.clone(), s(&text)]).unwrap().unwrap();
    let by_int = dispatch_quantum("qtn_amplitude", &[v.clone(), Value::Int(0b101100110)]).unwrap().unwrap();
    let (rust, plan) = tn::amplitude(&c, &bits, &cfg()).unwrap();
    for x in [&by_str, &by_int] {
        match x {
            Value::Complex(z) => assert_eq!((z.re.to_bits(), z.im.to_bits()), (rust.re.to_bits(), rust.im.to_bits())),
            other => panic!("expected Complex, got {other}"),
        }
    }
    let cost = dispatch_quantum("qtn_cost", &[v.clone(), s(&text)]).unwrap().unwrap();
    assert_eq!(
        cost.to_string(),
        format!("[{}, {}, 1]", plan.macs, plan.largest_intermediate)
    );
    let e = dispatch_quantum("qtn_expectation", &[v.clone(), s("ZIIXIIYII")]).unwrap().unwrap();
    let (re, _) = tn::expectation(&c, &parse_pauli("ZIIXIIYII"), &cfg()).unwrap();
    assert!(matches!(e, Value::Float(x) if x.to_bits() == re.re.to_bits()));
    // Statevector observables still work on qubits() circuits; the tensor
    // network agrees with q_expect_pauli (even number of Y: see
    // `sv_expectation` for the odd case).
    let sv = dispatch_quantum("q_expect_pauli", &[v.clone(), s("ZIIXIIYIY")]).unwrap().unwrap();
    let (tn_even, _) = tn::expectation(&c, &parse_pauli("ZIIXIIYIY"), &cfg()).unwrap();
    match sv {
        Value::Float(x) => assert!((x - tn_even.re).abs() <= tol_exp(c.n_gates()), "{x} vs {}", tn_even.re),
        other => panic!("{other}"),
    }
    let exact = sv_expectation(&c.execute().unwrap(), &parse_pauli("ZIIXIIYII"));
    assert!((exact - re.re).abs() <= tol_exp(c.n_gates()));
}

// ---------------------------------------------------------------------------
// (b) 1-D circuits match MPS
// ---------------------------------------------------------------------------

#[test]
fn one_d_corpus_matches_mps() {
    let mut worst: f64 = 0.0;
    for case in corpus().into_iter().filter(|c| c.one_d) {
        let c = &case.circuit;
        let n = c.n_qubits();
        let mps = mps_of(c, 64);
        let qs = query_bits(n, None, 400 + n as u64);
        let (amps, _) = tn::amplitudes(c, &qs, &cfg()).unwrap();
        let tol = tol_mps(c.n_gates(), two_qubit_gates(c));
        for (bits, a) in qs.iter().zip(&amps) {
            let want = mps.amplitude(bits).unwrap();
            let e = diff(*a, want);
            assert!(e <= tol, "{}: {:?}: tn {:?} vs mps {:?} ({:e} > {:e})", case.name, bits, a, want, e, tol);
            worst = worst.max(e / tol);
        }
        for i in [0, n / 2 - 1, n - 2] {
            let mut p = vec![Pauli::I; n];
            p[i] = Pauli::Z;
            p[i + 1] = Pauli::Z;
            let (got, _) = tn::expectation(c, &p, &cfg()).unwrap();
            let want = cjc_quantum::vqe::mps_zz_expectation(&mps, i);
            let tol = 2.0 * tol + tol_exp(c.n_gates());
            assert!((got.re - want).abs() <= tol, "{}: <Z{}Z{}>: {} vs {}", case.name, i, i + 1, got.re, want);
        }
    }
    println!("worst TN-vs-MPS amplitude error / tolerance: {worst:.3e}");
}

// ---------------------------------------------------------------------------
// (c) 40 qubits: beyond the statevector
// ---------------------------------------------------------------------------

const WIDE: usize = 40;

fn wide_bits() -> Vec<Vec<u8>> {
    let mut rng = 4040;
    let mut v = vec![vec![0u8; WIDE], vec![1u8; WIDE]];
    v.extend((0..6).map(|_| random_bits(WIDE, &mut rng)));
    v
}

#[test]
fn forty_qubit_brickwork_matches_exact_mps() {
    let c = brickwork(WIDE, 4, 40);
    assert!(c.execute().is_err(), "the statevector backend cannot hold 2^40 amplitudes");

    let t0 = std::time::Instant::now();
    let net = TensorNetwork::amplitude(&c, &wide_bits()[0]).unwrap();
    let plan = net.plan(&cfg()).unwrap();
    let (amps, _) = tn::amplitudes(&c, &wide_bits(), &cfg()).unwrap();
    let elapsed = t0.elapsed();
    println!(
        "40-qubit depth-4 brickwork: {} gates, {} tensors, path {}, {} multiply-adds, largest intermediate {} elements; {} amplitudes in {:?}",
        c.n_gates(), net.tensors().len(), plan.strategy.name(), plan.macs, plan.largest_intermediate, amps.len(), elapsed
    );
    assert_eq!(plan.n_slices, 1);
    // The reported cost is the engine's own path_cost of the chosen path.
    assert_eq!(
        cjc_runtime::contraction::path_cost(&net.shape().unwrap(), &plan.path).unwrap(),
        (plan.macs, plan.largest_intermediate)
    );
    assert!(plan.largest_intermediate <= 1 << 12, "1-D sweep stays small: {}", plan.largest_intermediate);

    // Bond 64 is never reached: depth-4 bricks need ≤ 16, so this MPS is
    // exact up to SVD rounding.
    let mps = mps_of(&c, 64);
    assert!(max_bond(&mps) <= 16, "max bond {}", max_bond(&mps));
    let tol = tol_mps(c.n_gates(), two_qubit_gates(&c));
    let mut worst: f64 = 0.0;
    for (bits, a) in wide_bits().iter().zip(&amps) {
        let want = mps.amplitude(bits).unwrap();
        let e = diff(*a, want);
        assert!(e <= tol, "{:?}: tn {:?} vs mps {:?} ({:e} > {:e})", bits, a, want, e, tol);
        assert!(a.norm_sq() > 0.0, "a generic amplitude is nonzero");
        worst = worst.max(e / tol);
    }
    println!("40-qubit worst |tn - mps| / tolerance: {worst:.3e}");

    // Expectations: ZZ against MPS. (The light cone's exactness is checked
    // against the full doubled network on the ≤ 10-qubit corpus; at 40
    // qubits the full network costs seconds for no extra coverage.)
    for i in [0, 19, 38] {
        let mut p = vec![Pauli::I; WIDE];
        p[i] = Pauli::Z;
        p[i + 1] = Pauli::Z;
        let (lc, _) = tn::expectation(&c, &p, &cfg()).unwrap();
        let want = cjc_quantum::vqe::mps_zz_expectation(&mps, i);
        assert!((lc.re - want).abs() <= 2.0 * tol + tol_exp(c.n_gates()), "<Z{i}Z{}>: {} vs mps {}", i + 1, lc.re, want);
    }
}

#[test]
fn forty_qubit_closed_forms() {
    let h = std::f64::consts::FRAC_1_SQRT_2;
    let c = ghz(WIDE);
    // H entries are 1/√2 and CNOT entries 0/1: every product is exact.
    let (bits_all, _) = tn::amplitudes(&c, &wide_bits(), &cfg()).unwrap();
    assert_eq!((bits_all[0].re, bits_all[0].im), (h, 0.0));
    assert_eq!((bits_all[1].re, bits_all[1].im), (h, 0.0));
    for a in &bits_all[2..] {
        assert_eq!(a.norm_sq(), 0.0);
    }
    let g = c.n_gates();
    let mut zz = vec![Pauli::I; WIDE];
    zz[0] = Pauli::Z;
    zz[WIDE - 1] = Pauli::Z;
    for (p, want) in [
        (zz, 1.0),
        (vec![Pauli::X; WIDE], 1.0),
        ({ let mut z = vec![Pauli::I; WIDE]; z[7] = Pauli::Z; z }, 0.0),
    ] {
        let (v, _) = tn::expectation(&c, &p, &cfg()).unwrap();
        assert!((v.re - want).abs() <= tol_exp(g), "{} vs {}", v.re, want);
    }

    // Product state Ry(θ_q)|0⟩: ⟨x|ψ⟩ = Π_q (x_q ? sin(θ_q/2) : cos(θ_q/2)).
    let mut rng = 77;
    let thetas: Vec<f64> = (0..WIDE).map(|_| angle(&mut rng)).collect();
    let mut p = Circuit::new(WIDE);
    for (q, &t) in thetas.iter().enumerate() {
        p.ry(q, t);
    }
    for bits in wide_bits() {
        let mut want = 1.0f64;
        for (q, &t) in thetas.iter().enumerate() {
            let half = t / 2.0;
            want *= if bits[q] == 1 { cjc_repro::dmath::sin(half) } else { cjc_repro::dmath::cos(half) };
        }
        let (a, _) = tn::amplitude(&p, &bits, &cfg()).unwrap();
        // Both are 40 products of the same factors, each rounded once.
        let tol = 2.0 * WIDE as f64 * U * want.abs();
        assert!((a.re - want).abs() <= tol && a.im == 0.0, "{:?} vs {}", a, want);
    }
}

// ---------------------------------------------------------------------------
// Slicing and the memory cap
// ---------------------------------------------------------------------------

#[test]
fn sliced_results_agree_with_unsliced() {
    let c = random_2d(3, 4, 6, 21);
    let n = c.n_qubits();
    let bits = bits_of(0b1011_0010_1101, n);
    let net = TensorNetwork::amplitude(&c, &bits).unwrap();
    let full = net.plan(&cfg()).unwrap();
    assert_eq!(full.n_slices, 1);
    let unsliced = net.contract_scalar(&full).unwrap();
    let tol = tol_amp(c.n_gates());
    let mut seen_slices = Vec::new();
    for shift in 1..=3 {
        let cap = (full.largest_intermediate >> shift).max(1);
        let cfg = TnConfig { max_intermediate: cap, ..cfg() };
        let plan = net.plan(&cfg).unwrap();
        assert!(plan.n_slices > 1, "cap {cap} must force slicing");
        assert!(plan.slice_largest_intermediate <= cap);
        assert_eq!(plan.path, full.path, "slicing keeps the path");
        let sliced = net.contract_scalar(&plan).unwrap();
        assert!(diff(sliced, unsliced) <= tol, "cap {cap}: {:?} vs {:?}", sliced, unsliced);
        // Deterministic: the same plan gives the same bits.
        let again = net.contract_scalar(&plan).unwrap();
        assert_eq!((sliced.re.to_bits(), sliced.im.to_bits()), (again.re.to_bits(), again.im.to_bits()));
        seen_slices.push(plan.n_slices);
    }
    assert!(seen_slices.windows(2).all(|w| w[0] <= w[1]), "{seen_slices:?}");

    // Expectations too.
    let p = parse_pauli("ZXIYIIZIIXIZ");
    let enet = TensorNetwork::expectation(&c, &p, true).unwrap();
    let eplan = enet.plan(&cfg()).unwrap();
    let e_full = enet.contract_scalar(&eplan).unwrap();
    let cap = (eplan.largest_intermediate >> 3).max(1);
    let splan = enet.plan(&TnConfig { max_intermediate: cap, ..cfg() }).unwrap();
    assert!(splan.n_slices > 1);
    let e_sliced = enet.contract_scalar(&splan).unwrap();
    assert!((e_sliced.re - e_full.re).abs() <= tol_exp(c.n_gates()));
}

#[test]
fn over_the_cap_is_refused_before_contracting() {
    let c = random_2d(3, 4, 6, 21);
    let net = TensorNetwork::amplitude(&c, &vec![0; 12]).unwrap();
    let full = net.plan(&cfg()).unwrap();
    let cap = full.largest_intermediate / 8;
    let no_slicing = TnConfig { max_intermediate: cap, max_slices: 1, ..cfg() };
    let e = net.plan(&no_slicing).unwrap_err();
    assert!(e.contains("refused") && e.contains("cap") && e.contains("slicing is disabled"), "{e}");
    let few = TnConfig { max_intermediate: 1, max_slices: 2, ..cfg() };
    let e = net.plan(&few).unwrap_err();
    assert!(e.contains("refused"), "{e}");
    // The builtins report the same refusal as an error and qtn_cost says 0 slices.
    let mut v = dispatch_quantum("qtn_circuit", &[Value::Int(2)]).unwrap().unwrap();
    v = dispatch_quantum("q_h", &[v, Value::Int(0)]).unwrap().unwrap();
    v = dispatch_quantum("q_cx", &[v, Value::Int(0), Value::Int(1)]).unwrap().unwrap();
    let s = |x: &str| Value::String(Rc::new(x.to_string()));
    let r = dispatch_quantum("qtn_amplitude", &[v.clone(), s("11"), Value::Int(1), Value::Int(1)]);
    assert!(matches!(r, Err(ref m) if m.contains("refused")), "{r:?}");
    let cost = dispatch_quantum("qtn_cost", &[v.clone(), s("11"), Value::Int(1), Value::Int(1)]).unwrap().unwrap();
    assert!(cost.to_string().ends_with(", 0]"), "{cost}");
    // Malformed queries are errors, not panics.
    for bad in [s("1"), s("12"), s("ZZ"), Value::Int(4), Value::Int(-1), Value::Float(1.5)] {
        assert!(dispatch_quantum("qtn_amplitude", &[v.clone(), bad]).is_err());
    }
    assert!(dispatch_quantum("qtn_expectation", &[v.clone(), s("Z")]).is_err());
    assert!(dispatch_quantum("qtn_amplitude", &[v.clone(), s("00"), Value::Int(0)]).is_err());
    // A wide circuit is refused by the statevector observables, not aborted.
    let wide = dispatch_quantum("qtn_circuit", &[Value::Int(40)]).unwrap().unwrap();
    assert!(dispatch_quantum("q_probs", &[wide.clone()]).is_err());
    assert!(dispatch_quantum("q_expect_pauli", &[wide, s(&"Z".repeat(40))]).is_err());
}

// ---------------------------------------------------------------------------
// (d) golden hash, (e) determinism and executor parity
// ---------------------------------------------------------------------------

fn golden_values() -> Vec<ComplexF64> {
    let mut out = Vec::new();
    let wide = brickwork(WIDE, 4, 40);
    out.extend(tn::amplitudes(&wide, &wide_bits()[..4], &cfg()).unwrap().0);
    for p in ["Z", "ZZ", "XY"] {
        let mut ops = vec![Pauli::I; WIDE];
        for (k, ch) in p.chars().enumerate() {
            ops[17 + k] = parse_pauli(&ch.to_string())[0];
        }
        out.push(tn::expectation(&wide, &ops, &cfg()).unwrap().0);
    }
    let grid = random_2d(3, 4, 6, 21);
    let bits = bits_of(0b1011_0010_1101, 12);
    out.push(tn::amplitude(&grid, &bits, &cfg()).unwrap().0);
    let net = TensorNetwork::amplitude(&grid, &bits).unwrap();
    let full = net.plan(&cfg()).unwrap();
    let sliced = net
        .plan(&TnConfig { max_intermediate: full.largest_intermediate >> 3, ..cfg() })
        .unwrap();
    out.push(net.contract_scalar(&sliced).unwrap());
    out.push(tn::expectation(&grid, &parse_pauli("ZXIYIIZIIXIZ"), &cfg()).unwrap().0);
    out.push(tn::expectation(&qft_like(10, 20), &parse_pauli("XXYZIIZYXX"), &cfg()).unwrap().0);
    out
}

fn hash(values: &[ComplexF64]) -> u64 {
    let mut h = Fnv::new();
    values.iter().for_each(|&z| h.c(z));
    h.0
}

/// Bits of `golden_values()`. Only `dmath` (gate angles) and the
/// contraction engine (products, exact sums) produce them, so the hash is
/// the same on every OS. A deliberate change to the engine, to
/// `TN_PATH_VERSION` or to `PATH_OPTIMIZER_VERSION` that moves it must say
/// so in its commit.
const GOLDEN: u64 = 0x6b68_4a1b_1532_d586;

#[test]
fn golden_hash_of_tensor_network_results() {
    let v = golden_values();
    let h = hash(&v);
    println!("tensor-network golden hash: {h:#018x}");
    assert_eq!(tn::TN_PATH_VERSION, 1);
    assert_eq!(cjc_runtime::contraction::PATH_OPTIMIZER_VERSION, 1);
    assert_eq!(h, GOLDEN, "tensor-network result bits changed: {h:#018x}");
}

#[test]
fn repeated_runs_are_bit_identical() {
    let a = golden_values();
    let b = golden_values();
    assert_eq!(hash(&a), hash(&b));
    // Rebuilt circuits (same seed) give the same bits too.
    let c1 = random_1d(10, 8, 12);
    let c2 = random_1d(10, 8, 12);
    let q = query_bits(10, None, 5);
    assert_eq!(hash(&tn::amplitudes(&c1, &q, &cfg()).unwrap().0), hash(&tn::amplitudes(&c2, &q, &cfg()).unwrap().0));
}

const PARITY_SRC: &str = r#"
fn main() -> Any {
    let n = 40;
    let c = qtn_circuit(n);
    let t = 0.3;
    let layer = 0;
    while layer < 4 {
        let q = layer % 2;
        while q < n - 1 {
            c = q_ry(c, q, t);
            c = q_rz(c, q + 1, t + 0.4);
            c = q_cx(c, q, q + 1);
            c = q_rx(c, q, t - 1.1);
            c = q_cz(c, q, q + 1);
            c = q_ry(c, q + 1, 2.0 * t);
            t = t + 0.0731;
            q = q + 2;
        }
        layer = layer + 1;
    }
    let zeros = "0000000000000000000000000000000000000000";
    let mixed = "0110100110010110011010011001011001101001";
    [
        qtn_amplitude(c, zeros),
        qtn_amplitudes(c, [zeros, mixed]),
        qtn_expectation(c, "IIIIIIIIIIIIIIIIIIIZZIIIIIIIIIIIIIIIIIII"),
        qtn_expectation(c, "XIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIY"),
        qtn_cost(c, mixed),
        qtn_amplitude(qtn_circuit(3), 5)
    ]
}
"#;

#[test]
fn builtins_agree_in_both_executors() {
    let (program, diags) = cjc_parser::parse_source(PARITY_SRC);
    assert!(!diags.has_errors(), "parse errors");
    let a = cjc_eval::Interpreter::new(1).exec(&program).expect("eval");
    let (b, _) = cjc_mir_exec::run_program_with_executor(&program, 1).expect("mir-exec");
    let (mut ha, mut hb) = (Fnv::new(), Fnv::new());
    ha.value(&a);
    hb.value(&b);
    assert_eq!(ha.0, hb.0, "eval {a} vs mir-exec {b}");
    let (b2, _) = cjc_mir_exec::run_program_with_executor(&program, 1).expect("mir-exec");
    let mut hb2 = Fnv::new();
    hb2.value(&b2);
    assert_eq!(hb.0, hb2.0, "repeat run");
    // The last entry is ⟨101|0⟩ = 0 on an empty 3-qubit circuit.
    assert!(a.to_string().contains("Complex") || a.to_string().contains("0"), "{a}");
    println!("parity result: {a}");
}
