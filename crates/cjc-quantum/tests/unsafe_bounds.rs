//! Safe functions must not let a bad argument reach the raw-pointer kernels
//! (docs/journal/0014-coverage-archive-memory.md).

use std::panic::catch_unwind;

use cjc_quantum::{gates::Gate, kernels, statevector::Statevector};
use cjc_runtime::complex::ComplexF64;

const ID: [[ComplexF64; 2]; 2] =
    [[ComplexF64::ONE, ComplexF64::ZERO], [ComplexF64::ZERO, ComplexF64::ONE]];

#[test]
fn kernels_reject_qubits_outside_the_state() {
    let amps = || vec![ComplexF64::ONE; 8];
    assert!(catch_unwind(|| kernels::apply_single_qubit(&mut amps(), 3, ID)).is_err());
    assert!(catch_unwind(|| kernels::apply_cnot(&mut amps(), 0, 3)).is_err());
    assert!(catch_unwind(|| kernels::apply_swap(&mut amps(), 5, 1)).is_err());
    assert!(catch_unwind(|| kernels::apply_toffoli(&mut amps(), 0, 1, 40)).is_err());
    assert!(catch_unwind(|| kernels::apply_cz(&mut amps(), 3, 0)).is_err());
    assert!(catch_unwind(|| kernels::apply_single_qubit(&mut vec![ComplexF64::ONE; 6], 2, ID)).is_err());
    kernels::apply_toffoli(&mut amps(), 2, 0, 1);
}

#[test]
fn a_gate_on_one_qubit_twice_is_an_error() {
    let mut sv = Statevector::new(3);
    for g in [Gate::CNOT(1, 1), Gate::SWAP(0, 0), Gate::CZ(2, 2), Gate::Toffoli(0, 1, 0)] {
        assert!(g.apply(&mut sv).is_err(), "{g}");
    }
    assert_eq!(sv.amplitudes, Statevector::new(3).amplitudes);
}
