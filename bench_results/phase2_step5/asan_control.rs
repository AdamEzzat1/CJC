//! Each call is safe Rust; AddressSanitizer must stop all of them.
use cjc_runtime::{complex::ComplexF64, tensor_simd::*, ObjectSlab};
#[test]
fn slab() {
    let mut s = ObjectSlab::new();
    let r = s.alloc(String::from("a string that lives on the heap"));
    let lent: &String = s.get(r).unwrap();
    *s.get_mut::<String>(r).unwrap() = Box::new(0);
    println!("{lent}");
}
#[test]
fn axpy_write() { let mut c = vec![0.0; 4]; simd_axpy(&mut c, &vec![1.0; 64], 2.0, 64); std::hint::black_box(c); }
#[test]
fn binop_read() { std::hint::black_box(simd_binop(&vec![1.0; 64], &vec![1.0; 4], BinOp::Add)); }
#[test]
fn qubit() {
    let o = ComplexF64::ONE;
    let mut a = vec![o; 8];
    cjc_quantum::kernels::apply_single_qubit(&mut a, 3, [[o, o], [o, o]]);
    std::hint::black_box(a);
}
