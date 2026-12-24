//! Runs [`cjc_mir::regcode`]: one loop, one window of registers per call, no `Value`s.

use cjc_mir::regcode::{Func, Op, Ty, REGISTERS};
use cjc_repro::dmath::{int_pow, DetMath};
use cjc_runtime::{call_stack::depth_error, Value};

use crate::MirExecError;

/// The registers of all active calls. Kept between runs, so a run does not allocate.
#[derive(Default)]
pub struct Stack {
    registers: Vec<u64>,
    callers: Vec<Caller>,
}

/// Where to continue when a call returns.
struct Caller {
    func: usize,
    pc: usize,
    base: usize,
    /// The register that receives the result.
    d: u8,
}

/// The arguments as bit patterns, or `None` if their number or types are not those of `func`.
pub fn encode(func: &Func, args: &[Value]) -> Option<Vec<u64>> {
    if args.len() != func.params.len() {
        return None;
    }
    let one = |(ty, arg): (&Ty, &Value)| match (ty, arg) {
        (Ty::I64, Value::Int(v)) => Some(*v as u64),
        (Ty::F64, Value::Float(v)) => Some(v.to_bits()),
        (Ty::Bool, Value::Bool(v)) => Some(*v as u64),
        _ => None,
    };
    func.params.iter().zip(args).map(one).collect()
}

pub fn decode(ty: Ty, bits: u64) -> Value {
    match ty {
        Ty::I64 => Value::Int(bits as i64),
        Ty::F64 => Value::Float(f64::from_bits(bits)),
        Ty::Bool => Value::Bool(bits != 0),
    }
}

/// The window that starts at `base`. Its length is fixed, so a `u8` index needs no check.
fn window(registers: &mut Vec<u64>, base: usize) -> &mut [u64; REGISTERS] {
    let end = base + REGISTERS;
    if registers.len() < end {
        registers.resize(end.max(2 * registers.len()), 0);
    }
    (&mut registers[base..end]).try_into().expect("the slice has REGISTERS elements")
}

/// Run `funcs[entry]`. `depth` is the number of active calls including this one; a call beyond
/// `max_depth` is the interpreter's `E8003`.
pub fn run(
    funcs: &[Func],
    entry: usize,
    args: &[u64],
    stack: &mut Stack,
    mut depth: usize,
    max_depth: usize,
) -> Result<u64, MirExecError> {
    let Stack { registers, callers } = stack;
    // An earlier run that failed leaves its callers behind.
    callers.clear();
    // The arguments of one call, between two windows that may overlap.
    let mut passed: Vec<u64> = Vec::new();

    let (mut func, mut pc, mut base) = (entry, 0, 0);
    let mut f = &funcs[func];
    let mut w = window(registers, base);
    for (reg, arg) in f.param_regs.iter().zip(args) {
        w[*reg as usize] = *arg;
    }

    loop {
        let i = f.code[pc];
        pc += 1;
        let (d, a, b) = (i.d as usize, i.a as usize, i.b as usize);
        macro_rules! int {
            (|$x:ident, $y:ident| $e:expr) => {{
                let ($x, $y) = (w[a] as i64, w[b] as i64);
                w[d] = $e as u64;
            }};
        }
        macro_rules! float {
            (|$x:ident, $y:ident| $e:expr) => {{
                let ($x, $y) = (f64::from_bits(w[a]), f64::from_bits(w[b]));
                w[d] = f64::to_bits($e);
            }};
        }
        macro_rules! float_test {
            (|$x:ident, $y:ident| $e:expr) => {{
                let ($x, $y) = (f64::from_bits(w[a]), f64::from_bits(w[b]));
                w[d] = $e as u64;
            }};
        }
        match i.op {
            Op::Const => w[d] = f.consts[i.x as usize],
            Op::Copy => w[d] = w[a],
            Op::ToF64 => w[d] = (w[a] as i64 as f64).to_bits(),

            Op::AddI => int!(|x, y| x.wrapping_add(y)),
            Op::SubI => int!(|x, y| x.wrapping_sub(y)),
            Op::MulI => int!(|x, y| x.wrapping_mul(y)),
            Op::DivI if w[b] == 0 => return Err(crate::division_by_zero()),
            Op::DivI => int!(|x, y| x.wrapping_div(y)),
            Op::ModI if w[b] == 0 => return Err(crate::modulo_by_zero()),
            Op::ModI => int!(|x, y| x.wrapping_rem(y)),
            Op::PowI => int!(|x, y| int_pow(x, y)),
            Op::AndI => int!(|x, y| x & y),
            Op::OrI => int!(|x, y| x | y),
            Op::XorI => int!(|x, y| x ^ y),
            Op::ShlI => int!(|x, y| x.wrapping_shl(y as u32)),
            Op::ShrI => int!(|x, y| x.wrapping_shr(y as u32)),

            Op::AddF => float!(|x, y| x + y),
            Op::SubF => float!(|x, y| x - y),
            Op::MulF => float!(|x, y| x * y),
            Op::DivF => float!(|x, y| x / y),
            Op::ModF => float!(|x, y| x % y),
            Op::PowF => float!(|x, y| x.det_powf(y)),

            Op::EqI => int!(|x, y| (x == y)),
            Op::NeI => int!(|x, y| (x != y)),
            Op::LtI => int!(|x, y| (x < y)),
            Op::LeI => int!(|x, y| (x <= y)),
            Op::EqF => float_test!(|x, y| (x == y)),
            Op::NeF => float_test!(|x, y| (x != y)),
            Op::LtF => float_test!(|x, y| (x < y)),
            Op::LeF => float_test!(|x, y| (x <= y)),

            Op::NegI => w[d] = (w[a] as i64).wrapping_neg() as u64,
            Op::NotI => w[d] = !w[a],
            Op::NegF => w[d] = (-f64::from_bits(w[a])).to_bits(),
            Op::NotB => w[d] = w[a] ^ 1,

            Op::Jump => pc = i.x as usize,
            Op::JumpIf => {
                if w[a] != 0 {
                    pc = i.x as usize;
                }
            }
            Op::JumpIfNot => {
                if w[a] == 0 {
                    pc = i.x as usize;
                }
            }

            Op::Call | Op::TailCall => {
                let site = &f.sites[i.x as usize];
                let callee = site.func as usize;
                passed.clear();
                passed.extend(site.args.iter().map(|r| w[*r as usize]));
                if i.op == Op::Call {
                    if depth >= max_depth {
                        return Err(MirExecError::Coded(
                            cjc_diag::ErrorCode::E8003,
                            depth_error(&funcs[callee].name, max_depth),
                        ));
                    }
                    depth += 1;
                    callers.push(Caller { func, pc, base, d: i.d });
                    base += f.frame;
                    w = window(registers, base);
                }
                func = callee;
                f = &funcs[func];
                pc = 0;
                for (reg, arg) in f.param_regs.iter().zip(&passed) {
                    w[*reg as usize] = *arg;
                }
            }
            Op::Return => {
                let result = w[a];
                let Some(caller) = callers.pop() else { return Ok(result) };
                depth -= 1;
                (func, pc, base) = (caller.func, caller.pc, caller.base);
                f = &funcs[func];
                w = window(registers, base);
                w[caller.d as usize] = result;
            }
        }
    }
}
