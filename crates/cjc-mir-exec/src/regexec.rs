//! Runs [`cjc_mir::regcode`]: one loop, one window of registers per call. Calls between compiled
//! functions stay in the loop; any other goes through [`MirExecutor::dispatch_call`].

use std::rc::Rc;

use cjc_ast::{BinOp, UnaryOp};
use cjc_diag::ErrorCode;
use cjc_mir::kinds::Kind;
use cjc_mir::regcode::{Func, Inst, Lit, Op, Ty, REGISTERS};
use cjc_repro::dmath::{int_pow, DetMath};
use cjc_runtime::{builtins, call_stack::depth_error, Value};

use crate::{MirExecError, MirExecResult, MirExecutor};

/// The registers of the active calls of one run. Kept for the next run, so that one does not
/// allocate.
#[derive(Default)]
pub struct Stack {
    raw: Vec<u64>,
    values: Vec<Value>,
    callers: Vec<Caller>,
}

/// Where to continue when a call returns.
struct Caller {
    func: u32,
    pc: u32,
    /// Where its windows start, and whether the one for `Value`s is its own.
    raw: usize,
    values: usize,
    own: bool,
    /// The register that receives the result. The type of the callee says of which set.
    d: u8,
}

fn has_kind(v: &Value, kind: Kind) -> bool {
    match kind {
        Kind::Int => matches!(v, Value::Int(_)),
        Kind::Float => matches!(v, Value::Float(_)),
        Kind::Bool => matches!(v, Value::Bool(_)),
        Kind::Str => matches!(v, Value::String(_)),
        Kind::Tensor => matches!(v, Value::Tensor(_)),
        Kind::Array => matches!(v, Value::Array(_)),
        Kind::Unknown => true,
    }
}

/// The bits of a value that has the type `ty`, which is raw.
fn encode(ty: Ty, v: &Value) -> Option<u64> {
    match (ty, v) {
        (Ty::I64, Value::Int(v)) => Some(*v as u64),
        (Ty::F64, Value::Float(v)) => Some(v.to_bits()),
        (Ty::Bool, Value::Bool(v)) => Some(*v as u64),
        _ => None,
    }
}

fn decode(ty: Ty, bits: u64) -> Value {
    match ty {
        Ty::I64 => Value::Int(bits as i64),
        Ty::F64 => Value::Float(f64::from_bits(bits)),
        Ty::Bool => Value::Bool(bits != 0),
        Ty::Val => unreachable!("not a raw register"),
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

/// The value of register `r`: moved out of a temporary, which is read once, or cloned from a local.
fn take(v: &mut [Value], r: u8, f: &Func) -> Value {
    let r = r as usize;
    if r < f.locals { v[r].clone() } else { std::mem::replace(&mut v[r], Value::Void) }
}

/// Drop what an instruction has read in place, if it is a temporary. Otherwise it would go on
/// sharing its array or tensor, and the next change in place would copy that.
fn release(v: &mut [Value], r: u8, f: &Func) {
    if r as usize >= f.locals {
        v[r as usize] = Value::Void;
    }
}

fn site_values(v: &mut [Value], site: u32, f: &Func) -> Vec<Value> {
    f.sites[site as usize].values.iter().map(|r| take(v, *r, f)).collect()
}

/// The most common instructions on `Value`s, in their most common case: the result is a float.
/// `false`: nothing is done, and [`MirExecutor::value_inst`] must run it. That one can also fail,
/// which makes it slow to enter.
#[inline(always)]
fn quick(i: Inst<u8>, f: &Func, w: &mut [u64; REGISTERS], v: &mut [Value]) -> bool {
    let (d, a, b) = (i.d as usize, i.a as usize, i.b as usize);
    let x = match i.op {
        Op::BinV(op) => {
            let (Value::Float(x), Value::Float(y)) = (&v[a], &v[b]) else { return false };
            match op {
                BinOp::Add => x + y,
                BinOp::Sub => x - y,
                BinOp::Mul => x * y,
                BinOp::Div => x / y,
                _ => return false,
            }
        }
        Op::Index | Op::IndexF => {
            let at = w[b] as i64 as usize;
            let x = match &v[a] {
                Value::Array(items) => match items.get(at) {
                    Some(Value::Float(x)) => *x,
                    _ => return false,
                },
                Value::Tensor(t) if t.ndim() == 1 => match t.get(&[at]) {
                    Ok(x) => x,
                    Err(_) => return false,
                },
                _ => return false,
            };
            release(v, i.a, f);
            if i.op == Op::IndexF {
                w[d] = x.to_bits();
                return true;
            }
            x
        }
        Op::BoxF => f64::from_bits(w[a]),
        Op::UnboxF => {
            let Value::Float(x) = v[a] else { return false };
            w[d] = x.to_bits();
            return true;
        }
        Op::NotInt => return !matches!(v[a], Value::Int(_)),
        _ => return false,
    };
    // In a loop the register holds the float of the last iteration: there is nothing to drop.
    match &mut v[d] {
        Value::Float(old) => *old = x,
        other => *other = Value::Float(x),
    }
    true
}

/// The inferred kind of a value is wrong. That is a bug; going on would give a wrong number.
#[cold]
fn wrong_kind(f: &Func, v: &Value) -> MirExecError {
    MirExecError::Runtime(format!("internal error: unexpected {} in compiled `{}`", v.type_name(), f.name))
}

impl MirExecutor {
    /// Run `name` in register code, if it was compiled and the arguments have the kinds it was
    /// compiled for. `Err(TailCall)` is a call that the caller must run in its place.
    pub(crate) fn run_register_code(&mut self, name: &str, args: &[Value]) -> Option<MirExecResult> {
        let entry = *self.register_code.index.get(name)?;
        let funcs = Rc::clone(&self.register_code.funcs);
        let f = &funcs[entry];
        if args.len() != f.params.len() || !args.iter().zip(&f.params).all(|(a, k)| has_kind(a, *k)) {
            return None;
        }
        // A function that is not compiled may call one that is, so a run can start inside another.
        let mut stack = self.register_code.stacks.pop().unwrap_or_default();
        let w = window(&mut stack.raw, 0);
        let mut regs = f.param_regs.iter();
        for (ty, arg) in f.param_types.iter().zip(args) {
            if ty.raw() {
                // The annotation of a raw parameter was checked above, so this does not fail.
                w[*regs.next()? as usize] = encode(*ty, arg)?;
            } else {
                stack.values.push(arg.clone());
            }
        }
        stack.values.resize(f.values, Value::Void);

        let depth = self.call_depth;
        let result = self.run_registers(&funcs, entry, &mut stack);
        // After an error, what was active is still there.
        self.call_depth = depth;
        stack.callers.clear();
        stack.values.clear();
        self.register_code.stacks.push(stack);
        Some(result)
    }

    /// Run `funcs[entry]`, whose arguments are in the first windows of `stack`.
    fn run_registers(&mut self, funcs: &[Func], entry: usize, stack: &mut Stack) -> MirExecResult {
        let Stack { raw, values, callers } = stack;
        // The arguments of one call, on their way between two windows.
        let mut passed: Vec<u64> = Vec::new();
        let mut passed_values: Vec<Value> = Vec::new();

        let (mut func, mut pc, mut base, mut value_base) = (entry, 0, 0, 0);
        // A function without `Value`s opens no window for them, so that a call of it costs nothing
        // more. `v` is then still the window of a caller.
        let mut own = true;
        // Active calls, this one included. `self.call_depth` is brought up to date when something
        // else runs.
        let mut depth = self.call_depth;
        let mut f = &funcs[func];
        let mut w = window(raw, base);
        let mut v = &mut values[value_base..];

        loop {
            // What the current function returns, if that is not in a raw register.
            let returned: Value = 'run: loop {
                let i = f.code[pc];
                pc += 1;
                let (d, a, b) = (i.d as usize, i.a as usize, i.b as usize);
                macro_rules! int {
                    (|$x:ident, $y:ident| $e:expr) => {{
                        let ($x, $y) = (w[a] as i64, w[b] as i64);
                        w[d] = $e as u64;
                    }};
                }
                // `None` if the result does not fit.
                macro_rules! checked {
                    (|$x:ident, $y:ident| $e:expr) => {{
                        let ($x, $y) = (w[a] as i64, w[b] as i64);
                        match $e {
                            Some(v) => w[d] = v as u64,
                            None => return Err(crate::int_overflow()),
                        }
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

                    Op::AddI => checked!(|x, y| x.checked_add(y)),
                    Op::SubI => checked!(|x, y| x.checked_sub(y)),
                    Op::MulI => checked!(|x, y| x.checked_mul(y)),
                    Op::DivI if w[b] == 0 => return Err(crate::division_by_zero()),
                    Op::DivI => checked!(|x, y| x.checked_div(y)),
                    Op::ModI if w[b] == 0 => return Err(crate::modulo_by_zero()),
                    Op::ModI => int!(|x, y| x.wrapping_rem(y)),
                    Op::PowI => checked!(|x, y| int_pow(x, y)),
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

                    Op::NegI => w[d] = (w[a] as i64).checked_neg().ok_or_else(crate::int_overflow)? as u64,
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

                    Op::Call => {
                        let site = &f.sites[i.x as usize];
                        let callee = &funcs[site.func as usize];
                        if depth >= self.max_call_depth {
                            let text = depth_error(&callee.name, self.max_call_depth);
                            return Err(MirExecError::Coded(ErrorCode::E8003, text));
                        }
                        depth += 1;
                        let window_of_callee = callee.values > 0;
                        if window_of_callee {
                            passed_values.extend(site.values.iter().map(|r| take(v, *r, f)));
                        }
                        let (from, to) = (base, base + f.frame);
                        callers.push(Caller { func: func as u32, pc: pc as u32, raw: base, values: value_base, own, d: i.d });
                        // The arguments are below `to`, so they are not in the new window.
                        if raw.len() < to + REGISTERS {
                            raw.resize(2 * (to + REGISTERS), 0);
                        }
                        let (below, above) = raw.split_at_mut(to);
                        w = above.first_chunk_mut().expect("resized above");
                        let from = &below[from..];
                        for (reg, arg) in callee.param_regs.iter().zip(&site.raw) {
                            w[*reg as usize] = from[*arg as usize];
                        }
                        (func, f, pc, base, own) = (site.func as usize, callee, 0, to, window_of_callee);
                        if own {
                            value_base = values.len();
                            values.append(&mut passed_values);
                            values.resize(value_base + f.values, Value::Void);
                            v = &mut values[value_base..];
                        }
                    }
                    Op::TailCall => {
                        let site = &f.sites[i.x as usize];
                        passed.clear();
                        passed.extend(site.raw.iter().map(|r| w[*r as usize]));
                        passed_values.extend(site.values.iter().map(|r| take(v, *r, f)));
                        func = site.func as usize;
                        f = &funcs[func];
                        pc = 0;
                        for (reg, arg) in f.param_regs.iter().zip(&passed) {
                            w[*reg as usize] = *arg;
                        }
                        if own || f.values > 0 {
                            if own {
                                values.truncate(value_base);
                            }
                            own = true;
                            value_base = values.len();
                            values.append(&mut passed_values);
                            values.resize(value_base + f.values, Value::Void);
                            v = &mut values[value_base..];
                        }
                    }
                    Op::Return => {
                        let result = w[a];
                        let Some(caller) = callers.pop() else { return Ok(decode(f.ret, result)) };
                        depth -= 1;
                        if own {
                            values.truncate(value_base);
                            v = &mut values[caller.values..];
                        }
                        (func, pc) = (caller.func as usize, caller.pc as usize);
                        (base, value_base, own) = (caller.raw, caller.values, caller.own);
                        f = &funcs[func];
                        w = window(raw, base);
                        w[caller.d as usize] = result;
                    }

                    Op::TailCallV => {
                        let name = &f.sites[i.x as usize].name;
                        let args = site_values(v, i.x, f);
                        if callers.is_empty() {
                            return Err(MirExecError::TailCall { name: name.clone(), args });
                        }
                        // It takes the place of this call, which has been counted.
                        self.call_depth = depth;
                        break 'run self.run_function(name, &args)?;
                    }
                    Op::ReturnV => break 'run std::mem::replace(&mut v[a], Value::Void),
                    _ if quick(i, f, w, v) => {}
                    _ => {
                        self.call_depth = depth;
                        if self.value_inst(i, f, w, v)? {
                            pc = i.x as usize;
                        }
                    }
                }
            };

            let ret = f.ret;
            let Some(caller) = callers.pop() else { return Ok(returned) };
            depth -= 1;
            if own {
                values.truncate(value_base);
            }
            let callee = f;
            (func, pc) = (caller.func as usize, caller.pc as usize);
            (base, value_base, own) = (caller.raw, caller.values, caller.own);
            f = &funcs[func];
            w = window(raw, base);
            v = &mut values[value_base..];
            if ret.raw() {
                w[caller.d as usize] = encode(ret, &returned).ok_or_else(|| wrong_kind(callee, &returned))?;
            } else {
                v[caller.d as usize] = returned;
            }
        }
    }

    /// One instruction that has to do with `Value`s; `true` if it jumps. Kept out of
    /// [`Self::run_registers`], which is slower on numbers if it contains all this.
    #[inline(never)]
    fn value_inst(
        &mut self,
        i: Inst<u8>,
        f: &Func,
        w: &mut [u64; REGISTERS],
        v: &mut [Value],
    ) -> Result<bool, MirExecError> {
        let (d, a, b) = (i.d as usize, i.a as usize, i.b as usize);
        macro_rules! unbox {
            ($kind:ident, $x:ident => $bits:expr) => {
                match v[a] {
                    Value::$kind($x) => w[d] = $bits,
                    ref other => return Err(wrong_kind(f, other)),
                }
            };
        }
        match i.op {
            Op::Lit => {
                v[d] = match &f.lits[i.x as usize] {
                    Lit::Str(s) => Value::String(Rc::new(s.clone())),
                    Lit::Na => Value::Na,
                    Lit::Void => Value::Void,
                }
            }
            Op::BoxI => v[d] = Value::Int(w[a] as i64),
            Op::BoxB => v[d] = Value::Bool(w[a] != 0),
            Op::CopyV => v[d] = take(v, i.a, f),
            Op::UnboxI => unbox!(Int, x => x as u64),
            Op::UnboxF => return Err(wrong_kind(f, &v[a])),
            Op::UnboxB => unbox!(Bool, x => x as u64),
            Op::BinV(op) => {
                let (l, r) = (take(v, i.a, f), take(v, i.b, f));
                v[d] = self.binary_values(op, l, r)?;
            }
            Op::NegV => v[d] = self.unary_value(UnaryOp::Neg, take(v, i.a, f))?,
            Op::NotV => v[d] = self.unary_value(UnaryOp::Not, take(v, i.a, f))?,
            Op::BitNotV => v[d] = self.unary_value(UnaryOp::BitNot, take(v, i.a, f))?,
            Op::Index => {
                let x = crate::index_values(&v[a], &Value::Int(w[b] as i64))?;
                release(v, i.a, f);
                v[d] = x;
            }
            Op::IndexF => {
                w[d] = match crate::index_values(&v[a], &Value::Int(w[b] as i64))? {
                    Value::Float(x) => x.to_bits(),
                    x => return Err(wrong_kind(f, &x)),
                };
                release(v, i.a, f);
            }
            Op::IndexV => {
                let x = crate::index_values(&v[a], &v[b])?;
                release(v, i.a, f);
                release(v, i.b, f);
                v[d] = x;
            }
            Op::ToIndex => {
                let Value::Int(x) = v[a] else { return Err(crate::index_not_int(&v[a])) };
                w[d] = x as u64;
            }
            Op::IndexMulti => {
                let at = f.sites[i.x as usize].raw.iter().map(|r| w[*r as usize] as i64 as usize);
                let at: Vec<usize> = at.collect();
                w[d] = crate::multi_index_value(&v[a], &at)?.to_bits();
                release(v, i.a, f);
            }
            Op::IfNot | Op::WhileNot => match &v[a] {
                Value::Bool(true) => {}
                Value::Bool(false) => return Ok(true),
                x => {
                    let what = if i.op == Op::IfNot { "if" } else { "while" };
                    return Err(crate::condition_not_bool(what, x));
                }
            },
            Op::AndV | Op::OrV => {
                let decides = i.op == Op::OrV;
                match v[a] {
                    Value::Bool(x) => return Ok(x == decides),
                    Value::Na => return Ok(true),
                    _ => return Err(crate::logic_not_bool(if decides { "||" } else { "&&" })),
                }
            }
            Op::Array => v[d] = Value::Array(Rc::new(site_values(v, i.x, f))),
            Op::Builtin => {
                let site = &f.sites[i.x as usize];
                // One argument is common, and needs no list.
                let result = if let [one] = site.values[..] {
                    let result = builtins::dispatch_builtin(&site.name, std::slice::from_ref(&v[one as usize]));
                    release(v, one, f);
                    result
                } else {
                    builtins::dispatch_builtin(&site.name, &site_values(v, i.x, f))
                };
                v[d] = match result.map_err(MirExecError::Runtime)? {
                    Some(x) => x,
                    None => unreachable!("`{}` is a builtin without state", site.name),
                };
            }
            Op::CallV => {
                let args = site_values(v, i.x, f);
                v[d] = self.dispatch_call(&f.sites[i.x as usize].name, args)?;
            }
            Op::InPlace => {
                let site = &f.sites[i.x as usize];
                let mut args = Vec::with_capacity(site.values.len() + 1);
                args.push(std::mem::replace(&mut v[d], Value::Void));
                args.extend(site.values.iter().map(|r| take(v, *r, f)));
                v[d] = match builtins::dispatch_builtin_owned(&site.name, &mut args).map_err(MirExecError::Runtime)? {
                    Some(x) => x,
                    None => unreachable!("`{}` is a builtin without state", site.name),
                };
            }
            Op::Method => {
                let (args, receiver) = (site_values(v, i.x, f), take(v, i.a, f));
                v[d] = self.dispatch_method(receiver, &f.sites[i.x as usize].name, args)?;
            }
            // As in `tensor_set`.
            Op::Set => {
                let args = site_values(v, i.x, f);
                if let Value::Tensor(t) = &mut v[d] {
                    let (indices, x) = self.tensor_set_args(&args)?;
                    t.set(&indices, x)?;
                } else {
                    let receiver = std::mem::replace(&mut v[d], Value::Void);
                    v[d] = self.dispatch_method(receiver, "set", args)?;
                }
            }
            Op::Clear => v[d] = Value::Void,
            Op::NotInt => crate::check_float(&v[a], || Some(f.sites[i.x as usize].name.clone()))?,
            op => unreachable!("{op:?} is run by the loop"),
        }
        Ok(false)
    }
}
