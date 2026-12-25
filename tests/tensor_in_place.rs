//! `+ - * /` on tensors write into a temporary when they can (`cjc_runtime::tensor_arith`). That must
//! never change a bit of the result, nor any tensor that the program still has.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use cjc_runtime::schedule::{force_schedule, ForcedSchedule};
use cjc_runtime::tensor::Tensor;
use cjc_runtime::tensor_arith::{number, tensors, Side};
use cjc_runtime::tensor_simd::{binop_assign, BinOp};

/// Counts the allocations of each thread.
struct Counting;

thread_local!(static ALLOCATIONS: Cell<usize> = const { Cell::new(0) });

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|n| n.set(n.get() + 1));
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        System.dealloc(p, layout)
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

const OPS: [BinOp; 4] = [BinOp::Add, BinOp::Sub, BinOp::Mul, BinOp::Div];

fn scalar(x: f64, y: f64, op: BinOp) -> f64 {
    match op {
        BinOp::Add => x + y,
        BinOp::Sub => x - y,
        BinOp::Mul => x * y,
        BinOp::Div => x / y,
    }
}

/// By bits; all NaNs count as one (ADR-0062).
fn bits(t: &Tensor) -> Vec<u64> {
    t.to_vec().iter().map(|x| if x.is_nan() { u64::MAX } else { x.to_bits() }).collect()
}

fn address(t: &Tensor) -> *const f64 {
    t.buffer.borrow_data().as_ptr()
}

/// A tensor whose buffer nobody else holds, with special values among the elements.
fn fresh(n: usize, seed: usize) -> Tensor {
    const SPECIAL: [f64; 9] =
        [0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, f64::MAX, f64::MIN_POSITIVE, 5e-324, -1.0];
    let element = |i: usize| match (i * 7 + seed * 5) % 13 {
        k if k < 9 => SPECIAL[k],
        _ => ((i * 7919 + seed * 104_729) % 1000) as f64 / 7.0 - 60.0,
    };
    Tensor::from_vec((0..n).map(element).collect(), &[n]).unwrap()
}

#[test]
fn every_way_to_store_the_result_gives_the_same_bits() {
    // Around the vector width, the unit of the schedule and the parallel threshold.
    for n in [0, 1, 3, 4, 5, 200, 4096, 100_000, 102_401] {
        for op in OPS {
            let (a, b) = (fresh(n, 1), fresh(n, 2));
            let want: Vec<f64> = a.to_vec().iter().zip(b.to_vec()).map(|(x, y)| scalar(*x, y, op)).collect();
            let want = bits(&Tensor::from_vec(want, &[n]).unwrap());
            let copy = |t: &Tensor| Tensor::from_vec(t.to_vec(), &[n]).unwrap();
            for (l, r) in [(a.clone(), b.clone()), (copy(&a), b.clone()), (a.clone(), copy(&b)), (copy(&a), copy(&b))] {
                assert_eq!(bits(&tensors(l, r, op).unwrap()), want, "{n} {op:?}");
            }
            for s in [2.5, 0.0, -0.0, f64::INFINITY, f64::NAN] {
                for side in [Side::Left, Side::Right] {
                    let f = |x: &f64| if side == Side::Right { scalar(*x, s, op) } else { scalar(s, *x, op) };
                    let want = bits(&Tensor::from_vec(a.to_vec().iter().map(f).collect(), &[n]).unwrap());
                    for t in [a.clone(), copy(&a)] {
                        assert_eq!(bits(&number(t, s, op, side)), want, "{n} {op:?} {s} {side:?}");
                    }
                }
            }
        }
    }
}

/// The threads and the order in which they write are the machine's choice (ADR-0060).
#[test]
fn the_schedule_does_not_change_the_result() {
    let n = 100_000 + 17; // above the parallel threshold, and not a whole number of units
    let (a, b) = (fresh(n, 1).to_vec(), fresh(n, 2).to_vec());
    let run = |op, side, schedule| {
        let mut out = a.clone();
        force_schedule(schedule);
        binop_assign(&mut out, &b, op, side);
        force_schedule(None);
        bits(&Tensor::from_vec(out, &[n]).unwrap())
    };
    for op in OPS {
        for side in [Side::Left, Side::Right] {
            let value = |(x, y): (&f64, &f64)| if side == Side::Left { scalar(*x, *y, op) } else { scalar(*y, *x, op) };
            let want = bits(&Tensor::from_vec(a.iter().zip(&b).map(value).collect(), &[n]).unwrap());
            assert_eq!(run(op, side, None), want, "{op:?} {side:?}");
            for (workers, seed) in [(1, 1), (3, 2), (16, 3)] {
                let schedule = ForcedSchedule { workers, seed, max_delay_us: 20 };
                assert_eq!(run(op, side, Some(schedule)), want, "{op:?} {side:?} {schedule:?}");
            }
        }
    }
}

#[test]
fn a_tensor_that_is_still_held_keeps_its_elements() {
    let matrix = |seed| fresh(12, seed).reshape(&[3, 4]).unwrap();
    for op in OPS {
        let (a, b) = (matrix(1), matrix(2));
        let (a_before, b_before) = (bits(&a), bits(&b));
        let row = a.slice(&[(0, 1), (0, 4)]).unwrap();
        let _ = tensors(a.clone(), b.clone(), op).unwrap();
        let _ = tensors(a.clone(), a.clone(), op).unwrap();
        let _ = tensors(matrix(3), b.clone(), op).unwrap();
        let _ = tensors(a.clone(), matrix(3), op).unwrap();
        let _ = tensors(a.transpose(), b.transpose(), op).unwrap();
        let _ = tensors(row.clone(), fresh(4, 1).reshape(&[1, 4]).unwrap(), op).unwrap();
        let _ = tensors(row.broadcast_to(&[3, 4]).unwrap(), b.clone(), op).unwrap();
        for side in [Side::Left, Side::Right] {
            let _ = number(a.clone(), 3.0, op, side);
            let _ = number(a.transpose(), 3.0, op, side);
            let _ = number(row.clone(), 3.0, op, side);
        }
        assert_eq!(bits(&a), a_before, "{op:?}");
        assert_eq!(bits(&b), b_before, "{op:?}");
    }
}

/// A view that is the only owner of its buffer: nobody would notice a write, but the elements are
/// not where the kernel would put them, or the buffer holds more than the tensor.
#[test]
fn views_give_the_right_elements() {
    let matrix = |seed| fresh(12, seed).reshape(&[3, 4]).unwrap();
    let square = |seed| fresh(9, seed).reshape(&[3, 3]).unwrap();
    type Make = Box<dyn Fn(usize) -> Tensor>;
    let views: Vec<(&str, Make)> = vec![
        ("transpose", Box::new(move |s| square(s).transpose())),
        ("plain", Box::new(square)),
        ("first rows", Box::new(move |s| matrix(s).slice(&[(0, 2), (0, 4)]).unwrap())),
        ("last rows", Box::new(move |s| matrix(s).slice(&[(1, 3), (0, 4)]).unwrap())),
        ("columns", Box::new(move |s| matrix(s).slice(&[(0, 2), (0, 4)]).unwrap().transpose())),
        ("broadcast", Box::new(move |s| fresh(3, s).broadcast_to(&[3, 3]).unwrap())),
        ("one element", Box::new(|s| fresh(1, s + 3))),
        ("row", Box::new(|s| fresh(3, s).reshape(&[1, 3]).unwrap())),
        ("column", Box::new(|s| fresh(3, s).reshape(&[3, 1]).unwrap())),
    ];
    let mut pairs = 0;
    for (left, l) in &views {
        for (right, r) in &views {
            for op in OPS {
                let plain = |t: Tensor| Tensor::from_vec(t.to_vec(), t.shape()).unwrap();
                // Both operands held, so this is the ordinary path.
                let (a, b) = (plain(l(1)), plain(r(2)));
                let want = tensors(a.clone(), b.clone(), op);
                let got = tensors(l(1), r(2), op);
                match (want, got) {
                    (Ok(want), Ok(got)) => {
                        pairs += 1;
                        assert_eq!(got.shape(), want.shape(), "{left} {op:?} {right}");
                        assert_eq!(bits(&got), bits(&want), "{left} {op:?} {right}");
                        assert!(got.is_contiguous(), "{left} {op:?} {right}");
                        assert_eq!(got.buffer.len(), got.len(), "{left} {op:?} {right}");
                    }
                    (Err(want), Err(got)) => assert_eq!(want.to_string(), got.to_string()),
                    (want, got) => panic!("{left} {op:?} {right}: {:?} {:?}", want.is_ok(), got.is_ok()),
                }
            }
        }
        for op in OPS {
            let a = l(1);
            let want: Vec<f64> = a.to_vec().iter().map(|x| scalar(2.0, *x, op)).collect();
            let got = number(l(1), 2.0, op, Side::Left);
            assert_eq!(bits(&got), bits(&Tensor::from_vec(want, a.shape()).unwrap()), "{left} {op:?}");
            assert_eq!(got.buffer.len(), got.len(), "{left} {op:?}");
        }
    }
    assert!(pairs > 100, "{pairs}");
}

#[test]
fn a_temporary_receives_the_result() {
    for op in OPS {
        let held = fresh(6, 9);
        let t = fresh(6, 1);
        let p = address(&t);
        assert_eq!(address(&tensors(t, held.clone(), op).unwrap()), p, "left {op:?}");
        let t = fresh(6, 1);
        let p = address(&t);
        assert_eq!(address(&tensors(held.clone(), t, op).unwrap()), p, "right {op:?}");
        let (t, u) = (fresh(6, 1), fresh(6, 2));
        let p = [address(&t), address(&u)];
        assert!(p.contains(&address(&tensors(t, u, op).unwrap())), "both {op:?}");
        for side in [Side::Left, Side::Right] {
            let t = fresh(6, 1);
            let p = address(&t);
            assert_eq!(address(&number(t, 3.0, op, side)), p, "number {op:?}");
        }
    }
}

fn run_both(src: &str) -> Vec<String> {
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(!diags.has_errors(), "{src}");
    let mut eval = cjc_eval::Interpreter::new(1);
    eval.exec(&program).unwrap();
    let (_, mir) = cjc_mir_exec::run_program_with_executor(&program, 1).unwrap();
    let (_, opt) = cjc_mir_exec::run_program_optimized_with_executor(&program, 1).unwrap();
    assert_eq!(eval.output, mir.output, "{src}");
    assert_eq!(eval.output, opt.output, "{src}");
    eval.output
}

/// Every way that a program can hold a tensor while an expression uses it.
#[test]
fn programs_keep_their_tensors() {
    let out = run_both(
        r#"
struct Box { t: Any }
let g: Any = Tensor.from_vec([1.0, 2.0], [2]);
fn global() -> Any { g }
fn same(x: Any) -> Any { x }
fn add_one(x: Any) -> Any { x + 1.0 }
fn main() {
    let a: Any = Tensor.from_vec([1.0, 2.0], [2]);
    let arr = [a, a];
    let tup = (a, 1);
    let b = Box { t: a };
    let f = |x: Any| x * a;
    print(global() + 1.0, same(a) * 5.0, add_one(a) - a);
    print(arr[0] + 1.0, arr[1] * a, 2.0 - tup.0, b.t / 2.0);
    print(f(a) + 1.0, (if true { a } else { b.t }) + 1.0, a + a, (a + a) * (a + a));
    let mut c: Any = a;
    c = c + 1.0;
    let d = c;
    c = c * c - d;
    c += d;
    print(c, d);
    print(a, g, arr[0], tup.0, b.t, f(a));
}
"#,
    );
    let last = out.last().unwrap();
    assert_eq!(out.len(), 5);
    assert_eq!(last.matches("[1.0, 2.0]").count(), 5, "{last}");
    assert!(last.contains("[1.0, 4.0]"), "{last}");
    assert!(out[3].contains("[4.0, 9.0]") && out[3].contains("[2.0, 3.0]"), "{}", out[3]);
}

/// Allocations of `r = <expr>` in a loop, per iteration.
fn allocations(expr: &str, eval: bool) -> f64 {
    let run = |n: usize| {
        let src = format!(
            "fn main() {{ let a: Any = Tensor.ones([8]); let b: Any = Tensor.ones([8]); let c: Any = Tensor.ones([8]); \
             let mut r: Any = a; let mut i = 0; while i < {n} {{ r = {expr}; i = i + 1; }} print(r, a, b, c); }}"
        );
        let (program, _) = cjc_parser::parse_source(&src);
        let before = ALLOCATIONS.get();
        if eval {
            cjc_eval::Interpreter::new(1).exec(&program).unwrap();
        } else {
            cjc_mir_exec::run_program_with_executor(&program, 1).unwrap();
        }
        ALLOCATIONS.get() - before
    };
    (run(3000) - run(1000)) as f64 / 2000.0
}

#[test]
fn a_chain_allocates_one_tensor() {
    let base = allocations("0", true);
    for (expr, count) in [
        ("a", 0.0),
        ("a * b", 2.0), // the data and its handle
        ("a * b + c", 2.0),
        ("a * b + c - a / b", 4.0),
        ("a - (b * c)", 2.0),
        ("1.0 - a * 2.0 / 3.0 + c", 2.0),
    ] {
        assert!((allocations(expr, false) - count).abs() < 0.1, "MIR {expr}: {}", allocations(expr, false));
        // The AST executor allocates for other reasons too, the same for every expression here.
        let eval = allocations(expr, true) - base;
        assert!((eval - count).abs() < 0.1, "eval {expr}: {eval}");
    }
}
