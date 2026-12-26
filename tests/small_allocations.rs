//! Broadcasting, method calls and `push` without needless allocations (phase 5 step 6): the same
//! results as before, and a bound on what they allocate.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use cjc_runtime::error::RuntimeError;
use cjc_runtime::tensor::Tensor;
use cjc_runtime::Buffer;

/// Counts the allocations of each thread, and their bytes.
struct Counting;

thread_local!(static ALLOCATED: Cell<(usize, usize)> = const { Cell::new((0, 0)) });

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATED.try_with(|a| a.set((a.get().0 + 1, a.get().1 + layout.size())));
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        System.dealloc(p, layout)
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

fn allocated<T>(run: impl FnOnce() -> T) -> (usize, usize) {
    let before = ALLOCATED.get();
    let result = run();
    let after = ALLOCATED.get();
    drop(result);
    (after.0 - before.0, after.1 - before.1)
}

// -- Broadcasting ------------------------------------------------------------

/// Elements `from`, `from + 1`, ...
fn counting(shape: &[usize], from: usize) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::from_vec((from..from + n).map(|i| i as f64).collect(), shape).unwrap()
}

/// Every index of `shape`, last dimension first.
fn indices(shape: &[usize]) -> Vec<Vec<usize>> {
    shape.iter().fold(vec![vec![]], |all, &n| {
        all.iter().flat_map(|index| (0..n).map(move |i| [&index[..], &[i]].concat())).collect()
    })
}

/// NumPy's rule, or the sizes that do not fit.
fn result_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>, (usize, usize)> {
    let rank = a.len().max(b.len());
    let size = |s: &[usize], d: usize| if d + s.len() < rank { 1 } else { s[d + s.len() - rank] };
    (0..rank)
        .map(|d| match (size(a, d), size(b, d)) {
            (x, y) if x == y => Ok(x),
            (1, y) => Ok(y),
            (x, 1) => Ok(x),
            (x, y) => Err((x, y)),
        })
        .collect()
}

/// `a - b` as it was computed before: a view of each operand, read index by index.
fn check(a: &Tensor, b: &Tensor) {
    let context = || format!("{:?} - {:?}", a.shape(), b.shape());
    let shape = match result_shape(a.shape(), b.shape()) {
        Ok(shape) => shape,
        Err((x, y)) => match a.sub(b) {
            Err(RuntimeError::ShapeMismatch { expected, got }) => {
                return assert_eq!((expected, got), (x, y), "{}", context());
            }
            other => panic!("{}: {other:?}", context()),
        },
    };
    let (va, vb) = (a.broadcast_to(&shape).unwrap(), b.broadcast_to(&shape).unwrap());
    let expected: Vec<f64> =
        indices(&shape).iter().map(|i| va.get(i).unwrap() - vb.get(i).unwrap()).collect();
    let result = a.sub(b).unwrap();
    assert_eq!(result.shape(), shape, "{}", context());
    assert_eq!(result.to_vec(), expected, "{}", context());
    // The strides of the result are right too.
    for (i, x) in indices(&shape).iter().zip(&expected) {
        assert_eq!(result.get(i).unwrap(), *x, "{} at {i:?}", context());
    }
}

/// All pairs of shapes with these sizes up to `rank`.
fn check_all(rank: usize, sizes: &[usize]) {
    let mut shapes = vec![vec![]];
    let mut last = shapes.clone();
    for _ in 0..rank {
        last = last.iter().flat_map(|s| sizes.iter().map(move |&n| [&s[..], &[n]].concat())).collect();
        shapes.extend(last.clone());
    }
    let tensors: Vec<[Tensor; 2]> =
        shapes.iter().map(|s| [counting(s, 1), counting(s, 1000)]).collect();
    for a in &tensors {
        for b in &tensors {
            check(&a[0], &b[1]);
        }
    }
}

#[test]
fn broadcasting_every_pair_of_small_shapes() {
    check_all(3, &[0, 1, 2, 3]);
    check_all(4, &[1, 2]);
}

#[test]
fn broadcasting_views() {
    let square = counting(&[4, 4], 1);
    let views = [
        square.transpose(),
        square.slice(&[(1, 3), (0, 4)]).unwrap(),
        square.slice(&[(1, 4), (2, 3)]).unwrap(),
        square.slice(&[(2, 3), (1, 3)]).unwrap().transpose(),
        counting(&[4, 1], 50).broadcast_to(&[2, 4, 4]).unwrap(),
        counting(&[4], 70),
        counting(&[], 90),
    ];
    for a in &views {
        for b in &views {
            check(a, b);
        }
    }
}

#[test]
fn broadcasting_ranks_around_the_limit_of_the_stack() {
    for rank in 7..=10 {
        let mut a = vec![1; rank];
        let mut b = vec![1; rank];
        (a[0], a[rank - 1], b[0], b[1], b[rank - 2]) = (2, 3, 2, 3, 2);
        check(&counting(&a, 1), &counting(&b, 1000));
        check(&counting(&[2, 3], 1), &counting(&b, 1000));
    }
}

#[test]
fn broadcasting_a_buffer_that_is_too_short_is_an_error() {
    let mut short = counting(&[2, 3], 1);
    short.buffer = Buffer::from_vec(vec![1.0; 5]);
    let row = counting(&[3], 1);
    for (result, side) in [(short.add(&row), "left"), (row.add(&short), "right")] {
        let message = result.unwrap_err().to_string();
        let expected = format!("broadcast binop: {side} operand index 5 out of bounds (buffer len 5)");
        assert!(message.contains(&expected), "{message}");
    }
}

#[test]
fn broadcasting_allocates_only_its_result() {
    // Elements, their handle, strides, and the shape as a list and as the tensor stores it.
    for (a, b) in [(vec![4, 5], vec![5]), (vec![3, 1, 2], vec![4, 1]), (vec![2; 8], vec![])] {
        let (a, b) = (counting(&a, 1), counting(&b, 1));
        assert_eq!(allocated(|| a.add(&b).unwrap()).0, 5, "{:?} + {:?}", a.shape(), b.shape());
    }
    // Elements, their handle, shape and strides.
    assert_eq!(allocated(|| Tensor::zeros(&[2, 3, 4])).0, 4);
}

// -- Programs ----------------------------------------------------------------

/// The output of each executor, which must be the same, and what each allocated.
fn run(src: &str) -> (Vec<String>, [(usize, usize); 2]) {
    let (program, diags) = cjc_parser::parse_source(src);
    assert!(diags.diagnostics.is_empty(), "{:?}", diags.diagnostics);
    let mut eval = cjc_eval::Interpreter::new(1);
    let by_eval = allocated(|| eval.exec(&program).unwrap());
    let mut output = vec![];
    let by_mir = allocated(|| {
        output = cjc_mir_exec::run_program_with_executor(&program, 1).unwrap().1.output;
    });
    assert_eq!(eval.output, output, "{src}");
    (output, [by_eval, by_mir])
}

/// The allocations and bytes of one more turn of a loop around `body`, for each executor.
fn per_turn(setup: &str, body: &str, turns: usize) -> [(f64, f64); 2] {
    let of = |n: usize| {
        run(&format!("fn main() {{ {setup} let mut i = 0; while i < {n} {{ {body} i = i + 1; }} }}")).1
    };
    of(turns); // the first run on a thread also creates its thread-local values
    let (few, many) = (of(turns), of(2 * turns));
    let per = |x: usize, y: usize| (y as f64 - x as f64) / turns as f64;
    [0, 1].map(|e| (per(few[e].0, many[e].0), per(few[e].1, many[e].1)))
}

#[test]
fn a_push_does_not_copy_the_array() {
    let setup = "let mut a: Any = [];";
    for name in ["push", "array_push"] {
        for (count, bytes) in per_turn(setup, &format!("a = {name}(a, i);"), 2048) {
            // A copy of 2,000 values takes more than 100,000 bytes.
            assert!(bytes < 2000.0, "{name}: {count} allocations, {bytes} bytes");
        }
    }
}

#[test]
fn a_pop_or_reverse_does_not_copy_the_array() {
    let setup = "let mut a: Any = []; let mut k = 0; while k < 5000 { a = array_push(a, k); k = k + 1; }";
    for body in ["a = array_pop(a); a = a.1;", "a = array_reverse(a);"] {
        for (count, bytes) in per_turn(setup, body, 1024) {
            assert!(bytes < 2000.0, "{body}: {count} allocations, {bytes} bytes");
        }
    }
}

#[test]
fn a_write_does_not_copy_the_tensor() {
    let setup = "let mut t: Any = Tensor.ones([5000]);";
    // In the second, the receiver of `len` is a temporary, which must not keep the tensor shared.
    for body in ["t = t.set([i], 2.0);", "let n = [i, i, i, i, (if i < 0 { 1 } else { t }).len()]; t = t.set([i], 2.0);"] {
        for (count, bytes) in per_turn(setup, body, 1024) {
            assert!(bytes < 2000.0, "{body}: {count} allocations, {bytes} bytes");
        }
    }
}

#[test]
fn a_method_call_allocates_no_name() {
    let setup = "let t: Any = Tensor.ones([2]); let mut n = 0;";
    let base = per_turn(setup, "n = i;", 64);
    for (executor, with) in ["eval", "MIR"].iter().zip(per_turn(setup, "n = t.len();", 64).iter().zip(base)) {
        assert_eq!(with.0 .0 - with.1 .0, 0.0, "{executor}");
    }
}

#[test]
fn method_names_do_not_mix_when_calls_nest() {
    let src = r#"
struct Point { x: i64 }
struct Line { n: i64 }
impl Point {
    fn next(self: Point) -> i64 { let l = Line { n: self.x }; l.twice() + self.plain() }
    fn plain(self: Point) -> i64 { self.x }
}
impl Line {
    fn twice(self: Line) -> i64 { let p = Point { x: self.n * 2 }; if self.n > 0 { p.plain() } else { 0 - p.next() } }
}
fn main() {
    let p = Point { x: 3 };
    print(p.next(), p.plain(), p.next());
    print(Point.next(p), Line.twice(Line { n: 5 }));
    let t: Any = Tensor.from_vec([1.0, 2.0], [2]);
    print(t.sum() + Tensor.ones([p.plain()]).sum(), t.len());
}
"#;
    assert_eq!(run(src).0, ["9 3 9", "9 10", "6 2"]);
}

#[test]
fn a_failed_method_call_leaves_the_next_one_intact() {
    let (bad, _) = cjc_parser::parse_source("let t: Any = Tensor.ones([2]); t.no_such_method();");
    let (good, _) = cjc_parser::parse_source("print(Tensor.ones([3]).sum());");
    let mut eval = cjc_eval::Interpreter::new(1);
    assert!(eval.exec(&bad).is_err());
    eval.exec(&good).unwrap();
    assert_eq!(eval.output, ["3"]);
    let mut mir = cjc_mir_exec::MirExecutor::new(1);
    assert!(mir.exec(&cjc_mir_exec::lower_to_mir(&bad)).is_err());
    mir.exec(&cjc_mir_exec::lower_to_mir(&good)).unwrap();
    assert_eq!(mir.output, ["3"]);
}

#[test]
fn a_failed_push_leaves_the_array() {
    for (call, message) in [
        ("push(a)", "push requires 2 arguments: array and value"),
        ("push(b, a)", "push requires an Array as first argument"),
    ] {
        let src = format!("let b = 1; let mut a = [1, 2]; a = {call};");
        let (bad, _) = cjc_parser::parse_source(&src);
        let (good, _) = cjc_parser::parse_source("print(a);");
        let mut eval = cjc_eval::Interpreter::new(1);
        assert!(eval.exec(&bad).unwrap_err().to_string().contains(message), "{call}");
        eval.exec(&good).unwrap();
        assert_eq!(eval.output, ["[1, 2]"], "{call}");
        let mut mir = cjc_mir_exec::MirExecutor::new(1);
        assert!(mir.exec(&cjc_mir_exec::lower_to_mir(&bad)).unwrap_err().to_string().contains(message));
        mir.exec(&cjc_mir_exec::lower_to_mir(&good)).unwrap();
        assert_eq!(mir.output, ["[1, 2]"], "{call}");
    }
}
