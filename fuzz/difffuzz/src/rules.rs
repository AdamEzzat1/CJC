//! CJC's derivative rules at edge inputs, for `oracles/rules.py` (Phase 3 step 4).
//!
//! For each case: the value, the first derivative (`backward`) and the second
//! derivative (`hvp` with direction 1) of one op, as bits. Unary ops take a
//! scalar `x`; `div` and `pow` also take a second operand, fixed per case.
//! Vector cases (softmax, cross-entropy) give the gradient and H e_0.
//! Nothing here is random: the edge points are listed below.

use std::fmt::Write;

use cjc_ad::GradGraph;
use cjc_runtime::Tensor;

use crate::grad::guarded;

/// The edge points: signed zeros, subnormals, ±1, overflow edges of exp, the
/// saturation points of sigmoid and tanh, huge values, infinities and NaN.
pub const POINTS: [f64; 26] = [
    0.0, -0.0, 5e-324, -5e-324, 1e-310, -1e-310, 1e-8, -1e-8, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 20.0, -20.0, 40.0,
    -40.0, 709.0, 710.0, -745.0, -746.0, 1e300, -1e300, f64::INFINITY, f64::NEG_INFINITY,
];

/// Unary ops by the names `oracles/rules.py` uses.
pub const UNARY: [&str; 19] = [
    "exp", "ln", "log2", "sin", "cos", "sqrt", "abs", "neg", "sigmoid", "relu", "tanh", "gelu", "silu", "elu", "selu",
    "clamp", "scalar_mul", "square", "recip",
];

/// Exponents for `pow(x, n)`.
pub const POWERS: [f64; 8] = [0.0, 1.0, 2.0, 3.0, 0.5, -1.0, -0.5, 2.5];

fn t(d: &[f64]) -> Tensor {
    Tensor::from_vec_unchecked(d.to_vec(), &[d.len()])
}

fn hex(x: f64) -> String {
    format!("\"{:016x}\"", x.to_bits())
}

fn hexes(v: &[f64]) -> String {
    let parts: Vec<String> = v.iter().map(|&x| hex(x)).collect();
    format!("[{}]", parts.join(","))
}

/// Value, gradient and H·v of `loss = sum(op(x))` for the graph `build` makes.
fn run(
    xs: &[f64],
    v: &[f64],
    build: &dyn Fn(&mut GradGraph, usize) -> usize,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), String> {
    guarded("rule", || {
        let mut g = GradGraph::new();
        let x = g.parameter(t(xs));
        let y = build(&mut g, x);
        let loss = g.sum(y);
        let value = g.tensor(y).to_vec();
        let (grad, hv) = g.gradient_and_hvp(loss, x, &t(v))?;
        Ok((value, grad.to_vec(), hv.to_vec()))
    })?
}

fn line(out: &mut String, op: &str, arg: Option<f64>, xs: &[f64], r: Result<(Vec<f64>, Vec<f64>, Vec<f64>), String>) {
    let arg = arg.map(hex).unwrap_or_else(|| "null".into());
    let _ = write!(out, "{{\"op\":\"{op}\",\"arg\":{arg},\"x\":{}", hexes(xs));
    let _ = match r {
        Ok((y, d, h)) => writeln!(out, ",\"y\":{},\"d\":{},\"h\":{}}}", hexes(&y), hexes(&d), hexes(&h)),
        Err(e) => writeln!(out, ",\"error\":{:?}}}", e),
    };
}

fn unary(g: &mut GradGraph, op: &str, x: usize) -> usize {
    match op {
        "exp" => g.exp(x),
        "ln" => g.ln(x),
        "log2" => g.log2(x),
        "sin" => g.sin(x),
        "cos" => g.cos(x),
        "sqrt" => g.sqrt(x),
        "abs" => g.abs(x),
        "neg" => g.neg(x),
        "sigmoid" => g.sigmoid(x),
        "relu" => g.relu(x),
        "tanh" => g.tanh_act(x),
        "gelu" => g.gelu(x),
        "silu" => g.silu(x),
        "elu" => g.elu(x),
        "selu" => g.selu(x),
        "clamp" => g.clamp(x, -1.0, 1.0),
        "scalar_mul" => g.scalar_mul(x, 2.0),
        "square" => g.mul(x, x),
        "recip" => {
            let one = g.input(t(&[1.0]));
            g.div(one, x)
        }
        _ => unreachable!("{op}"),
    }
}

/// Every case, one JSON line each.
pub fn all() -> String {
    let mut out = String::new();
    let points: Vec<f64> = POINTS.iter().copied().chain([f64::NAN]).collect();
    for op in UNARY {
        for &x in &points {
            line(&mut out, op, None, &[x], run(&[x], &[1.0], &|g, p| unary(g, op, p)));
        }
    }
    for n in POWERS {
        for &x in &points {
            line(&mut out, "pow", Some(n), &[x], run(&[x], &[1.0], &|g, p| g.pow(p, n)));
        }
    }
    // x / b for fixed b, the numerator's rules.
    for b in [2.0, -0.0, 0.0, f64::INFINITY] {
        for &x in &points {
            line(&mut out, "div_num", Some(b), &[x], run(&[x], &[1.0], &|g, p| {
                let d = g.input(t(&[b]));
                g.div(p, d)
            }));
        }
    }
    // Vectors: softmax and cross-entropy against a fixed target.
    let vectors: [[f64; 3]; 8] = [
        [0.5, -1.0, 2.0],
        [1000.0, 0.0, -1000.0],
        [-1000.0, -1000.0, -1000.0],
        [f64::INFINITY, 0.0, 1.0],
        [f64::NEG_INFINITY, 0.0, 1.0],
        [f64::NAN, 0.0, 1.0],
        [0.0, -0.0, 0.0],
        [1e300, -1e300, 0.0],
    ];
    let target = [0.2, 0.5, 0.3];
    let onehot = [0.0, 1.0, 0.0];
    for z in vectors {
        line(&mut out, "softmax", None, &z, run(&z, &[1.0, 0.0, 0.0], &|g, p| g.softmax(p)));
        for (name, tg) in [("cross_entropy", target), ("cross_entropy_onehot", onehot)] {
            line(&mut out, name, None, &z, run(&z, &[1.0, 0.0, 0.0], &|g, p| {
                let tt = g.input(Tensor::from_vec_unchecked(tg.to_vec(), &[1, 3]));
                let p2 = g.reshape(p, &[1, 3]);
                g.cross_entropy(p2, tt)
            }));
        }
    }
    out
}
