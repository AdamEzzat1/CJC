//! Tier E: random gradient graphs.
//!
//! Each graph is differentiated by CJC in several ways that must agree to the
//! bit (`check`), and written as a case for `oracles/grad.py`, which compares it
//! with PyTorch, JAX and a high-precision reference.

use std::collections::BTreeSet;
use std::fmt::Write;
use std::panic::{catch_unwind, AssertUnwindSafe};

use cjc_ad::pinn::Activation;
use cjc_ad::{GradGraph, GradOp};
use cjc_runtime::Tensor;

use crate::rng::Rng;
use crate::run::{self, Canon, Outcome};

#[derive(Clone, Debug)]
pub struct Leaf {
    pub shape: Vec<usize>,
    pub data: Vec<f64>,
    /// A parameter gets a gradient, an input does not.
    pub param: bool,
}

/// Arguments are node numbers: the leaves first, then the operations in order.
#[derive(Clone, Debug)]
pub struct Node {
    pub op: &'static str,
    pub args: Vec<usize>,
    /// Constants: exponent, factor, bounds, axis, field number.
    pub nums: Vec<f64>,
    /// New shape for `reshape`, indices for `gather`.
    pub dims: Vec<usize>,
    pub act: &'static str,
}

#[derive(Clone, Debug)]
pub struct Graph {
    pub leaves: Vec<Leaf>,
    pub nodes: Vec<Node>,
    /// Gradient of the loss with respect to the last node.
    pub seed: Vec<f64>,
    /// One direction per leaf for a Hessian-vector product (journal 0048);
    /// empty for an input.
    pub dirs: Vec<Vec<f64>>,
}

/// Every operation of `GradGraph`, with its weight.
const OPS: &[(&str, u32)] = &[
    ("add", 4), ("sub", 4), ("mul", 5), ("div", 4), ("neg", 1), ("scalar_mul", 2), ("matmul", 4),
    ("sum", 2), ("mean", 2), ("exp", 2), ("ln", 2), ("log2", 2), ("sin", 2), ("cos", 2), ("sqrt", 2),
    ("pow", 3), ("abs", 2), ("clamp", 2), ("sigmoid", 2), ("relu", 2), ("tanh", 2), ("gelu", 2),
    ("silu", 2), ("elu", 2), ("selu", 2), ("softmax", 3), ("cross_entropy", 3), ("layer_norm", 3),
    ("batch_norm", 2), ("where", 2), ("reshape", 2), ("transpose", 2), ("cat", 3), ("gather", 3),
    ("mlp_layer", 4), ("mlp_layer_matmul", 3), ("struct_field", 2), ("map_lookup", 2),
];

const ACTS: &[(&str, Activation)] = &[
    ("tanh", Activation::Tanh), ("sigmoid", Activation::Sigmoid), ("relu", Activation::Relu),
    ("none", Activation::None), ("gelu", Activation::Gelu), ("silu", Activation::Silu),
    ("elu", Activation::Elu), ("selu", Activation::Selu), ("sin", Activation::SinAct),
];

pub fn op_names() -> impl Iterator<Item = &'static str> {
    OPS.iter().map(|o| o.0)
}

fn tensor(shape: &[usize], data: Vec<f64>) -> Tensor {
    Tensor::from_vec(data, shape).expect("the generator keeps shapes right")
}

struct Maker {
    rng: Rng,
    leaves: Vec<Leaf>,
    nodes: Vec<Node>,
    /// Values so far: leaves and operations are numbered separately until the end.
    g: GradGraph,
    /// Position in `g` -> (is leaf, number).
    kind: Vec<(bool, usize)>,
}

impl Maker {
    fn shape(&mut self) -> Vec<usize> {
        let rank = [1, 2, 3][self.rng.weighted(&[30, 55, 15])];
        (0..rank).map(|_| 1 + self.rng.below(4)).collect()
    }

    fn number(&mut self, positive: bool) -> f64 {
        let unit = (self.rng.next() >> 11) as f64 / (1u64 << 53) as f64;
        let x = match self.rng.weighted(&[60, 12, 10, 8, 6, 4]) {
            0 => (unit - 0.5) * 6.0,
            1 => *self.rng.pick(&[0.0, 0.5, 1.0, -1.0, 2.0, -0.5]),
            2 => (unit - 0.5) * 80.0,
            3 => (unit - 0.5) * 1e-6,
            4 => (unit - 0.5) * 2e3,
            _ => self.rng.below(9) as f64 - 4.0,
        };
        if positive { x.abs() + if x == 0.0 { 0.25 } else { 0.0 } } else { x }
    }

    fn leaf(&mut self, shape: &[usize], positive: bool, param: bool) -> usize {
        let data: Vec<f64> = (0..shape.iter().product()).map(|_| self.number(positive)).collect();
        let t = tensor(shape, data.clone());
        self.kind.push((true, self.leaves.len()));
        self.leaves.push(Leaf { shape: shape.to_vec(), data, param });
        if param { self.g.parameter(t) } else { self.g.input(t) }
    }

    /// An earlier node (recent ones more often) that fits, or a new leaf.
    fn node(&mut self, shape: &[usize], positive: bool, fits: impl Fn(&Tensor) -> bool) -> usize {
        if self.rng.chance(85) {
            let old: Vec<usize> = (0..self.g.len()).filter(|&i| fits(&self.g.tensor(i))).collect();
            if !old.is_empty() {
                let i = if self.rng.chance(60) { old.len() - 1 } else { self.rng.below(old.len()) };
                return old[i];
            }
        }
        let param = self.rng.chance(85);
        self.leaf(shape, positive, param)
    }

    fn any(&mut self) -> usize {
        let s = self.shape();
        self.node(&s, false, |_| true)
    }

    /// A shape that broadcasts with `s`.
    fn partner(&mut self, s: &[usize]) -> Vec<usize> {
        let mut t = s.to_vec();
        for d in t.iter_mut() {
            if self.rng.chance(25) {
                *d = 1;
            }
        }
        if t.len() > 1 && self.rng.chance(25) {
            t.remove(0);
        }
        t
    }

    fn step(&mut self, op: &'static str, alone: bool) {
        let mut n = Node { op, args: vec![], nums: vec![], dims: vec![], act: "" };
        let positive = |t: &Tensor| t.to_vec().iter().all(|&x| x > 1e-9);
        let nonzero = |t: &Tensor| t.to_vec().iter().all(|&x| x.abs() > 1e-3);
        let s = self.shape();
        match op {
            "add" | "sub" | "mul" | "div" => {
                let a = self.any();
                let sa = self.g.tensor(a).shape().to_vec();
                let want = self.partner(&sa);
                let b = self.node(&want, op == "div", |t| {
                    broadcasts(&sa, t.shape()) && (op != "div" || nonzero(t))
                });
                n.args = if op != "div" && self.rng.chance(50) { vec![b, a] } else { vec![a, b] };
            }
            "ln" | "log2" | "sqrt" => n.args = vec![self.node(&s, true, positive)],
            "exp" => n.args = vec![self.node(&s, false, |t| t.to_vec().iter().all(|&x| x < 60.0))],
            "pow" => {
                let a = self.any();
                let p = positive(&self.g.tensor(a));
                n.nums = vec![*self.rng.pick(if p { &[2.0, 3.0, 0.5, -1.0, 1.5, -2.0, 0.0, 1.0] } else { &[2.0, 3.0, 4.0, 1.0, 0.0] })];
                n.args = vec![a];
            }
            "scalar_mul" => {
                n.nums = vec![self.number(false)];
                n.args = vec![self.any()];
            }
            "clamp" => {
                let lo = self.number(false);
                n.nums = vec![lo, lo + self.number(true)];
                n.args = vec![self.any()];
            }
            "matmul" => {
                let two: Vec<usize> = (0..2).map(|_| 1 + self.rng.below(4)).collect();
                let a = self.node(&two, false, |t| t.ndim() == 2);
                let k = self.g.tensor(a).shape()[1];
                let want = [k, 1 + self.rng.below(4)];
                n.args = vec![a, self.node(&want, false, |t| t.ndim() == 2 && t.shape()[0] == k)];
            }
            "transpose" => n.args = vec![self.node(&[2, 3], false, |t| t.ndim() == 2)],
            "batch_norm" => n.args = vec![self.node(&s, false, |_| true)],
            "cross_entropy" => {
                let a = self.any();
                let sa = self.g.tensor(a).shape().to_vec();
                let t = self.leaf(&sa, true, false);
                // Probabilities more often than not; other targets are allowed too.
                if self.rng.chance(60) {
                    let LeafAt(i) = self.leaf_at(t);
                    let k = sa[sa.len() - 1];
                    for row in self.leaves[i].data.chunks_mut(k) {
                        let total: f64 = row.iter().sum();
                        row.iter_mut().for_each(|x| *x /= total);
                    }
                    let d = tensor(&sa, self.leaves[i].data.clone());
                    self.g.set_tensor(t, d);
                }
                n.args = vec![a, t];
            }
            "where" => {
                let a = self.any();
                let sa = self.g.tensor(a).shape().to_vec();
                let b = self.node(&sa, false, |t| t.shape() == sa);
                let c = self.leaf(&sa, false, false);
                let LeafAt(i) = self.leaf_at(c);
                for x in self.leaves[i].data.iter_mut() {
                    *x = f64::from(u8::from(*x > 0.0));
                }
                let t = tensor(&sa, self.leaves[i].data.clone());
                self.g.set_tensor(c, t);
                n.args = vec![c, a, b];
            }
            "reshape" => {
                let a = self.any();
                let size = self.g.tensor(a).shape().iter().product::<usize>();
                let d = *self.rng.pick(&(1..=size).filter(|d| size % d == 0).collect::<Vec<_>>());
                n.dims = if self.rng.chance(30) { vec![size] } else { vec![d, size / d] };
                n.args = vec![a];
            }
            "cat" => {
                let a = self.any();
                let sa = self.g.tensor(a).shape().to_vec();
                let axis = self.rng.below(sa.len());
                n.args = vec![a];
                for _ in 0..1 + self.rng.below(2) {
                    let mut want = sa.clone();
                    want[axis] = 1 + self.rng.below(3);
                    let fits = |t: &Tensor| {
                        t.ndim() == sa.len() && (0..sa.len()).all(|d| d == axis || t.shape()[d] == sa[d])
                    };
                    n.args.push(self.node(&want, false, fits));
                }
                n.nums = vec![axis as f64];
            }
            "gather" => {
                let a = self.any();
                let sa = self.g.tensor(a).shape().to_vec();
                let axis = self.rng.below(sa.len());
                n.dims = (0..1 + self.rng.below(4)).map(|_| self.rng.below(sa[axis])).collect();
                n.nums = vec![axis as f64];
                n.args = vec![a];
            }
            "mlp_layer" | "mlp_layer_matmul" => {
                let x = self.node(&[2, 3], false, |t| t.ndim() == 2);
                let (inner, out) = (self.g.tensor(x).shape()[1], 1 + self.rng.below(4));
                n.args = vec![x, self.leaf(&[out, inner], false, true), self.leaf(&[out], false, true)];
                if op == "mlp_layer_matmul" {
                    let last = 1 + self.rng.below(3);
                    n.args.push(self.leaf(&[out, last], false, true));
                }
                n.act = self.rng.pick(ACTS).0;
            }
            // One of several fields of equal size, stored side by side in the parent.
            "struct_field" | "map_lookup" => {
                let total = 1 + self.rng.below(4);
                let size = total * (1 + self.rng.below(3));
                let a = self.node(&[size], false, |t| t.ndim() == 1 && t.shape()[0] % total == 0);
                n.nums = vec![self.rng.below(total) as f64, total as f64];
                n.args = vec![a];
            }
            _ => n.args = vec![self.any()],
        }
        self.kind.push((false, self.nodes.len()));
        apply(&mut self.g, &n, &n.args);
        self.nodes.push(n);
    }

    fn leaf_at(&self, i: usize) -> LeafAt {
        LeafAt(self.kind[i].1)
    }
}

struct LeafAt(usize);

fn broadcasts(a: &[usize], b: &[usize]) -> bool {
    a.iter().rev().zip(b.iter().rev()).all(|(x, y)| x == y || *x == 1 || *y == 1)
}

/// Adds the operation to `g`; `at` holds its arguments' positions there.
fn apply(g: &mut GradGraph, n: &Node, at: &[usize]) -> usize {
    let act = || ACTS.iter().find(|a| a.0 == n.act).expect("a known activation").1;
    let a = at[0];
    match n.op {
        "add" => g.add(a, at[1]),
        "sub" => g.sub(a, at[1]),
        "mul" => g.mul(a, at[1]),
        "div" => g.div(a, at[1]),
        "matmul" => g.matmul(a, at[1]),
        "neg" => g.neg(a),
        "scalar_mul" => g.scalar_mul(a, n.nums[0]),
        "sum" => g.sum(a),
        "mean" => g.mean(a),
        "exp" => g.exp(a),
        "ln" => g.ln(a),
        "log2" => g.log2(a),
        "sin" => g.sin(a),
        "cos" => g.cos(a),
        "sqrt" => g.sqrt(a),
        "pow" => g.pow(a, n.nums[0]),
        "abs" => g.abs(a),
        "clamp" => g.clamp(a, n.nums[0], n.nums[1]),
        "sigmoid" => g.sigmoid(a),
        "relu" => g.relu(a),
        "tanh" => g.tanh_act(a),
        "gelu" => g.gelu(a),
        "silu" => g.silu(a),
        "elu" => g.elu(a),
        "selu" => g.selu(a),
        "softmax" => g.softmax(a),
        "cross_entropy" => g.cross_entropy(a, at[1]),
        "layer_norm" => g.layer_norm(a),
        "batch_norm" => g.batch_norm(a),
        "where" => g.where_cond(a, at[1], at[2]),
        "reshape" => g.reshape(a, &n.dims),
        "transpose" => g.transpose_op(a),
        "cat" => g.cat(at, n.nums[0] as usize),
        "gather" => g.gather(a, &n.dims, n.nums[0] as usize),
        "mlp_layer" => g.mlp_layer(a, at[1], at[2], act()),
        "mlp_layer_matmul" => g.mlp_layer_matmul(a, at[1], at[2], act(), at[3]),
        "struct_field" | "map_lookup" => {
            let (field, total) = (n.nums[0] as usize, n.nums[1] as usize);
            let all = g.tensor(a).to_vec();
            let size = all.len() / total;
            let part = tensor(&[size], all[field * size..(field + 1) * size].to_vec());
            let op = if n.op == "struct_field" {
                GradOp::StructField { parent: a, field_index: field, total_fields: total }
            } else {
                GradOp::MapLookup { map_node: a, key_index: field, total_keys: total }
            };
            g.push_node(op, part, None)
        }
        op => unreachable!("{op}"),
    }
}

/// `None` if a value became too large to say anything about its gradient.
pub fn generate(seed: u64) -> Option<Graph> {
    let mut m = Maker { rng: Rng::new(seed), leaves: vec![], nodes: vec![], g: GradGraph::new(), kind: vec![] };
    let alone = m.rng.chance(40);
    let steps = if alone { 1 } else { 2 + m.rng.below(7) };
    let weights: Vec<u32> = OPS.iter().map(|o| o.1).collect();
    for _ in 0..steps {
        let op = OPS[m.rng.weighted(&weights)].0;
        m.step(op, alone);
        if m.g.tensor(m.g.len() - 1).to_vec().iter().any(|x| !(x.abs() < 1e30)) {
            return None;
        }
    }
    let size = m.g.tensor(m.g.len() - 1).to_vec().len();
    let seed = (0..size).map(|_| m.number(false)).collect();
    // Drawn last, so every earlier draw, and so every graph, is as before.
    let wanted: Vec<(bool, usize)> = m.leaves.iter().map(|l| (l.param, l.data.len())).collect();
    let dirs = wanted.into_iter().map(|(p, n)| if p { (0..n).map(|_| m.number(false)).collect() } else { vec![] }).collect();
    // Leaves first, then operations.
    let at = |i: usize| match m.kind[i] {
        (true, k) => k,
        (false, k) => m.leaves.len() + k,
    };
    let mut nodes = m.nodes.clone();
    for n in &mut nodes {
        n.args = n.args.iter().map(|&i| at(i)).collect();
    }
    Some(Graph { leaves: m.leaves, nodes, seed, dirs })
}

/// Equal unless the bits differ; every NaN counts as the same.
fn bits(t: &Tensor) -> (Vec<usize>, Vec<u64>) {
    let canon = |x: f64| if x.is_nan() { f64::NAN.to_bits() } else { x.to_bits() };
    (t.shape().to_vec(), t.to_vec().into_iter().map(canon).collect())
}

type Bits = (Vec<usize>, Vec<u64>);

pub struct Run {
    pub value: Bits,
    /// One per leaf; `None` for inputs.
    pub grads: Vec<Option<Bits>>,
    /// `hvp` of the loss along `dirs`, one per leaf; `None` for inputs and
    /// where it is an error (a value from outside the graph).
    pub hvps: Vec<Option<Bits>>,
}

impl Graph {
    /// The operation, or `graph` for more than one.
    pub fn kernel(&self) -> String {
        match &self.nodes[..] {
            [n] if n.act.is_empty() => n.op.into(),
            [n] => format!("{}:{}", n.op, n.act),
            _ => "graph".into(),
        }
    }

    fn build(&self, data: impl Fn(&Leaf) -> Vec<f64>) -> GradGraph {
        let mut g = GradGraph::new();
        for l in &self.leaves {
            let t = tensor(&l.shape, data(l));
            if l.param { g.parameter(t) } else { g.input(t) };
        }
        for n in &self.nodes {
            apply(&mut g, n, &n.args);
        }
        g
    }

    fn grads(&self, g: &GradGraph) -> Vec<Option<Bits>> {
        self.leaves.iter().enumerate().map(|(i, l)| if l.param { g.grad(i).map(|t| bits(&t)) } else { None }).collect()
    }

    /// `backward`, through a loss `sum(output * seed)`.
    fn backward(&self) -> (GradGraph, usize) {
        let mut g = self.build(|l| l.data.clone());
        let out = g.len() - 1;
        let seed = tensor(g.tensor(out).shape(), self.seed.clone());
        let s = g.input(seed);
        let scaled = g.mul(out, s);
        let loss = g.sum(scaled);
        g.backward(loss);
        (g, loss)
    }

    pub fn run(&self) -> Result<Run, String> {
        let (value, grads) = guarded("backward", || {
            let (g, _) = self.backward();
            let out = self.leaves.len() + self.nodes.len() - 1;
            (bits(&g.tensor(out)), self.grads(&g))
        })?;
        // A panic here is reported by `check`.
        let hvps = guarded("hvp", || {
            let (g, loss) = self.backward();
            (0..self.leaves.len()).map(|i| self.hvp(&g, loss, i).and_then(Result::ok).map(|(_, h)| bits(&h))).collect()
        })
        .unwrap_or_else(|_| vec![None; self.leaves.len()]);
        Ok(Run { value, grads, hvps })
    }

    /// `gradient_and_hvp` of leaf `i` along its direction; `None` for an input.
    fn hvp(&self, g: &GradGraph, loss: usize, i: usize) -> Option<Result<(Tensor, Tensor), String>> {
        let l = &self.leaves[i];
        l.param.then(|| g.gradient_and_hvp(loss, i, &tensor(&l.shape, self.dirs[i].clone())))
    }

    /// CJC against itself: what must agree to the bit and does not.
    pub fn check(&self, want: &Run) -> Vec<String> {
        let mut bad = Vec::new();
        let same = |bad: &mut Vec<String>, what: &str, got: Result<Vec<Option<Bits>>, String>, want: &[Option<Bits>]| match got {
            Err(e) => bad.push(e),
            Ok(got) => {
                if let Some(i) = (0..want.len()).find(|&i| got[i] != want[i]) {
                    bad.push(format!("{what}: {i}: {} against {}", show(&got[i]), show(&want[i])));
                }
            }
        };
        same(
            &mut bad,
            "backward_with_seed and backward, leaf",
            guarded("backward_with_seed", || {
                let mut g = self.build(|l| l.data.clone());
                let out = g.len() - 1;
                let seed = tensor(g.tensor(out).shape(), self.seed.clone());
                g.backward_with_seed(out, &seed);
                self.grads(&g)
            }),
            // One backward pass since journal 0046, so the sign of zero agrees too.
            &want.grads,
        );
        // Forward-over-reverse carries the gradient as its value part.
        same(&mut bad, "gradient_and_hvp and backward, leaf", guarded("gradient_and_hvp", || {
            let (g, loss) = self.backward();
            (0..self.leaves.len()).map(|i| match self.hvp(&g, loss, i) {
                Some(Ok((grad, _))) => Some(bits(&grad)),
                // A value from outside the graph: nothing to compare.
                Some(Err(_)) => want.grads[i].clone(),
                None => None,
            }).collect()
        }), &want.grads);
        // Gradients add up until `zero_grad`.
        let twice: Vec<Option<Bits>> = want.grads.iter().map(|g| {
            g.as_ref().map(|(s, b)| bits(&tensor(s, b.iter().map(|&b| 2.0 * f64::from_bits(b)).collect())))
        }).collect();
        same(&mut bad, "a second backward doubles the gradient, leaf", guarded("second backward", || {
            let (mut g, loss) = self.backward();
            g.backward(loss);
            self.grads(&g)
        }), &twice);
        // New leaf values with `reforward` against a new graph.
        if !self.nodes.iter().any(|n| n.op == "struct_field" || n.op == "map_lookup") {
            let moved = |l: &Leaf| l.data.iter().map(|x| if l.param { x + 0.375 } else { *x }).collect();
            let values = |g: &GradGraph| (0..g.len()).map(|i| Some(bits(&g.tensor(i)))).collect::<Vec<_>>();
            let fresh = self.build(moved);
            same(&mut bad, "reforward and a new graph, node", guarded("reforward", || {
                let mut g = self.build(|l| l.data.clone());
                for (i, l) in self.leaves.iter().enumerate() {
                    g.set_tensor(i, tensor(&l.shape, moved(l)));
                }
                g.reforward(0, g.len() - 1).expect("recomputable");
                values(&g)
            }), &values(&fresh));
        }
        if let Some(src) = self.source() {
            match run::run_all(&src) {
                Err(e) => bad.push(format!("script: {e}")),
                Ok(outcomes) => {
                    if let Some(d) = run::disagreement(&outcomes) {
                        bad.push(format!("script: {d}"));
                    }
                    same(&mut bad, "script and library, leaf", self.script_grads(&outcomes[0]), &want.grads);
                }
            }
        }
        bad
    }

    /// The same graph through the `grad_graph_*` builtins, where they exist.
    pub fn source(&self) -> Option<String> {
        let floats = |v: &[f64]| v.iter().map(|x| format!("{x:?}")).collect::<Vec<_>>().join(", ");
        let mut s = String::from("fn main() -> Any {\n    grad_graph_new();\n");
        for (i, l) in self.leaves.iter().enumerate() {
            let make = if l.param { "param" } else { "input" };
            writeln!(s, "    let n{i} = grad_graph_{make}(Tensor.from_vec([{}], {:?}));", floats(&l.data), l.shape).ok()?;
        }
        for (k, n) in self.nodes.iter().enumerate() {
            let at: Vec<String> = n.args.iter().map(|a| format!("n{a}")).collect();
            let list = at.join(", ");
            let call = match n.op {
                "add" | "sub" | "mul" | "div" | "matmul" | "neg" | "sum" | "mean" | "exp" | "ln" | "sin" | "cos"
                | "sqrt" | "tanh" | "gelu" | "silu" | "softmax" | "cross_entropy" | "layer_norm" | "batch_norm" => {
                    format!("{}({list})", n.op)
                }
                "pow" | "scalar_mul" => format!("{}({list}, {:?})", n.op, n.nums[0]),
                "reshape" => format!("reshape({list}, {:?})", n.dims),
                "cat" => format!("cat([{list}], {})", n.nums[0]),
                "gather" => format!("gather({list}, {:?}, {})", n.dims, n.nums[0]),
                "mlp_layer" => format!("mlp_layer({list}, \"{}\")", n.act),
                _ => return None,
            };
            writeln!(s, "    let n{} = grad_graph_{call};", self.leaves.len() + k).ok()?;
        }
        let out = self.leaves.len() + self.nodes.len() - 1;
        let shape = &self.run().ok()?.value.0;
        writeln!(s, "    let seed = grad_graph_input(Tensor.from_vec([{}], {shape:?}));", floats(&self.seed)).ok()?;
        writeln!(s, "    let loss = grad_graph_sum(grad_graph_mul(n{out}, seed));\n    grad_graph_backward(loss);").ok()?;
        let wanted: Vec<String> = self.leaves.iter().enumerate().filter(|(_, l)| l.param)
            .map(|(i, _)| format!("grad_graph_param_grad(n{i})")).collect();
        if wanted.is_empty() {
            return None;
        }
        writeln!(s, "    [{}]\n}}", wanted.join(", ")).ok()?;
        Some(s)
    }

    fn script_grads(&self, o: &Outcome) -> Result<Vec<Option<Bits>>, String> {
        let Outcome::Value(Canon::Array(got)) = o else { return Err(format!("script: {o:?}")) };
        let mut got = got.iter();
        self.leaves.iter().map(|l| match (l.param, l.param.then(|| got.next()).flatten()) {
            (false, _) => Ok(None),
            (true, Some(Canon::Tensor(s, b))) => Ok(Some((s.clone(), b.clone()))),
            (true, other) => Err(format!("script: a gradient is {other:?}")),
        }).collect()
    }

    /// One JSON line for `oracles/grad.py`, without its `id`.
    pub fn case(&self, r: &Run) -> String {
        let hex = |b: &[u64]| b.iter().map(|b| format!("\"{b:016x}\"")).collect::<Vec<_>>().join(",");
        let t = |(s, b): &Bits| format!("{{\"shape\":{s:?},\"bits\":[{}]}}", hex(b));
        let raw = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let leaves: Vec<String> = self.leaves.iter()
            .map(|l| format!("{{\"param\":{},\"shape\":{:?},\"bits\":[{}]}}", l.param, l.shape, hex(&raw(&l.data)))).collect();
        let nodes: Vec<String> = self.nodes.iter().map(|n| {
            format!(
                "{{\"op\":\"{}\",\"args\":{:?},\"nums\":[{}],\"dims\":{:?},\"act\":\"{}\"}}",
                n.op, n.args, hex(&raw(&n.nums)), n.dims, n.act
            )
        }).collect();
        let grads: Vec<String> = r.grads.iter().map(|g| g.as_ref().map_or("null".into(), t)).collect();
        let dirs: Vec<String> = self.dirs.iter().map(|d| format!("[{}]", hex(&raw(d)))).collect();
        let hvps: Vec<String> = r.hvps.iter().map(|g| g.as_ref().map_or("null".into(), t)).collect();
        format!(
            "\"kernel\":\"{}\",\"leaves\":[{}],\"nodes\":[{}],\"seed\":[{}],\"value\":{},\"grads\":[{}],\"dirs\":[{}],\"hvps\":[{}]",
            self.kernel(), leaves.join(","), nodes.join(","), hex(&raw(&self.seed)), t(&r.value), grads.join(","),
            dirs.join(","), hvps.join(",")
        )
    }

    pub fn ops(&self) -> BTreeSet<&'static str> {
        self.nodes.iter().map(|n| n.op).collect()
    }
}

fn show(b: &Option<Bits>) -> String {
    let Some((s, b)) = b else { return "nothing".into() };
    format!("{:?} {s:?}", b.iter().map(|&b| f64::from_bits(b)).collect::<Vec<_>>())
}

pub(crate) fn guarded<T>(what: &str, f: impl FnOnce() -> T) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(f)).map_err(|p| {
        let text = p.downcast_ref::<String>().cloned().or(p.downcast_ref::<&str>().map(|s| s.to_string()));
        format!("{what} panicked: {}", text.unwrap_or_default().lines().next().unwrap_or(""))
    })
}
