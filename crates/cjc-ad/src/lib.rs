//! Automatic differentiation for CJC.
//!
//! Provides forward-mode differentiation via dual numbers and reverse-mode
//! differentiation via a computation tape. Supports `grad()`, `jacobian()`,
//! and gradient graph construction for ML training loops.

use cjc_repro::dmath::DetMath;
use cjc_runtime::Tensor;

pub mod idx;
pub mod pinn;
pub mod dispatch;
pub mod rules;
mod value;

use rules::{Elementwise, KahanSum};
use value::{DualTensor, GradValue};

pub use dispatch::dispatch_grad_graph;
pub use idx::{LayerIdx, NodeIdx, ParamIdx};

// ── Forward-Mode AD (Dual Numbers) ──────────────────────────────

/// Dual number for forward-mode automatic differentiation.
///
/// Carries a primal value and its derivative (tangent) through arithmetic
/// operations so that `f(Dual::variable(x))` yields both `f(x)` and `f'(x)`
/// in a single forward pass.
///
/// # Examples
///
/// ```rust,ignore
/// // Compute f(x) = x^2 and f'(x) at x = 3
/// let x = Dual::variable(3.0);
/// let y = x.clone() * x;
/// assert_eq!(y.value, 9.0);
/// assert_eq!(y.deriv, 6.0);
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Dual {
    /// The primal (function) value.
    pub value: f64,
    /// The tangent (derivative) value.
    pub deriv: f64,
}

impl Dual {
    /// Create a dual number with an explicit value and derivative.
    ///
    /// # Arguments
    ///
    /// * `value` - The primal value.
    /// * `deriv` - The tangent (derivative) seed.
    pub fn new(value: f64, deriv: f64) -> Self {
        Self { value, deriv }
    }

    /// Create a dual number representing a constant (derivative = 0).
    ///
    /// # Arguments
    ///
    /// * `value` - The constant value.
    pub fn constant(value: f64) -> Self {
        Self { value, deriv: 0.0 }
    }

    /// Create a dual number representing the independent variable (derivative = 1).
    ///
    /// Use this for the variable with respect to which you are differentiating.
    ///
    /// # Arguments
    ///
    /// * `value` - The point at which to evaluate.
    pub fn variable(value: f64) -> Self {
        Self { value, deriv: 1.0 }
    }

    /// Return the additive identity dual number (value = 0, derivative = 0).
    pub fn zero() -> Self {
        Self {
            value: 0.0,
            deriv: 0.0,
        }
    }

    /// Return the multiplicative identity dual number (value = 1, derivative = 0).
    pub fn one() -> Self {
        Self {
            value: 1.0,
            deriv: 0.0,
        }
    }
}

impl std::ops::Add for Dual {
    type Output = Dual;
    fn add(self, rhs: Dual) -> Dual {
        Dual {
            value: self.value + rhs.value,
            deriv: self.deriv + rhs.deriv,
        }
    }
}

impl std::ops::Sub for Dual {
    type Output = Dual;
    fn sub(self, rhs: Dual) -> Dual {
        Dual {
            value: self.value - rhs.value,
            deriv: self.deriv - rhs.deriv,
        }
    }
}

impl std::ops::Mul for Dual {
    type Output = Dual;
    fn mul(self, rhs: Dual) -> Dual {
        Dual {
            value: self.value * rhs.value,
            // A zero tangent contributes zero, even against an infinite value.
            deriv: rules::strong(rhs.deriv, self.value * rhs.deriv) + rules::strong(self.deriv, self.deriv * rhs.value),
        }
    }
}

impl std::ops::Div for Dual {
    type Output = Dual;
    fn div(self, rhs: Dual) -> Dual {
        let denom = rhs.value * rhs.value;
        Dual {
            value: self.value / rhs.value,
            deriv: {
                let num = rules::strong(self.deriv, self.deriv * rhs.value) - rules::strong(rhs.deriv, self.value * rhs.deriv);
                rules::strong(num, num / denom)
            },
        }
    }
}

impl std::ops::Neg for Dual {
    type Output = Dual;
    fn neg(self) -> Dual {
        Dual {
            value: -self.value,
            deriv: -self.deriv,
        }
    }
}

impl Dual {
    /// Compute the sine, propagating the derivative via the chain rule: `d/dx sin(x) = cos(x)`.
    pub fn sin(self) -> Dual {
        Dual {
            value: self.value.det_sin(),
            deriv: rules::strong(self.deriv, self.deriv * self.value.det_cos()),
        }
    }

    /// Compute the cosine, propagating the derivative via the chain rule: `d/dx cos(x) = -sin(x)`.
    pub fn cos(self) -> Dual {
        Dual {
            value: self.value.det_cos(),
            deriv: rules::strong(self.deriv, -self.deriv * self.value.det_sin()),
        }
    }

    /// Compute the exponential, propagating the derivative: `d/dx exp(x) = exp(x)`.
    pub fn exp(self) -> Dual {
        let e = self.value.det_exp();
        Dual {
            value: e,
            deriv: rules::strong(self.deriv, self.deriv * e),
        }
    }

    /// Compute the natural logarithm, propagating the derivative: `d/dx ln(x) = 1/x`.
    pub fn ln(self) -> Dual {
        Dual {
            value: self.value.det_ln(),
            deriv: rules::strong(self.deriv, self.deriv / self.value),
        }
    }

    /// Compute the square root, propagating the derivative: `d/dx sqrt(x) = 1/(2*sqrt(x))`.
    pub fn sqrt(self) -> Dual {
        let s = self.value.sqrt();
        Dual {
            value: s,
            deriv: rules::strong(self.deriv, self.deriv / (2.0 * s)),
        }
    }

    /// Raise to a constant power `n`, propagating the derivative: `d/dx x^n = n * x^(n-1)`.
    ///
    /// # Arguments
    ///
    /// * `n` - The exponent (constant, not differentiated).
    pub fn pow(self, n: f64) -> Dual {
        Dual {
            value: self.value.det_powf(n),
            // Not the reverse rule's `n * x^(n-1)`: this order of products keeps its bits.
            deriv: rules::strong(
                self.deriv,
                if n == 0.0 { self.deriv * 0.0 } else { self.deriv * n * self.value.det_powf(n - 1.0) },
            ),
        }
    }
}

// ── Reverse-Mode AD (Computational Graph) ───────────────────────

/// Operation recorded in the reverse-mode AD computation graph.
///
/// Each variant stores the node indices of its operands so the backward pass
/// can look up parent tensors and propagate gradients.
#[derive(Debug, Clone)]
pub enum GradOp {
    /// External input data (no gradient accumulated).
    Input,
    /// Trainable parameter (gradients are accumulated here during backward).
    Parameter,
    /// Element-wise addition of two nodes.
    Add(usize, usize),
    /// Element-wise subtraction of two nodes.
    Sub(usize, usize),
    /// Element-wise (Hadamard) multiplication of two nodes.
    Mul(usize, usize),
    /// Element-wise division of two nodes.
    Div(usize, usize),
    /// Element-wise negation.
    Neg(usize),
    /// Matrix multiplication of two 2-D nodes.
    MatMul(usize, usize),
    /// Sum all elements to a scalar `[1]` tensor.
    Sum(usize),
    /// Mean of all elements to a scalar `[1]` tensor.
    Mean(usize),
    /// Multiply every element by a constant scalar.
    ScalarMul(usize, f64),
    /// Element-wise exponential.
    Exp(usize),
    /// Element-wise natural logarithm.
    Ln(usize),
    /// Gradient through struct field access: parent node, field index.
    StructField {
        parent: usize,
        field_index: usize,
        total_fields: usize,
    },
    /// Gradient through map lookup: map node, key index in insertion order.
    MapLookup {
        map_node: usize,
        key_index: usize,
        total_keys: usize,
    },
    /// Element-wise sine: `d/dx sin(x) = cos(x)`.
    Sin(usize),
    /// Element-wise cosine: `d/dx cos(x) = -sin(x)`.
    Cos(usize),
    /// Element-wise square root: `d/dx sqrt(x) = 1/(2*sqrt(x))`.
    Sqrt(usize),
    /// Element-wise power with a constant exponent: `d/dx x^n = n * x^(n-1)`.
    Pow(usize, f64),
    /// Logistic sigmoid activation: `sigma(x) = 1 / (1 + exp(-x))`.
    Sigmoid(usize),
    /// Rectified linear unit activation: `max(0, x)`.
    Relu(usize),
    /// Hyperbolic tangent activation: `tanh(x)`.
    TanhAct(usize),
    /// Element-wise absolute value with sub-gradient `sign(x)` at zero.
    Abs(usize),
    /// Base-2 logarithm: `d/dx log2(x) = 1/(x * ln(2))`.
    Log2(usize),
    /// Softmax over the last axis, producing a probability distribution.
    Softmax(usize),
    /// Cross-entropy loss between predicted logits and target labels.
    CrossEntropy {
        /// Node index of the raw logit tensor.
        logits: usize,
        /// Node index of the target (one-hot or class-index) tensor.
        targets: usize,
    },
    /// Layer normalization over the last axis; stores statistics for backward.
    LayerNorm(usize),
    /// Batch normalization over the first axis; stores statistics for backward.
    BatchNorm(usize),
    /// Element-wise clamping to the range `[min, max]`.
    Clamp {
        /// Node index of the input tensor.
        input: usize,
        /// Lower bound.
        min: f64,
        /// Upper bound.
        max: f64,
    },
    /// Element-wise conditional select using a `{0.0, 1.0}` mask tensor.
    Where {
        /// Node index of the condition mask.
        cond: usize,
        /// Node index selected where condition is `1.0`.
        on_true: usize,
        /// Node index selected where condition is `0.0`.
        on_false: usize,
    },
    /// Reshape a tensor, storing the original shape for backward reconstruction.
    Reshape {
        /// Node index of the input tensor.
        input: usize,
        /// Shape before the reshape (used during backward).
        original_shape: Vec<usize>,
    },
    /// Transpose a 2-D tensor (swap rows and columns).
    TransposeOp(usize),
    /// Einstein summation over any number of nodes (ADR-0056, phase C3),
    /// e.g. `"bqd,bkd->bqk"`. The forward value is `Tensor::einsum`; the
    /// gradient of each operand is another `einsum` through the same
    /// contraction engine (see [`einsum_input_grad`]).
    Einsum {
        /// The notation, validated against the operand shapes when the
        /// node was built.
        notation: String,
        /// Node indices of the operands, in notation order. The same node
        /// may appear more than once; its gradients accumulate.
        inputs: Vec<usize>,
    },
    /// Concatenate tensors along an axis, storing per-input sizes for backward splitting.
    CatOp {
        /// Node indices of the tensors to concatenate.
        inputs: Vec<usize>,
        /// Axis along which to concatenate.
        axis: usize,
        /// Size of each input along the concatenation axis.
        sizes: Vec<usize>,
    },
    /// Gather elements along an axis by index.
    GatherOp {
        /// Node index of the source tensor.
        input: usize,
        /// Indices to gather.
        indices: Vec<usize>,
        /// Axis along which to gather.
        axis: usize,
    },
    /// Gaussian Error Linear Unit: `x * Φ(x)` where `Φ` is the standard normal CDF.
    Gelu(usize),
    /// Sigmoid Linear Unit (Swish): `x * sigmoid(x)`.
    Silu(usize),
    /// Exponential Linear Unit: `x if x>0 else exp(x)-1` (α=1).
    Elu(usize),
    /// Scaled Exponential Linear Unit: `λ*(x if x>0 else α*(exp(x)-1))`.
    Selu(usize),
    /// Fused dense layer: `activation(input @ weight^T + bias)`.
    /// Collapses transpose + matmul + bias-add + activation into one node,
    /// reducing graph size by 3× per layer and fusing the backward pass.
    MlpLayer {
        /// Node index of the input tensor [batch, in_features].
        input: usize,
        /// Node index of the weight parameter [out_features, in_features].
        weight: usize,
        /// Node index of the bias parameter [out_features].
        bias: usize,
        /// Activation function applied after affine transform.
        activation: crate::pinn::Activation,
    },
    /// CANA Phase 3.5b — fused MLP layer + output projection:
    /// `activation(input @ w1^T + b1) @ w2`.
    ///
    /// Collapses [transpose + matmul + bias-add + activation + matmul] into
    /// one node, reducing graph size by 4× per layer-pair and avoiding the
    /// `[batch, hidden]` intermediate tensor between the activation and the
    /// output projection.
    ///
    /// This is the GradGraph-level analogue of the literal
    /// `fused_mlp_matmul_dot` from the brief — "dot" in autodiff context
    /// reduces to `Mul + Sum` ops, so a true mlp+matmul+dot is a one-extra-
    /// step extension that builds on top of this variant.
    MlpLayerMatMul {
        /// Node index of the input tensor [batch, in_features].
        input: usize,
        /// Node index of the first weight parameter [hidden, in_features].
        w1: usize,
        /// Node index of the first bias parameter [hidden].
        b1: usize,
        /// Activation applied after the first affine transform.
        activation: crate::pinn::Activation,
        /// Node index of the second weight parameter [hidden, out_features].
        w2: usize,
    },
}

/// A node in the reverse-mode AD graph.
/// Kept for backward compatibility of `GradNode` type references.
#[derive(Debug, Clone)]
pub struct GradNode {
    pub op: GradOp,
    pub tensor: Tensor,
    pub grad: Option<Tensor>,
}

/// The reverse-mode AD tape/graph.
///
/// Flat arena storage: ops, tensors, and parameter gradients are stored
/// in parallel Vec<>s indexed by node ID. This eliminates Rc<RefCell<>>
/// overhead and enables zero-copy backward traversal.
pub struct GradGraph {
    ops: Vec<GradOp>,
    tensors: Vec<Tensor>,
    param_grads: Vec<Option<Tensor>>,
}

impl GradGraph {
    pub fn new() -> Self {
        Self {
            ops: Vec::new(),
            tensors: Vec::new(),
            param_grads: Vec::new(),
        }
    }

    /// Backward compatibility: return number of nodes.
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// Returns true if the graph has no nodes.
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Push a raw node into the arena. Used by external code that previously
    /// accessed `self.nodes` directly.
    pub fn push_node(&mut self, op: GradOp, tensor: Tensor, grad: Option<Tensor>) -> usize {
        let idx = self.ops.len();
        self.ops.push(op);
        self.tensors.push(tensor);
        self.param_grads.push(grad);
        idx
    }

    /// Push an elementwise op, computing its value with the shared rule.
    fn push_elementwise(&mut self, op: GradOp) -> usize {
        let (a, rule) = elementwise_of(&op).expect("an elementwise op");
        let result = rule.fwd_tensor(&self.tensors[a]);
        let idx = self.ops.len();
        self.ops.push(op);
        self.tensors.push(result);
        self.param_grads.push(None);
        idx
    }

    /// Create an input node (data, no gradient).
    pub fn input(&mut self, tensor: Tensor) -> usize {
        let idx = self.ops.len();
        self.ops.push(GradOp::Input);
        self.tensors.push(tensor);
        self.param_grads.push(None);
        idx
    }

    /// Create a parameter node (trainable, accumulates gradients).
    pub fn parameter(&mut self, tensor: Tensor) -> usize {
        let idx = self.ops.len();
        let shape = tensor.shape().to_vec();
        self.ops.push(GradOp::Parameter);
        self.tensors.push(tensor);
        self.param_grads.push(Some(Tensor::zeros(&shape)));
        idx
    }

    /// Element-wise addition.
    pub fn add(&mut self, a: usize, b: usize) -> usize {
        let a_t = self.tensors[a].clone();
        let b_t = self.tensors[b].clone();
        let result = a_t.add_unchecked(&b_t);
        let idx = self.ops.len();
        self.ops.push(GradOp::Add(a, b));
        self.tensors.push(result);
        self.param_grads.push(None);
        idx
    }

    /// Element-wise subtraction.
    pub fn sub(&mut self, a: usize, b: usize) -> usize {
        let a_t = self.tensors[a].clone();
        let b_t = self.tensors[b].clone();
        let result = a_t.sub_unchecked(&b_t);
        let idx = self.ops.len();
        self.ops.push(GradOp::Sub(a, b));
        self.tensors.push(result);
        self.param_grads.push(None);
        idx
    }

    /// Element-wise multiplication.
    pub fn mul(&mut self, a: usize, b: usize) -> usize {
        let a_t = self.tensors[a].clone();
        let b_t = self.tensors[b].clone();
        let result = a_t.mul_elem_unchecked(&b_t);
        let idx = self.ops.len();
        self.ops.push(GradOp::Mul(a, b));
        self.tensors.push(result);
        self.param_grads.push(None);
        idx
    }

    /// Matrix multiplication.
    pub fn matmul(&mut self, a: usize, b: usize) -> usize {
        let a_t = self.tensors[a].clone();
        let b_t = self.tensors[b].clone();
        let result = a_t.matmul_unchecked(&b_t);
        let idx = self.ops.len();
        self.ops.push(GradOp::MatMul(a, b));
        self.tensors.push(result);
        self.param_grads.push(None);
        idx
    }

    /// Sum all elements.
    pub fn sum(&mut self, a: usize) -> usize {
        let a_t = self.tensors[a].clone();
        let s = a_t.sum();
        let result = Tensor::from_vec_unchecked(vec![s], &[1]);
        let idx = self.ops.len();
        self.ops.push(GradOp::Sum(a));
        self.tensors.push(result);
        self.param_grads.push(None);
        idx
    }

    /// Mean of all elements.
    pub fn mean(&mut self, a: usize) -> usize {
        let a_t = self.tensors[a].clone();
        let m = a_t.mean();
        let result = Tensor::from_vec_unchecked(vec![m], &[1]);
        let idx = self.ops.len();
        self.ops.push(GradOp::Mean(a));
        self.tensors.push(result);
        self.param_grads.push(None);
        idx
    }

    // ── Phase B8: Transcendental & activation forward ops ──

    /// Element-wise sine.
    pub fn sin(&mut self, a: usize) -> usize {
        self.push_elementwise(GradOp::Sin(a))
    }

    /// Element-wise cosine.
    pub fn cos(&mut self, a: usize) -> usize {
        self.push_elementwise(GradOp::Cos(a))
    }

    /// Element-wise square root.
    pub fn sqrt(&mut self, a: usize) -> usize {
        self.push_elementwise(GradOp::Sqrt(a))
    }

    /// Element-wise power with constant exponent.
    pub fn pow(&mut self, a: usize, n: f64) -> usize {
        self.push_elementwise(GradOp::Pow(a, n))
    }

    /// Sigmoid activation: 1 / (1 + exp(-x)).
    pub fn sigmoid(&mut self, a: usize) -> usize {
        self.push_elementwise(GradOp::Sigmoid(a))
    }

    /// ReLU activation: max(0, x).
    pub fn relu(&mut self, a: usize) -> usize {
        self.push_elementwise(GradOp::Relu(a))
    }

    /// Tanh activation.
    pub fn tanh_act(&mut self, a: usize) -> usize {
        self.push_elementwise(GradOp::TanhAct(a))
    }

    /// GELU activation: x * Φ(x) ≈ 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x³))).
    pub fn gelu(&mut self, a: usize) -> usize {
        self.push_elementwise(GradOp::Gelu(a))
    }

    /// SiLU (Swish) activation: x * sigmoid(x), computed with one division as
    /// `x / (1 + exp(-x))`, like `Tensor::silu` and `reforward`.
    pub fn silu(&mut self, a: usize) -> usize {
        self.push_elementwise(GradOp::Silu(a))
    }

    /// ELU activation: x if x>0, else exp(x)-1 (α=1).
    pub fn elu(&mut self, a: usize) -> usize {
        self.push_elementwise(GradOp::Elu(a))
    }

    /// SELU activation: λ * (x if x>0, else α*(exp(x)-1)).
    pub fn selu(&mut self, a: usize) -> usize {
        self.push_elementwise(GradOp::Selu(a))
    }

    // ── Phase 8: Extended AD forward ops ──

    /// Element-wise absolute value.
    pub fn abs(&mut self, a: usize) -> usize {
        self.push_elementwise(GradOp::Abs(a))
    }

    /// Element-wise log base 2.
    pub fn log2(&mut self, a: usize) -> usize {
        self.push_elementwise(GradOp::Log2(a))
    }

    /// Softmax along the last axis: each row is normalised on its own; a
    /// 1-D input is one row. Uses numerically stable log-sum-exp: softmax(x_i) = exp(x_i - max(x)) / sum(exp(x_j - max(x)))
    pub fn softmax(&mut self, a: usize) -> usize {
        let result = Self::softmax_forward(&self.tensors[a]);
        let idx = self.ops.len();
        self.ops.push(GradOp::Softmax(a));
        self.tensors.push(result);
        self.param_grads.push(None);
        idx
    }

    /// Cross-entropy loss: -sum(targets * log(softmax(logits)))
    /// Uses numerically stable log-sum-exp internally.
    /// Returns a scalar [1] tensor.
    ///
    /// A row of targets may have any sum: a row of zeros masks that row. Targets
    /// are labels and get no gradient.
    pub fn cross_entropy(&mut self, logits: usize, targets: usize) -> usize {
        let result = Self::cross_entropy_forward(&self.tensors[logits], &self.tensors[targets]);
        let idx = self.ops.len();
        self.ops.push(GradOp::CrossEntropy { logits, targets });
        self.tensors.push(result);
        self.param_grads.push(None);
        idx
    }

    /// Forward kernel of [`GradGraph::softmax`], shared with `reforward`.
    /// Softmax along the last axis: every row is normalised on its own
    /// (see [`rowwise`]).
    fn softmax_forward<V: GradValue>(a_t: &V) -> V {
        let (_, inner) = rowwise::last_axis(a_t.shape());
        V::from_scalars(rowwise::softmax(&a_t.scalars(), inner), a_t.shape())
    }

    /// Forward kernel of [`GradGraph::cross_entropy`], shared with `reforward`.
    /// `-Σ targets · log_softmax(logits)`, with log-softmax taken along the
    /// last axis and the sum over every row: one scalar.
    fn cross_entropy_forward<V: GradValue>(logits_t: &V, targets_t: &V) -> V {
        let (_, inner) = rowwise::last_axis(logits_t.shape());
        let ce = rowwise::cross_entropy(&logits_t.scalars(), &targets_t.scalars(), inner);
        V::from_scalars(vec![ce], &[1])
    }

    /// Layer normalization along the last axis: each row is shifted to
    /// zero mean and scaled to unit variance on its own,
    /// y = (x - mean(x)) / sqrt(var(x) + eps), eps = 1e-5. A 1-D input is
    /// one row.
    pub fn layer_norm(&mut self, a: usize) -> usize {
        let result = Self::layer_norm_forward(&self.tensors[a]);
        let idx = self.ops.len();
        self.ops.push(GradOp::LayerNorm(a));
        self.tensors.push(result);
        self.param_grads.push(None);
        idx
    }

    /// Batch normalization: normalize along the first axis (batch dimension).
    /// For a tensor of shape [batch, features], normalizes each feature across the batch.
    /// y = (x - mean(x)) / sqrt(var(x) + eps), where eps = 1e-5.
    /// For 1-D inputs, behaves identically to layer_norm.
    /// With more axes, every position after the first axis is its own feature.
    /// A batch of one row gives zeros, and no gradient.
    pub fn batch_norm(&mut self, a: usize) -> usize {
        let result = Self::batch_norm_forward(&self.tensors[a]);
        let idx = self.ops.len();
        self.ops.push(GradOp::BatchNorm(a));
        self.tensors.push(result);
        self.param_grads.push(None);
        idx
    }

    /// Forward kernel of [`GradGraph::layer_norm`], shared with `reforward`.
    /// Normalises each row of the last axis on its own (see [`rowwise`]).
    fn layer_norm_forward<V: GradValue>(a_t: &V) -> V {
        let (_, inner) = rowwise::last_axis(a_t.shape());
        V::from_scalars(rowwise::layer_norm(&a_t.scalars(), inner), a_t.shape())
    }

    /// Forward kernel of [`GradGraph::batch_norm`], shared with `reforward`.
    /// Normalises each feature on its own, over the first axis.
    fn batch_norm_forward<V: GradValue>(a_t: &V) -> V {
        V::from_scalars(rowwise::batch_norm(&a_t.scalars(), a_t.shape()), a_t.shape())
    }

    /// Element-wise clamp to [min, max].
    pub fn clamp(&mut self, a: usize, min: f64, max: f64) -> usize {
        self.push_elementwise(GradOp::Clamp { input: a, min, max })
    }

    /// Conditional select: where(cond, on_true, on_false).
    /// cond is a tensor of 0.0/1.0 values acting as a mask.
    pub fn where_cond(&mut self, cond: usize, on_true: usize, on_false: usize) -> usize {
        let result = Self::where_forward(
            &self.tensors[cond],
            &self.tensors[on_true],
            &self.tensors[on_false],
        );
        let idx = self.ops.len();
        self.ops.push(GradOp::Where { cond, on_true, on_false });
        self.tensors.push(result);
        self.param_grads.push(None);
        idx
    }

    /// Forward kernel of [`GradGraph::where_cond`], shared with `reforward`.
    /// The condition is read as values only; it gets no tangent.
    fn where_forward<V: GradValue>(cond_t: &V, true_t: &V, false_t: &V) -> V {
        let c = cond_t.scalars();
        let t = true_t.scalars();
        let f = false_t.scalars();
        let result_data: Vec<V::S> = c.iter().zip(t.iter().zip(f.iter()))
            .map(|(&ci, (&ti, &fi))| if rules::Scalar::value(ci) != 0.0 { ti } else { fi })
            .collect();
        V::from_scalars(result_data, cond_t.shape())
    }

    /// Reshape a tensor. Stores the original shape for backward.
    pub fn reshape(&mut self, a: usize, new_shape: &[usize]) -> usize {
        let a_t = self.tensors[a].clone();
        let original_shape = a_t.shape().to_vec();
        let result = a_t.reshape(new_shape).expect("GradGraph::reshape: shape mismatch");
        let idx = self.ops.len();
        self.ops.push(GradOp::Reshape { input: a, original_shape });
        self.tensors.push(result);
        self.param_grads.push(None);
        idx
    }

    /// Transpose a 2-D tensor.
    pub fn transpose_op(&mut self, a: usize) -> usize {
        let a_t = self.tensors[a].clone();
        let result = a_t.transpose();
        let idx = self.ops.len();
        self.ops.push(GradOp::TransposeOp(a));
        self.tensors.push(result);
        self.param_grads.push(None);
        idx
    }

    /// Fused dense layer: `activation(input @ weight^T + bias)`.
    ///
    /// Collapses transpose + matmul + bias-add + activation into a single graph
    /// node, reducing graph size by 3× per layer. The backward pass computes
    /// gradients for input, weight, and bias in one fused step.
    ///
    /// - `input`: node index for input tensor `[batch, in_features]`
    /// - `weight`: node index for weight parameter `[out_features, in_features]`
    /// - `bias`: node index for bias parameter `[out_features]`
    pub fn mlp_layer(&mut self, input: usize, weight: usize, bias: usize, activation: crate::pinn::Activation) -> usize {
        // Forward: activation(input @ weight^T + bias)
        let result = activation_fwd(activation, &mlp_affine(&self.tensors[input], &self.tensors[weight], &self.tensors[bias]));

        let idx = self.ops.len();
        self.ops.push(GradOp::MlpLayer { input, weight, bias, activation });
        self.tensors.push(result);
        self.param_grads.push(None);
        idx
    }

    /// CANA Phase 3.5b — fused MLP layer + output projection in one node.
    ///
    /// Forward: `output = activation(input @ w1^T + b1) @ w2`
    ///
    /// - `input`: node index for input tensor `[batch, in_features]`
    /// - `w1`: node index for first weight parameter `[hidden, in_features]`
    /// - `b1`: node index for first bias parameter `[hidden]`
    /// - `activation`: applied after the first affine transform
    /// - `w2`: node index for output weight parameter `[hidden, out_features]`
    ///
    /// Produces a tensor of shape `[batch, out_features]`. Bit-identical to
    /// the unfused chain `matmul(mlp_layer(input, w1, b1, act), w2)` on the
    /// sequential matmul path.
    pub fn mlp_layer_matmul(
        &mut self,
        input: usize,
        w1: usize,
        b1: usize,
        activation: crate::pinn::Activation,
        w2: usize,
    ) -> usize {
        let h = activation_fwd(activation, &mlp_affine(&self.tensors[input], &self.tensors[w1], &self.tensors[b1]));
        let result = h.matmul_unchecked(&self.tensors[w2]);

        let idx = self.ops.len();
        self.ops.push(GradOp::MlpLayerMatMul {
            input,
            w1,
            b1,
            activation,
            w2,
        });
        self.tensors.push(result);
        self.param_grads.push(None);
        idx
    }

    /// Concatenate tensors along an axis.
    /// All input tensors must have the same shape except along the concatenation axis.
    pub fn cat(&mut self, inputs: &[usize], axis: usize) -> usize {
        let tensors: Vec<Tensor> = inputs.iter()
            .map(|&i| self.tensors[i].clone())
            .collect();
        let sizes: Vec<usize> = tensors.iter()
            .map(|t| t.shape()[axis])
            .collect();
        let result = Self::cat_forward(&tensors, axis, &sizes);
        let input_vec = inputs.to_vec();
        let idx = self.ops.len();
        self.ops.push(GradOp::CatOp { inputs: input_vec, axis, sizes });
        self.tensors.push(result);
        self.param_grads.push(None);
        idx
    }

    /// Forward kernel of [`GradGraph::cat`], shared with `reforward`.
    fn cat_forward<V: GradValue>(tensors: &[V], axis: usize, sizes: &[usize]) -> V {
        // One rule for every rank and axis: block by block, each input's slices.
        let data: Vec<Vec<V::S>> = tensors.iter().map(GradValue::scalars).collect();
        let total: usize = sizes.iter().sum();
        let mut result_shape = tensors[0].shape().to_vec();
        result_shape[axis] = total;
        let (outer, _, inner) = gather_layout(&result_shape, axis);
        let mut all_data = Vec::with_capacity(outer * total * inner);
        for o in 0..outer {
            for (d, &size) in data.iter().zip(sizes) {
                all_data.extend_from_slice(&d[o * size * inner..(o + 1) * size * inner]);
            }
        }
        V::from_scalars(all_data, &result_shape)
    }

    /// Einstein summation over graph nodes, e.g.
    /// `g.einsum("ij,jk->ik", &[a, b])` (ADR-0056, phase C3).
    ///
    /// The forward value is exactly `Tensor::einsum(notation, ...)`, so a
    /// scalar output (`"ij->"`) has shape `[1]`. Backward differentiates
    /// every operand; see [`GradOp::Einsum`].
    ///
    /// # Panics
    /// If the notation is invalid or does not fit the operand shapes, or an
    /// index is out of range. Use [`GradGraph::try_einsum`] to get the error.
    pub fn einsum(&mut self, notation: &str, inputs: &[usize]) -> usize {
        self.try_einsum(notation, inputs)
            .unwrap_or_else(|e| panic!("{e}"))
    }

    /// [`GradGraph::einsum`], returning an error instead of panicking. The
    /// graph is unchanged on error.
    pub fn try_einsum(&mut self, notation: &str, inputs: &[usize]) -> Result<usize, String> {
        let n = self.ops.len();
        if let Some(&bad) = inputs.iter().find(|&&k| k >= n) {
            return Err(format!(
                "einsum: node index {bad} out of range (graph has {n} nodes)"
            ));
        }
        let ts: Vec<&Tensor> = inputs.iter().map(|&k| &self.tensors[k]).collect();
        let result = Self::einsum_forward(notation, &ts)?;
        let idx = self.ops.len();
        self.ops.push(GradOp::Einsum {
            notation: notation.to_string(),
            inputs: inputs.to_vec(),
        });
        self.tensors.push(result);
        self.param_grads.push(None);
        Ok(idx)
    }

    /// Forward kernel of [`GradGraph::einsum`], shared with `reforward`.
    fn einsum_forward(notation: &str, tensors: &[&Tensor]) -> Result<Tensor, String> {
        Tensor::einsum(notation, tensors).map_err(|e| format!("einsum: {e}"))
    }

    /// Gather elements along an axis using indices.
    /// For a 1-D tensor, returns tensor[indices].
    pub fn gather(&mut self, a: usize, indices: &[usize], axis: usize) -> usize {
        let result = Self::gather_forward(&self.tensors[a], indices, axis);
        let idx = self.ops.len();
        self.ops.push(GradOp::GatherOp { input: a, indices: indices.to_vec(), axis });
        self.tensors.push(result);
        self.param_grads.push(None);
        idx
    }

    /// Forward kernel of [`GradGraph::gather`], shared with `reforward`.
    /// Selects `indices` along `axis` (like `index_select`): the result
    /// has the input's shape with `shape[axis] = indices.len()`.
    ///
    /// One rule for every rank and axis. Before Phase 1 step 4 only 1-D
    /// and 2-D axis 0 were right; any other case read `indices` as flat
    /// positions and built a shape that did not match its data.
    fn gather_forward<V: GradValue>(a_t: &V, indices: &[usize], axis: usize) -> V {
        let data = a_t.scalars();
        let (outer, axis_len, inner) = gather_layout(a_t.shape(), axis);
        let mut gathered = Vec::with_capacity(outer * indices.len() * inner);
        for o in 0..outer {
            for &i in indices {
                assert!(i < axis_len, "gather: index {i} out of range for axis {axis} (size {axis_len})");
                let start = (o * axis_len + i) * inner;
                gathered.extend_from_slice(&data[start..start + inner]);
            }
        }
        let mut result_shape = a_t.shape().to_vec();
        if !result_shape.is_empty() {
            result_shape[axis] = indices.len();
        }
        V::from_scalars(gathered, &result_shape)
    }

    // ── Phase C1: Missing forward methods ──

    /// Element-wise division: a / b.
    /// GradOp::Div(a, b) already has backward implementation.
    pub fn div(&mut self, a: usize, b: usize) -> usize {
        let a_tensor = self.tensors[a].clone();
        let b_tensor = self.tensors[b].clone();
        let result = a_tensor.div_elem_unchecked(&b_tensor);
        let node = GradNode { op: GradOp::Div(a, b), tensor: result, grad: None };
        self.ops.push(node.op);
        self.tensors.push(node.tensor);
        self.param_grads.push(node.grad);
        self.ops.len() - 1
    }

    /// Element-wise negation: -a.
    /// GradOp::Neg(a) already has backward implementation.
    pub fn neg(&mut self, a: usize) -> usize {
        let a_tensor = self.tensors[a].clone();
        let result = a_tensor.neg();
        let node = GradNode { op: GradOp::Neg(a), tensor: result, grad: None };
        self.ops.push(node.op);
        self.tensors.push(node.tensor);
        self.param_grads.push(node.grad);
        self.ops.len() - 1
    }

    /// Scalar multiply: a * s (where s is an f64 constant).
    /// GradOp::ScalarMul(a, s) already has backward implementation.
    pub fn scalar_mul(&mut self, a: usize, s: f64) -> usize {
        let a_tensor = self.tensors[a].clone();
        let result = a_tensor.scalar_mul(s);
        let node = GradNode { op: GradOp::ScalarMul(a, s), tensor: result, grad: None };
        self.ops.push(node.op);
        self.tensors.push(node.tensor);
        self.param_grads.push(node.grad);
        self.ops.len() - 1
    }

    /// Element-wise exponential: exp(a).
    /// GradOp::Exp(a) already has backward implementation.
    pub fn exp(&mut self, a: usize) -> usize {
        self.push_elementwise(GradOp::Exp(a))
    }

    /// Element-wise natural logarithm: ln(a).
    /// GradOp::Ln(a) already has backward implementation.
    pub fn ln(&mut self, a: usize) -> usize {
        self.push_elementwise(GradOp::Ln(a))
    }

    /// Get the scalar value from a 1-element tensor node.
    pub fn value(&self, idx: usize) -> f64 {
        let data = self.tensors[idx].to_vec();
        data[0]
    }

    /// Get the tensor at a node.
    pub fn tensor(&self, idx: usize) -> Tensor {
        self.tensors[idx].clone()
    }

    /// Set the tensor at a node (for parameter updates).
    pub fn set_tensor(&mut self, idx: usize, tensor: Tensor) {
        self.tensors[idx] = tensor;
    }

    /// Get the gradient at a node.
    pub fn grad(&self, idx: usize) -> Option<Tensor> {
        self.param_grads[idx].clone()
    }

    /// Batched backward + gradient collection: zero_grad, backward, then
    /// collect gradients for the given parameter indices into a Vec.
    /// Collapses three interpreter round-trips into one native call.
    pub fn backward_collect(&mut self, loss_idx: usize, param_indices: &[usize]) -> Vec<Option<Tensor>> {
        self.zero_grad();
        self.backward(loss_idx);
        param_indices.iter().map(|&idx| self.grad(idx)).collect()
    }

    /// Zero out all gradients.
    pub fn zero_grad(&mut self) {
        for pg in &mut self.param_grads {
            if let Some(ref mut grad) = pg {
                let shape = grad.shape().to_vec();
                *grad = Tensor::zeros(&shape);
            }
        }
    }

    /// Clip all gradients to `[-max_norm, max_norm]` (element-wise).
    /// This prevents gradient explosion during backpropagation.
    pub fn clip_grad(&mut self, max_norm: f64) {
        for pg in &mut self.param_grads {
            if let Some(ref mut grad) = pg {
                let data = grad.to_vec();
                let clipped: Vec<f64> = data.iter()
                    .map(|&x| x.max(-max_norm).min(max_norm))
                    .collect();
                let shape = grad.shape().to_vec();
                *grad = Tensor::from_vec_unchecked(clipped, &shape);
            }
        }
    }

    /// Clip gradients by global norm: if ||grads||_2 > max_norm, scale all
    /// gradients so the global norm equals max_norm. Deterministic via
    /// sequential accumulation.
    pub fn clip_grad_norm(&mut self, max_norm: f64) -> f64 {
        use cjc_repro::KahanAccumulatorF64;
        // Compute global norm
        let mut acc = KahanAccumulatorF64::new();
        for pg in &self.param_grads {
            if let Some(ref grad) = pg {
                for &v in &grad.to_vec() {
                    acc.add(v * v);
                }
            }
        }
        let global_norm = acc.finalize().sqrt();

        if global_norm > max_norm && global_norm > 0.0 {
            let scale = max_norm / global_norm;
            for pg in &mut self.param_grads {
                if let Some(ref mut grad) = pg {
                    let data = grad.to_vec();
                    let scaled: Vec<f64> = data.iter().map(|&x| x * scale).collect();
                    let shape = grad.shape().to_vec();
                    *grad = Tensor::from_vec_unchecked(scaled, &shape);
                }
            }
        }

        global_norm
    }

    /// Mark the children of node `i` as reachable for dead-node elimination.
    fn mark_children_reachable(&self, i: usize, reachable: &mut [bool]) {
        match &self.ops[i] {
            GradOp::Input | GradOp::Parameter => {}
            GradOp::Add(a, b) | GradOp::Sub(a, b) | GradOp::Mul(a, b)
            | GradOp::Div(a, b) | GradOp::MatMul(a, b) => {
                reachable[*a] = true;
                reachable[*b] = true;
            }
            GradOp::Neg(a) | GradOp::Sum(a) | GradOp::Mean(a)
            | GradOp::Exp(a) | GradOp::Ln(a) | GradOp::Sin(a)
            | GradOp::Cos(a) | GradOp::Sqrt(a) | GradOp::Sigmoid(a)
            | GradOp::Relu(a) | GradOp::TanhAct(a) | GradOp::Abs(a)
            | GradOp::Log2(a) | GradOp::Softmax(a) | GradOp::LayerNorm(a)
            | GradOp::BatchNorm(a) | GradOp::TransposeOp(a)
            | GradOp::Gelu(a) | GradOp::Silu(a) | GradOp::Elu(a)
            | GradOp::Selu(a) => {
                reachable[*a] = true;
            }
            GradOp::ScalarMul(a, _) | GradOp::Pow(a, _) => {
                reachable[*a] = true;
            }
            GradOp::CrossEntropy { logits, targets } => {
                reachable[*logits] = true;
                reachable[*targets] = true;
            }
            GradOp::Clamp { input, .. } => {
                reachable[*input] = true;
            }
            GradOp::Where { cond, on_true, on_false } => {
                reachable[*cond] = true;
                reachable[*on_true] = true;
                reachable[*on_false] = true;
            }
            GradOp::Reshape { input, .. } => {
                reachable[*input] = true;
            }
            GradOp::CatOp { inputs, .. } | GradOp::Einsum { inputs, .. } => {
                for &idx in inputs {
                    reachable[idx] = true;
                }
            }
            GradOp::GatherOp { input, .. } => {
                reachable[*input] = true;
            }
            GradOp::StructField { parent, .. } => {
                reachable[*parent] = true;
            }
            GradOp::MapLookup { map_node, .. } => {
                reachable[*map_node] = true;
            }
            GradOp::MlpLayer { input, weight, bias, .. } => {
                reachable[*input] = true;
                reachable[*weight] = true;
                reachable[*bias] = true;
            }
            GradOp::MlpLayerMatMul { input, w1, b1, w2, .. } => {
                reachable[*input] = true;
                reachable[*w1] = true;
                reachable[*b1] = true;
                reachable[*w2] = true;
            }
        }
    }

    /// Run the backward pass from a loss node, with gradient 1 for every
    /// element of the loss: `backward_with_seed(loss_idx, ones)`.
    ///
    /// Only nodes reachable from the loss are visited, so unreachable
    /// branches (e.g. unused policy/value heads) cost nothing.
    pub fn backward(&mut self, loss_idx: usize) {
        let seed = Tensor::ones(self.tensors[loss_idx].shape());
        self.backward_from(loss_idx, seed);
    }

    /// Backward pass with a custom gradient seed tensor (for Jacobian computation).
    pub fn backward_with_seed(&mut self, loss_idx: usize, seed: &Tensor) {
        self.backward_from(loss_idx, seed.clone());
    }

    /// The one backward pass (Scholium job 0003). `backward` and
    /// `backward_with_seed` used to be two copies of it, and differed in the
    /// sign of zero (journal 0041); elementwise rules live in [`rules`].
    fn backward_from(&mut self, loss_idx: usize, seed: Tensor) {
        let collected = self.backward_core(
            loss_idx,
            seed,
            &|k| self.tensors[k].clone(),
            &|k| self.param_grads[k].is_some(),
        );
        for (i, grad) in collected {
            // A node with a gradient slot (every parameter) collects its
            // gradient. A slot of zeros (new, or after `zero_grad`) takes the
            // gradient as it is: adding it to +0.0 would turn -0.0 into +0.0.
            // Later passes add to it.
            let existing = self.param_grads[i].as_ref().expect("a gradient slot");
            let collected = if existing.with_slice(|v| v.iter().all(|&x| x == 0.0)) {
                grad
            } else {
                existing.add_unchecked(&grad)
            };
            self.param_grads[i] = Some(collected);
        }
    }

    /// The backward pass from `loss_idx` with gradient `seed`, on values
    /// `val(k)` of the nodes: [`Tensor`]s for first-order AD, or
    /// [`DualTensor`]s for forward-over-reverse (journal 0048). Written once,
    /// so the two cannot drift apart.
    ///
    /// Returns the gradient of every node `k` with `collect(k)`, in the order
    /// the pass reaches them (decreasing `k`).
    fn backward_core<V: GradValue>(
        &self,
        loss_idx: usize,
        seed: V,
        val: &dyn Fn(usize) -> V,
        collect: &dyn Fn(usize) -> bool,
    ) -> Vec<(usize, V)> {
        let n = self.ops.len();

        // Reachability from the loss (O(N)): unreached nodes are skipped.
        let mut reachable = vec![false; n];
        reachable[loss_idx] = true;
        for i in (0..=loss_idx).rev() {
            if !reachable[i] { continue; }
            self.mark_children_reachable(i, &mut reachable);
        }

        let mut grads: Vec<Option<V>> = vec![None; n];
        grads[loss_idx] = Some(seed);
        let mut collected = Vec::new();

        for i in (0..=loss_idx).rev() {
            if !reachable[i] { continue; }
            let grad = match grads[i].take() {
                Some(g) => g,
                None => continue,
            };
            if collect(i) {
                collected.push((i, grad.clone()));
            }

            match &self.ops[i] {
                GradOp::Input | GradOp::Parameter => {}
                // Element-wise binary ops broadcast their operands in the
                // forward pass, so the upstream gradient has the output
                // shape; reduce it back to each operand's own shape.
                &GradOp::Add(a, b) => {
                    accumulate_grad_unbroadcast(&mut grads, a, &grad, val(a).shape());
                    accumulate_grad_unbroadcast(&mut grads, b, &grad, val(b).shape());
                }
                &GradOp::Sub(a, b) => {
                    accumulate_grad_unbroadcast(&mut grads, a, &grad, val(a).shape());
                    let neg_grad = grad.neg();
                    accumulate_grad_unbroadcast(&mut grads, b, &neg_grad, val(b).shape());
                }
                &GradOp::Mul(a, b) => {
                    let (a_val, b_val) = (val(a), val(b));
                    let grad_a = grad.mul_elem(&b_val);
                    let grad_b = grad.mul_elem(&a_val);
                    accumulate_grad_unbroadcast(&mut grads, a, &grad_a, a_val.shape());
                    accumulate_grad_unbroadcast(&mut grads, b, &grad_b, b_val.shape());
                }
                &GradOp::Div(a, b) => {
                    let (a_val, b_val) = (val(a), val(b));
                    // d/da (a/b) = 1/b
                    let grad_a = grad.div_elem(&b_val);
                    // d/db (a/b) = -a/b^2
                    let b_sq = b_val.mul_elem(&b_val);
                    let neg_a = a_val.neg();
                    let grad_b = grad.mul_elem(&neg_a.div_elem(&b_sq));
                    accumulate_grad_unbroadcast(&mut grads, a, &grad_a, a_val.shape());
                    accumulate_grad_unbroadcast(&mut grads, b, &grad_b, b_val.shape());
                }
                &GradOp::Neg(a) => {
                    accumulate_grad(&mut grads, a, &grad.neg());
                }
                &GradOp::MatMul(a, b) => {
                    // d/da (a @ b) = grad @ b^T, d/db (a @ b) = a^T @ grad
                    let grad_a = grad.matmul(&val(b).transpose());
                    let grad_b = val(a).transpose().matmul(&grad);
                    accumulate_grad(&mut grads, a, &grad_a);
                    accumulate_grad(&mut grads, b, &grad_b);
                }
                &GradOp::Sum(a) => {
                    // Gradient of sum is all ones, scaled by upstream grad
                    let a_shape = val(a).shape().to_vec();
                    let grad_val = grad.scalars()[0];
                    let expanded = V::from_scalars(vec![grad_val; a_shape.iter().product()], &a_shape);
                    accumulate_grad(&mut grads, a, &expanded);
                }
                &GradOp::Mean(a) => {
                    let a_shape = val(a).shape().to_vec();
                    let n_elem = a_shape.iter().product::<usize>() as f64;
                    let grad_val = grad.scalars()[0] / <V::S as rules::Scalar>::cst(n_elem);
                    let expanded = V::from_scalars(vec![grad_val; a_shape.iter().product()], &a_shape);
                    accumulate_grad(&mut grads, a, &expanded);
                }
                &GradOp::ScalarMul(a, s) => {
                    accumulate_grad(&mut grads, a, &grad.scalar_mul(s));
                }
                &GradOp::StructField { parent, field_index, total_fields } => {
                    let pg = slot_backward(val(parent).shape(), field_index, total_fields, &grad);
                    accumulate_grad(&mut grads, parent, &pg);
                }
                &GradOp::MapLookup { map_node, key_index, total_keys } => {
                    let mg = slot_backward(val(map_node).shape(), key_index, total_keys, &grad);
                    accumulate_grad(&mut grads, map_node, &mg);
                }
                GradOp::Exp(_) | GradOp::Ln(_) | GradOp::Log2(_) | GradOp::Sin(_) | GradOp::Cos(_)
                | GradOp::Sqrt(_) | GradOp::Pow(..) | GradOp::Abs(_) | GradOp::Sigmoid(_)
                | GradOp::Relu(_) | GradOp::TanhAct(_) | GradOp::Gelu(_) | GradOp::Silu(_)
                | GradOp::Elu(_) | GradOp::Selu(_) | GradOp::Clamp { .. } => {
                    let (a, rule) = elementwise_of(&self.ops[i]).expect("an elementwise op");
                    let grad_a = val(a).elementwise_pullback(rule, &val(i), &grad);
                    accumulate_grad(&mut grads, a, &grad_a);
                }
                &GradOp::Softmax(a) => {
                    // Per row: grad_input = softmax * (grad - sum(grad * softmax))
                    let node = val(i);
                    let (_, inner) = rowwise::last_axis(node.shape());
                    let gi = rowwise::softmax_backward(&node.scalars(), &grad.scalars(), inner);
                    accumulate_grad(&mut grads, a, &V::from_scalars(gi, node.shape()));
                }
                &GradOp::CrossEntropy { logits, targets } => {
                    // grad_logits = upstream * (softmax(logits) * sum(targets) - targets), per row.
                    // No gradient flows to targets (they are labels).
                    let lv = val(logits);
                    let (_, inner) = rowwise::last_axis(lv.shape());
                    let upstream = grad.scalars()[0]; // CE produces a scalar
                    let gl = rowwise::cross_entropy_backward(
                        &lv.scalars(), &val(targets).scalars(), inner, upstream,
                    );
                    accumulate_grad(&mut grads, logits, &V::from_scalars(gl, lv.shape()));
                }
                &GradOp::LayerNorm(a) => {
                    // Per row: dx = (grad - mean(grad) - x_hat * mean(grad * x_hat)) / std
                    let av = val(a);
                    let (_, inner) = rowwise::last_axis(av.shape());
                    let dx = rowwise::layer_norm_backward(
                        &av.scalars(), &val(i).scalars(), &grad.scalars(), inner,
                    );
                    accumulate_grad(&mut grads, a, &V::from_scalars(dx, av.shape()));
                }
                &GradOp::BatchNorm(a) => {
                    let av = val(a);
                    let dx = rowwise::batch_norm_backward(
                        &av.scalars(), &val(i).scalars(), &grad.scalars(), av.shape(),
                    );
                    accumulate_grad(&mut grads, a, &V::from_scalars(dx, av.shape()));
                }
                &GradOp::Where { cond, on_true, on_false } => {
                    // No gradient to the condition, which is read as values.
                    let cond_data = val(cond).scalars();
                    let grad_data = grad.scalars();
                    let zero = <V::S as rules::Scalar>::cst(0.0);
                    let grad_true: Vec<V::S> = cond_data.iter().zip(grad_data.iter())
                        .map(|(&c, &g)| if rules::Scalar::value(c) != 0.0 { g } else { zero })
                        .collect();
                    let grad_false: Vec<V::S> = cond_data.iter().zip(grad_data.iter())
                        .map(|(&c, &g)| if rules::Scalar::value(c) != 0.0 { zero } else { g })
                        .collect();
                    accumulate_grad(&mut grads, on_true, &V::from_scalars(grad_true, grad.shape()));
                    accumulate_grad(&mut grads, on_false, &V::from_scalars(grad_false, grad.shape()));
                }
                GradOp::Reshape { input, original_shape } => {
                    accumulate_grad(&mut grads, *input, &grad.reshape(original_shape));
                }
                &GradOp::TransposeOp(a) => {
                    // Transpose is its own inverse for 2-D
                    accumulate_grad(&mut grads, a, &grad.transpose());
                }
                GradOp::Einsum { notation, inputs } => {
                    // The gradient for operand `pos` is multilinear in the
                    // upstream gradient and the *other* operands; operand
                    // `pos` itself supplies only its shape, so it is passed
                    // as a fixed zero placeholder, never as an argument.
                    for (pos, &k) in inputs.iter().enumerate() {
                        let mut args: Vec<V> = Vec::with_capacity(inputs.len());
                        args.push(grad.clone());
                        args.extend(inputs.iter().enumerate().filter(|&(q, _)| q != pos).map(|(_, &q)| val(q)));
                        let refs: Vec<&V> = args.iter().collect();
                        let hole = Tensor::zeros(val(k).shape());
                        let g = V::multilinear(&refs, &|xs: &[&Tensor]| {
                            let mut ops: Vec<&Tensor> = xs[1..].to_vec();
                            ops.insert(pos, &hole);
                            einsum_input_grad(notation, &ops, xs[0], pos)
                        })
                        .unwrap_or_else(|e| panic!("einsum backward: {e}"));
                        accumulate_grad(&mut grads, k, &g);
                    }
                }
                GradOp::CatOp { inputs, axis, sizes } => {
                    for (&idx, piece) in inputs.iter().zip(cat_backward(&grad, *axis, sizes)) {
                        accumulate_grad(&mut grads, idx, &piece);
                    }
                }
                GradOp::GatherOp { input, indices, axis } => {
                    // Scatter-add the gradient back to the gathered positions.
                    let input_shape = val(*input).shape().to_vec();
                    let g = gather_backward(&input_shape, indices, *axis, &grad.scalars());
                    accumulate_grad(&mut grads, *input, &V::from_scalars(g, &input_shape));
                }
                &GradOp::MlpLayer { input, weight, bias, activation } => {
                    // output = activation(z), z = input @ weight^T + bias
                    let z = mlp_affine(&val(input), &val(weight), &val(bias));
                    let dz = activation_pullback(activation, &z, &val(i), &grad);
                    mlp_affine_backward(&mut grads, &dz, (input, weight, bias), val);
                }
                &GradOp::MlpLayerMatMul { input, w1, b1, activation, w2 } => {
                    // CANA Phase 3.5b: output = h @ w2, h = activation(z),
                    // z = input @ w1^T + b1. Through the projection first:
                    //   d_h = d_output @ w2^T,  d_w2 = h^T @ d_output.
                    let z = mlp_affine(&val(input), &val(w1), &val(b1));
                    let h = activation_fwd(activation, &z);
                    let d_h = grad.matmul(&val(w2).transpose());
                    let d_w2 = h.transpose().matmul(&grad);
                    accumulate_grad(&mut grads, w2, &d_w2);
                    let dz = activation_pullback(activation, &z, &h, &d_h);
                    mlp_affine_backward(&mut grads, &dz, (input, w1, b1), val);
                }
            }
        }
        collected
    }

    /// Compute the Jacobian of a vector-valued output node with respect to
    /// a parameter node. Returns a 2D tensor of shape [output_dim, param_dim].
    ///
    /// Strategy: run backward once per output element with a one-hot seed.
    pub fn jacobian(&mut self, output_idx: usize, param_idx: usize) -> Tensor {
        let output_shape = self.tensors[output_idx].shape().to_vec();
        let output_dim: usize = output_shape.iter().product();
        let param_shape = self.tensors[param_idx].shape().to_vec();
        let param_dim: usize = param_shape.iter().product();

        let mut jac_data = vec![0.0_f64; output_dim * param_dim];

        for i in 0..output_dim {
            // Zero all gradients
            self.zero_grad();

            // Create one-hot seed for output element i
            let mut seed = vec![0.0_f64; output_dim];
            seed[i] = 1.0;
            let seed_tensor = Tensor::from_vec_unchecked(seed, &output_shape);

            // Run backward with this seed
            self.backward_with_seed(output_idx, &seed_tensor);

            // Read gradient of param node
            let grad = self.param_grads[param_idx].clone();
            if let Some(g) = grad {
                let g_vec = g.to_vec();
                for j in 0..param_dim {
                    jac_data[i * param_dim + j] = g_vec[j];
                }
            }
        }

        Tensor::from_vec_unchecked(jac_data, &[output_dim, param_dim])
    }

    /// Hessian-vector product `H v` by forward-over-reverse (Scholium job
    /// 0002, journal 0048): `H` is the Hessian of the sum of `loss_idx`'s
    /// elements with respect to parameter `param_idx`, and `v` has the
    /// parameter's shape.
    ///
    /// The forward pass is rerun on [`DualTensor`]s, with tangent `v` at the
    /// parameter, and the backward pass runs on those values: the tangent of
    /// the parameter's gradient is `H v`. Exact up to rounding; no step size.
    /// The value part is the ordinary gradient, to the bit. The graph is not
    /// changed.
    ///
    /// Second derivatives at a kink (`relu`, `abs`, `clamp`, `where`) are 0,
    /// as in JAX: the side taken by the primal value is differentiated.
    ///
    /// # Errors
    /// If `v` does not have the parameter's shape, or a node that depends on
    /// the parameter cannot be recomputed (`StructField`, `MapLookup`).
    pub fn hvp(&self, loss_idx: usize, param_idx: usize, v: &Tensor) -> Result<Tensor, String> {
        Ok(self.gradient_and_hvp(loss_idx, param_idx, v)?.1)
    }

    /// The gradient of the sum of `loss_idx`'s elements with respect to
    /// `param_idx`, and [`GradGraph::hvp`], from one forward-over-reverse
    /// pass. The gradient is the one [`GradGraph::backward`] gives, to the bit,
    /// computed again: no gradient slot is read or written.
    ///
    /// # Errors
    /// As [`GradGraph::hvp`].
    pub fn gradient_and_hvp(&self, loss_idx: usize, param_idx: usize, v: &Tensor) -> Result<(Tensor, Tensor), String> {
        let g = self.dual_gradient(loss_idx, param_idx, v)?;
        Ok((g.value, g.tangent))
    }

    /// The gradient of `loss_idx` with respect to `param_idx` on
    /// [`DualTensor`]s, the parameter's tangent being `v`.
    fn dual_gradient(&self, loss_idx: usize, param_idx: usize, v: &Tensor) -> Result<DualTensor, String> {
        let shape = self.tensors[param_idx].shape().to_vec();
        if v.shape() != shape.as_slice() {
            return Err(format!("hvp: v has shape {:?}, the parameter {:?}", v.shape(), shape));
        }
        let duals = self.dual_forward(loss_idx, param_idx, v)?;
        let seed = DualTensor::constant(Tensor::ones(self.tensors[loss_idx].shape()));
        let got = self.backward_core(loss_idx, seed, &|k| duals[k].clone(), &|k| k == param_idx);
        Ok(match got.into_iter().next() {
            Some((_, g)) => DualTensor::new(
                Tensor::from_vec_unchecked(g.value.to_vec(), &shape),
                Tensor::from_vec_unchecked(g.tangent.to_vec(), &shape),
            ),
            None => DualTensor::constant(Tensor::zeros(&shape)),
        })
    }

    /// Every node's value up to `loss_idx` as a [`DualTensor`]: tangent `v`
    /// at `param_idx`, recomputed by [`GradGraph::forward_op`] for the nodes
    /// that depend on it, tangent 0 elsewhere.
    fn dual_forward(&self, loss_idx: usize, param_idx: usize, v: &Tensor) -> Result<Vec<DualTensor>, String> {
        let dirty = self.dependents_of(param_idx, loss_idx.max(param_idx));
        for k in (param_idx + 1)..=loss_idx {
            if dirty[k] {
                self.check_recomputable(k)?;
            }
        }
        let mut duals: Vec<DualTensor> = Vec::with_capacity(loss_idx + 1);
        for k in 0..=loss_idx {
            let d = if k == param_idx {
                DualTensor::new(self.tensors[k].clone(), v.clone())
            } else if k > param_idx && dirty[k] {
                self.forward_op(k, &|j| duals[j].clone())?.expect("a leaf cannot depend on the parameter")
            } else {
                DualTensor::constant(self.tensors[k].clone())
            };
            duals.push(d);
        }
        Ok(duals)
    }

    /// The diagonal of the Hessian of the sum of `loss_idx`'s elements with
    /// respect to parameter `param_idx`, in the parameter's shape: one
    /// [`GradGraph::hvp`] per element, exact (journal 0048; central
    /// differences with a step before). The graph is not changed.
    ///
    /// # Errors
    /// As [`GradGraph::hvp`].
    pub fn hessian_diag(&self, loss_idx: usize, param_idx: usize) -> Result<Tensor, String> {
        let shape = self.tensors[param_idx].shape().to_vec();
        let n: usize = shape.iter().product();
        let mut diag = Vec::with_capacity(n);
        for i in 0..n {
            diag.push(self.hvp(loss_idx, param_idx, &unit(&shape, i))?.to_vec()[i]);
        }
        Ok(Tensor::from_vec_unchecked(diag, &shape))
    }

    /// The Hessian of the sum of `loss_idx`'s elements with respect to
    /// parameter `param_idx`: shape `[n, n]`, `n` the parameter's size, with
    /// row `i` = `H e_i` from [`GradGraph::hvp`]. Exact (journal 0048). In
    /// floating point it need not be symmetric to the bit; `H[i][j]` and
    /// `H[j][i]` agree to rounding. The graph is not changed.
    ///
    /// # Errors
    /// As [`GradGraph::hvp`].
    pub fn hessian(&self, loss_idx: usize, param_idx: usize) -> Result<Tensor, String> {
        let shape = self.tensors[param_idx].shape().to_vec();
        let n: usize = shape.iter().product();
        let mut data = Vec::with_capacity(n * n);
        for i in 0..n {
            data.extend(self.hvp(loss_idx, param_idx, &unit(&shape, i))?.to_vec());
        }
        Ok(Tensor::from_vec_unchecked(data, &[n, n]))
    }

    /// Direct operand indices of node `i`, in the same order as
    /// `mark_children_reachable`.
    fn op_inputs(&self, i: usize) -> Vec<usize> {
        match &self.ops[i] {
            GradOp::Input | GradOp::Parameter => vec![],
            GradOp::Add(a, b) | GradOp::Sub(a, b) | GradOp::Mul(a, b)
            | GradOp::Div(a, b) | GradOp::MatMul(a, b) => vec![*a, *b],
            GradOp::Neg(a) | GradOp::Sum(a) | GradOp::Mean(a)
            | GradOp::Exp(a) | GradOp::Ln(a) | GradOp::Sin(a)
            | GradOp::Cos(a) | GradOp::Sqrt(a) | GradOp::Sigmoid(a)
            | GradOp::Relu(a) | GradOp::TanhAct(a) | GradOp::Abs(a)
            | GradOp::Log2(a) | GradOp::Softmax(a) | GradOp::LayerNorm(a)
            | GradOp::BatchNorm(a) | GradOp::TransposeOp(a)
            | GradOp::Gelu(a) | GradOp::Silu(a) | GradOp::Elu(a)
            | GradOp::Selu(a) | GradOp::ScalarMul(a, _) | GradOp::Pow(a, _) => vec![*a],
            GradOp::CrossEntropy { logits, targets } => vec![*logits, *targets],
            GradOp::Clamp { input, .. } | GradOp::Reshape { input, .. }
            | GradOp::GatherOp { input, .. } => vec![*input],
            GradOp::Where { cond, on_true, on_false } => vec![*cond, *on_true, *on_false],
            GradOp::CatOp { inputs, .. } | GradOp::Einsum { inputs, .. } => inputs.clone(),
            GradOp::StructField { parent, .. } => vec![*parent],
            GradOp::MapLookup { map_node, .. } => vec![*map_node],
            GradOp::MlpLayer { input, weight, bias, .. } => vec![*input, *weight, *bias],
            GradOp::MlpLayerMatMul { input, w1, b1, w2, .. } => vec![*input, *w1, *b1, *w2],
        }
    }

    /// `dirty[k]` is true iff node `k` (for `k` in `src..=end`) is `src` or
    /// transitively depends on it. Nodes only reference earlier nodes, so one
    /// forward scan suffices.
    fn dependents_of(&self, src: usize, end: usize) -> Vec<bool> {
        let len = end.max(src) + 1;
        let mut dirty = vec![false; len];
        dirty[src] = true;
        for k in (src + 1)..len {
            dirty[k] = self.op_inputs(k).iter().any(|&c| c < len && dirty[c]);
        }
        dirty
    }

    /// `Err` if `reforward` has no rule to recompute node `node_i`.
    ///
    /// `StructField` and `MapLookup` nodes carry a tensor supplied from
    /// outside the graph (via `push_node`); the graph does not know how to
    /// derive it from the parent, so it cannot be recomputed.
    fn check_recomputable(&self, node_i: usize) -> Result<(), String> {
        let name = match &self.ops[node_i] {
            GradOp::StructField { .. } => "StructField",
            GradOp::MapLookup { .. } => "MapLookup",
            _ => return Ok(()),
        };
        Err(format!(
            "reforward: cannot recompute node {node_i} ({name}): its value is supplied \
             from outside the graph, so it would keep a stale forward value"
        ))
    }

    /// Re-run the forward pass for all nodes from `start` up to and including `end`.
    ///
    /// This is needed before backward when a parameter has been perturbed, so that
    /// intermediate computation nodes hold updated tensor values.
    /// Recompute forward-pass tensors for nodes `start..=end`, skipping
    /// `Input` and `Parameter` nodes (whose tensors are assumed up-to-date).
    /// Call `set_tensor()` on any parameters that changed before calling this.
    ///
    /// # Errors
    /// If any node in the range cannot be recomputed (`StructField`,
    /// `MapLookup`). The range is checked before any tensor is written, so on
    /// error the graph is unchanged.
    pub fn reforward(&mut self, start: usize, end: usize) -> Result<(), String> {
        self.reforward_masked(start, end, None)
    }

    /// [`GradGraph::reforward`], optionally restricted to the nodes whose
    /// `mask` entry is true.
    fn reforward_masked(&mut self, start: usize, end: usize, mask: Option<&[bool]>) -> Result<(), String> {
        let selected = |k: usize| mask.map_or(true, |m| m[k]);
        for node_i in start..=end {
            if selected(node_i) {
                self.check_recomputable(node_i)?;
            }
        }
        for node_i in start..=end {
            if !selected(node_i) {
                continue;
            }
            if let Some(t) = self.forward_op(node_i, &|k| self.tensors[k].clone())? {
                self.tensors[node_i] = t;
            }
        }
        Ok(())
    }

    /// The forward value of node `node_i` from its operands' values `val(k)`:
    /// `None` for a leaf. One copy for [`GradGraph::reforward`] (on
    /// [`Tensor`]s) and forward-over-reverse (on [`DualTensor`]s).
    ///
    /// # Errors
    /// For `StructField` and `MapLookup`, whose values come from outside.
    fn forward_op<V: GradValue>(&self, node_i: usize, val: &dyn Fn(usize) -> V) -> Result<Option<V>, String> {
        let out = match &self.ops[node_i] {
            GradOp::Input | GradOp::Parameter => return Ok(None),
            &GradOp::Add(a, b) => val(a).add(&val(b)),
            &GradOp::Sub(a, b) => val(a).sub(&val(b)),
            &GradOp::Mul(a, b) => val(a).mul_elem(&val(b)),
            &GradOp::Div(a, b) => val(a).div_elem(&val(b)),
            &GradOp::Neg(a) => val(a).neg(),
            &GradOp::ScalarMul(a, s) => val(a).scalar_mul(s),
            &GradOp::MatMul(a, b) => val(a).matmul(&val(b)),
            &GradOp::Sum(a) => V::from_scalars(vec![val(a).sum_all()], &[1]),
            &GradOp::Mean(a) => V::from_scalars(vec![val(a).mean_all()], &[1]),
            GradOp::Exp(_) | GradOp::Ln(_) | GradOp::Log2(_) | GradOp::Sin(_) | GradOp::Cos(_)
            | GradOp::Sqrt(_) | GradOp::Pow(..) | GradOp::Abs(_) | GradOp::Sigmoid(_)
            | GradOp::Relu(_) | GradOp::TanhAct(_) | GradOp::Gelu(_) | GradOp::Silu(_)
            | GradOp::Elu(_) | GradOp::Selu(_) | GradOp::Clamp { .. } => {
                let (a, rule) = elementwise_of(&self.ops[node_i]).expect("an elementwise op");
                val(a).elementwise_fwd(rule)
            }
            // The op keeps only the input's shape; the output's is the node's.
            GradOp::Reshape { input, .. } => V::from_scalars(val(*input).scalars(), self.tensors[node_i].shape()),
            &GradOp::TransposeOp(a) => val(a).transpose(),
            &GradOp::MlpLayer { input, weight, bias, activation } => {
                activation_fwd(activation, &mlp_affine(&val(input), &val(weight), &val(bias)))
            }
            &GradOp::MlpLayerMatMul { input, w1, b1, activation, w2 } => {
                // output = activation(input @ w1^T + b1) @ w2
                activation_fwd(activation, &mlp_affine(&val(input), &val(w1), &val(b1))).matmul(&val(w2))
            }
            &GradOp::Softmax(a) => Self::softmax_forward(&val(a)),
            &GradOp::CrossEntropy { logits, targets } => Self::cross_entropy_forward(&val(logits), &val(targets)),
            &GradOp::LayerNorm(a) => Self::layer_norm_forward(&val(a)),
            &GradOp::BatchNorm(a) => Self::batch_norm_forward(&val(a)),
            &GradOp::Where { cond, on_true, on_false } => {
                Self::where_forward(&val(cond), &val(on_true), &val(on_false))
            }
            GradOp::CatOp { inputs, axis, sizes } => {
                let ts: Vec<V> = inputs.iter().map(|&k| val(k)).collect();
                Self::cat_forward(&ts, *axis, sizes)
            }
            GradOp::Einsum { notation, inputs } => {
                let ts: Vec<V> = inputs.iter().map(|&k| val(k)).collect();
                let refs: Vec<&V> = ts.iter().collect();
                V::multilinear(&refs, &|xs: &[&Tensor]| Self::einsum_forward(notation, xs))?
            }
            GradOp::GatherOp { input, indices, axis } => Self::gather_forward(&val(*input), indices, *axis),
            // Never silently keep a stale value.
            GradOp::StructField { .. } | GradOp::MapLookup { .. } => {
                return Err(self.check_recomputable(node_i).unwrap_err());
            }
        };
        Ok(Some(out))
    }

    /// The diagonal of the Hessian: the same as [`GradGraph::hessian_diag`],
    /// kept under its old name. Exact since journal 0048.
    ///
    /// # Errors
    /// As [`GradGraph::hvp`].
    pub fn double_backward(&self, loss_idx: usize, param_idx: usize) -> Result<Tensor, String> {
        self.hessian_diag(loss_idx, param_idx)
    }

    /// Vectorized map (batched evaluation) over a batch dimension.
    ///
    /// For each tensor in `batch_data`, sets the input node `input_idx` to that tensor,
    /// re-evaluates all downstream nodes by re-running the forward pass (recomputing
    /// tensor values from the graph structure), and records the output node index
    /// after each evaluation.
    ///
    /// Returns a `Vec<usize>` of output node indices (one per batch element). After
    /// calling this, `g.value(results[k])` returns the output for batch element k.
    ///
    /// Note: This is a simple batched evaluation helper. It mutates node tensors
    /// in-place. After calling vmap_forward, the graph holds the values for the
    /// LAST batch element. Use `g.value(results[k])` to read individual results
    /// (stored in snapshot tensors inside each returned node).
    ///
    /// Implementation: for each batch element, set the input tensor, recompute
    /// every node that depends on `input_idx` with the same kernels as
    /// [`GradGraph::reforward`], and record the final node's value in a fresh
    /// snapshot `Input` node. Nodes that do not depend on the input keep their
    /// values, which stay correct for every element.
    ///
    /// # Errors
    /// If a node that depends on `input_idx` cannot be recomputed
    /// (`StructField`, `MapLookup`). This is checked before any tensor is
    /// written or any snapshot is pushed, so on error the graph is unchanged.
    pub fn vmap_forward(&mut self, input_idx: usize, batch_data: &[Tensor]) -> Result<Vec<usize>, String> {
        let mut result_indices = Vec::with_capacity(batch_data.len());
        let graph_len = self.ops.len();
        if batch_data.is_empty() || input_idx + 1 >= graph_len {
            // Nothing downstream to recompute: every element's output is the
            // input itself (or there is no element).
            for batch_tensor in batch_data {
                self.tensors[input_idx] = batch_tensor.clone();
                result_indices.push(self.push_snapshot(graph_len - 1));
            }
            return Ok(result_indices);
        }
        let last = graph_len - 1;
        // Recompute only what depends on the input. Snapshot nodes pushed by
        // earlier iterations lie beyond `last` and are never touched.
        let dirty = self.dependents_of(input_idx, last);
        for node_i in (input_idx + 1)..=last {
            if dirty[node_i] {
                self.check_recomputable(node_i)?;
            }
        }

        for batch_tensor in batch_data {
            self.tensors[input_idx] = batch_tensor.clone();
            self.reforward_masked(input_idx + 1, last, Some(&dirty))?;
            result_indices.push(self.push_snapshot(last));
        }
        Ok(result_indices)
    }

    /// Append an `Input` node holding a copy of node `src`'s current value.
    fn push_snapshot(&mut self, src: usize) -> usize {
        let snapshot_idx = self.ops.len();
        let value = self.tensors[src].clone();
        self.ops.push(GradOp::Input);
        self.tensors.push(value);
        self.param_grads.push(None);
        snapshot_idx
    }

}

/// Gradient of `O = einsum(notation, inputs)` with respect to `inputs[pos]`,
/// given the upstream gradient `grad` (shape of `O`).
///
/// For `"s1,...,sn->out"` the gradient of operand `i` is
/// `einsum("out,s1..(skip i)..sn->si", G, X1..(skip i)..Xn)`, contracted by
/// the same engine along its own optimiser-chosen path
/// (`contract_network` with no pinned path), so it is a deterministic
/// function of the notation, the shapes and the data. Two cases need more
/// than that one contraction:
///
/// * **one-sided labels** — a label of `si` that is in no other operand
///   and not in `out` was summed over `Xi` alone, so `O` does not depend on
///   its index: the gradient is the same for every value of it. The
///   contraction is done without the label and the result is broadcast
///   along its axis.
/// * **repeated labels** (`"ii->i"`, `"ii->"`) — the forward pass reads
///   only the diagonal, so the gradient is the contraction's value on the
///   diagonal and exactly `0.0` elsewhere.
///
/// Both are a pure copy (scatter) of the contraction's values: no extra
/// arithmetic, hence no extra rounding. A scalar output (shape `[1]`) is
/// read as a rank-0 operand.
pub fn einsum_input_grad(
    notation: &str,
    inputs: &[&Tensor],
    grad: &Tensor,
    pos: usize,
) -> Result<Tensor, String> {
    use cjc_runtime::contraction::{self as c, DenseOperand, Label};

    let spec = c::parse_einsum(notation)?;
    if spec.inputs.len() != inputs.len() || pos >= inputs.len() {
        return Err(format!(
            "{} input specs, {} tensors, operand {pos}",
            spec.inputs.len(),
            inputs.len()
        ));
    }
    let si = &spec.inputs[pos];
    let xshape = inputs[pos].shape().to_vec();
    if si.len() != xshape.len() {
        return Err(format!(
            "operand {pos}: spec has {} dims but tensor has {}",
            si.len(),
            xshape.len()
        ));
    }

    // Unique labels of si (first-appearance order) and, per axis, which
    // unique label it carries.
    let mut uniq: Vec<Label> = Vec::new();
    let mut axis_label: Vec<usize> = Vec::with_capacity(si.len());
    for &l in si {
        let u = match uniq.iter().position(|&x| x == l) {
            Some(u) => u,
            None => {
                uniq.push(l);
                uniq.len() - 1
            }
        };
        axis_label.push(u);
    }
    // Labels the upstream contraction can produce: those in `out` or in
    // another operand. The rest are one-sided and get broadcast.
    let connected = |l: Label| {
        spec.output.contains(&l)
            || spec
                .inputs
                .iter()
                .enumerate()
                .any(|(k, s)| k != pos && s.contains(&l))
    };
    let conn: Vec<Label> = uniq.iter().copied().filter(|&l| connected(l)).collect();

    // Upstream gradient as an operand. A scalar output is rank 0.
    let gdata = grad.to_vec();
    let gshape: Vec<usize> = if spec.output.is_empty() {
        if gdata.len() != 1 {
            return Err(format!(
                "scalar output but upstream gradient has {} elements",
                gdata.len()
            ));
        }
        Vec::new()
    } else {
        grad.shape().to_vec()
    };
    let mut operands = Vec::with_capacity(inputs.len());
    operands.push(DenseOperand {
        data: gdata,
        shape: gshape,
        labels: spec.output.clone(),
    });
    for (k, (labels, t)) in spec.inputs.iter().zip(inputs).enumerate() {
        if k != pos {
            operands.push(DenseOperand {
                data: t.to_vec(),
                shape: t.shape().to_vec(),
                labels: labels.clone(),
            });
        }
    }
    let h = c::contract_network(operands, &conn, None)?;

    if conn.as_slice() == si.as_slice() {
        // Plain case: no repeated and no one-sided labels.
        return Tensor::from_vec(h.data, &xshape).map_err(|e| format!("{e}"));
    }

    // Scatter: element x[idx] of the gradient is h at idx's values of the
    // connected labels if idx is on the diagonal of every repeated label,
    // else 0.0.
    let mut hstride_of = vec![0usize; uniq.len()];
    {
        let mut s = 1usize;
        for (cpos, &l) in conn.iter().enumerate().rev() {
            let u = uniq.iter().position(|&x| x == l).expect("conn ⊆ uniq");
            hstride_of[u] = s;
            s *= h.shape[cpos];
        }
    }
    let numel: usize = xshape.iter().product();
    let nd = xshape.len();
    let mut out = vec![0.0_f64; numel];
    let mut idx = vec![0usize; nd];
    let mut val_of = vec![0usize; uniq.len()];
    let mut seen = vec![false; uniq.len()];
    for slot in out.iter_mut() {
        seen.iter_mut().for_each(|s| *s = false);
        let mut on_diag = true;
        for d in 0..nd {
            let u = axis_label[d];
            if seen[u] {
                if val_of[u] != idx[d] {
                    on_diag = false;
                    break;
                }
            } else {
                seen[u] = true;
                val_of[u] = idx[d];
            }
        }
        if on_diag {
            let off: usize = (0..uniq.len()).map(|u| val_of[u] * hstride_of[u]).sum();
            *slot = h.data[off];
        }
        // Row-major increment.
        for d in (0..nd).rev() {
            idx[d] += 1;
            if idx[d] < xshape[d] {
                break;
            }
            idx[d] = 0;
        }
    }
    Tensor::from_vec(out, &xshape).map_err(|e| format!("{e}"))
}

/// Last-axis ("row-wise") kernels for softmax, cross-entropy and layer
/// norm, shared by the forward pass, `reforward` and both backward passes
/// (one copy of each formula, so the passes cannot drift apart: H-11).
///
/// A tensor is viewed as `rows × inner`, `inner` = its last dimension
/// (a 1-D tensor is one row; a scalar is one row of one). Every row is
/// computed on its own, so row i's bits depend only on row i: the ops are
/// batch-invariant (Phase 1 step 4, findings B1–B3; they used to normalise
/// over the whole flattened tensor). Within a row the arithmetic is exactly
/// what the whole-tensor version did for a 1-D input, so 1-D results keep
/// their bits.
mod rowwise {
    use crate::rules::{KahanSum, Scalar};

    /// `(rows, inner)` for a shape: rows of the last axis.
    pub(super) fn last_axis(shape: &[usize]) -> (usize, usize) {
        let len: usize = shape.iter().product();
        match shape.last().copied() {
            None => (len, 1),
            Some(0) => (0, 0),
            Some(inner) => (len / inner, inner),
        }
    }

    fn rows<S>(data: &[S], inner: usize) -> std::slice::ChunksExact<'_, S> {
        // `inner == 0` only for an empty tensor; any chunk size works then.
        data.chunks_exact(inner.max(1))
    }

    /// The largest primal value of a row, as a constant. Softmax and
    /// log-sum-exp do not depend on the shift, so its tangent is 0 exactly.
    fn shift<S: Scalar>(row: &[S]) -> S {
        S::cst(row.iter().map(|v| v.value()).fold(f64::NEG_INFINITY, f64::max))
    }

    fn kahan<S: Scalar>(values: impl IntoIterator<Item = S>) -> S {
        let mut acc = S::Sum::start();
        for v in values {
            acc.push(v);
        }
        acc.total()
    }

    pub(super) fn softmax<S: Scalar>(x: &[S], inner: usize) -> Vec<S> {
        let mut out = Vec::with_capacity(x.len());
        for row in rows(x, inner) {
            let max_val = shift(row);
            let exp_shifted: Vec<S> = row.iter().map(|&v| (v - max_val).det_exp()).collect();
            let sum_exp = kahan(exp_shifted.iter().copied());
            out.extend(exp_shifted.iter().map(|&e| e / sum_exp));
        }
        out
    }

    pub(super) fn softmax_backward<S: Scalar>(sm: &[S], grad: &[S], inner: usize) -> Vec<S> {
        let mut out = Vec::with_capacity(sm.len());
        for (s_row, g_row) in rows(sm, inner).zip(rows(grad, inner)) {
            let dot = kahan(g_row.iter().zip(s_row).map(|(&g, &s)| g * s));
            out.extend(s_row.iter().zip(g_row).map(|(&s, &g)| s * (g - dot)));
        }
        out
    }

    /// `-Σ_rows Σ_j t_ij · log_softmax(x_i)_j`, one accumulator in
    /// row-major order.
    pub(super) fn cross_entropy<S: Scalar>(logits: &[S], targets: &[S], inner: usize) -> S {
        let mut ce_acc = S::Sum::start();
        for (row, t_row) in rows(logits, inner).zip(rows(targets, inner)) {
            let max_val = shift(row);
            let shifted: Vec<S> = row.iter().map(|&v| v - max_val).collect();
            let log_sum_exp = kahan(shifted.iter().map(|&v| v.det_exp())).det_ln();
            for (&t, &v) in t_row.iter().zip(&shifted) {
                ce_acc.push(-t * (v - log_sum_exp));
            }
        }
        ce_acc.total()
    }

    /// `upstream * (softmax(x_i) * Σ_j t_ij - t_i)` per row. The shorter
    /// `softmax - targets` assumes that each row of targets sums to 1.
    ///
    /// With e = exp(x - max) and Z = Σ e, element j is computed as
    /// `(e_j * Σ_{i≠j} t_i - t_j * Σ_{i≠j} e_i) / Z`. No term is added and then
    /// taken away again, so `1 - softmax` keeps its digits when the softmax is
    /// near 1, and a large sum of targets loses none (journal 0044).
    pub(super) fn cross_entropy_backward<S: Scalar>(
        logits: &[S],
        targets: &[S],
        inner: usize,
        upstream: S,
    ) -> Vec<S> {
        let mut out = Vec::with_capacity(logits.len());
        for (row, t_row) in rows(logits, inner).zip(rows(targets, inner)) {
            let max_val = shift(row);
            let e: Vec<S> = row.iter().map(|&v| (v - max_val).det_exp()).collect();
            let z = kahan(e.iter().copied());
            let (e_others, t_others) = (sums_of_others(&e), sums_of_others(t_row));
            for j in 0..e.len() {
                let g = (e[j] * t_others[j] - t_row[j] * e_others[j]) / z;
                // On `Dual`, the quotient rule on that expression cancels its
                // two large terms (`t_j E_j E_j'`) and keeps a small one with
                // few digits (journal 0048). The tangent comes from the same
                // function as `p T - t q`, p = e/z, q = E/z with the tangent
                // of `1 - p`: p' is the softmax tangent, and nothing cancels.
                let g = g.with_tangent_of(|| {
                    let p = e[j] / z;
                    let q = (e_others[j] / z).with_tangent_of(|| S::cst(1.0) - p);
                    p * t_others[j] - t_row[j] * q
                });
                out.push(upstream * g);
            }
        }
        out
    }

    /// For each j, the sum of every element but `x[j]`: a prefix sum plus a
    /// suffix sum, each in a fixed order.
    fn sums_of_others<S: Scalar>(x: &[S]) -> Vec<S> {
        let mut suffix = vec![S::cst(0.0); x.len() + 1];
        let mut acc = S::Sum::start();
        for j in (0..x.len()).rev() {
            acc.push(x[j]);
            suffix[j] = acc.total();
        }
        let mut acc = S::Sum::start();
        let mut out = Vec::with_capacity(x.len());
        for j in 0..x.len() {
            out.push(acc.total() + suffix[j + 1]);
            acc.push(x[j]);
        }
        out
    }

    const LN_EPS: f64 = 1e-5;

    /// Mean and `sqrt(var + eps)` of one row (population variance).
    fn mean_std<S: Scalar>(row: &[S]) -> (S, S) {
        let n = S::cst(row.len() as f64);
        let mean = kahan(row.iter().copied()) / n;
        let var = kahan(row.iter().map(|&v| {
            let d = v - mean;
            d * d
        })) / n;
        (mean, (var + S::cst(LN_EPS)).sqrt())
    }

    pub(super) fn layer_norm<S: Scalar>(x: &[S], inner: usize) -> Vec<S> {
        let mut out = Vec::with_capacity(x.len());
        for row in rows(x, inner) {
            let (mean, std) = mean_std(row);
            out.extend(row.iter().map(|&v| (v - mean) / std));
        }
        out
    }

    pub(super) fn layer_norm_backward<S: Scalar>(
        x: &[S],
        x_hat: &[S],
        grad: &[S],
        inner: usize,
    ) -> Vec<S> {
        let mut out = Vec::with_capacity(x.len());
        for ((row, xh_row), g_row) in rows(x, inner).zip(rows(x_hat, inner)).zip(rows(grad, inner)) {
            let n = S::cst(row.len() as f64);
            let (_, std_val) = mean_std(row);
            let mean_grad = kahan(g_row.iter().copied()) / n;
            let mean_grad_xhat = kahan(g_row.iter().zip(xh_row).map(|(&g, &xh)| g * xh)) / n;
            out.extend(
                g_row
                    .iter()
                    .zip(xh_row)
                    .map(|(&g, &xh)| (g - mean_grad - xh * mean_grad_xhat) / std_val),
            );
        }
        out
    }

    /// `(batch, features)`: the first axis, and everything after it.
    fn first_axis(shape: &[usize]) -> (usize, usize) {
        let batch = shape.first().copied().unwrap_or(1);
        (batch, shape.iter().skip(1).product())
    }

    /// Row-major `rows x cols` to `cols x rows`.
    fn transposed<S: Copy>(x: &[S], rows: usize, cols: usize) -> Vec<S> {
        (0..cols).flat_map(|c| (0..rows).map(move |r| x[r * cols + c])).collect()
    }

    /// Each feature over the batch: [`layer_norm`] of the transposed data.
    pub(super) fn batch_norm<S: Scalar>(x: &[S], shape: &[usize]) -> Vec<S> {
        let (batch, features) = first_axis(shape);
        transposed(&layer_norm(&transposed(x, batch, features), batch), features, batch)
    }

    pub(super) fn batch_norm_backward<S: Scalar>(x: &[S], x_hat: &[S], grad: &[S], shape: &[usize]) -> Vec<S> {
        let (batch, features) = first_axis(shape);
        let t = |v: &[S]| transposed(v, batch, features);
        transposed(&layer_norm_backward(&t(x), &t(x_hat), &t(grad), batch), features, batch)
    }
}

/// `(outer, axis_len, inner)` for selecting along `axis` of `shape`: the
/// tensor is `outer` blocks of `axis_len` slices of `inner` elements.
/// A scalar (empty shape) is one block of one slice of one element.
fn gather_layout(shape: &[usize], axis: usize) -> (usize, usize, usize) {
    if shape.is_empty() {
        return (1, 1, 1);
    }
    let outer: usize = shape[..axis].iter().product();
    let inner: usize = shape[axis + 1..].iter().product();
    (outer, shape[axis], inner)
}

/// The unit vector `e_i` in a tensor of `shape`.
fn unit(shape: &[usize], i: usize) -> Tensor {
    let mut e = vec![0.0; shape.iter().product()];
    e[i] = 1.0;
    Tensor::from_vec_unchecked(e, shape)
}

/// `input @ weight^T + bias`, the affine part of a fused MLP layer.
fn mlp_affine<V: GradValue>(input: &V, weight: &V, bias: &V) -> V {
    input.matmul(&weight.transpose()).add(bias)
}

/// Gradients of `z = input @ weight^T + bias` from `dz`:
/// `d_input = dz @ weight`, `d_weight = dz^T @ input`, and `d_bias` is
/// `dz` reduced to the bias's shape, in that order. These are the rules
/// of the separate `matmul`, `transpose` and `add` ops, so a fused layer
/// has the gradients of the layer built from them, to the bit; the bias
/// sum is Kahan's, as every reduction (it was a plain sum before
/// journal 0046).
fn mlp_affine_backward<V: GradValue>(
    grads: &mut [Option<V>],
    dz: &V,
    (input, weight, bias): (usize, usize, usize),
    val: &dyn Fn(usize) -> V,
) {
    accumulate_grad(grads, input, &dz.matmul(&val(weight)));
    accumulate_grad(grads, weight, &dz.transpose().matmul(&val(input)));
    accumulate_grad_unbroadcast(grads, bias, dz, val(bias).shape());
}

/// A fused layer's activation: the identity for `None`.
fn activation_fwd<V: GradValue>(act: pinn::Activation, z: &V) -> V {
    match Elementwise::of_activation(act) {
        Some(rule) => z.elementwise_fwd(rule),
        None => z.clone(),
    }
}

/// A fused layer's activation pullback: `g` itself for `None`.
fn activation_pullback<V: GradValue>(act: pinn::Activation, z: &V, h: &V, g: &V) -> V {
    match Elementwise::of_activation(act) {
        Some(rule) => z.elementwise_pullback(rule, h, g),
        None => g.clone(),
    }
}

/// Backward of [`GradGraph::cat`]: cut `grad` along `axis` into one piece
/// per input.
fn cat_backward<V: GradValue>(grad: &V, axis: usize, sizes: &[usize]) -> Vec<V> {
    let data = grad.scalars();
    let (outer, total, inner) = gather_layout(grad.shape(), axis);
    let mut start = 0;
    let mut pieces = Vec::with_capacity(sizes.len());
    for &size in sizes {
        let mut piece = Vec::with_capacity(outer * size * inner);
        for o in 0..outer {
            let at = (o * total + start) * inner;
            piece.extend_from_slice(&data[at..at + size * inner]);
        }
        let mut shape = grad.shape().to_vec();
        shape[axis] = size;
        pieces.push(V::from_scalars(piece, &shape));
        start += size;
    }
    pieces
}

/// Backward of [`GradGraph::gather`]: scatter-add `grad` to the gathered
/// positions with plain `+` in a fixed order (outer block, then index
/// position, then inner element), so a repeated index sums its gradients in
/// index order. For 1-D and 2-D axis 0 this is the same order as before
/// Phase 1 step 4.
fn gather_backward<S: rules::Scalar>(input_shape: &[usize], indices: &[usize], axis: usize, grad: &[S]) -> Vec<S> {
    let (outer, axis_len, inner) = gather_layout(input_shape, axis);
    let mut scatter = vec![S::cst(0.0); outer * axis_len * inner];
    let n_idx = indices.len();
    for o in 0..outer {
        for (gi, &idx) in indices.iter().enumerate() {
            let dst = (o * axis_len + idx) * inner;
            let src = (o * n_idx + gi) * inner;
            for c in 0..inner {
                scatter[dst + c] = scatter[dst + c] + grad[src + c];
            }
        }
    }
    scatter
}

/// Backward of `StructField` and `MapLookup`: the parent holds `total` slots
/// of equal size, and only slot `index` was read.
fn slot_backward<V: GradValue>(parent_shape: &[usize], index: usize, total: usize, grad: &V) -> V {
    let size: usize = parent_shape.iter().product();
    let start = index * (size / total);
    let g = grad.scalars();
    let mut out = vec![<V::S as rules::Scalar>::cst(0.0); size];
    out[start..start + g.len()].copy_from_slice(&g);
    V::from_scalars(out, parent_shape)
}

/// The elementwise rule of an op and its operand, if it is elementwise.
fn elementwise_of(op: &GradOp) -> Option<(usize, Elementwise)> {
    let pair = match *op {
        GradOp::Exp(a) => (a, Elementwise::Exp),
        GradOp::Ln(a) => (a, Elementwise::Ln),
        GradOp::Log2(a) => (a, Elementwise::Log2),
        GradOp::Sin(a) => (a, Elementwise::Sin),
        GradOp::Cos(a) => (a, Elementwise::Cos),
        GradOp::Sqrt(a) => (a, Elementwise::Sqrt),
        GradOp::Pow(a, n) => (a, Elementwise::Pow(n)),
        GradOp::Abs(a) => (a, Elementwise::Abs),
        GradOp::Sigmoid(a) => (a, Elementwise::Sigmoid),
        GradOp::Relu(a) => (a, Elementwise::Relu),
        GradOp::TanhAct(a) => (a, Elementwise::Tanh),
        GradOp::Gelu(a) => (a, Elementwise::Gelu),
        GradOp::Silu(a) => (a, Elementwise::Silu),
        GradOp::Elu(a) => (a, Elementwise::Elu),
        GradOp::Selu(a) => (a, Elementwise::Selu),
        GradOp::Clamp { input, min, max } => (input, Elementwise::Clamp { min, max }),
        _ => return None,
    };
    Some(pair)
}

fn accumulate_grad<V: GradValue>(grads: &mut [Option<V>], idx: usize, grad: &V) {
    match &mut grads[idx] {
        Some(existing) => {
            existing.add_assign(grad);
        }
        slot @ None => {
            *slot = Some(grad.clone());
        }
    }
}

/// [`accumulate_grad`] for an operand of a broadcasting op: when `grad` has
/// the (larger) broadcast output shape, it is first reduced to
/// `target_shape` with [`unbroadcast`]. The same-shape case is passed
/// through untouched, so non-broadcast graphs are bit-identical to before.
fn accumulate_grad_unbroadcast<V: GradValue>(
    grads: &mut [Option<V>],
    idx: usize,
    grad: &V,
    target_shape: &[usize],
) {
    if grad.shape() == target_shape {
        accumulate_grad(grads, idx, grad);
    } else {
        accumulate_grad(grads, idx, &unbroadcast_value(grad, target_shape));
    }
}

/// Reduce a gradient computed at a broadcast output shape back to the shape
/// of the operand that was broadcast (NumPy rules; the adjoint of
/// `Tensor::broadcast_to`).
///
/// Sums over (a) the leading axes the operand did not have and (b) every
/// axis where the operand had size 1 but the gradient does not. Each output
/// element accumulates its contributions in increasing row-major order of
/// the gradient with a Kahan-compensated accumulator, so the result is
/// deterministic and independent of thread count.
///
/// A gradient whose rank is *smaller* than `target_shape` is treated as
/// left-padded with size-1 axes (e.g. `[3]` into `[1, 3]` is a pure reshape).
///
/// # Panics
/// If `target_shape` does not broadcast to `grad`'s shape.
pub fn unbroadcast(grad: &Tensor, target_shape: &[usize]) -> Tensor {
    unbroadcast_value(grad, target_shape)
}

/// [`unbroadcast`] for any [`GradValue`]; on a `DualTensor` the tangents are
/// summed by their own Kahan accumulators.
fn unbroadcast_value<V: GradValue>(grad: &V, target_shape: &[usize]) -> V {
    let gshape = grad.shape();
    if gshape == target_shape {
        return grad.clone();
    }
    let nd = gshape.len().max(target_shape.len());
    let pad_dims = |s: &[usize]| -> Vec<usize> {
        let mut v = vec![1usize; nd - s.len()];
        v.extend_from_slice(s);
        v
    };
    let gdims = pad_dims(gshape);
    let tdims = pad_dims(target_shape);
    for d in 0..nd {
        assert!(
            tdims[d] == gdims[d] || tdims[d] == 1,
            "unbroadcast: gradient shape {:?} is not a broadcast of {:?}",
            gshape,
            target_shape
        );
    }
    // Row-major strides of the target, with stride 0 on reduced axes.
    let mut tstrides = vec![0usize; nd];
    let mut stride = 1usize;
    for d in (0..nd).rev() {
        if tdims[d] == gdims[d] {
            tstrides[d] = stride;
        }
        stride *= tdims[d];
    }
    let out_len: usize = target_shape.iter().product();
    let mut accs: Vec<<V::S as rules::Scalar>::Sum> = (0..out_len).map(|_| KahanSum::start()).collect();
    let data = grad.scalars();
    let mut index = vec![0usize; nd];
    for &v in &data {
        let mut o = 0usize;
        for d in 0..nd {
            o += index[d] * tstrides[d];
        }
        accs[o].push(v);
        for d in (0..nd).rev() {
            index[d] += 1;
            if index[d] < gdims[d] {
                break;
            }
            index[d] = 0;
        }
    }
    V::from_scalars(accs.iter().map(|a| a.total()).collect(), target_shape)
}

// Close the impl block — backward_with_seed, jacobian, hessian_diag are all inside impl GradGraph

impl Default for GradGraph {
    fn default() -> Self {
        Self::new()
    }
}

// ── Finite Difference Validation ────────────────────────────────

/// Validate gradient using finite differences.
pub fn check_grad_finite_diff<F>(
    f: F,
    x: f64,
    expected_grad: f64,
    eps: f64,
    tol: f64,
) -> bool
where
    F: Fn(f64) -> f64,
{
    let fd_grad = (f(x + eps) - f(x - eps)) / (2.0 * eps);
    (fd_grad - expected_grad).abs() < tol
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── Forward Mode Tests ──────────────────────────────────

    #[test]
    fn test_dual_add() {
        let a = Dual::variable(3.0);
        let b = Dual::constant(2.0);
        let c = a + b;
        assert_eq!(c.value, 5.0);
        assert_eq!(c.deriv, 1.0);
    }

    #[test]
    fn test_dual_mul() {
        let a = Dual::variable(3.0);
        let b = Dual::constant(2.0);
        let c = a * b;
        assert_eq!(c.value, 6.0);
        assert_eq!(c.deriv, 2.0); // d/dx (x * 2) = 2
    }

    #[test]
    fn test_dual_chain_rule() {
        // f(x) = x^2 + 2x + 1, f'(x) = 2x + 2, f'(3) = 8
        let x = Dual::variable(3.0);
        let result = x.clone() * x.clone() + Dual::constant(2.0) * x + Dual::one();
        assert_eq!(result.value, 16.0);
        assert_eq!(result.deriv, 8.0);
    }

    #[test]
    fn test_dual_exp() {
        let x = Dual::variable(1.0);
        let result = x.exp();
        assert!((result.value - std::f64::consts::E).abs() < 1e-10);
        assert!((result.deriv - std::f64::consts::E).abs() < 1e-10);
    }

    #[test]
    fn test_dual_sin_cos() {
        let x = Dual::variable(0.0);
        let sin_x = x.clone().sin();
        let cos_x = x.cos();
        assert!((sin_x.value - 0.0).abs() < 1e-10);
        assert!((sin_x.deriv - 1.0).abs() < 1e-10); // d/dx sin(x) at 0 = cos(0) = 1
        assert!((cos_x.value - 1.0).abs() < 1e-10);
        assert!((cos_x.deriv - 0.0).abs() < 1e-10); // d/dx cos(x) at 0 = -sin(0) = 0
    }

    #[test]
    fn test_dual_div() {
        let a = Dual::variable(6.0);
        let b = Dual::constant(3.0);
        let c = a / b;
        assert_eq!(c.value, 2.0);
        assert!((c.deriv - 1.0 / 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_finite_diff_validation() {
        // f(x) = x^2, f'(3) = 6
        let f = |x: f64| x * x;
        assert!(check_grad_finite_diff(f, 3.0, 6.0, 1e-7, 1e-5));
    }

    // ── Reverse Mode Tests ──────────────────────────────────

    #[test]
    fn test_reverse_add() {
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![3.0], &[1]));
        let b = g.parameter(Tensor::from_vec_unchecked(vec![2.0], &[1]));
        let c = g.add(a, b);

        g.backward(c);

        let ga = g.grad(a).unwrap();
        let gb = g.grad(b).unwrap();
        assert!((ga.to_vec()[0] - 1.0).abs() < 1e-10);
        assert!((gb.to_vec()[0] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_reverse_mul() {
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![3.0], &[1]));
        let b = g.parameter(Tensor::from_vec_unchecked(vec![2.0], &[1]));
        let c = g.mul(a, b);

        g.backward(c);

        let ga = g.grad(a).unwrap();
        let gb = g.grad(b).unwrap();
        assert!((ga.to_vec()[0] - 2.0).abs() < 1e-10); // d/da (a*b) = b = 2
        assert!((gb.to_vec()[0] - 3.0).abs() < 1e-10); // d/db (a*b) = a = 3
    }

    #[test]
    fn test_reverse_matmul_gradient() {
        let mut g = GradGraph::new();

        // Simple 2x2 matmul
        let a = g.parameter(Tensor::from_vec_unchecked(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]));
        let b = g.parameter(Tensor::from_vec_unchecked(vec![5.0, 6.0, 7.0, 8.0], &[2, 2]));
        let c = g.matmul(a, b);
        let loss = g.sum(c);

        g.backward(loss);

        // Gradient of sum(A @ B) w.r.t. A = ones @ B^T
        let ga = g.grad(a).unwrap();
        let ga_data = ga.to_vec();
        // B^T = [[5,7],[6,8]], ones@B^T = [[5+7, 6+8],[5+7, 6+8]] = [[12,14],[12,14]]
        // Wait: grad = ones(2,2), grad @ B^T
        // B^T = [[5,7],[6,8]]
        // ones(2,2) @ B^T = [[5+6, 7+8],[5+6, 7+8]] = [[11,15],[11,15]]
        assert!((ga_data[0] - 11.0).abs() < 1e-10);
        assert!((ga_data[1] - 15.0).abs() < 1e-10);
    }

    #[test]
    fn test_reverse_mean_gradient() {
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![2.0, 4.0, 6.0, 8.0], &[4]));
        let loss = g.mean(a);

        g.backward(loss);

        let ga = g.grad(a).unwrap();
        let ga_data = ga.to_vec();
        // d/da mean(a) = 1/N for each element
        for &v in &ga_data {
            assert!((v - 0.25).abs() < 1e-10);
        }
    }

    // ── Phase B8: Reverse Mode Transcendental & Activation Tests ──

    #[test]
    fn test_reverse_sin() {
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![0.0], &[1]));
        let b = g.sin(a);
        g.backward(b);
        let ga = g.grad(a).unwrap();
        // d/dx sin(x) at x=0 = cos(0) = 1.0
        assert!((ga.to_vec()[0] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_reverse_cos() {
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![0.0], &[1]));
        let b = g.cos(a);
        g.backward(b);
        let ga = g.grad(a).unwrap();
        // d/dx cos(x) at x=0 = -sin(0) = 0.0
        assert!(ga.to_vec()[0].abs() < 1e-10);
    }

    #[test]
    fn test_reverse_sqrt() {
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![4.0], &[1]));
        let b = g.sqrt(a);
        g.backward(b);
        let ga = g.grad(a).unwrap();
        // d/dx sqrt(x) at x=4 = 1/(2*2) = 0.25
        assert!((ga.to_vec()[0] - 0.25).abs() < 1e-10);
    }

    #[test]
    fn test_reverse_pow() {
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![2.0], &[1]));
        let b = g.pow(a, 3.0); // x^3
        g.backward(b);
        let ga = g.grad(a).unwrap();
        // d/dx x^3 at x=2 = 3*4 = 12.0
        assert!((ga.to_vec()[0] - 12.0).abs() < 1e-10);
    }

    #[test]
    fn test_reverse_sigmoid() {
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![0.0], &[1]));
        let b = g.sigmoid(a);
        g.backward(b);
        let ga = g.grad(a).unwrap();
        // sigmoid(0) = 0.5, sigmoid'(0) = 0.5 * 0.5 = 0.25
        assert!((ga.to_vec()[0] - 0.25).abs() < 1e-10);
    }

    #[test]
    fn test_reverse_relu_positive() {
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![3.0], &[1]));
        let b = g.relu(a);
        g.backward(b);
        let ga = g.grad(a).unwrap();
        // relu'(3) = 1.0
        assert!((ga.to_vec()[0] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_reverse_relu_negative() {
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![-2.0], &[1]));
        let b = g.relu(a);
        g.backward(b);
        let ga = g.grad(a).unwrap();
        // relu'(-2) = 0.0
        assert!(ga.to_vec()[0].abs() < 1e-10);
    }

    #[test]
    fn test_reverse_tanh() {
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![0.0], &[1]));
        let b = g.tanh_act(a);
        g.backward(b);
        let ga = g.grad(a).unwrap();
        // tanh'(0) = 1 - tanh(0)^2 = 1 - 0 = 1.0
        assert!((ga.to_vec()[0] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_reverse_sin_cos_chain() {
        // f(x) = sin(cos(x)), f'(x) = cos(cos(x)) * (-sin(x))
        // at x=1: f'(1) = cos(cos(1)) * (-sin(1))
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![1.0], &[1]));
        let c = g.cos(a);
        let s = g.sin(c);
        g.backward(s);
        let ga = g.grad(a).unwrap();
        let expected = 1.0_f64.cos().cos() * (-1.0_f64.sin());
        assert!((ga.to_vec()[0] - expected).abs() < 1e-10, "got {}, expected {expected}", ga.to_vec()[0]);
    }

    #[test]
    fn test_reverse_sigmoid_sum() {
        // f(x) = sum(sigmoid(x)) for vector x
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![0.0, 1.0, -1.0], &[3]));
        let s = g.sigmoid(a);
        let loss = g.sum(s);
        g.backward(loss);
        let ga = g.grad(a).unwrap();
        let ga_data = ga.to_vec();
        // sigmoid'(0) = 0.25, sigmoid'(1) = sig(1)*(1-sig(1)), sigmoid'(-1) = sig(-1)*(1-sig(-1))
        let sig1 = 1.0 / (1.0 + (-1.0_f64).exp());
        let sig_neg1 = 1.0 / (1.0 + 1.0_f64.exp());
        assert!((ga_data[0] - 0.25).abs() < 1e-10);
        assert!((ga_data[1] - sig1 * (1.0 - sig1)).abs() < 1e-10);
        assert!((ga_data[2] - sig_neg1 * (1.0 - sig_neg1)).abs() < 1e-10);
    }

    #[test]
    fn test_b8_determinism() {
        let mut g1 = GradGraph::new();
        let a1 = g1.parameter(Tensor::from_vec_unchecked(vec![1.5], &[1]));
        let s1 = g1.sin(a1);
        g1.backward(s1);
        let ga1 = g1.grad(a1).unwrap().to_vec()[0];

        let mut g2 = GradGraph::new();
        let a2 = g2.parameter(Tensor::from_vec_unchecked(vec![1.5], &[1]));
        let s2 = g2.sin(a2);
        g2.backward(s2);
        let ga2 = g2.grad(a2).unwrap().to_vec()[0];

        assert_eq!(ga1.to_bits(), ga2.to_bits());
    }

    #[test]
    fn test_reverse_mse_loss() {
        // MSE = mean((pred - target)^2)
        let mut g = GradGraph::new();

        let w = g.parameter(Tensor::from_vec_unchecked(vec![1.0, 1.0], &[2, 1]));
        let x = g.input(Tensor::from_vec_unchecked(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]));
        let target = g.input(Tensor::from_vec_unchecked(vec![3.0, 7.0], &[2, 1]));

        let pred = g.matmul(x, w);
        let diff = g.sub(pred, target);
        let sq = g.mul(diff, diff);
        let loss = g.mean(sq);

        let loss_val = g.value(loss);
        g.backward(loss);

        let gw = g.grad(w).unwrap();

        // Verify loss is finite and gradient exists
        assert!(loss_val.is_finite());
        assert_eq!(gw.to_vec().len(), 2);
        for &v in &gw.to_vec() {
            assert!(v.is_finite());
        }
    }

    // ── Phase C1: Reverse Mode Tests for New Forward Methods ──

    #[test]
    fn test_reverse_div() {
        // f(x) = x / 2, f'(x) = 0.5
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![6.0], &[1]));
        let b = g.input(Tensor::from_vec_unchecked(vec![2.0], &[1]));
        let c = g.div(a, b);
        g.backward(c);
        let ga = g.grad(a).unwrap();
        assert!((ga.to_vec()[0] - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_reverse_neg() {
        // f(x) = -x, f'(x) = -1
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![3.0], &[1]));
        let c = g.neg(a);
        g.backward(c);
        let ga = g.grad(a).unwrap();
        assert!((ga.to_vec()[0] - (-1.0)).abs() < 1e-10);
    }

    #[test]
    fn test_reverse_scalar_mul() {
        // f(x) = 3x, f'(x) = 3
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![2.0], &[1]));
        let c = g.scalar_mul(a, 3.0);
        g.backward(c);
        let ga = g.grad(a).unwrap();
        assert!((ga.to_vec()[0] - 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_reverse_exp() {
        // f(x) = exp(x), f'(x) = exp(x)
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![1.0], &[1]));
        let c = g.exp(a);
        g.backward(c);
        let ga = g.grad(a).unwrap();
        assert!((ga.to_vec()[0] - std::f64::consts::E).abs() < 1e-10);
    }

    #[test]
    fn test_reverse_ln() {
        // f(x) = ln(x), f'(x) = 1/x, at x=2 → 0.5
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![2.0], &[1]));
        let c = g.ln(a);
        g.backward(c);
        let ga = g.grad(a).unwrap();
        assert!((ga.to_vec()[0] - 0.5).abs() < 1e-10);
    }

    // ── Phase 8: Extended AD Tests ──

    #[test]
    fn test_reverse_abs_positive() {
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![3.0], &[1]));
        let b = g.abs(a);
        g.backward(b);
        let ga = g.grad(a).unwrap();
        // abs'(3) = sign(3) = 1.0
        assert!((ga.to_vec()[0] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_reverse_abs_negative() {
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![-2.5], &[1]));
        let b = g.abs(a);
        g.backward(b);
        let ga = g.grad(a).unwrap();
        // abs'(-2.5) = sign(-2.5) = -1.0
        assert!((ga.to_vec()[0] - (-1.0)).abs() < 1e-10);
    }

    #[test]
    fn test_reverse_abs_zero() {
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![0.0], &[1]));
        let b = g.abs(a);
        g.backward(b);
        let ga = g.grad(a).unwrap();
        // abs'(0) = 0.0 (subgradient convention)
        assert!(ga.to_vec()[0].abs() < 1e-10);
    }

    #[test]
    fn test_reverse_abs_vector() {
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![-1.0, 2.0, 0.0, -3.0], &[4]));
        let b = g.abs(a);
        let loss = g.sum(b);
        g.backward(loss);
        let ga = g.grad(a).unwrap();
        let expected = vec![-1.0, 1.0, 0.0, -1.0];
        for (i, (&got, &exp)) in ga.to_vec().iter().zip(expected.iter()).enumerate() {
            assert!((got - exp).abs() < 1e-10, "abs grad[{i}]: got {got}, expected {exp}");
        }
    }

    #[test]
    fn test_reverse_log2() {
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![4.0], &[1]));
        let b = g.log2(a);
        g.backward(b);
        let ga = g.grad(a).unwrap();
        // d/dx log2(x) at x=4 = 1/(4 * ln(2))
        let expected = 1.0 / (4.0 * std::f64::consts::LN_2);
        assert!((ga.to_vec()[0] - expected).abs() < 1e-10);
    }

    #[test]
    fn test_reverse_log2_vector() {
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![1.0, 2.0, 8.0], &[3]));
        let b = g.log2(a);
        let loss = g.sum(b);
        g.backward(loss);
        let ga = g.grad(a).unwrap();
        let ln2 = std::f64::consts::LN_2;
        let expected = vec![1.0 / (1.0 * ln2), 1.0 / (2.0 * ln2), 1.0 / (8.0 * ln2)];
        for (i, (&got, &exp)) in ga.to_vec().iter().zip(expected.iter()).enumerate() {
            assert!((got - exp).abs() < 1e-10, "log2 grad[{i}]: got {got}, expected {exp}");
        }
    }

    #[test]
    fn test_softmax_forward() {
        let mut g = GradGraph::new();
        let a = g.input(Tensor::from_vec_unchecked(vec![1.0, 2.0, 3.0], &[3]));
        let b = g.softmax(a);
        let sm = g.tensor(b);
        let sm_data = sm.to_vec();
        // softmax values should sum to 1
        let sum: f64 = sm_data.iter().sum();
        assert!((sum - 1.0).abs() < 1e-10);
        // Verify ordering: softmax(3) > softmax(2) > softmax(1)
        assert!(sm_data[2] > sm_data[1]);
        assert!(sm_data[1] > sm_data[0]);
    }

    #[test]
    fn test_reverse_softmax() {
        // Finite difference check for softmax gradient
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![1.0, 2.0, 3.0], &[3]));
        let b = g.softmax(a);
        let loss = g.sum(b);
        g.backward(loss);
        let ga = g.grad(a).unwrap();
        // sum(softmax(x)) = 1 always, so d/dx sum(softmax(x)) = 0
        for &v in &ga.to_vec() {
            assert!(v.abs() < 1e-10, "softmax sum grad should be 0, got {v}");
        }
    }

    #[test]
    fn test_reverse_softmax_single_element() {
        // With a single element, softmax gradient through sum should be 0
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![2.0, 1.0], &[2]));
        let b = g.softmax(a);
        // Take only first element via scalar_mul trick: multiply by [1, 0]
        // Instead, use a direct sum which should give zero grad
        let loss = g.sum(b);
        g.backward(loss);
        let ga = g.grad(a).unwrap();
        for &v in &ga.to_vec() {
            assert!(v.abs() < 1e-10);
        }
    }

    #[test]
    fn test_cross_entropy_forward() {
        let mut g = GradGraph::new();
        let logits = g.input(Tensor::from_vec_unchecked(vec![2.0, 1.0, 0.1], &[3]));
        let targets = g.input(Tensor::from_vec_unchecked(vec![1.0, 0.0, 0.0], &[3])); // one-hot
        let ce = g.cross_entropy(logits, targets);
        let loss_val = g.value(ce);
        assert!(loss_val > 0.0, "CE loss should be positive");
        assert!(loss_val.is_finite(), "CE loss should be finite");
    }

    #[test]
    fn test_reverse_cross_entropy() {
        let mut g = GradGraph::new();
        let logits = g.parameter(Tensor::from_vec_unchecked(vec![2.0, 1.0, 0.1], &[3]));
        let targets = g.input(Tensor::from_vec_unchecked(vec![1.0, 0.0, 0.0], &[3]));
        let ce = g.cross_entropy(logits, targets);
        g.backward(ce);
        let ga = g.grad(logits).unwrap();
        let ga_data = ga.to_vec();
        // grad = softmax(logits) - targets
        // softmax should give something like [0.659, 0.242, 0.099]
        // grad[0] should be negative (softmax < 1.0 for correct class)
        assert!(ga_data[0] < 0.0, "CE grad for correct class should be negative");
        assert!(ga_data[1] > 0.0, "CE grad for incorrect class should be positive");
        assert!(ga_data[2] > 0.0, "CE grad for incorrect class should be positive");
        // Sum of gradients should be ~0 (softmax sums to 1, targets sum to 1)
        let sum: f64 = ga_data.iter().sum();
        assert!(sum.abs() < 1e-10, "CE grad should sum to 0, got {sum}");
    }

    #[test]
    fn test_layer_norm_forward() {
        let mut g = GradGraph::new();
        let a = g.input(Tensor::from_vec_unchecked(vec![1.0, 2.0, 3.0, 4.0], &[4]));
        let b = g.layer_norm(a);
        let normed = g.tensor(b).to_vec();
        // After layer norm, mean should be ~0 and std ~1
        let mean: f64 = normed.iter().sum::<f64>() / normed.len() as f64;
        assert!(mean.abs() < 1e-5, "LayerNorm mean should be ~0, got {mean}");
        let var: f64 = normed.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / normed.len() as f64;
        assert!((var - 1.0).abs() < 0.01, "LayerNorm variance should be ~1, got {var}");
    }

    #[test]
    fn test_reverse_layer_norm() {
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![1.0, 2.0, 3.0, 4.0], &[4]));
        let b = g.layer_norm(a);
        let loss = g.sum(b);
        g.backward(loss);
        let ga = g.grad(a).unwrap();
        // Gradient should be finite and non-zero
        for &v in &ga.to_vec() {
            assert!(v.is_finite(), "LayerNorm grad should be finite");
        }
        // Finite difference check
        let eps = 1e-5;
        let input_data = vec![1.0, 2.0, 3.0, 4.0];
        for i in 0..4 {
            let mut plus = input_data.clone();
            plus[i] += eps;
            let mut g_plus = GradGraph::new();
            let a_plus = g_plus.input(Tensor::from_vec_unchecked(plus, &[4]));
            let b_plus = g_plus.layer_norm(a_plus);
            let loss_plus = g_plus.sum(b_plus);
            let val_plus = g_plus.value(loss_plus);

            let mut minus = input_data.clone();
            minus[i] -= eps;
            let mut g_minus = GradGraph::new();
            let a_minus = g_minus.input(Tensor::from_vec_unchecked(minus, &[4]));
            let b_minus = g_minus.layer_norm(a_minus);
            let loss_minus = g_minus.sum(b_minus);
            let val_minus = g_minus.value(loss_minus);

            let fd_grad = (val_plus - val_minus) / (2.0 * eps);
            let ad_grad = ga.to_vec()[i];
            assert!(
                (fd_grad - ad_grad).abs() < 1e-4,
                "LayerNorm FD check failed at [{i}]: fd={fd_grad}, ad={ad_grad}"
            );
        }
    }

    #[test]
    fn test_batch_norm_forward() {
        let mut g = GradGraph::new();
        let a = g.input(Tensor::from_vec_unchecked(vec![2.0, 4.0, 6.0, 8.0], &[4]));
        let b = g.batch_norm(a);
        let normed = g.tensor(b).to_vec();
        let mean: f64 = normed.iter().sum::<f64>() / normed.len() as f64;
        assert!(mean.abs() < 1e-5, "BatchNorm mean should be ~0, got {mean}");
    }

    #[test]
    fn test_reverse_batch_norm() {
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![2.0, 4.0, 6.0, 8.0], &[4]));
        let b = g.batch_norm(a);
        let loss = g.sum(b);
        g.backward(loss);
        let ga = g.grad(a).unwrap();
        for &v in &ga.to_vec() {
            assert!(v.is_finite(), "BatchNorm grad should be finite");
        }
    }

    #[test]
    fn test_reverse_clamp_in_range() {
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![1.5], &[1]));
        let b = g.clamp(a, 0.0, 3.0);
        g.backward(b);
        let ga = g.grad(a).unwrap();
        // 1.5 is in [0, 3], so grad passes through: 1.0
        assert!((ga.to_vec()[0] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_reverse_clamp_out_of_range() {
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![5.0], &[1]));
        let b = g.clamp(a, 0.0, 3.0);
        g.backward(b);
        let ga = g.grad(a).unwrap();
        // 5.0 is outside [0, 3], so grad is 0
        assert!(ga.to_vec()[0].abs() < 1e-10);
    }

    #[test]
    fn test_reverse_clamp_vector() {
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![-1.0, 0.5, 2.0, 4.0], &[4]));
        let b = g.clamp(a, 0.0, 3.0);
        let loss = g.sum(b);
        g.backward(loss);
        let ga = g.grad(a).unwrap();
        let expected = vec![0.0, 1.0, 1.0, 0.0]; // -1 out, 0.5 in, 2 in, 4 out
        for (i, (&got, &exp)) in ga.to_vec().iter().zip(expected.iter()).enumerate() {
            assert!((got - exp).abs() < 1e-10, "clamp grad[{i}]: got {got}, expected {exp}");
        }
    }

    #[test]
    fn test_reverse_where_cond() {
        let mut g = GradGraph::new();
        let cond = g.input(Tensor::from_vec_unchecked(vec![1.0, 0.0, 1.0], &[3]));
        let a = g.parameter(Tensor::from_vec_unchecked(vec![10.0, 20.0, 30.0], &[3]));
        let b = g.parameter(Tensor::from_vec_unchecked(vec![100.0, 200.0, 300.0], &[3]));
        let w = g.where_cond(cond, a, b);
        // Forward: should select [10, 200, 30]
        let result = g.tensor(w).to_vec();
        assert!((result[0] - 10.0).abs() < 1e-10);
        assert!((result[1] - 200.0).abs() < 1e-10);
        assert!((result[2] - 30.0).abs() < 1e-10);
        let loss = g.sum(w);
        g.backward(loss);
        let ga = g.grad(a).unwrap().to_vec();
        let gb = g.grad(b).unwrap().to_vec();
        // grad flows to a where cond=1, to b where cond=0
        assert!((ga[0] - 1.0).abs() < 1e-10);
        assert!(ga[1].abs() < 1e-10);
        assert!((ga[2] - 1.0).abs() < 1e-10);
        assert!(gb[0].abs() < 1e-10);
        assert!((gb[1] - 1.0).abs() < 1e-10);
        assert!(gb[2].abs() < 1e-10);
    }

    #[test]
    fn test_reverse_reshape() {
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]));
        let b = g.reshape(a, &[3, 2]);
        let loss = g.sum(b);
        g.backward(loss);
        let ga = g.grad(a).unwrap();
        // Reshape backward: grad should have original shape [2, 3], all ones
        assert_eq!(ga.shape(), &[2, 3]);
        for &v in &ga.to_vec() {
            assert!((v - 1.0).abs() < 1e-10);
        }
    }

    #[test]
    fn test_reverse_transpose_op() {
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]));
        let b = g.transpose_op(a);
        // Transposed shape should be [3, 2]
        assert_eq!(g.tensor(b).shape(), &[3, 2]);
        let loss = g.sum(b);
        g.backward(loss);
        let ga = g.grad(a).unwrap();
        // Transpose backward: grad should have original shape [2, 3], all ones
        assert_eq!(ga.shape(), &[2, 3]);
        for &v in &ga.to_vec() {
            assert!((v - 1.0).abs() < 1e-10);
        }
    }

    #[test]
    fn test_reverse_cat_1d() {
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![1.0, 2.0], &[2]));
        let b = g.parameter(Tensor::from_vec_unchecked(vec![3.0, 4.0, 5.0], &[3]));
        let c = g.cat(&[a, b], 0);
        // Forward: [1, 2, 3, 4, 5]
        let result = g.tensor(c).to_vec();
        assert_eq!(result, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        let loss = g.sum(c);
        g.backward(loss);
        let ga = g.grad(a).unwrap().to_vec();
        let gb = g.grad(b).unwrap().to_vec();
        // All gradients should be 1 (from sum)
        assert_eq!(ga, vec![1.0, 1.0]);
        assert_eq!(gb, vec![1.0, 1.0, 1.0]);
    }

    #[test]
    fn test_reverse_cat_2d_axis0() {
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![1.0, 2.0], &[1, 2]));
        let b = g.parameter(Tensor::from_vec_unchecked(vec![3.0, 4.0, 5.0, 6.0], &[2, 2]));
        let c = g.cat(&[a, b], 0);
        assert_eq!(g.tensor(c).shape(), &[3, 2]);
        let loss = g.sum(c);
        g.backward(loss);
        let ga = g.grad(a).unwrap();
        let gb = g.grad(b).unwrap();
        assert_eq!(ga.shape(), &[1, 2]);
        assert_eq!(gb.shape(), &[2, 2]);
        for &v in &ga.to_vec() {
            assert!((v - 1.0).abs() < 1e-10);
        }
        for &v in &gb.to_vec() {
            assert!((v - 1.0).abs() < 1e-10);
        }
    }

    #[test]
    fn test_reverse_gather_1d() {
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![10.0, 20.0, 30.0, 40.0], &[4]));
        let b = g.gather(a, &[1, 3], 0);
        // Forward: [20, 40]
        let result = g.tensor(b).to_vec();
        assert!((result[0] - 20.0).abs() < 1e-10);
        assert!((result[1] - 40.0).abs() < 1e-10);
        let loss = g.sum(b);
        g.backward(loss);
        let ga = g.grad(a).unwrap().to_vec();
        // Scatter-add: indices [1, 3] get grad 1.0 each, others get 0
        assert!((ga[0]).abs() < 1e-10);
        assert!((ga[1] - 1.0).abs() < 1e-10);
        assert!((ga[2]).abs() < 1e-10);
        assert!((ga[3] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_reverse_gather_duplicate_indices() {
        let mut g = GradGraph::new();
        let a = g.parameter(Tensor::from_vec_unchecked(vec![10.0, 20.0, 30.0], &[3]));
        let b = g.gather(a, &[1, 1, 2], 0);
        let loss = g.sum(b);
        g.backward(loss);
        let ga = g.grad(a).unwrap().to_vec();
        // Index 1 appears twice, so its grad should be 2.0
        assert!((ga[0]).abs() < 1e-10);
        assert!((ga[1] - 2.0).abs() < 1e-10);
        assert!((ga[2] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_phase8_determinism() {
        // Run twice and verify bit-identical gradients
        for _ in 0..2 {
            let run = || {
                let mut g = GradGraph::new();
                let a = g.parameter(Tensor::from_vec_unchecked(vec![1.0, -2.0, 3.0, -0.5], &[4]));
                let b = g.abs(a);
                let c = g.clamp(b, 0.0, 2.5);
                let d = g.layer_norm(c);
                let loss = g.sum(d);
                g.backward(loss);
                g.grad(a).unwrap().to_vec()
            };
            let r1 = run();
            let r2 = run();
            for (i, (v1, v2)) in r1.iter().zip(r2.iter()).enumerate() {
                assert_eq!(v1.to_bits(), v2.to_bits(), "Determinism failed at [{i}]");
            }
        }
    }

    #[test]
    fn test_phase8_softmax_cross_entropy_chain() {
        // Verify that softmax + CE combined gradient works end-to-end
        let mut g = GradGraph::new();
        let logits = g.parameter(Tensor::from_vec_unchecked(vec![1.0, 2.0, 3.0], &[3]));
        let targets = g.input(Tensor::from_vec_unchecked(vec![0.0, 0.0, 1.0], &[3]));
        let ce = g.cross_entropy(logits, targets);
        g.backward(ce);
        let ga = g.grad(logits).unwrap().to_vec();
        // Verify all gradients are finite
        for &v in &ga {
            assert!(v.is_finite());
        }
        // CE grad for correct class (index 2) should be negative (softmax - 1)
        assert!(ga[2] < 0.0, "CE grad for correct class should be negative");
    }

    // ── Sprint 1 SciML Hardening: hessian, double_backward, vmap_forward ──

    #[test]
    fn test_double_backward_cubic() {
        // f(x) = x^3, f'(x) = 3x^2, f''(x) = 6x
        let mut g = GradGraph::new();
        let x = g.parameter(Tensor::from_vec_unchecked(vec![2.0], &[1]));
        let x2 = g.mul(x, x);
        let x3 = g.mul(x2, x);
        let loss = g.sum(x3);
        let hess = g.double_backward(loss, x).unwrap();
        // f''(2) = 6*2 = 12
        assert!((hess.to_vec()[0] - 12.0).abs() < 1e-4);
    }

    #[test]
    fn test_full_hessian_quadratic() {
        // f(x, y) = x^2 + y^2 using p = [x, y]
        // H = [[2, 0], [0, 2]]
        let mut g = GradGraph::new();
        let p = g.parameter(Tensor::from_vec_unchecked(vec![1.0, 1.0], &[2]));
        let p2 = g.mul(p, p); // [x^2, y^2]
        let s = g.sum(p2); // x^2 + y^2
        let hess = g.hessian(s, p).unwrap();
        let h = hess.to_vec();
        assert!((h[0] - 2.0).abs() < 1e-3); // d2f/dx2 = 2
        assert!((h[1] - 0.0).abs() < 1e-3); // d2f/dxdy = 0
        assert!((h[2] - 0.0).abs() < 1e-3); // d2f/dydx = 0
        assert!((h[3] - 2.0).abs() < 1e-3); // d2f/dy2 = 2
    }

    #[test]
    fn test_vmap_forward() {
        let mut g = GradGraph::new();
        let x = g.parameter(Tensor::from_vec_unchecked(vec![1.0], &[1]));
        let x2 = g.mul(x, x);
        let loss = g.sum(x2);

        // vmap over batch [1.0, 2.0, 3.0]
        let batch = vec![
            Tensor::from_vec_unchecked(vec![1.0], &[1]),
            Tensor::from_vec_unchecked(vec![2.0], &[1]),
            Tensor::from_vec_unchecked(vec![3.0], &[1]),
        ];
        let results = g.vmap_forward(x, &batch).unwrap();
        // Results should be [1.0, 4.0, 9.0]
        assert!((g.value(results[0]) - 1.0).abs() < 1e-10);
        assert!((g.value(results[1]) - 4.0).abs() < 1e-10);
        assert!((g.value(results[2]) - 9.0).abs() < 1e-10);
    }

    #[test]
    fn test_hessian_determinism() {
        let mut g = GradGraph::new();
        let p = g.parameter(Tensor::from_vec_unchecked(vec![3.0, 4.0], &[2]));
        let p2 = g.mul(p, p);
        let s = g.sum(p2);
        let h1 = g.hessian(s, p).unwrap();
        // Reset and redo
        g.set_tensor(p, Tensor::from_vec_unchecked(vec![3.0, 4.0], &[2]));
        let h2 = g.hessian(s, p).unwrap();
        assert_eq!(h1.to_vec(), h2.to_vec(), "Hessian must be deterministic");
    }
}
