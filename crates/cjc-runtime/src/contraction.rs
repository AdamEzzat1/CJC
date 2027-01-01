//! Deterministic tensor-contraction engine.
//!
//! This module is the shared core behind `einsum`, `einsum_path`, the
//! `einsum` gradient in `cjc-ad`, and the tensor-network backend in
//! `cjc-quantum` (see `docs/tensor_contraction/ROADMAP.md` and ADR-0056).
//!
//! It has three layers:
//!
//! 1. **Pairwise kernel** ([`contract_pair`]). Contracts two dense row-major
//!    operands. Every label is put in one of six groups: batch (kept, in
//!    both), free-A / free-B (kept, in one), shared contracted (summed, in
//!    both) and one-sided contracted (summed, in one). Both operands are
//!    packed so the summed labels are contiguous, then each output element is
//!    one exact dot product.
//! 2. **Order optimiser** ([`optimize_path`]). Exact dynamic programming over
//!    subsets for small networks, deterministic greedy above that.
//! 3. **Executor** ([`contract_network`]). Runs a path step by step.
//!
//! # Determinism and rounding
//!
//! * Every output element of a pairwise step is a sum of products `a * b`
//!   accumulated in [`BinnedAccumulatorF64`] (exact, ADR-0049) and rounded
//!   once. A step's result is therefore independent of loop order, packing
//!   and blocking. For two operands it is bit-identical to the naive
//!   all-indices-at-once loop the old `Tensor::einsum` used.
//! * With three or more operands each intermediate is rounded, so **the
//!   contraction order is part of the result** (ADR-0056, decision D1). The
//!   optimiser is a pure function of the labels and sizes, it never looks at
//!   the data or the clock, ties are broken by a fixed total order, and its
//!   behaviour is versioned by [`PATH_OPTIMIZER_VERSION`].
//! * No fused multiply-add: products and sums are separate IEEE operations.
//! * Only `BTreeMap`/`BTreeSet` and `Vec` are used.
//!
//! Labels are `u32` ids. The `einsum` string notation maps characters to
//! ids; the quantum backend uses integer labels directly, so large networks
//! are not limited to 52 letters.

use std::collections::{BTreeMap, BTreeSet};

use crate::accumulator::BinnedAccumulatorF64;
use crate::complex::ComplexF64;

/// Index label. Characters in `einsum` notation map to their code point.
pub type Label = u32;

/// Version of the path optimiser. Bump it whenever a change to
/// [`optimize_path`] can choose a different path for any input, because a
/// different path changes the bits of results with three or more operands.
pub const PATH_OPTIMIZER_VERSION: u32 = 1;

/// Largest number of operands for which [`optimize_path`] uses the exact
/// dynamic-programming search. Above it, the greedy search is used.
pub const OPTIMAL_MAX_OPERANDS: usize = 12;

// ---------------------------------------------------------------------------
// Element types
// ---------------------------------------------------------------------------

/// An element type the kernel can contract.
///
/// `mul_add` adds the exact product terms of `a * b` to the accumulator; the
/// accumulator is exact, so the order of calls does not matter.
pub trait ContractElem: Copy {
    /// Exact accumulator for one output element.
    type Acc;
    /// A fresh, empty accumulator.
    fn new_acc() -> Self::Acc;
    /// Accumulate `a * b`.
    fn mul_add(acc: &mut Self::Acc, a: Self, b: Self);
    /// Round the accumulated sum once.
    fn finish(acc: &Self::Acc) -> Self;
    /// Multiplicative identity, used for single-operand steps.
    fn one() -> Self;
    /// Additive identity.
    fn zero() -> Self;
}

impl ContractElem for f64 {
    type Acc = BinnedAccumulatorF64;
    #[inline]
    fn new_acc() -> Self::Acc {
        BinnedAccumulatorF64::new()
    }
    #[inline]
    fn mul_add(acc: &mut Self::Acc, a: f64, b: f64) {
        acc.add(a * b);
    }
    #[inline]
    fn finish(acc: &Self::Acc) -> f64 {
        acc.finalize()
    }
    fn one() -> f64 {
        1.0
    }
    fn zero() -> f64 {
        0.0
    }
}

/// Complex elements. The four real products of `a * b` go into the
/// accumulators separately (`re += ar*br - ai*bi`, `im += ar*bi + ai*br`),
/// so each product is rounded once and the sums are exact. This is more
/// accurate than forming `a.mul_fixed(b)` first, which rounds `ar*br - ai*bi`
/// before it is summed.
impl ContractElem for ComplexF64 {
    type Acc = (BinnedAccumulatorF64, BinnedAccumulatorF64);
    #[inline]
    fn new_acc() -> Self::Acc {
        (BinnedAccumulatorF64::new(), BinnedAccumulatorF64::new())
    }
    #[inline]
    fn mul_add(acc: &mut Self::Acc, a: ComplexF64, b: ComplexF64) {
        let t1 = a.re * b.re;
        let t2 = a.im * b.im;
        let t3 = a.re * b.im;
        let t4 = a.im * b.re;
        acc.0.add(t1);
        acc.0.add(-t2);
        acc.1.add(t3);
        acc.1.add(t4);
    }
    #[inline]
    fn finish(acc: &Self::Acc) -> ComplexF64 {
        ComplexF64::new(acc.0.finalize(), acc.1.finalize())
    }
    fn one() -> ComplexF64 {
        ComplexF64::new(1.0, 0.0)
    }
    fn zero() -> ComplexF64 {
        ComplexF64::new(0.0, 0.0)
    }
}

// ---------------------------------------------------------------------------
// Dense operands
// ---------------------------------------------------------------------------

/// A dense row-major tensor with one label per axis.
///
/// Labels may repeat within one operand (a diagonal, as in `"ii->i"`); both
/// axes must then have the same size.
#[derive(Debug, Clone, PartialEq)]
pub struct DenseOperand<T> {
    /// Row-major data, `shape.iter().product()` elements.
    pub data: Vec<T>,
    /// Size of each axis.
    pub shape: Vec<usize>,
    /// Label of each axis.
    pub labels: Vec<Label>,
}

fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; shape.len()];
    for d in (0..shape.len().saturating_sub(1)).rev() {
        s[d] = s[d + 1] * shape[d + 1];
    }
    s
}

/// Unique labels of an operand in first-appearance order, with the size of
/// each and the element stride that walks it. A repeated label's stride is
/// the sum of its axes' strides, which walks the diagonal.
fn unique_axes<T>(op: &DenseOperand<T>) -> Result<Vec<(Label, usize, usize)>, String> {
    let strides = row_major_strides(&op.shape);
    let mut out: Vec<(Label, usize, usize)> = Vec::with_capacity(op.labels.len());
    for (d, &l) in op.labels.iter().enumerate() {
        if let Some(e) = out.iter_mut().find(|e| e.0 == l) {
            if e.1 != op.shape[d] {
                return Err(format!(
                    "label {} is repeated with different sizes {} and {}",
                    label_display(l),
                    e.1,
                    op.shape[d]
                ));
            }
            e.2 += strides[d];
        } else {
            out.push((l, op.shape[d], strides[d]));
        }
    }
    Ok(out)
}

/// Copy `src` into a new row-major array whose axes are `dims` (size, source
/// stride) in order. Pure data movement: no arithmetic, no rounding.
fn gather<T: Copy>(src: &[T], dims: &[(usize, usize)]) -> Vec<T> {
    let total: usize = dims.iter().map(|d| d.0).product();
    let mut out = Vec::with_capacity(total);
    if total == 0 {
        return out;
    }
    if dims.is_empty() {
        out.push(src[0]);
        return out;
    }
    let nd = dims.len();
    let mut idx = vec![0usize; nd];
    let mut off = 0usize;
    let (last_n, last_s) = dims[nd - 1];
    loop {
        // Innermost axis as a tight loop.
        let mut o = off;
        for _ in 0..last_n {
            out.push(src[o]);
            o += last_s;
        }
        // Advance the outer axes like an odometer.
        let mut d = nd - 1;
        loop {
            if d == 0 {
                return out;
            }
            d -= 1;
            idx[d] += 1;
            off += dims[d].1;
            if idx[d] < dims[d].0 {
                break;
            }
            off -= dims[d].1 * dims[d].0;
            idx[d] = 0;
        }
    }
}

/// Render a label for error messages: a character when it is one.
pub fn label_display(l: Label) -> String {
    match char::from_u32(l) {
        Some(c) if !c.is_control() => format!("'{c}'"),
        _ => format!("#{l}"),
    }
}

// ---------------------------------------------------------------------------
// Pairwise kernel
// ---------------------------------------------------------------------------

/// Contract two operands into an operand with labels `out_labels`.
///
/// `out_labels` must be distinct and each must appear in `a` or `b`. Labels
/// of `a` and `b` that are not in `out_labels` are summed over. For a
/// single-operand step pass [`DenseOperand::scalar_one`] as `b`.
///
/// Each output element is `Σ a·b` over all summed labels, accumulated
/// exactly and rounded once.
pub fn contract_pair<T: ContractElem>(
    a: &DenseOperand<T>,
    b: &DenseOperand<T>,
    out_labels: &[Label],
) -> Result<DenseOperand<T>, String> {
    let ua = unique_axes(a)?;
    let ub = unique_axes(b)?;
    let find = |u: &[(Label, usize, usize)], l: Label| u.iter().find(|e| e.0 == l).copied();

    // Output labels: distinct, present, consistent sizes.
    let mut out_set = BTreeSet::new();
    for &l in out_labels {
        if !out_set.insert(l) {
            return Err(format!("output label {} appears twice", label_display(l)));
        }
    }

    // Groups. Kept labels follow `out_labels` order.
    let mut batch = Vec::new(); // (label, size)
    let mut free_a = Vec::new();
    let mut free_b = Vec::new();
    for &l in out_labels {
        match (find(&ua, l), find(&ub, l)) {
            (Some(x), Some(y)) => {
                if x.1 != y.1 {
                    return Err(format!(
                        "label {} has sizes {} and {}",
                        label_display(l),
                        x.1,
                        y.1
                    ));
                }
                batch.push((l, x.1));
            }
            (Some(x), None) => free_a.push((l, x.1)),
            (None, Some(y)) => free_b.push((l, y.1)),
            (None, None) => {
                return Err(format!(
                    "output label {} does not appear in any input",
                    label_display(l)
                ))
            }
        }
    }
    let mut shared = Vec::new();
    let mut only_a = Vec::new();
    for &(l, n, _) in &ua {
        if out_set.contains(&l) {
            continue;
        }
        match find(&ub, l) {
            Some(y) => {
                if y.1 != n {
                    return Err(format!(
                        "label {} has sizes {} and {}",
                        label_display(l),
                        n,
                        y.1
                    ));
                }
                shared.push((l, n));
            }
            None => only_a.push((l, n)),
        }
    }
    let only_b: Vec<(Label, usize)> = ub
        .iter()
        .filter(|e| !out_set.contains(&e.0) && find(&ua, e.0).is_none())
        .map(|e| (e.0, e.1))
        .collect();

    let prod = |g: &[(Label, usize)]| g.iter().map(|e| e.1).product::<usize>();
    let nb = prod(&batch);
    let nm = prod(&free_a);
    let nn = prod(&free_b);
    let nk = prod(&shared);
    let nka = prod(&only_a);
    let nkb = prod(&only_b);

    // Pack A as [batch, free_a, shared, only_a] and B as [batch, free_b, shared, only_b].
    let dims_for = |u: &[(Label, usize, usize)], groups: &[&[(Label, usize)]]| -> Vec<(usize, usize)> {
        groups
            .iter()
            .flat_map(|g| g.iter())
            .map(|&(l, n)| (n, u.iter().find(|e| e.0 == l).unwrap().2))
            .collect()
    };
    let pa = gather(&a.data, &dims_for(&ua, &[&batch, &free_a, &shared, &only_a]));
    let pb = gather(&b.data, &dims_for(&ub, &[&batch, &free_b, &shared, &only_b]));

    // C[batch, free_a, free_b].
    let a_inner = nk * nka;
    let b_inner = nk * nkb;
    let mut c: Vec<T> = Vec::with_capacity(nb * nm * nn);
    for bt in 0..nb {
        for i in 0..nm {
            let arow = &pa[(bt * nm + i) * a_inner..][..a_inner];
            for j in 0..nn {
                let brow = &pb[(bt * nn + j) * b_inner..][..b_inner];
                let mut acc = T::new_acc();
                if nka == 1 && nkb == 1 {
                    for p in 0..nk {
                        T::mul_add(&mut acc, arow[p], brow[p]);
                    }
                } else {
                    for p in 0..nk {
                        let ab = &arow[p * nka..][..nka];
                        let bb = &brow[p * nkb..][..nkb];
                        for &x in ab {
                            for &y in bb {
                                T::mul_add(&mut acc, x, y);
                            }
                        }
                    }
                }
                c.push(T::finish(&acc));
            }
        }
    }

    // Permute [batch, free_a, free_b] into `out_labels` order.
    let natural: Vec<(Label, usize)> = batch
        .iter()
        .chain(free_a.iter())
        .chain(free_b.iter())
        .copied()
        .collect();
    let nat_shape: Vec<usize> = natural.iter().map(|e| e.1).collect();
    let nat_strides = row_major_strides(&nat_shape);
    let out_shape: Vec<usize> = out_labels
        .iter()
        .map(|l| natural.iter().find(|e| e.0 == *l).unwrap().1)
        .collect();
    let identity = natural.iter().map(|e| e.0).eq(out_labels.iter().copied());
    let data = if identity {
        c
    } else {
        let dims: Vec<(usize, usize)> = out_labels
            .iter()
            .map(|l| {
                let p = natural.iter().position(|e| e.0 == *l).unwrap();
                (nat_shape[p], nat_strides[p])
            })
            .collect();
        gather(&c, &dims)
    };
    Ok(DenseOperand {
        data,
        shape: out_shape,
        labels: out_labels.to_vec(),
    })
}

impl<T: ContractElem> DenseOperand<T> {
    /// The rank-0 operand `1`, the second argument of a single-operand step.
    pub fn scalar_one() -> Self {
        DenseOperand {
            data: vec![T::one()],
            shape: vec![],
            labels: vec![],
        }
    }
}

// ---------------------------------------------------------------------------
// Paths
// ---------------------------------------------------------------------------

/// A contraction order in the `opt_einsum` "linear" format.
///
/// Each step lists one or two positions in the current operand list. Those
/// operands are removed and their contraction is appended at the end. A path
/// for n operands has n − 1 pair steps, plus single-operand steps if any.
pub type Path = Vec<Vec<usize>>;

/// The result of [`optimize_path`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathInfo {
    /// The order, in `opt_einsum` linear format.
    pub path: Path,
    /// Total multiply-adds: Σ over steps of the product of the sizes of
    /// every label in the step. Saturates at `u128::MAX`.
    pub macs: u128,
    /// Number of elements in the largest intermediate (or the output).
    pub largest_intermediate: u128,
    /// `"optimal"` or `"greedy"`.
    pub method: &'static str,
}

/// Labels and sizes of a network, without data. The input to the optimiser.
#[derive(Debug, Clone)]
pub struct NetworkShape {
    /// Labels of each operand (may contain repeats).
    pub inputs: Vec<Vec<Label>>,
    /// Output labels.
    pub output: Vec<Label>,
    /// Size of every label.
    pub sizes: BTreeMap<Label, usize>,
}

impl NetworkShape {
    /// Build from operand labels and shapes, checking that each label has
    /// one size.
    pub fn new(
        inputs: Vec<Vec<Label>>,
        shapes: &[Vec<usize>],
        output: Vec<Label>,
    ) -> Result<Self, String> {
        if inputs.len() != shapes.len() {
            return Err(format!(
                "{} label lists but {} shapes",
                inputs.len(),
                shapes.len()
            ));
        }
        let mut sizes = BTreeMap::new();
        for (i, (ls, sh)) in inputs.iter().zip(shapes).enumerate() {
            if ls.len() != sh.len() {
                return Err(format!(
                    "operand {i} has {} labels but {} dimensions",
                    ls.len(),
                    sh.len()
                ));
            }
            for (&l, &n) in ls.iter().zip(sh) {
                match sizes.get(&l) {
                    Some(&m) if m != n => {
                        return Err(format!(
                            "label {} has conflicting sizes {} vs {}",
                            label_display(l),
                            m,
                            n
                        ))
                    }
                    _ => {
                        sizes.insert(l, n);
                    }
                }
            }
        }
        let mut seen = BTreeSet::new();
        for &l in &output {
            if !sizes.contains_key(&l) {
                return Err(format!("unknown label {} in output", label_display(l)));
            }
            if !seen.insert(l) {
                return Err(format!("output label {} appears twice", label_display(l)));
            }
        }
        Ok(NetworkShape {
            inputs,
            output,
            sizes,
        })
    }

    fn size_of(&self, labels: &BTreeSet<Label>) -> u128 {
        labels
            .iter()
            .fold(1u128, |p, l| p.saturating_mul(self.sizes[l] as u128))
    }
}

/// Labels an intermediate keeps: those in `labels` that are in the output or
/// in any operand outside the group (`outside_count[l] > 0`).
fn kept_labels(
    labels: &BTreeSet<Label>,
    output: &BTreeSet<Label>,
    outside: impl Fn(Label) -> bool,
) -> BTreeSet<Label> {
    labels
        .iter()
        .copied()
        .filter(|&l| output.contains(&l) || outside(l))
        .collect()
}

/// Choose a contraction order.
///
/// * One operand: `[[0]]`. Two: `[[0, 1]]`.
/// * Up to [`OPTIMAL_MAX_OPERANDS`] operands and at most 64 distinct labels:
///   exact dynamic programming over subsets, minimising total multiply-adds,
///   then the largest intermediate. Outer products are allowed.
/// * Otherwise: greedy (see [`greedy_path`]).
///
/// The result depends only on `net`. It never looks at data or time.
pub fn optimize_path(net: &NetworkShape) -> PathInfo {
    let n = net.inputs.len();
    let n_labels = net.sizes.len();
    if n <= 2 {
        let path = if n == 1 { vec![vec![0]] } else { vec![vec![0, 1]] };
        let (macs, largest) = path_cost(net, &path).expect("trivial path is valid");
        return PathInfo {
            path,
            macs,
            largest_intermediate: largest,
            method: "optimal",
        };
    }
    // Single-operand steps first: an operand with a repeated label (a
    // diagonal) or a label nobody else needs is reduced on its own, which
    // never costs more multiply-adds than carrying those labels into a pair.
    let (prefix, reduced) = reduce_single_operands(net);
    let mut info = if n <= OPTIMAL_MAX_OPERANDS && n_labels <= 64 {
        optimal_path(&reduced)
    } else {
        greedy_path(&reduced)
    };
    if !prefix.is_empty() {
        let mut path = prefix;
        path.extend(info.path);
        let (macs, largest) = path_cost(net, &path).expect("reduced path is valid");
        info = PathInfo {
            path,
            macs,
            largest_intermediate: largest,
            method: info.method,
        };
    }
    info
}

/// Single-operand reduction steps for every operand that has a repeated
/// label or a label that is neither in the output nor in another operand,
/// in operand order. Returns the steps (linear format) and the network as it
/// stands after them: untouched operands in their original order, then the
/// reduced ones in operand order.
fn reduce_single_operands(net: &NetworkShape) -> (Path, NetworkShape) {
    let out: BTreeSet<Label> = net.output.iter().copied().collect();
    let mut count: BTreeMap<Label, usize> = BTreeMap::new();
    for ls in &net.inputs {
        let uniq: BTreeSet<Label> = ls.iter().copied().collect();
        for l in uniq {
            *count.entry(l).or_insert(0) += 1;
        }
    }
    let mut prefix = Vec::new();
    let mut untouched = Vec::new();
    let mut reduced = Vec::new();
    // Current list of original operand ids, to compute linear positions.
    let mut list: Vec<usize> = (0..net.inputs.len()).collect();
    for (i, ls) in net.inputs.iter().enumerate() {
        let uniq: Vec<Label> = {
            let mut seen = BTreeSet::new();
            ls.iter().copied().filter(|l| seen.insert(*l)).collect()
        };
        let keep: Vec<Label> = uniq
            .iter()
            .copied()
            .filter(|l| out.contains(l) || count[l] > 1)
            .collect();
        if keep.len() == ls.len() {
            untouched.push(ls.clone());
            continue;
        }
        let pos = list.iter().position(|&x| x == i).unwrap();
        prefix.push(vec![pos]);
        list.remove(pos);
        list.push(usize::MAX);
        reduced.push(keep);
    }
    let inputs: Vec<Vec<Label>> = untouched.into_iter().chain(reduced).collect();
    let used: BTreeSet<Label> = inputs.iter().flatten().copied().collect();
    let sizes = net
        .sizes
        .iter()
        .filter(|(l, _)| used.contains(l))
        .map(|(&l, &s)| (l, s))
        .collect();
    (
        prefix,
        NetworkShape {
            inputs,
            output: net.output.clone(),
            sizes,
        },
    )
}

/// Multiply-adds and largest intermediate of `path` on `net`, or an error if
/// the path is invalid.
pub fn path_cost(net: &NetworkShape, path: &[Vec<usize>]) -> Result<(u128, u128), String> {
    let out: BTreeSet<Label> = net.output.iter().copied().collect();
    let mut ops: Vec<BTreeSet<Label>> = net
        .inputs
        .iter()
        .map(|l| l.iter().copied().collect())
        .collect();
    let mut macs: u128 = 0;
    let mut largest: u128 = 0;
    for (s, step) in path.iter().enumerate() {
        if step.is_empty() || step.len() > 2 {
            return Err(format!("path step {s} must name one or two operands"));
        }
        if step.len() == 2 && step[0] == step[1] {
            return Err(format!("path step {s} names operand {} twice", step[0]));
        }
        for &p in step {
            if p >= ops.len() {
                return Err(format!(
                    "path step {s} names operand {p}, but only {} remain",
                    ops.len()
                ));
            }
        }
        let mut sorted = step.clone();
        sorted.sort_unstable();
        let mut union = BTreeSet::new();
        for &p in &sorted {
            union.extend(ops[p].iter().copied());
        }
        let last = ops.len() == step.len();
        let rest: Vec<&BTreeSet<Label>> = ops
            .iter()
            .enumerate()
            .filter(|(i, _)| !sorted.contains(i))
            .map(|(_, o)| o)
            .collect();
        let kept = kept_labels(&union, &out, |l| rest.iter().any(|o| o.contains(&l)));
        macs = macs.saturating_add(net.size_of(&union));
        largest = largest.max(net.size_of(&kept));
        for &p in sorted.iter().rev() {
            ops.remove(p);
        }
        ops.push(if last { out.clone() } else { kept });
    }
    if ops.len() != 1 {
        return Err(format!(
            "path leaves {} operands; it must reduce them to one",
            ops.len()
        ));
    }
    Ok((macs, largest))
}

/// Exact search over all binary contraction trees (dynamic programming over
/// subsets). Requires ≤ 64 distinct labels.
fn optimal_path(net: &NetworkShape) -> PathInfo {
    let n = net.inputs.len();
    // Dense label ids 0..L in label order.
    let ids: BTreeMap<Label, usize> = net.sizes.keys().enumerate().map(|(i, &l)| (l, i)).collect();
    let sizes: Vec<u128> = net.sizes.values().map(|&s| s as u128).collect();
    let mask_of = |ls: &[Label]| ls.iter().fold(0u64, |m, l| m | (1u64 << ids[l]));
    let leaf: Vec<u64> = net.inputs.iter().map(|l| mask_of(l)).collect();
    let out_mask = mask_of(&net.output);
    let size = |m: u64| {
        let mut p = 1u128;
        let mut x = m;
        while x != 0 {
            let b = x.trailing_zeros() as usize;
            p = p.saturating_mul(sizes[b]);
            x &= x - 1;
        }
        p
    };
    let full = (1u32 << n) - 1;
    // Labels of each subset (union over its leaves) and labels outside it.
    let mut union = vec![0u64; 1 << n];
    for s in 1..=full as usize {
        let low = s.trailing_zeros() as usize;
        union[s] = union[s & (s - 1)] | leaf[low];
    }
    let kept = |s: usize| -> u64 {
        let outside = union[full as usize & !s];
        union[s] & (out_mask | outside)
    };
    // Labels an operand in the tree carries: a leaf keeps all its labels (the
    // kernel sums its one-sided labels inside the step), an intermediate
    // keeps only the labels still needed.
    let carried = |s: usize| -> u64 {
        if s.count_ones() == 1 {
            union[s]
        } else {
            kept(s)
        }
    };

    #[derive(Clone, Copy)]
    struct Best {
        macs: u128,
        largest: u128,
        left: u32,
    }
    let mut best: Vec<Option<Best>> = vec![None; 1 << n];
    for i in 0..n {
        best[1 << i] = Some(Best {
            macs: 0,
            largest: 0,
            left: 0,
        });
    }
    // Subsets in increasing numeric order: every proper subset comes first.
    for s in 1..=full {
        if s.count_ones() < 2 {
            continue;
        }
        let low = s & s.wrapping_neg();
        let result_size = size(if s == full { out_mask & union[s as usize] } else { kept(s as usize) });
        let mut cand: Option<Best> = None;
        // Left part always contains the lowest operand, so each split is seen once.
        let rest = s & !low;
        let mut sub = rest;
        loop {
            let left = low | sub;
            if left != s {
                let right = s & !left;
                let (bl, br) = (best[left as usize].unwrap(), best[right as usize].unwrap());
                let step = size(carried(left as usize) | carried(right as usize));
                let macs = bl.macs.saturating_add(br.macs).saturating_add(step);
                let largest = bl.largest.max(br.largest).max(result_size);
                let better = match cand {
                    None => true,
                    Some(c) => (macs, largest) < (c.macs, c.largest),
                };
                if better {
                    cand = Some(Best { macs, largest, left });
                }
            }
            if sub == 0 {
                break;
            }
            sub = (sub - 1) & rest;
        }
        best[s as usize] = cand;
    }

    // Linearise the tree: contract the left subtree, then the right, then the pair.
    let mut list: Vec<u32> = (0..n as u32).map(|i| 1u32 << i).collect();
    let mut path = Vec::with_capacity(n - 1);
    fn emit(s: u32, best: &[Option<Best>], list: &mut Vec<u32>, path: &mut Path) {
        if s.count_ones() == 1 {
            return;
        }
        let left = best[s as usize].unwrap().left;
        let right = s & !left;
        emit(left, best, list, path);
        emit(right, best, list, path);
        let pl = list.iter().position(|&x| x == left).unwrap();
        let pr = list.iter().position(|&x| x == right).unwrap();
        let (a, b) = (pl.min(pr), pl.max(pr));
        path.push(vec![a, b]);
        list.remove(b);
        list.remove(a);
        list.push(s);
    }
    emit(full, &best, &mut list, &mut path);
    let (macs, largest) = path_cost(net, &path).expect("optimal path is valid");
    PathInfo {
        path,
        macs,
        largest_intermediate: largest,
        method: "optimal",
    }
}

/// Greedy search for large networks.
///
/// Repeatedly contract the pair, among pairs that share a label, that
/// minimises `size(result) − size(a) − size(b)`; ties go to the smaller
/// step cost, then to the lexicographically smaller pair of positions. When
/// no pair shares a label, the two smallest operands are multiplied (outer
/// product). Deterministic: a pure function of the labels and sizes.
pub fn greedy_path(net: &NetworkShape) -> PathInfo {
    let out: BTreeSet<Label> = net.output.iter().copied().collect();
    let mut ops: Vec<BTreeSet<Label>> = net
        .inputs
        .iter()
        .map(|l| l.iter().copied().collect())
        .collect();
    // How many current operands hold each label.
    let mut count: BTreeMap<Label, usize> = BTreeMap::new();
    for o in &ops {
        for &l in o {
            *count.entry(l).or_insert(0) += 1;
        }
    }
    let mut path = Vec::new();
    while ops.len() > 1 {
        let mut best: Option<((i128, u128, usize, usize), BTreeSet<Label>)> = None;
        let consider = |i: usize, j: usize, ops: &Vec<BTreeSet<Label>>, best: &mut Option<((i128, u128, usize, usize), BTreeSet<Label>)>| {
            let union: BTreeSet<Label> = ops[i].union(&ops[j]).copied().collect();
            let kept = kept_labels(&union, &out, |l| {
                count[&l] - ops[i].contains(&l) as usize - ops[j].contains(&l) as usize > 0
            });
            let si = net.size_of(&ops[i]) as i128;
            let sj = net.size_of(&ops[j]) as i128;
            let sr = net.size_of(&kept) as i128;
            let key = (sr - si - sj, net.size_of(&union), i, j);
            if best.as_ref().map_or(true, |b| key < b.0) {
                *best = Some((key, kept));
            }
        };
        // Candidate pairs: operands that share at least one label.
        let mut holders: BTreeMap<Label, Vec<usize>> = BTreeMap::new();
        for (i, o) in ops.iter().enumerate() {
            for &l in o {
                holders.entry(l).or_default().push(i);
            }
        }
        let mut pairs: BTreeSet<(usize, usize)> = BTreeSet::new();
        for hs in holders.values() {
            for x in 0..hs.len() {
                for y in x + 1..hs.len() {
                    pairs.insert((hs[x], hs[y]));
                }
            }
        }
        if pairs.is_empty() {
            // Outer product of the two smallest operands (ties: lower position).
            let mut by_size: Vec<(u128, usize)> =
                ops.iter().enumerate().map(|(i, o)| (net.size_of(o), i)).collect();
            by_size.sort();
            let (i, j) = (by_size[0].1.min(by_size[1].1), by_size[0].1.max(by_size[1].1));
            pairs.insert((i, j));
        }
        for &(i, j) in &pairs {
            consider(i, j, &ops, &mut best);
        }
        let ((_, _, i, j), kept) = best.expect("at least one candidate pair");
        let kept = if ops.len() == 2 { out.clone() } else { kept };
        for &l in ops[i].iter().chain(ops[j].iter()) {
            *count.get_mut(&l).unwrap() -= 1;
        }
        // A label in both operands was decremented twice; that is right,
        // because both holders are gone.
        for &l in &kept {
            *count.entry(l).or_insert(0) += 1;
        }
        path.push(vec![i, j]);
        ops.remove(j);
        ops.remove(i);
        ops.push(kept);
    }
    if path.is_empty() {
        path.push(vec![0]);
    }
    let (macs, largest) = path_cost(net, &path).expect("greedy path is valid");
    PathInfo {
        path,
        macs,
        largest_intermediate: largest,
        method: "greedy",
    }
}

/// [`optimize_path`] with a process-wide cache keyed by the network's labels
/// and sizes. The optimiser is a pure function, so the cache cannot change
/// any result; it only saves the search on repeated calls (training loops).
pub fn optimize_path_cached(net: &NetworkShape) -> PathInfo {
    use std::sync::{Mutex, OnceLock};
    type Key = (Vec<Vec<Label>>, Vec<Label>, Vec<(Label, usize)>);
    static CACHE: OnceLock<Mutex<BTreeMap<Key, PathInfo>>> = OnceLock::new();
    const MAX_ENTRIES: usize = 4096;
    let key: Key = (
        net.inputs.clone(),
        net.output.clone(),
        net.sizes.iter().map(|(&l, &n)| (l, n)).collect(),
    );
    let cache = CACHE.get_or_init(|| Mutex::new(BTreeMap::new()));
    if let Some(hit) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return hit.clone();
    }
    let info = optimize_path(net);
    let mut c = cache.lock().unwrap_or_else(|e| e.into_inner());
    if c.len() >= MAX_ENTRIES {
        c.clear();
    }
    c.insert(key, info.clone());
    info
}

// ---------------------------------------------------------------------------
// Executor
// ---------------------------------------------------------------------------

/// Contract a whole network along `path` (or along [`optimize_path`]'s
/// choice when `path` is `None`). Returns the output operand, whose labels
/// are `output` in order.
pub fn contract_network<T: ContractElem>(
    operands: Vec<DenseOperand<T>>,
    output: &[Label],
    path: Option<&[Vec<usize>]>,
) -> Result<DenseOperand<T>, String> {
    if operands.is_empty() {
        return Err("no operands".to_string());
    }
    for (i, op) in operands.iter().enumerate() {
        let numel: usize = op.shape.iter().product();
        if op.data.len() != numel || op.labels.len() != op.shape.len() {
            return Err(format!("operand {i} has inconsistent data, shape or labels"));
        }
    }
    let net = NetworkShape::new(
        operands.iter().map(|o| o.labels.clone()).collect(),
        &operands.iter().map(|o| o.shape.clone()).collect::<Vec<_>>(),
        output.to_vec(),
    )?;
    let chosen;
    let path: &[Vec<usize>] = match path {
        Some(p) => {
            path_cost(&net, p)?;
            p
        }
        None => {
            chosen = optimize_path_cached(&net).path;
            &chosen
        }
    };
    let out_set: BTreeSet<Label> = output.iter().copied().collect();
    let mut ops = operands;
    let one = DenseOperand::<T>::scalar_one();
    for step in path {
        let last = ops.len() == step.len();
        let mut sorted = step.clone();
        sorted.sort_unstable();
        let keep: Vec<Label> = if last {
            output.to_vec()
        } else {
            // Kept labels in first-appearance order over the step's operands.
            let mut seen = BTreeSet::new();
            let mut v = Vec::new();
            for &p in step {
                for &l in &ops[p].labels {
                    let needed = out_set.contains(&l)
                        || ops
                            .iter()
                            .enumerate()
                            .any(|(q, o)| !sorted.contains(&q) && o.labels.contains(&l));
                    if needed && seen.insert(l) {
                        v.push(l);
                    }
                }
            }
            v
        };
        let r = if step.len() == 2 {
            contract_pair(&ops[step[0]], &ops[step[1]], &keep)?
        } else {
            contract_pair(&ops[step[0]], &one, &keep)?
        };
        for &p in sorted.iter().rev() {
            ops.remove(p);
        }
        ops.push(r);
    }
    let mut r = ops.pop().expect("path validated to leave one operand");
    if r.labels != output {
        // Only reachable for an empty path, which path_cost rejects; kept as
        // a guard so the contract on the output order always holds.
        r = contract_pair(&r, &one, output)?;
    }
    Ok(r)
}

// ---------------------------------------------------------------------------
// einsum notation
// ---------------------------------------------------------------------------

/// Parsed `einsum` notation: one label list per input and the output list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EinsumSpec {
    /// Labels of each input.
    pub inputs: Vec<Vec<Label>>,
    /// Output labels.
    pub output: Vec<Label>,
}

/// Parse `"ij,jk->ik"`. Every character other than `,` is a label; the
/// `->` and the output are required (as before). Whitespace is ignored.
pub fn parse_einsum(notation: &str) -> Result<EinsumSpec, String> {
    let compact: String = notation.chars().filter(|c| !c.is_whitespace()).collect();
    let parts: Vec<&str> = compact.split("->").collect();
    if parts.len() != 2 {
        return Err(format!(
            "expected 'subscripts->output' notation, got '{notation}'"
        ));
    }
    let label_list = |s: &str| -> Result<Vec<Label>, String> {
        s.chars()
            .map(|c| {
                if c == '-' || c == '>' || c == '.' {
                    Err(format!("'{c}' is not a valid einsum label"))
                } else {
                    Ok(c as Label)
                }
            })
            .collect()
    };
    let inputs = parts[0]
        .split(',')
        .map(label_list)
        .collect::<Result<Vec<_>, _>>()?;
    let output = label_list(parts[1])?;
    Ok(EinsumSpec { inputs, output })
}

/// Render a path as text, e.g. `"[[0,1],[0,1]]"`, for goldens and messages.
pub fn path_to_string(path: &[Vec<usize>]) -> String {
    let steps: Vec<String> = path
        .iter()
        .map(|s| {
            let v: Vec<String> = s.iter().map(|x| x.to_string()).collect();
            format!("[{}]", v.join(","))
        })
        .collect();
    format!("[{}]", steps.join(","))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(data: Vec<f64>, shape: &[usize], labels: &str) -> DenseOperand<f64> {
        DenseOperand {
            data,
            shape: shape.to_vec(),
            labels: labels.chars().map(|c| c as Label).collect(),
        }
    }
    fn ls(s: &str) -> Vec<Label> {
        s.chars().map(|c| c as Label).collect()
    }

    #[test]
    fn pair_matmul() {
        let a = op(vec![1., 2., 3., 4.], &[2, 2], "ij");
        let b = op(vec![5., 6., 7., 8.], &[2, 2], "jk");
        let c = contract_pair(&a, &b, &ls("ik")).unwrap();
        assert_eq!(c.data, vec![19., 22., 43., 50.]);
        let ct = contract_pair(&a, &b, &ls("ki")).unwrap();
        assert_eq!(ct.data, vec![19., 43., 22., 50.]);
    }

    #[test]
    fn unary_trace_diag_transpose() {
        let a = op(vec![1., 2., 3., 4.], &[2, 2], "ii");
        let one = DenseOperand::scalar_one();
        assert_eq!(contract_pair(&a, &one, &ls("i")).unwrap().data, vec![1., 4.]);
        assert_eq!(contract_pair(&a, &one, &[]).unwrap().data, vec![5.]);
        let b = op(vec![1., 2., 3., 4., 5., 6.], &[2, 3], "ij");
        assert_eq!(
            contract_pair(&b, &one, &ls("ji")).unwrap().data,
            vec![1., 4., 2., 5., 3., 6.]
        );
    }

    #[test]
    fn one_sided_sums() {
        // "ij,jk->k" = Σ_i Σ_j a_ij b_jk
        let a = op(vec![1., 2., 3., 4.], &[2, 2], "ij");
        let b = op(vec![1., 10., 100., 1000.], &[2, 2], "jk");
        let c = contract_pair(&a, &b, &ls("k")).unwrap();
        // col sums of a: j=0: 4, j=1: 6 → k0 = 4*1+6*100, k1 = 4*10+6*1000
        assert_eq!(c.data, vec![604., 6040.]);
    }

    #[test]
    fn dp_finds_chain_order() {
        // (A:2x100)(B:100x2)(C:2x100): best is (AB)C.
        let net = NetworkShape::new(
            vec![ls("ij"), ls("jk"), ls("kl")],
            &[vec![2, 100], vec![100, 2], vec![2, 100]],
            ls("il"),
        )
        .unwrap();
        let p = optimize_path(&net);
        assert_eq!(p.path, vec![vec![0, 1], vec![0, 1]]);
        assert_eq!(p.macs, 2 * 100 * 2 + 2 * 2 * 100);
    }

    #[test]
    fn invalid_paths_rejected() {
        let net = NetworkShape::new(
            vec![ls("ij"), ls("jk"), ls("kl")],
            &[vec![2, 3], vec![3, 4], vec![4, 5]],
            ls("il"),
        )
        .unwrap();
        assert!(path_cost(&net, &[vec![0, 1]]).is_err());
        assert!(path_cost(&net, &[vec![0, 0], vec![0, 1]]).is_err());
        assert!(path_cost(&net, &[vec![0, 3], vec![0, 1]]).is_err());
        assert!(path_cost(&net, &[vec![1, 2], vec![0, 1]]).is_ok());
    }
}
