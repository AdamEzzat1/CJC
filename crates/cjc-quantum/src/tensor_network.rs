//! Tensor-network backend (ADR-0056, phase C4).
//!
//! A circuit becomes a network of complex tensors, contracted by the
//! deterministic engine in `cjc_runtime::contraction`:
//!
//! * an amplitude ⟨x|U|0⟩ is the network `|0⟩` inputs → gate tensors →
//!   `⟨x_q|` projections, contracted to a scalar;
//! * an expectation ⟨0|U†PU|0⟩ of a Pauli string `P` is the doubled network:
//!   the ket network, the Pauli matrices in the middle, and the mirrored bra
//!   network with conjugated gate entries.
//!
//! The width is not limited by 2^n memory. The cost is set by the network's
//! contraction width (treewidth), so shallow and 1-D circuits are cheap at 40+
//! qubits while deep random circuits stay exponential. Every query reports its
//! cost first ([`TensorNetwork::plan`]) and is refused, with an error, when its
//! largest intermediate would exceed a configurable cap and slicing cannot
//! bring it under the cap.
//!
//! # Network construction
//!
//! * Labels are `u32` ids, one per wire segment.
//! * A gate whose matrix is diagonal (`Z`, `S`, `T`, `Rz`, `CZ`) is a rank-k
//!   tensor of its diagonal on the wires it touches; no new wire segment
//!   (a hyperedge). Any other k-qubit gate is a rank-2k tensor with labels
//!   `[out…, in…]` and a new segment per qubit.
//! * Expectations use the backward light cone: a gate that touches no qubit
//!   the observable (as conjugated by the later kept gates) acts on cancels
//!   against its adjoint and is left out, along with qubits that nothing
//!   reaches. This is exact in real arithmetic; it only removes rounding.
//!
//! # Contraction order
//!
//! Three candidate paths are costed (the same numbers as the engine's
//! `path_cost`), and the cheapest is used: a path that fits under the cap
//! beats one that does not, then fewer multiply-adds, then a smaller largest
//! intermediate, then the fixed order QubitSweep < TimeSweep < Engine.
//!
//! The two sweeps first **fuse** every single-wire tensor (input,
//! projection, one-qubit gate, observable entry) into a neighbouring tensor on
//! the same half of the network, so each multi-qubit gate travels with the
//! one-qubit gates around it; then they absorb the fused groups, placed at
//! their multi-qubit gate, into one accumulator (see `sweep_path`):
//!
//! * **QubitSweep:** in (lowest qubit, time) order. For 1-D circuits this is
//!   an MPS-like sweep whose accumulator is bounded by the gates crossing
//!   one cut.
//! * **TimeSweep:** in time order, inputs at their qubit's first gate and
//!   projections at its last (Schrödinger-like; bounded by 2^(active qubits)
//!   per half).
//! * **Engine:** `cjc_runtime::contraction::optimize_path` (exact DP for ≤ 12
//!   operands, greedy above), for networks of at most
//!   [`ENGINE_MAX_OPERANDS`] tensors.
//!
//! All three are pure functions of the network's labels and sizes. The
//! chosen path is part of the result's bits (ADR-0056 D1), so the choice rule
//! is versioned by [`TN_PATH_VERSION`].
//!
//! # Slicing
//!
//! When the largest intermediate exceeds the cap, labels are fixed one at a
//! time (greedy: the label of the largest intermediate whose removal leaves
//! the smallest largest intermediate, ties to the lower label) until it fits.
//! Each slice is contracted along the same path; the slice results are added
//! element-wise in exact binned accumulators (ADR-0049) and rounded once. The
//! sum is therefore independent of slice order; it differs from the unsliced
//! result only by the rounding inside each slice's contraction.
//!
//! # Determinism
//!
//! No floating-point work happens here except through the engine (products
//! rounded once, exact sums, no FMA) and the exact slice sum. Gate entries
//! come from [`Gate::matrix`] (angles via `dmath`). Only `BTreeMap`/`BTreeSet`.

use std::collections::{BTreeMap, BTreeSet};

use cjc_runtime::accumulator::BinnedAccumulatorF64;
use cjc_runtime::complex::ComplexF64;
use cjc_runtime::contraction::{
    contract_pair, optimize_path, DenseOperand, Label, NetworkShape, Path,
};

use crate::circuit::Circuit;
use crate::fermion::Pauli;
use crate::gates::Gate;

/// Widest circuit the tensor-network builtins accept (`qtn_circuit`). The
/// network has O(n + gates) tensors; the cap keeps one constructor call
/// bounded.
pub const MAX_TN_QUBITS: usize = 4096;

/// Default cap on the largest intermediate, in complex elements
/// (2^24 elements = 256 MiB).
pub const DEFAULT_MAX_INTERMEDIATE: u128 = 1 << 24;

/// Default cap on the number of slices.
pub const DEFAULT_MAX_SLICES: u128 = 1 << 16;

/// Above this many tensors the engine's greedy optimiser is not tried as a
/// candidate path (its search is quadratic in the operand count); the
/// structure-aware sweeps are used.
pub const ENGINE_MAX_OPERANDS: usize = 400;

/// Version of the path-choice rule (candidates, their ordering keys, the
/// selection key and the slicing rule). Bump it when a change can choose a
/// different path or slicing for any circuit, because that changes bits.
pub const TN_PATH_VERSION: u32 = 1;

/// How the contraction path is chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum PathStrategy {
    /// Cost every candidate below and use the cheapest.
    Auto,
    /// Sweep qubit by qubit (MPS-like).
    QubitSweep,
    /// Sweep gate by gate in time order (Schrödinger-like).
    TimeSweep,
    /// The engine's `optimize_path`.
    Engine,
}

impl PathStrategy {
    /// Short name, as reported by `qtn_cost`.
    pub fn name(self) -> &'static str {
        match self {
            PathStrategy::Auto => "auto",
            PathStrategy::QubitSweep => "qubit_sweep",
            PathStrategy::TimeSweep => "time_sweep",
            PathStrategy::Engine => "engine",
        }
    }
}

/// Limits and choices for a contraction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TnConfig {
    /// Largest intermediate allowed, in complex elements (16 bytes each).
    pub max_intermediate: u128,
    /// Largest number of slices allowed. `1` disables slicing.
    pub max_slices: u128,
    /// Path choice.
    pub strategy: PathStrategy,
    /// Drop gates outside the observable's backward light cone
    /// (expectations only).
    pub lightcone: bool,
}

impl Default for TnConfig {
    fn default() -> Self {
        TnConfig {
            max_intermediate: DEFAULT_MAX_INTERMEDIATE,
            max_slices: DEFAULT_MAX_SLICES,
            strategy: PathStrategy::Auto,
            lightcone: true,
        }
    }
}

/// A costed contraction: the path, its cost, and the slicing that makes it
/// fit under the cap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContractionPlan {
    /// The strategy whose path was chosen (never `Auto`).
    pub strategy: PathStrategy,
    /// The order, in `opt_einsum` linear format, over the network's tensors.
    pub path: Path,
    /// Multiply-adds of the unsliced contraction (engine `path_cost`).
    pub macs: u128,
    /// Largest intermediate of the unsliced contraction, in elements.
    pub largest_intermediate: u128,
    /// Labels fixed by slicing, ascending. Empty when the network fits.
    pub sliced_labels: Vec<Label>,
    /// Number of slices (product of the sliced labels' sizes; 1 if none).
    pub n_slices: u128,
    /// Multiply-adds of one slice.
    pub slice_macs: u128,
    /// Largest intermediate of one slice, in elements.
    pub slice_largest_intermediate: u128,
}

impl ContractionPlan {
    /// Multiply-adds over all slices.
    pub fn total_macs(&self) -> u128 {
        self.slice_macs.saturating_mul(self.n_slices)
    }
}

/// Where a tensor sits in the circuit, for the sweep orders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Role {
    KetInput,
    KetGate,
    Middle,
    BraGate,
    BraInput,
}

#[derive(Debug, Clone, Copy)]
struct Meta {
    /// Lowest qubit the tensor touches.
    column: usize,
    /// Position in time; see `Builder` for the encoding.
    time: i64,
    role: Role,
    /// Touches a single wire (input, projection, one-qubit gate, observable).
    single: bool,
}

/// A circuit query as a network of complex tensors.
#[derive(Debug, Clone)]
pub struct TensorNetwork {
    n_qubits: usize,
    tensors: Vec<DenseOperand<ComplexF64>>,
    meta: Vec<Meta>,
    output: Vec<Label>,
    /// Amplitude networks: the projection tensor of each qubit.
    projections: Vec<usize>,
}

/// A gate as a tensor body: its qubits (argument order) and either the full
/// matrix or, when it is diagonal, just the diagonal.
enum GateBody {
    Dense(Vec<usize>, Vec<ComplexF64>),
    Diagonal(Vec<usize>, Vec<ComplexF64>),
}

fn is_zero(c: ComplexF64) -> bool {
    c.re == 0.0 && c.im == 0.0
}

fn gate_body(g: &Gate, n_qubits: usize) -> Result<GateBody, String> {
    let qs = g.qubits();
    for (i, &q) in qs.iter().enumerate() {
        if q >= n_qubits {
            return Err(format!("{}: qubit {} out of range (n_qubits={})", g, q, n_qubits));
        }
        if qs[..i].contains(&q) {
            return Err(format!("{}: qubit operands must be distinct", g));
        }
    }
    let m = g.matrix();
    let dim = 1usize << qs.len();
    let diagonal = (0..dim).all(|r| (0..dim).all(|c| r == c || is_zero(m[r * dim + c])));
    Ok(if diagonal {
        let d = (0..dim).map(|i| m[i * dim + i]).collect();
        GateBody::Diagonal(qs, d)
    } else {
        GateBody::Dense(qs, m)
    })
}

fn conj_all(v: &[ComplexF64]) -> Vec<ComplexF64> {
    v.iter().map(|c| c.conj()).collect()
}

/// Accumulates tensors and metadata while wiring labels.
///
/// Time encoding (gate `j` of `g` kept gates, `first[q]`/`last[q]` the first
/// and last gate on qubit `q`, both `g` for a qubit with no gate):
/// ket input `2·first − 1`, ket gate `2j`, projection / observable
/// `2·last + 1`, bra gate `2(2g − j)`, bra input `2(2g − first) + 1`.
struct Builder {
    tensors: Vec<DenseOperand<ComplexF64>>,
    meta: Vec<Meta>,
    next_label: Label,
}

impl Builder {
    fn new() -> Self {
        Builder {
            tensors: Vec::new(),
            meta: Vec::new(),
            next_label: 0,
        }
    }

    fn fresh(&mut self) -> Label {
        let l = self.next_label;
        self.next_label += 1;
        l
    }

    fn push(&mut self, data: Vec<ComplexF64>, labels: Vec<Label>, meta: Meta) -> usize {
        self.tensors.push(DenseOperand {
            data,
            shape: vec![2; labels.len()],
            labels,
        });
        self.meta.push(meta);
        self.tensors.len() - 1
    }

    /// Add a gate on the wires `wire`, advancing them for a dense gate.
    /// Dense tensors get labels `[out…, in…]` (out = later in time) and
    /// entries `M[out][in]` on the ket side, `conj(M)[out][in]` on the bra
    /// side.
    fn gate(&mut self, body: &GateBody, wire: &mut [Label], conj: bool, meta: Meta) {
        match body {
            GateBody::Diagonal(qs, d) => {
                let labels = qs.iter().map(|&q| wire[q]).collect();
                let data = if conj { conj_all(d) } else { d.clone() };
                self.push(data, labels, meta);
            }
            GateBody::Dense(qs, m) => {
                // `cur` is the wire as it stands, `new` the segment on the far
                // side of the gate. On the ket side `cur` is the gate's input
                // (earlier in time); on the bra side, built backwards from the
                // observable, `cur` is its output (later in time).
                let cur: Vec<Label> = qs.iter().map(|&q| wire[q]).collect();
                let new: Vec<Label> = qs.iter().map(|_| self.fresh()).collect();
                for (&q, &o) in qs.iter().zip(&new) {
                    wire[q] = o;
                }
                let (data, labels) = if conj {
                    (conj_all(m), cur.into_iter().chain(new).collect())
                } else {
                    (m.clone(), new.into_iter().chain(cur).collect())
                };
                self.push(data, labels, meta);
            }
        }
    }
}

fn basis(bit: u8) -> Vec<ComplexF64> {
    if bit == 0 {
        vec![ComplexF64::ONE, ComplexF64::ZERO]
    } else {
        vec![ComplexF64::ZERO, ComplexF64::ONE]
    }
}

fn min_qubit(body: &GateBody) -> usize {
    match body {
        GateBody::Dense(qs, _) | GateBody::Diagonal(qs, _) => *qs.iter().min().unwrap(),
    }
}

fn body_qubits(body: &GateBody) -> &[usize] {
    match body {
        GateBody::Dense(qs, _) | GateBody::Diagonal(qs, _) => qs,
    }
}

/// First and last gate index on each qubit (`g` when there is none).
fn first_last(bodies: &[GateBody], n: usize) -> (Vec<usize>, Vec<usize>) {
    let g = bodies.len();
    let mut first = vec![g; n];
    let mut last = vec![g; n];
    for (j, b) in bodies.iter().enumerate() {
        for &q in body_qubits(b) {
            if first[q] == g {
                first[q] = j;
            }
            last[q] = j;
        }
    }
    (first, last)
}

/// Check a bitstring: one entry per qubit, each 0 or 1.
fn check_bits(bits: &[u8], n: usize) -> Result<(), String> {
    if bits.len() != n {
        return Err(format!(
            "bitstring has {} bits, expected one per qubit ({})",
            bits.len(),
            n
        ));
    }
    if let Some(b) = bits.iter().find(|&&b| b > 1) {
        return Err(format!("bitstring entries must be 0 or 1, got {}", b));
    }
    Ok(())
}

impl TensorNetwork {
    /// The network for ⟨x|U|0⟩, `bits[q]` the value of qubit `q`.
    pub fn amplitude(circuit: &Circuit, bits: &[u8]) -> Result<Self, String> {
        let n = circuit.n_qubits();
        if n == 0 {
            return Err("tensor network needs at least one qubit".into());
        }
        check_bits(bits, n)?;
        let bodies = circuit
            .gates()
            .iter()
            .map(|g| gate_body(g, n))
            .collect::<Result<Vec<_>, _>>()?;
        let g = bodies.len() as i64;
        let (first, last) = first_last(&bodies, n);
        let mut b = Builder::new();
        let mut wire: Vec<Label> = Vec::with_capacity(n);
        for q in 0..n {
            let w = b.fresh();
            wire.push(w);
            let meta = Meta { column: q, time: 2 * first[q] as i64 - 1, role: Role::KetInput, single: true };
            b.push(basis(0), vec![w], meta);
        }
        for (j, body) in bodies.iter().enumerate() {
            let meta = Meta { column: min_qubit(body), time: 2 * j as i64, role: Role::KetGate, single: body_qubits(body).len() == 1 };
            b.gate(body, &mut wire, false, meta);
        }
        let mut projections = Vec::with_capacity(n);
        for q in 0..n {
            let t = if first[q] as i64 == g { 2 * g + 1 } else { 2 * last[q] as i64 + 1 };
            let meta = Meta { column: q, time: t, role: Role::Middle, single: true };
            projections.push(b.push(basis(bits[q]), vec![wire[q]], meta));
        }
        Ok(TensorNetwork {
            n_qubits: n,
            tensors: b.tensors,
            meta: b.meta,
            output: vec![],
            projections,
        })
    }

    /// The doubled network for ⟨0|U†PU|0⟩, `paulis[q]` acting on qubit `q`.
    /// With `lightcone`, gates outside the observable's backward light cone
    /// are left out (they cancel against their adjoints).
    pub fn expectation(circuit: &Circuit, paulis: &[Pauli], lightcone: bool) -> Result<Self, String> {
        let n = circuit.n_qubits();
        if n == 0 {
            return Err("tensor network needs at least one qubit".into());
        }
        if paulis.len() != n {
            return Err(format!(
                "Pauli string has {} operators, expected one per qubit ({})",
                paulis.len(),
                n
            ));
        }
        let all = circuit
            .gates()
            .iter()
            .map(|g| gate_body(g, n))
            .collect::<Result<Vec<_>, _>>()?;
        // Light cone: walk backwards, keep a gate if it touches the support.
        let mut active: Vec<bool> = paulis.iter().map(|&p| p != Pauli::I || !lightcone).collect();
        let mut keep = vec![!lightcone; all.len()];
        if lightcone {
            for j in (0..all.len()).rev() {
                let qs = body_qubits(&all[j]);
                if qs.iter().any(|&q| active[q]) {
                    keep[j] = true;
                    for &q in qs {
                        active[q] = true;
                    }
                }
            }
        }
        let bodies: Vec<GateBody> = all
            .into_iter()
            .zip(&keep)
            .filter(|(_, &k)| k)
            .map(|(b, _)| b)
            .collect();
        let g = bodies.len() as i64;
        let (first, last) = first_last(&bodies, n);
        let mut b = Builder::new();
        let mut wire: Vec<Label> = vec![0; n];
        for q in (0..n).filter(|&q| active[q]) {
            wire[q] = b.fresh();
            let meta = Meta { column: q, time: 2 * first[q] as i64 - 1, role: Role::KetInput, single: true };
            b.push(basis(0), vec![wire[q]], meta);
        }
        for (j, body) in bodies.iter().enumerate() {
            let meta = Meta { column: min_qubit(body), time: 2 * j as i64, role: Role::KetGate, single: body_qubits(body).len() == 1 };
            b.gate(body, &mut wire, false, meta);
        }
        // The observable: identity and Z keep the ket label on the bra side.
        let mut bra = wire.clone();
        for q in (0..n).filter(|&q| active[q]) {
            let t = if first[q] as i64 == g { 2 * g + 1 } else { 2 * last[q] as i64 + 1 };
            let meta = Meta { column: q, time: t, role: Role::Middle, single: true };
            let (o, z, i) = (ComplexF64::ONE, ComplexF64::ZERO, ComplexF64::I);
            match paulis[q] {
                Pauli::I => {}
                Pauli::Z => {
                    b.push(vec![o, ComplexF64::new(-1.0, 0.0)], vec![wire[q]], meta);
                }
                Pauli::X | Pauli::Y => {
                    // Labels [bra, ket], entries ⟨y|P|x⟩.
                    let data = if paulis[q] == Pauli::X {
                        vec![z, o, o, z]
                    } else {
                        vec![z, i.neg(), i, z]
                    };
                    bra[q] = b.fresh();
                    b.push(data, vec![bra[q], wire[q]], meta);
                }
            }
        }
        for (j, body) in bodies.iter().enumerate().rev() {
            let meta = Meta {
                column: min_qubit(body),
                time: 2 * (2 * g - j as i64),
                role: Role::BraGate,
                single: body_qubits(body).len() == 1,
            };
            b.gate(body, &mut bra, true, meta);
        }
        for q in (0..n).filter(|&q| active[q]) {
            let meta = Meta {
                column: q,
                time: 2 * (2 * g - first[q] as i64) + 1,
                role: Role::BraInput,
                single: true,
            };
            b.push(basis(0), vec![bra[q]], meta);
        }
        Ok(TensorNetwork {
            n_qubits: n,
            tensors: b.tensors,
            meta: b.meta,
            output: vec![],
            projections: vec![],
        })
    }

    /// Number of qubits of the circuit.
    pub fn n_qubits(&self) -> usize {
        self.n_qubits
    }

    /// The tensors, in construction order (the operand order of
    /// [`ContractionPlan::path`]).
    pub fn tensors(&self) -> &[DenseOperand<ComplexF64>] {
        &self.tensors
    }

    /// Labels and sizes of the network, the optimiser's input.
    pub fn shape(&self) -> Result<NetworkShape, String> {
        NetworkShape::new(
            self.tensors.iter().map(|t| t.labels.clone()).collect(),
            &self.tensors.iter().map(|t| t.shape.clone()).collect::<Vec<_>>(),
            self.output.clone(),
        )
    }

    fn sweep(&self, order: &[usize]) -> Path {
        let single: Vec<bool> = self.meta.iter().map(|m| m.single).collect();
        let bra: Vec<bool> = self
            .meta
            .iter()
            .map(|m| matches!(m.role, Role::BraGate | Role::BraInput))
            .collect();
        sweep_path(&self.tensors, &single, &bra, order)
    }

    /// The path a strategy produces (`Auto` is not a single strategy).
    pub fn path_for(&self, strategy: PathStrategy) -> Result<Path, String> {
        let shape = self.shape()?;
        match strategy {
            PathStrategy::Auto => Err("Auto is resolved by plan(), not path_for()".into()),
            PathStrategy::Engine => Ok(optimize_path(&shape).path),
            PathStrategy::QubitSweep => {
                let mut order: Vec<usize> = (0..self.tensors.len()).collect();
                order.sort_by_key(|&i| {
                    let m = self.meta[i];
                    (m.column, m.time, m.role, i)
                });
                Ok(self.sweep(&order))
            }
            PathStrategy::TimeSweep => {
                let mut order: Vec<usize> = (0..self.tensors.len()).collect();
                order.sort_by_key(|&i| {
                    let m = self.meta[i];
                    (m.time, m.role, m.column, i)
                });
                Ok(self.sweep(&order))
            }
        }
    }

    /// Choose a path, report its cost, and slice it to fit under
    /// `cfg.max_intermediate`. Errors (without contracting anything) when
    /// the contraction cannot fit within `cfg.max_slices` slices.
    pub fn plan(&self, cfg: &TnConfig) -> Result<ContractionPlan, String> {
        if cfg.max_intermediate == 0 || cfg.max_slices == 0 {
            return Err("max_intermediate and max_slices must be at least 1".into());
        }
        if self.tensors.is_empty() {
            // ⟨0|0⟩ with every gate outside the light cone: the value is 1.
            return Ok(ContractionPlan {
                strategy: PathStrategy::QubitSweep,
                path: vec![],
                macs: 0,
                largest_intermediate: 1,
                sliced_labels: vec![],
                n_slices: 1,
                slice_macs: 0,
                slice_largest_intermediate: 1,
            });
        }
        let shape = self.shape()?;
        let candidates: Vec<PathStrategy> = match cfg.strategy {
            PathStrategy::Auto => {
                let mut c = vec![PathStrategy::QubitSweep, PathStrategy::TimeSweep];
                if self.tensors.len() <= ENGINE_MAX_OPERANDS {
                    c.push(PathStrategy::Engine);
                }
                c
            }
            s => vec![s],
        };
        // Key: fits under the cap, then multiply-adds, then largest
        // intermediate, then the strategy's fixed rank.
        // Costs come from `profile`, which computes exactly what the engine's
        // `path_cost` does (tested) but with label counts instead of a scan
        // of every remaining operand, so it is linear in the path length.
        let inputs: Vec<Vec<Label>> = self.tensors.iter().map(|t| t.labels.clone()).collect();
        let out: BTreeSet<Label> = self.output.iter().copied().collect();
        let mut sliced: BTreeSet<Label> = BTreeSet::new();
        let mut best: Option<((bool, u128, u128, PathStrategy), Path)> = None;
        for s in candidates {
            let path = self.path_for(s)?;
            let (macs, largest, _) = profile(&inputs, &out, &shape.sizes, &sliced, &path)?;
            let key = (largest > cfg.max_intermediate, macs, largest, s);
            if best.as_ref().map_or(true, |(k, _)| key < *k) {
                best = Some((key, path));
            }
        }
        let ((_, macs, largest, strategy), path) = best.expect("at least one candidate");

        let mut n_slices: u128 = 1;
        let mut cur = profile(&inputs, &out, &shape.sizes, &sliced, &path)?;
        while cur.1 > cfg.max_intermediate {
            let refuse = |why: String| {
                Err(format!(
                    "tensor-network contraction refused: its largest intermediate has {} elements \
                     ({} MiB) but the cap is {} elements; {} (path {}, {} multiply-adds)",
                    largest,
                    largest.saturating_mul(16) >> 20,
                    cfg.max_intermediate,
                    why,
                    strategy.name(),
                    macs
                ))
            };
            if cfg.max_slices <= 1 {
                return refuse("slicing is disabled (max_slices = 1)".into());
            }
            // Fixing a label of size s divides any intermediate by at most s,
            // so the slices still allowed can shrink the current largest
            // intermediate by at most their number: refuse without searching.
            if cur.1 > cfg.max_intermediate.saturating_mul(cfg.max_slices / n_slices) {
                return refuse(format!(
                    "fitting it would need more than max_slices = {} slices",
                    cfg.max_slices
                ));
            }
            let mut choice: Option<((u128, u128, Label), (u128, u128, BTreeSet<Label>))> = None;
            for &l in &cur.2 {
                if out.contains(&l) || sliced.contains(&l) {
                    continue;
                }
                sliced.insert(l);
                let p = profile(&inputs, &out, &shape.sizes, &sliced, &path)?;
                sliced.remove(&l);
                let key = (p.1, p.0, l);
                if choice.as_ref().map_or(true, |(k, _)| key < *k) {
                    choice = Some((key, p));
                }
            }
            let ((_, _, l), p) = match choice {
                Some(c) => c,
                None => return refuse("no label of the largest intermediate can be sliced".into()),
            };
            n_slices = n_slices.saturating_mul(shape.sizes[&l] as u128);
            if n_slices > cfg.max_slices {
                return refuse(format!(
                    "fitting it would need more than max_slices = {} slices",
                    cfg.max_slices
                ));
            }
            sliced.insert(l);
            cur = p;
        }
        Ok(ContractionPlan {
            strategy,
            path,
            macs,
            largest_intermediate: largest,
            sliced_labels: sliced.into_iter().collect(),
            n_slices,
            slice_macs: cur.0,
            slice_largest_intermediate: cur.1,
        })
    }

    /// Contract along `plan` (from [`TensorNetwork::plan`] on this network or
    /// one with the same structure). Returns the output tensor; amplitude
    /// and expectation networks have a scalar output.
    pub fn contract(&self, plan: &ContractionPlan) -> Result<DenseOperand<ComplexF64>, String> {
        if self.tensors.is_empty() {
            return Ok(DenseOperand {
                data: vec![ComplexF64::ONE],
                shape: vec![],
                labels: vec![],
            });
        }
        if plan.sliced_labels.is_empty() {
            return execute_path(self.tensors.clone(), &self.output, &plan.path);
        }
        let sizes = self.shape()?.sizes;
        let mut accs: Vec<(BinnedAccumulatorF64, BinnedAccumulatorF64)> = Vec::new();
        let mut shape: Vec<usize> = Vec::new();
        // Slices in lexicographic order of the sliced labels' values (first
        // label most significant). The exact sum makes the order irrelevant.
        for s in 0..plan.n_slices {
            let mut fix: BTreeMap<Label, usize> = BTreeMap::new();
            let mut rem = s;
            for &l in plan.sliced_labels.iter().rev() {
                let n = sizes[&l] as u128;
                fix.insert(l, (rem % n) as usize);
                rem /= n;
            }
            let ops = self.tensors.iter().map(|t| slice_operand(t, &fix)).collect();
            let r = execute_path(ops, &self.output, &plan.path)?;
            if accs.is_empty() {
                accs = (0..r.data.len())
                    .map(|_| (BinnedAccumulatorF64::new(), BinnedAccumulatorF64::new()))
                    .collect();
                shape = r.shape.clone();
            }
            for (acc, v) in accs.iter_mut().zip(&r.data) {
                acc.0.add(v.re);
                acc.1.add(v.im);
            }
        }
        Ok(DenseOperand {
            data: accs.iter().map(|a| ComplexF64::new(a.0.finalize(), a.1.finalize())).collect(),
            shape,
            labels: self.output.clone(),
        })
    }

    /// The scalar value of a scalar-output network.
    pub fn contract_scalar(&self, plan: &ContractionPlan) -> Result<ComplexF64, String> {
        let r = self.contract(plan)?;
        if !r.shape.is_empty() {
            return Err("network output is not a scalar".into());
        }
        Ok(r.data[0])
    }

    /// Re-target an amplitude network to another bitstring. The structure
    /// (and so the plan) is unchanged.
    pub fn set_bits(&mut self, bits: &[u8]) -> Result<(), String> {
        if self.projections.is_empty() {
            return Err("set_bits applies to amplitude networks".into());
        }
        check_bits(bits, self.n_qubits)?;
        for (q, &t) in self.projections.iter().enumerate() {
            self.tensors[t].data = basis(bits[q]);
        }
        Ok(())
    }
}

/// Fix the labels in `fix` to their values: the operand loses those axes.
fn slice_operand(op: &DenseOperand<ComplexF64>, fix: &BTreeMap<Label, usize>) -> DenseOperand<ComplexF64> {
    if !op.labels.iter().any(|l| fix.contains_key(l)) {
        return op.clone();
    }
    let nd = op.shape.len();
    let mut strides = vec![1usize; nd];
    for d in (0..nd.saturating_sub(1)).rev() {
        strides[d] = strides[d + 1] * op.shape[d + 1];
    }
    let mut base = 0usize;
    let mut free: Vec<(usize, usize)> = Vec::new(); // (size, stride)
    let mut labels = Vec::new();
    for d in 0..nd {
        match fix.get(&op.labels[d]) {
            Some(&v) => base += v * strides[d],
            None => {
                free.push((op.shape[d], strides[d]));
                labels.push(op.labels[d]);
            }
        }
    }
    let total: usize = free.iter().map(|f| f.0).product();
    let mut data = Vec::with_capacity(total);
    for flat in 0..total {
        let mut rem = flat;
        let mut off = base;
        for &(size, stride) in free.iter().rev() {
            off += (rem % size) * stride;
            rem /= size;
        }
        data.push(op.data[off]);
    }
    DenseOperand {
        data,
        shape: free.iter().map(|f| f.0).collect(),
        labels,
    }
}

/// Builds a path in `opt_einsum` linear format by naming nodes (inputs
/// `0..n`, then one new node per step) and tracking list positions.
struct PathBuilder {
    list: Vec<usize>,
    next: usize,
    path: Path,
}

impl PathBuilder {
    fn new(n: usize) -> Self {
        PathBuilder { list: (0..n).collect(), next: n, path: Vec::new() }
    }

    /// Contract nodes `a` and `b`; returns the new node.
    fn pair(&mut self, a: usize, b: usize) -> usize {
        let pa = self.list.iter().position(|&x| x == a).unwrap();
        let pb = self.list.iter().position(|&x| x == b).unwrap();
        let (lo, hi) = (pa.min(pb), pa.max(pb));
        self.path.push(vec![lo, hi]);
        self.list.remove(hi);
        self.list.remove(lo);
        let id = self.next;
        self.next += 1;
        self.list.push(id);
        id
    }

    /// Contract `nodes` one after another into an accumulator.
    fn chain(&mut self, nodes: &[usize]) -> usize {
        let mut acc = nodes[0];
        for &t in &nodes[1..] {
            acc = self.pair(acc, t);
        }
        acc
    }

    fn finish(mut self) -> Path {
        if self.path.is_empty() {
            self.path.push(vec![0]);
        }
        self.path
    }
}

/// The sweep path for tensors visited in `order` (a permutation).
///
/// 1. **Fuse.** Every tensor that touches one wire (inputs, projections,
///    one-qubit gates, observable entries) joins the group of its earliest
///    neighbour in `order` (a tensor sharing a label); groups made only of
///    such tensors keep joining their earliest outside neighbour until they
///    contain a multi-qubit gate or have no outside neighbour. Each group is
///    contracted on its own, starting from its multi-qubit gate (its anchor;
///    else its earliest member) and always taking the earliest member
///    connected to what is built so far.
/// 2. **Sweep.** The group results are absorbed into one accumulator in the
///    order of their anchors, so fusing never moves a multi-qubit gate.
///
/// Without step 1, a one-qubit gate on a later wire leaves two legs open in
/// the accumulator between the multi-qubit gates around it; fused, it leaves
/// none. Fusion never crosses between the ket half (inputs, gates, the
/// observable) and the bra half of an expectation network: across the
/// identity links that would open bra wires while the ket sweep is still
/// running. Pure function of the labels, `bra` and `order`.
fn sweep_path(
    tensors: &[DenseOperand<ComplexF64>],
    single_wire: &[bool],
    bra: &[bool],
    order: &[usize],
) -> Path {
    let n = tensors.len();
    let mut rank = vec![0usize; n]; // position in the sweep
    for (r, &i) in order.iter().enumerate() {
        rank[i] = r;
    }
    // Neighbours through shared labels.
    let mut holders: BTreeMap<Label, Vec<usize>> = BTreeMap::new();
    for (i, t) in tensors.iter().enumerate() {
        for &l in t.labels.iter().collect::<BTreeSet<_>>() {
            holders.entry(l).or_default().push(i);
        }
    }
    let neighbours: Vec<BTreeSet<usize>> = (0..n)
        .map(|i| {
            tensors[i]
                .labels
                .iter()
                .flat_map(|l| holders[l].iter().copied())
                .filter(|&j| j != i && bra[j] == bra[i])
                .collect()
        })
        .collect();
    // Union-find over groups; the root is the member earliest in the sweep.
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut Vec<usize>, x: usize) -> usize {
        let mut r = x;
        while p[r] != r {
            r = p[r];
        }
        let mut y = x;
        while p[y] != r {
            let nx = p[y];
            p[y] = r;
            y = nx;
        }
        r
    }
    let union = |p: &mut Vec<usize>, a: usize, b: usize| {
        let (ra, rb) = (find(p, a), find(p, b));
        if ra != rb {
            let (keep, drop) = if rank[ra] < rank[rb] { (ra, rb) } else { (rb, ra) };
            p[drop] = keep;
        }
    };
    for &i in order {
        if single_wire[i] {
            if let Some(&j) = neighbours[i].iter().min_by_key(|&&j| rank[j]) {
                union(&mut parent, i, j);
            }
        }
    }
    loop {
        let mut members: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &i in order {
            let r = find(&mut parent, i);
            members.entry(r).or_default().push(i);
        }
        let mut changed = false;
        for (_, m) in members.iter().filter(|(_, m)| m.iter().all(|&i| single_wire[i])) {
            let outside = m
                .iter()
                .flat_map(|&i| neighbours[i].iter().copied())
                .filter(|j| !m.contains(j))
                .min_by_key(|&j| rank[j]);
            if let Some(j) = outside {
                union(&mut parent, m[0], j);
                changed = true;
                break; // recompute groups
            }
        }
        if !changed {
            break;
        }
    }
    // Contract each group, then sweep the groups. Only single-wire tensors
    // ever join a group, so a group holds at most one multi-qubit gate, its
    // anchor; the group is placed at the anchor (or, with none, at its
    // earliest member), so fusing never moves a multi-qubit gate.
    let mut by_root: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &i in order {
        let r = find(&mut parent, i);
        by_root.entry(r).or_default().push(i);
    }
    let mut groups: BTreeMap<usize, (usize, Vec<usize>)> = BTreeMap::new(); // position -> (anchor, members)
    for members in by_root.into_values() {
        let anchor = members.iter().copied().find(|&i| !single_wire[i]).unwrap_or(members[0]);
        groups.insert(rank[anchor], (anchor, members));
    }
    let mut b = PathBuilder::new(n);
    let mut results = Vec::with_capacity(groups.len());
    for (anchor, members) in groups.values() {
        // Connected order: the anchor, then always the earliest member that
        // shares a label with those already taken.
        let mut taken = vec![*anchor];
        let mut labels: BTreeSet<Label> = tensors[*anchor].labels.iter().copied().collect();
        let mut rest: Vec<usize> = members.iter().copied().filter(|i| i != anchor).collect();
        while !rest.is_empty() {
            let k = rest
                .iter()
                .position(|&j| tensors[j].labels.iter().any(|l| labels.contains(l)))
                .unwrap_or(0);
            let j = rest.remove(k);
            labels.extend(tensors[j].labels.iter().copied());
            taken.push(j);
        }
        results.push(b.chain(&taken));
    }
    b.chain(&results);
    b.finish()
}

/// Multiply-adds, largest intermediate, and the labels of the (first)
/// largest intermediate of `path` on the network with the `removed` labels
/// sliced away. Computes the same numbers as the engine's `path_cost` (and
/// rejects the same invalid paths), but tracks how many operands hold each
/// label instead of scanning the remaining operands at every step.
fn profile(
    inputs: &[Vec<Label>],
    output: &BTreeSet<Label>,
    sizes: &BTreeMap<Label, usize>,
    removed: &BTreeSet<Label>,
    path: &[Vec<usize>],
) -> Result<(u128, u128, BTreeSet<Label>), String> {
    check_path(inputs.len(), path)?;
    let size = |s: &BTreeSet<Label>| s.iter().fold(1u128, |p, l| p.saturating_mul(sizes[l] as u128));
    let mut ops: Vec<BTreeSet<Label>> = inputs
        .iter()
        .map(|ls| ls.iter().copied().filter(|l| !removed.contains(l)).collect())
        .collect();
    let mut count: BTreeMap<Label, usize> = BTreeMap::new();
    for o in &ops {
        for &l in o {
            *count.entry(l).or_insert(0) += 1;
        }
    }
    let (mut macs, mut largest, mut largest_labels) = (0u128, 0u128, BTreeSet::new());
    for step in path {
        let mut sorted = step.clone();
        sorted.sort_unstable();
        let mut union = BTreeSet::new();
        for &p in &sorted {
            union.extend(ops[p].iter().copied());
        }
        let kept: BTreeSet<Label> = union
            .iter()
            .copied()
            .filter(|l| {
                let inside = sorted.iter().filter(|&&p| ops[p].contains(l)).count();
                output.contains(l) || count[l] > inside
            })
            .collect();
        macs = macs.saturating_add(size(&union));
        let ks = size(&kept);
        if ks > largest {
            largest = ks;
            largest_labels = kept.clone();
        }
        for &p in &sorted {
            for &l in &ops[p] {
                *count.get_mut(&l).unwrap() -= 1;
            }
        }
        for &l in &kept {
            *count.entry(l).or_insert(0) += 1;
        }
        for &p in sorted.iter().rev() {
            ops.remove(p);
        }
        ops.push(kept);
    }
    Ok((macs, largest, largest_labels))
}

/// A path is valid when every step names one or two distinct operands that
/// exist at that point and it leaves exactly one operand.
fn check_path(n_operands: usize, path: &[Vec<usize>]) -> Result<(), String> {
    let mut len = n_operands;
    for (s, step) in path.iter().enumerate() {
        if step.is_empty() || step.len() > 2 || (step.len() == 2 && step[0] == step[1]) {
            return Err(format!("path step {s} must name one or two distinct operands"));
        }
        if let Some(&p) = step.iter().find(|&&p| p >= len) {
            return Err(format!("path step {s} names operand {p}, but only {len} remain"));
        }
        len = len + 1 - step.len();
    }
    if len != 1 {
        return Err(format!("path leaves {len} operands; it must reduce them to one"));
    }
    Ok(())
}

/// Run `path` with the engine's pairwise kernel. Same steps, operands and
/// kept labels (in the same first-appearance order) as
/// `cjc_runtime::contraction::contract_network`, so the bits are the same;
/// it only finds the kept labels from per-label operand counts instead of
/// scanning every remaining operand, which is quadratic on networks of
/// hundreds of tensors.
fn execute_path(
    operands: Vec<DenseOperand<ComplexF64>>,
    output: &[Label],
    path: &[Vec<usize>],
) -> Result<DenseOperand<ComplexF64>, String> {
    check_path(operands.len(), path)?;
    let out: BTreeSet<Label> = output.iter().copied().collect();
    let holders = |op: &DenseOperand<ComplexF64>| -> BTreeSet<Label> { op.labels.iter().copied().collect() };
    let mut count: BTreeMap<Label, usize> = BTreeMap::new();
    for op in &operands {
        for l in holders(op) {
            *count.entry(l).or_insert(0) += 1;
        }
    }
    let one = DenseOperand::<ComplexF64>::scalar_one();
    let mut ops = operands;
    for step in path {
        let last = ops.len() == step.len();
        let mut sorted = step.clone();
        sorted.sort_unstable();
        let keep: Vec<Label> = if last {
            output.to_vec()
        } else {
            let mut seen = BTreeSet::new();
            let mut v = Vec::new();
            for &p in step {
                for &l in &ops[p].labels {
                    let inside = sorted.iter().filter(|&&q| ops[q].labels.contains(&l)).count();
                    if (out.contains(&l) || count[&l] > inside) && seen.insert(l) {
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
        for &p in &sorted {
            for l in holders(&ops[p]) {
                *count.get_mut(&l).unwrap() -= 1;
            }
        }
        for l in holders(&r) {
            *count.entry(l).or_insert(0) += 1;
        }
        for &p in sorted.iter().rev() {
            ops.remove(p);
        }
        ops.push(r);
    }
    let mut r = ops.pop().expect("path validated to leave one operand");
    if r.labels != output {
        r = contract_pair(&r, &one, output)?;
    }
    Ok(r)
}

// ---------------------------------------------------------------------------
// Queries
// ---------------------------------------------------------------------------

/// ⟨x|U|0⟩ with its plan.
pub fn amplitude(
    circuit: &Circuit,
    bits: &[u8],
    cfg: &TnConfig,
) -> Result<(ComplexF64, ContractionPlan), String> {
    let net = TensorNetwork::amplitude(circuit, bits)?;
    let plan = net.plan(cfg)?;
    Ok((net.contract_scalar(&plan)?, plan))
}

/// ⟨x|U|0⟩ for several bitstrings. The networks share one structure, so the
/// plan is computed once.
pub fn amplitudes(
    circuit: &Circuit,
    bitstrings: &[Vec<u8>],
    cfg: &TnConfig,
) -> Result<(Vec<ComplexF64>, Option<ContractionPlan>), String> {
    let first = match bitstrings.first() {
        Some(b) => b,
        None => return Ok((vec![], None)),
    };
    let mut net = TensorNetwork::amplitude(circuit, first)?;
    let plan = net.plan(cfg)?;
    let mut out = Vec::with_capacity(bitstrings.len());
    for bits in bitstrings {
        net.set_bits(bits)?;
        out.push(net.contract_scalar(&plan)?);
    }
    Ok((out, Some(plan)))
}

/// ⟨0|U†PU|0⟩ with its plan. Real for a Pauli string up to rounding; the
/// imaginary part is returned as computed.
pub fn expectation(
    circuit: &Circuit,
    paulis: &[Pauli],
    cfg: &TnConfig,
) -> Result<(ComplexF64, ContractionPlan), String> {
    let net = TensorNetwork::expectation(circuit, paulis, cfg.lightcone)?;
    let plan = net.plan(cfg)?;
    Ok((net.contract_scalar(&plan)?, plan))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cjc_runtime::contraction::{contract_network, path_cost};

    fn bell() -> Circuit {
        let mut c = Circuit::new(2);
        c.h(0).cnot(0, 1);
        c
    }

    #[test]
    fn diagonal_gates_are_hyperedges() {
        let mut c = Circuit::new(2);
        c.h(0).cz(0, 1).rz(1, 0.3).cnot(0, 1);
        let net = TensorNetwork::amplitude(&c, &[0, 0]).unwrap();
        // 2 inputs, H (dense, rank 2), CZ (diag, rank 2), Rz (diag, rank 1),
        // CNOT (dense, rank 4), 2 projections.
        let ranks: Vec<usize> = net.tensors().iter().map(|t| t.labels.len()).collect();
        assert_eq!(ranks, vec![1, 1, 2, 2, 1, 4, 1, 1]);
    }

    #[test]
    fn sequential_path_is_valid_and_profile_matches_path_cost() {
        let mut c = Circuit::new(4);
        c.h(0).cnot(0, 1).ry(2, 0.4).cnot(1, 2).cz(2, 3).rx(3, 0.2).cnot(3, 0);
        let net = TensorNetwork::expectation(&c, &[Pauli::Z, Pauli::X, Pauli::I, Pauli::Y], false).unwrap();
        let shape = net.shape().unwrap();
        let inputs: Vec<Vec<Label>> = net.tensors().iter().map(|t| t.labels.clone()).collect();
        for s in [PathStrategy::QubitSweep, PathStrategy::TimeSweep, PathStrategy::Engine] {
            let path = net.path_for(s).unwrap();
            let (m, l) = path_cost(&shape, &path).unwrap();
            let p = profile(&inputs, &BTreeSet::new(), &shape.sizes, &BTreeSet::new(), &path).unwrap();
            assert_eq!((p.0, p.1), (m, l), "{:?}", s);
            // The local executor is the engine's executor, bit for bit.
            let mine = execute_path(net.tensors().to_vec(), &[], &path).unwrap();
            let engine = contract_network(net.tensors().to_vec(), &[], Some(&path)).unwrap();
            assert_eq!(mine, engine, "{:?}", s);
        }
        // Invalid paths are rejected like path_cost rejects them.
        for bad in [vec![vec![0, 0]], vec![vec![0, 99]], vec![vec![0, 1]], vec![vec![]]] {
            assert!(check_path(inputs.len(), &bad).is_err());
            assert!(path_cost(&shape, &bad).is_err());
        }
    }

    #[test]
    fn bell_amplitudes_and_expectations() {
        let c = bell();
        let cfg = TnConfig::default();
        let h = std::f64::consts::FRAC_1_SQRT_2;
        for (bits, want) in [([0u8, 0u8], h), ([1, 1], h), ([0, 1], 0.0), ([1, 0], 0.0)] {
            let (a, _) = amplitude(&c, &bits, &cfg).unwrap();
            assert_eq!((a.re, a.im), (want, 0.0), "{:?}", bits);
        }
        // (1/√2)² rounds to 0.5000000000000001, so ⟨ZZ⟩ = 1 + 2^-52 exactly,
        // as in the statevector backend.
        let (zz, _) = expectation(&c, &[Pauli::Z, Pauli::Z], &cfg).unwrap();
        assert_eq!(zz.re, 1.0 + f64::EPSILON);
        let (z0, _) = expectation(&c, &[Pauli::Z, Pauli::I], &cfg).unwrap();
        assert_eq!(z0.re, 0.0);
        let (yy, _) = expectation(&c, &[Pauli::Y, Pauli::Y], &cfg).unwrap();
        assert!((yy.re + 1.0).abs() < 1e-15, "{:?}", yy);
    }

    #[test]
    fn bra_side_uses_the_conjugate_not_the_adjoint() {
        // Ry is real and not symmetric: a transposed bra gate gives a wrong
        // ⟨Z⟩. (Found by the corpus test; the Bell test only has symmetric
        // gates.)
        let mut c = Circuit::new(1);
        c.ry(0, 0.7).rx(0, 0.3);
        let (z, _) = expectation(&c, &[Pauli::Z], &TnConfig::default()).unwrap();
        let sv = c.execute().unwrap();
        let want = sv.amplitudes[0].norm_sq() - sv.amplitudes[1].norm_sq();
        assert!((z.re - want).abs() < 1e-15, "{} vs {}", z.re, want);
    }

    #[test]
    fn y_expectation_has_the_physical_sign() {
        // Rx(θ)|0⟩ = cos(θ/2)|0⟩ − i·sin(θ/2)|1⟩, so ⟨Y⟩ = −sin θ:
        // 2·Im(conj(a0)·a1) from the amplitudes.
        let mut c = Circuit::new(1);
        c.rx(0, 0.9);
        let sv = c.execute().unwrap();
        let (a0, a1) = (sv.amplitudes[0], sv.amplitudes[1]);
        let want = 2.0 * a0.conj().mul_fixed(a1).im;
        assert!(want < -0.78, "{want}");
        let (y, _) = expectation(&c, &[Pauli::Y], &TnConfig::default()).unwrap();
        assert!((y.re - want).abs() < 1e-15, "{} vs {}", y.re, want);
    }

    #[test]
    fn identity_observable_outside_the_light_cone_is_one() {
        let c = bell();
        let net = TensorNetwork::expectation(&c, &[Pauli::I, Pauli::I], true).unwrap();
        assert!(net.tensors().is_empty());
        let (v, _) = expectation(&c, &[Pauli::I, Pauli::I], &TnConfig::default()).unwrap();
        assert_eq!((v.re, v.im), (1.0, 0.0));
    }

    #[test]
    fn bad_inputs_are_errors() {
        let c = bell();
        let cfg = TnConfig::default();
        assert!(amplitude(&c, &[0], &cfg).is_err());
        assert!(amplitude(&c, &[0, 2], &cfg).is_err());
        assert!(expectation(&c, &[Pauli::Z], &cfg).is_err());
        let mut bad = Circuit::new(2);
        bad.h(5);
        assert!(amplitude(&bad, &[0, 0], &cfg).is_err());
        let mut dup = Circuit::new(2);
        dup.cnot(1, 1);
        assert!(amplitude(&dup, &[0, 0], &cfg).is_err());
    }

    #[test]
    fn slice_operand_fixes_axes() {
        let op = DenseOperand {
            data: (0..8).map(|i| ComplexF64::real(i as f64)).collect(),
            shape: vec![2, 2, 2],
            labels: vec![7, 8, 9],
        };
        let fix: BTreeMap<Label, usize> = [(8, 1)].into_iter().collect();
        let s = slice_operand(&op, &fix);
        assert_eq!(s.labels, vec![7, 9]);
        let vals: Vec<f64> = s.data.iter().map(|c| c.re).collect();
        assert_eq!(vals, vec![2.0, 3.0, 6.0, 7.0]);
    }
}
