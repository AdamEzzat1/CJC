//! Matrix Product States (MPS) — Tensor-Train decomposition for large qubit systems.
//!
//! # Architecture
//!
//! For N qubits, the full statevector requires 2^N complex amplitudes. MPS represents
//! the same state as a chain of 3-index tensors (one per qubit), connected by bond
//! dimensions. For states with limited entanglement (e.g., GHZ, product states),
//! the bond dimension stays small and memory scales as O(N * chi^2) instead of O(2^N).
//!
//! # Sign-Stabilized SVD
//!
//! Standard SVD has sign ambiguity: columns of U and V can be multiplied by -1 without
//! changing the decomposition. This breaks bit-identical determinism. We enforce a
//! convention: the largest-magnitude element in each left singular vector is positive.
//!
//! # Determinism
//!
//! - SVD uses one-sided Jacobi rotations (no random pivoting)
//! - Sign stabilization applied after every SVD
//! - All reductions use Kahan summation
//! - Bond truncation uses deterministic sorted ordering

use cjc_repro::KahanAccumulatorF64;
use cjc_runtime::complex::ComplexF64;

/// Maximum bond dimension before truncation.
const DEFAULT_MAX_BOND: usize = 64;

/// Convergence tolerance for Jacobi SVD.
const SVD_TOL: f64 = 1e-14;

/// Truncation only counts as discarding state when the largest dropped
/// singular value exceeds this fraction of the largest one. Below it the
/// dropped values are SVD round-off (measured ~1e-13 relative on brickwork
/// circuits), and canonicalizing the whole chain to drop them optimally
/// would cost O(n) SVDs per gate for no change in the state.
const TRUNC_REL_TOL: f64 = 1e-10;

/// True when keeping the first `max_bond` of the descending singular values
/// `s` discards more than round-off.
fn truncation_is_significant(s: &[f64], max_bond: usize) -> bool {
    s.len() > max_bond && s[max_bond] > TRUNC_REL_TOL * s[0]
}

/// Maximum Jacobi SVD iterations.
const SVD_MAX_ITER: usize = 200;

// ---------------------------------------------------------------------------
// Dense Complex Matrix (minimal, for SVD)
// ---------------------------------------------------------------------------

/// Row-major dense complex matrix.
#[derive(Clone, Debug)]
pub struct DenseMatrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<ComplexF64>,
}

impl DenseMatrix {
    /// Create a zero-filled matrix with the given dimensions.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![ComplexF64::ZERO; rows * cols],
        }
    }

    /// Create an n×n identity matrix.
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = ComplexF64::ONE;
        }
        m
    }

    /// Get the element at row `r`, column `c`.
    #[inline]
    pub fn get(&self, r: usize, c: usize) -> ComplexF64 {
        self.data[r * self.cols + c]
    }

    /// Set the element at row `r`, column `c` to `v`.
    #[inline]
    pub fn set(&mut self, r: usize, c: usize, v: ComplexF64) {
        self.data[r * self.cols + c] = v;
    }

    /// Frobenius norm of off-diagonal elements of A^H * A (for convergence check).
    fn off_diag_norm_ata(&self) -> f64 {
        let m = self.rows;
        let n = self.cols;
        let mut sum = 0.0;
        for i in 0..n {
            for j in (i + 1)..n {
                // Compute (A^H A)_{ij} = sum_k conj(A_{ki}) * A_{kj}
                let mut dot = ComplexF64::ZERO;
                for k in 0..m {
                    dot = dot.add(self.get(k, i).conj().mul_fixed(self.get(k, j)));
                }
                sum += dot.norm_sq();
            }
        }
        sum.sqrt()
    }
}

/// Conjugate-transpose a complex `DenseMatrix`. For an `m × n` input
/// returns an `n × m` matrix whose entry `(c, r)` is `conj(input[r][c])`.
///
/// Used by [`svd_sign_stabilized`] to route wide matrices (`m < n`)
/// through the tall path — see that function's docstring for the
/// SVD identity.
fn conj_transpose_matrix(a: &DenseMatrix) -> DenseMatrix {
    let mut result = DenseMatrix::zeros(a.cols, a.rows);
    for r in 0..a.rows {
        for c in 0..a.cols {
            result.set(c, r, a.get(r, c).conj());
        }
    }
    result
}

// ---------------------------------------------------------------------------
// Sign-Stabilized SVD (One-Sided Jacobi)
// ---------------------------------------------------------------------------

/// Result of a sign-stabilized SVD: A = U * diag(S) * V^H
#[derive(Clone, Debug)]
pub struct SvdResult {
    /// Left singular vectors (m×k matrix).
    pub u: DenseMatrix,
    /// Singular values in descending order.
    pub s: Vec<f64>,
    /// Conjugate-transposed right singular vectors (k×n matrix).
    pub vh: DenseMatrix,
}

/// Compute the sign-stabilized SVD of an m×n complex matrix.
///
/// Uses one-sided Jacobi rotations for determinism (no random pivoting,
/// no parallel sweeps). After convergence, sign stabilization ensures
/// the largest-magnitude element in each column of U is real and positive.
///
/// Returns (U, S, V^H) where A ≈ U * diag(S) * V^H.
///
/// ## Wide-matrix routing (m < n)
///
/// One-sided Jacobi rotates *columns* of `work`. For tall matrices
/// (m >= n) the converged work matrix's first `min(m, n) = n` columns
/// contain all the non-zero singular triplets. For **wide** matrices
/// (m < n), however, the algorithm can leave the non-zero singular
/// vectors in any of the `n` columns of `work`, but the extraction
/// loop below only reads the first `min(m, n) = m` columns — silently
/// losing dominant singular triplets that ended up in columns
/// `>= m`. This was a real bug discovered while implementing the
/// TT-SVD path in `cjc-cana-compress::tensor_train`.
///
/// **Fix**: route wide matrices through the tall path via the SVD
/// conjugate-transpose identity. If `SVD(A^H) = (U', Σ, V'^H)` then
///
/// ```text
///   A^H = V Σ U^H  ⇒  U_A = (V'^H)^H  and  V_A^H = (U')^H, Σ_A = Σ.
/// ```
///
/// The inner recursive call hits the tall path (rows of `A^H` are
/// `n >= m = cols of A^H`), so the routing is single-level. For real
/// inputs (im == 0 throughout), `conj` is a no-op and this reduces to
/// a plain transpose adapter.
pub fn svd_sign_stabilized(a: &DenseMatrix) -> SvdResult {
    let m = a.rows;
    let n = a.cols;
    let k = m.min(n);

    if m == 0 || n == 0 {
        return SvdResult {
            u: DenseMatrix::zeros(m, 0),
            s: vec![],
            vh: DenseMatrix::zeros(0, n),
        };
    }

    if m < n {
        // Recurse on A^H (which is tall: rows = n >= m = cols).
        let a_h = conj_transpose_matrix(a);
        let SvdResult {
            u: u_of_ah,
            s,
            vh: vh_of_ah,
        } = svd_sign_stabilized(&a_h);
        // U_A = (V'^H)^H,  V_A^H = (U')^H.
        let u = conj_transpose_matrix(&vh_of_ah);
        let vh = conj_transpose_matrix(&u_of_ah);
        return SvdResult { u, s, vh };
    }
    debug_assert!(
        m >= n,
        "tall-path invariant violated by wide-matrix routing"
    );

    // Work on a copy; columns will be orthogonalized in place.
    let mut work = a.clone();
    let mut v = DenseMatrix::identity(n);

    // One-sided Jacobi: apply rotations to columns of `work` until A^H A is diagonal.
    for _iter in 0..SVD_MAX_ITER {
        let off = work.off_diag_norm_ata();
        if off < SVD_TOL {
            break;
        }

        // Sweep all column pairs (i, j) with i < j
        for i in 0..n {
            for j in (i + 1)..n {
                // Compute 2x2 Gram sub-matrix of columns i, j
                let mut aii = 0.0f64;
                let mut ajj = 0.0f64;
                let mut aij = ComplexF64::ZERO;

                for r in 0..m {
                    let ai = work.get(r, i);
                    let aj = work.get(r, j);
                    aii += ai.norm_sq();
                    ajj += aj.norm_sq();
                    aij = aij.add(ai.conj().mul_fixed(aj));
                }

                if aij.norm_sq() < SVD_TOL * SVD_TOL {
                    continue;
                }

                // Compute Jacobi rotation to zero aij.
                // Decompose: U = D * R where D = diag(1, e^{-iφ}) removes the
                // phase of aij, and R is the real Jacobi rotation for the
                // resulting real symmetric 2×2 Gram sub-matrix.
                let (cs, s_real, conj_phase) = jacobi_rotation_complex(aii, ajj, aij);

                // The unitary Q = [[c, -s], [s*conj(phase), c*conj(phase)]]
                // Applied to columns: new_i = c*col_i + s*conj(phase)*col_j
                //                     new_j = -s*col_i + c*conj(phase)*col_j
                let q10 = conj_phase.scale(s_real); // s * conj(phase)
                let q11 = conj_phase.scale(cs); // c * conj(phase)
                let neg_s = -s_real;

                for r in 0..m {
                    let wi = work.get(r, i);
                    let wj = work.get(r, j);
                    let ni = wi.scale(cs).add(wj.mul_fixed(q10));
                    let nj = wi.scale(neg_s).add(wj.mul_fixed(q11));
                    work.set(r, i, ni);
                    work.set(r, j, nj);
                }

                // Apply same rotation to V
                for r in 0..n {
                    let vi = v.get(r, i);
                    let vj = v.get(r, j);
                    let ni = vi.scale(cs).add(vj.mul_fixed(q10));
                    let nj = vi.scale(neg_s).add(vj.mul_fixed(q11));
                    v.set(r, i, ni);
                    v.set(r, j, nj);
                }
            }
        }
    }

    // Extract singular values (column norms of work) and normalize to get U
    let mut singular_values = Vec::with_capacity(k);
    let mut u_mat = DenseMatrix::zeros(m, k);

    for j in 0..k {
        let mut norm_sq = 0.0f64;
        for r in 0..m {
            norm_sq += work.get(r, j).norm_sq();
        }
        let sigma = norm_sq.sqrt();
        singular_values.push(sigma);

        if sigma > SVD_TOL {
            let inv_sigma = 1.0 / sigma;
            for r in 0..m {
                u_mat.set(r, j, work.get(r, j).scale(inv_sigma));
            }
        }
    }

    // Sort by descending singular value (deterministic: stable sort by value)
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b| {
        singular_values[b]
            .partial_cmp(&singular_values[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut sorted_s = Vec::with_capacity(k);
    let mut sorted_u = DenseMatrix::zeros(m, k);
    let mut sorted_v = DenseMatrix::zeros(n, k);

    for (new_j, &old_j) in order.iter().enumerate() {
        sorted_s.push(singular_values[old_j]);
        for r in 0..m {
            sorted_u.set(r, new_j, u_mat.get(r, old_j));
        }
        for r in 0..n {
            sorted_v.set(r, new_j, v.get(r, old_j));
        }
    }

    // Sign stabilization: ensure largest-magnitude element in each U column is real+positive
    for j in 0..k {
        if sorted_s[j] < SVD_TOL {
            continue;
        }

        // Find element with largest magnitude in column j of U
        let mut max_mag = 0.0f64;
        let mut max_val = ComplexF64::ONE;
        for r in 0..m {
            let val = sorted_u.get(r, j);
            let mag = val.norm_sq();
            if mag > max_mag {
                max_mag = mag;
                max_val = val;
            }
        }

        if max_mag < SVD_TOL * SVD_TOL {
            continue;
        }

        // Phase factor: e^{-i*arg(max_val)}
        let abs_val = max_mag.sqrt();
        let phase = ComplexF64::new(max_val.re / abs_val, -max_val.im / abs_val);

        // Multiply both U and V columns by the same phase.
        // A = U*S*V^H, so (U*P)*S*(V*P)^H = U*P*S*P^H*V^H = U*S*V^H
        // because P*S*P^H has diagonal entries phase_i*sigma_i*conj(phase_i) = sigma_i.
        for r in 0..m {
            sorted_u.set(r, j, sorted_u.get(r, j).mul_fixed(phase));
        }
        for r in 0..n {
            sorted_v.set(r, j, sorted_v.get(r, j).mul_fixed(phase));
        }
    }

    // Build V^H from V
    let mut vh = DenseMatrix::zeros(k, n);
    for r in 0..k {
        for c in 0..n {
            vh.set(r, c, sorted_v.get(c, r).conj());
        }
    }

    SvdResult {
        u: sorted_u,
        s: sorted_s,
        vh,
    }
}

/// Compute Jacobi rotation parameters for a 2x2 Hermitian matrix [[aii, aij], [conj(aij), ajj]].
///
/// Returns (cos, sin_real, conj_phase) for the decomposed rotation U = D * R:
/// - D = diag(1, e^{-iφ}) removes the complex phase from aij
/// - R = [[c, -s], [s, c]] is the real Jacobi rotation
/// - conj_phase = e^{-iφ} = conj(aij) / |aij|
fn jacobi_rotation_complex(aii: f64, ajj: f64, aij: ComplexF64) -> (f64, f64, ComplexF64) {
    let off_mag = aij.norm_sq().sqrt();
    if off_mag < SVD_TOL {
        return (1.0, 0.0, ComplexF64::ONE);
    }

    // Phase of aij: e^{iφ} = aij / |aij|, conjugate: e^{-iφ}
    let conj_phase = ComplexF64::new(aij.re / off_mag, -aij.im / off_mag);

    // Real Jacobi rotation for [[aii, b], [b, ajj]] with b = |aij|.
    // The caller applies new_i = c*col_i + s*col_j', new_j = -s*col_i + c*col_j',
    // whose Gram off-diagonal is c*s*(ajj - aii) + (c^2 - s^2)*b. Setting it to
    // zero with t = s/c gives t^2 - 2*tau*t - 1 = 0, tau = (ajj - aii) / (2b);
    // take the root of smaller magnitude (|t| <= 1, rotation angle <= pi/4).
    // (Before 2026-09-25 this used the root of t^2 + 2*tau*t - 1 = 0, the
    // Golub-Van Loan sign for the opposite rotation convention, so rotations
    // only zeroed aij when aii == ajj and the SVD rarely converged.)
    let tau = (ajj - aii) / (2.0 * off_mag);
    let t = if tau >= 0.0 {
        -1.0 / (tau + (1.0 + tau * tau).sqrt())
    } else {
        1.0 / (-tau + (1.0 + tau * tau).sqrt())
    };

    let cs = 1.0 / (1.0 + t * t).sqrt();
    let s_real = t * cs;

    (cs, s_real, conj_phase)
}

// ---------------------------------------------------------------------------
// MPS Tensor (one per qubit site)
// ---------------------------------------------------------------------------

/// A single MPS tensor for site k.
///
/// Shape: (bond_left, physical=2, bond_right)
/// Stored as two matrices (one per physical index 0, 1):
///   A[0]: bond_left × bond_right
///   A[1]: bond_left × bond_right
#[derive(Clone, Debug)]
pub struct MpsTensor {
    pub bond_left: usize,
    pub bond_right: usize,
    /// a[s] is the bond_left × bond_right matrix for physical index s ∈ {0, 1}
    pub a: [DenseMatrix; 2],
}

impl MpsTensor {
    /// Create a zero-initialized tensor with the given bond dimensions.
    pub fn new(bond_left: usize, bond_right: usize) -> Self {
        Self {
            bond_left,
            bond_right,
            a: [
                DenseMatrix::zeros(bond_left, bond_right),
                DenseMatrix::zeros(bond_left, bond_right),
            ],
        }
    }
}

// ---------------------------------------------------------------------------
// Environment transfer kernels (two-pass, O(chi^3))
// ---------------------------------------------------------------------------
//
// A transfer step T[a,b] = Σ_{s,j,j'} o_s · env[j,j'] · conj(A^s[j,a]) · A^s[j',b]
// is evaluated as two matrix products instead of one four-deep loop:
//
//   pass 1:  X^s[j',a] = Σ_j env[j,j'] · conj(A^s[j,a])         (env^T · conj(A^s))
//   pass 2:  T[a,b]   += o_s · Σ_{j'} X^s[j',a] · A^s[j',b]
//
// Both passes are plain loops with a fixed nesting order, so every output
// element accumulates its terms in the same order on every run. Products use
// `mul_fixed` (no FMA). They are deliberately not routed through
// `cjc_runtime::contraction`: at the bond dimensions MPS code runs at
// (chi <= 16), the engine's per-call setup dominates (ADR-0056, phase C6).

/// Pass 1 of a left-to-right transfer.
///
/// `env` is `bond_left × bond_left`, stored `[bra][ket]`. Returns `X` as a
/// flat row-major `bond_left × bond_right` buffer with
/// `X[j'*bond_right + a] = Σ_j env[j][j'] · conj(m[j, a])`, the sum taken in
/// ascending `j`.
pub(crate) fn left_env_conj(m: &DenseMatrix, env: &[Vec<ComplexF64>]) -> Vec<ComplexF64> {
    let bl = m.rows;
    let br = m.cols;
    debug_assert_eq!(env.len(), bl);
    let mut x = vec![ComplexF64::ZERO; bl * br];
    for j in 0..bl {
        let m_row = &m.data[j * br..(j + 1) * br];
        for jp in 0..bl {
            let e = env[j][jp];
            if e.re == 0.0 && e.im == 0.0 {
                continue;
            }
            let x_row = &mut x[jp * br..(jp + 1) * br];
            for a in 0..br {
                x_row[a] = x_row[a].add(e.mul_fixed(m_row[a].conj()));
            }
        }
    }
    x
}

/// Pass 2 of a left-to-right transfer: `out[a][b] += factor · Σ_{j'} x[j'][a] · m[j', b]`,
/// the sum taken in ascending `j'`. `factor == None` means 1 with no multiply.
pub(crate) fn left_accumulate(
    out: &mut [Vec<ComplexF64>],
    x: &[ComplexF64],
    m: &DenseMatrix,
    factor: Option<ComplexF64>,
) {
    let bl = m.rows;
    let br = m.cols;
    debug_assert_eq!(x.len(), bl * br);
    for jp in 0..bl {
        let m_row = &m.data[jp * br..(jp + 1) * br];
        for a in 0..br {
            let mut xa = x[jp * br + a];
            if let Some(f) = factor {
                xa = xa.mul_fixed(f);
            }
            if xa.re == 0.0 && xa.im == 0.0 {
                continue;
            }
            let out_row = &mut out[a];
            for b in 0..br {
                out_row[b] = out_row[b].add(xa.mul_fixed(m_row[b]));
            }
        }
    }
}

/// Pass 1 of a right-to-left transfer.
///
/// `env` is `bond_right × bond_right`, stored `[bra][ket]`. Returns `W` as a
/// flat row-major `bond_right × bond_left` buffer with
/// `W[a'*bond_left + j] = Σ_a env[a][a'] · conj(m[j, a])`, the sum taken in
/// ascending `a`.
pub(crate) fn right_env_conj(m: &DenseMatrix, env: &[Vec<ComplexF64>]) -> Vec<ComplexF64> {
    let bl = m.rows;
    let br = m.cols;
    debug_assert_eq!(env.len(), br);
    let mut w = vec![ComplexF64::ZERO; br * bl];
    for a in 0..br {
        for ap in 0..br {
            let e = env[a][ap];
            if e.re == 0.0 && e.im == 0.0 {
                continue;
            }
            let w_row = &mut w[ap * bl..(ap + 1) * bl];
            for j in 0..bl {
                w_row[j] = w_row[j].add(e.mul_fixed(m.data[j * br + a].conj()));
            }
        }
    }
    w
}

/// Pass 2 of a right-to-left transfer: `out[j][j'] += factor · Σ_{a'} w[a'][j] · m[j', a']`,
/// the sum taken in ascending `a'`. `factor == None` means 1 with no multiply.
pub(crate) fn right_accumulate(
    out: &mut [Vec<ComplexF64>],
    w: &[ComplexF64],
    m: &DenseMatrix,
    factor: Option<ComplexF64>,
) {
    let bl = m.rows;
    let br = m.cols;
    debug_assert_eq!(w.len(), br * bl);
    for ap in 0..br {
        for j in 0..bl {
            let mut wj = w[ap * bl + j];
            if let Some(f) = factor {
                wj = wj.mul_fixed(f);
            }
            if wj.re == 0.0 && wj.im == 0.0 {
                continue;
            }
            let out_row = &mut out[j];
            for jp in 0..bl {
                out_row[jp] = out_row[jp].add(wj.mul_fixed(m.data[jp * br + ap]));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Matrix Product State
// ---------------------------------------------------------------------------

/// Matrix Product State representation for N qubits.
///
/// Memory: O(N * chi^2 * 2) where chi = max bond dimension.
/// For product states chi=1; for GHZ chi=2.
#[derive(Clone, Debug)]
pub struct Mps {
    pub n_qubits: usize,
    pub tensors: Vec<MpsTensor>,
    pub max_bond: usize,
}

impl Mps {
    /// Create an MPS for the |0...0⟩ state.
    pub fn new(n_qubits: usize) -> Self {
        Self::with_max_bond(n_qubits, DEFAULT_MAX_BOND)
    }

    /// Create an MPS for |0...0⟩ with specified max bond dimension.
    pub fn with_max_bond(n_qubits: usize, max_bond: usize) -> Self {
        assert!(n_qubits > 0, "MPS requires at least 1 qubit");

        let mut tensors = Vec::with_capacity(n_qubits);
        for i in 0..n_qubits {
            let bl = if i == 0 { 1 } else { 1 };
            let br = if i == n_qubits - 1 { 1 } else { 1 };
            let mut t = MpsTensor::new(bl, br);
            // |0⟩ state: A[0] = [[1]], A[1] = [[0]]
            t.a[0].set(0, 0, ComplexF64::ONE);
            tensors.push(t);
        }

        Self {
            n_qubits,
            tensors,
            max_bond,
        }
    }

    /// Apply a single-qubit gate to qubit q.
    ///
    /// For single-qubit gates, MPS application is exact (no truncation needed):
    /// new_A[s'] = sum_s U[s',s] * A[s]
    ///
    /// Optimized: in-place computation with zero heap allocations.
    pub fn apply_single_qubit(&mut self, q: usize, u: [[ComplexF64; 2]; 2]) {
        assert!(q < self.n_qubits, "Qubit index out of range");

        let t = &mut self.tensors[q];
        let bl = t.bond_left;
        let br = t.bond_right;

        // In-place update: read both old values, compute both new values, write back.
        // No heap allocations — just stack temporaries.
        for r in 0..bl {
            for c in 0..br {
                let idx = r * br + c;
                let old0 = t.a[0].data[idx];
                let old1 = t.a[1].data[idx];

                t.a[0].data[idx] = u[0][0].mul_fixed(old0).add(u[0][1].mul_fixed(old1));
                t.a[1].data[idx] = u[1][0].mul_fixed(old0).add(u[1][1].mul_fixed(old1));
            }
        }
    }

    /// Apply a CNOT gate between adjacent qubits (control=q, target=q+1).
    ///
    /// For two-qubit gates on adjacent sites, we:
    /// 1. Contract tensors at sites q and q+1 into a single 4-index tensor
    /// 2. Apply the gate (CNOT permutation fused into contraction)
    /// 3. Reshape into matrix and SVD to split back into two tensors
    /// 4. Truncate bond dimension if needed
    ///
    /// Optimized: gate permutation is fused into the contraction step, eliminating
    /// 4 intermediate matrix clones. Combined matrix is built directly from theta.
    pub fn apply_cnot_adjacent(&mut self, ctrl: usize, targ: usize) {
        self.apply_cnot_adjacent_impl(ctrl, targ, false);
    }

    /// `canonical`: the MPS is already in mixed-canonical form around this
    /// bond. See [`Mps::apply_two_qubit_gate`] for why truncation needs it.
    fn apply_cnot_adjacent_impl(&mut self, ctrl: usize, targ: usize, canonical: bool) {
        assert!(
            targ == ctrl + 1 || ctrl == targ + 1,
            "CNOT requires adjacent qubits for MPS"
        );

        let (q_left, q_right) = if ctrl < targ {
            (ctrl, targ)
        } else {
            (targ, ctrl)
        };

        // Contract sites q_left and q_right
        let tl = &self.tensors[q_left];
        let tr = &self.tensors[q_right];
        let bl = tl.bond_left;
        let bm = tl.bond_right; // = tr.bond_left
        let br = tr.bond_right;

        // CNOT permutation lookup: gate_map[sl][sr] = (new_sl, new_sr)
        // ctrl < targ (ctrl=left):  |00⟩→|00⟩, |01⟩→|01⟩, |10⟩→|11⟩, |11⟩→|10⟩
        // ctrl > targ (ctrl=right): |00⟩→|00⟩, |01⟩→|11⟩, |10⟩→|10⟩, |11⟩→|01⟩
        let gate_map: [[usize; 2]; 4] = if ctrl < targ {
            [[0, 0], [0, 1], [1, 1], [1, 0]] // (sl,sr) → (new_sl, new_sr)
        } else {
            [[0, 0], [1, 1], [1, 0], [0, 1]]
        };

        // Build combined (2*bl) × (2*br) matrix directly, fusing contraction + gate
        let m = bl * 2;
        let n = 2 * br;
        let mut combined = DenseMatrix::zeros(m, n);

        for i in 0..bl {
            for k in 0..br {
                // Accumulate theta[sl][sr](i,k) and write directly to permuted position
                for sl in 0..2usize {
                    for sr in 0..2usize {
                        let mut acc = ComplexF64::ZERO;
                        for j in 0..bm {
                            let al = tl.a[sl].get(i, j);
                            let ar = tr.a[sr].get(j, k);
                            acc = acc.add(al.mul_fixed(ar));
                        }
                        // Write to gate-permuted position in combined matrix
                        let [new_sl, new_sr] = gate_map[sl * 2 + sr];
                        let row = new_sl * bl + i;
                        let col = new_sr * br + k;
                        combined.set(row, col, combined.get(row, col).add(acc));
                    }
                }
            }
        }

        // SVD and truncate
        let svd = svd_sign_stabilized(&combined);
        let nonzero = svd.s.iter().filter(|&&s| s > SVD_TOL).count();
        if !canonical && truncation_is_significant(&svd.s, self.max_bond) {
            self.mixed_canonicalize(q_left);
            return self.apply_cnot_adjacent_impl(ctrl, targ, true);
        }
        let chi = nonzero.min(self.max_bond).max(1); // at least bond dim 1
        let sv = truncated_singular_values(&svd.s, chi, canonical);

        // Build new left tensor: A_left[s](i, j) from U * sqrt(S)
        let mut new_left = MpsTensor::new(bl, chi);
        for s in 0..2 {
            for i in 0..bl {
                for j in 0..chi {
                    let row = s * bl + i;
                    let val = svd.u.get(row, j).scale(sv[j].sqrt());
                    new_left.a[s].set(i, j, val);
                }
            }
        }

        // Build new right tensor: A_right[s](j, k) from sqrt(S) * Vh
        let mut new_right = MpsTensor::new(chi, br);
        for s in 0..2 {
            for j in 0..chi {
                for k in 0..br {
                    let col = s * br + k;
                    let val = svd.vh.get(j, col).scale(sv[j].sqrt());
                    new_right.a[s].set(j, k, val);
                }
            }
        }

        self.tensors[q_left] = new_left;
        self.tensors[q_right] = new_right;
    }

    /// Apply one circuit gate. Single-qubit gates are exact; two-qubit gates
    /// go through [`Mps::apply_gate_swap_network`] (SVD split, adjacent or
    /// via SWAPs). Toffoli is not supported on this backend.
    pub fn apply_gate(&mut self, gate: &crate::gates::Gate) -> Result<(), String> {
        let qs = gate.qubits();
        for (i, &q) in qs.iter().enumerate() {
            if q >= self.n_qubits {
                return Err(format!("qubit {} out of range (n_qubits={})", q, self.n_qubits));
            }
            if qs[..i].contains(&q) {
                return Err(format!("{}: qubit operands must be distinct", gate));
            }
        }
        let m = gate.matrix();
        match qs.len() {
            1 => {
                self.apply_single_qubit(qs[0], [[m[0], m[1]], [m[2], m[3]]]);
                Ok(())
            }
            2 => {
                // `apply_gate_swap_network` takes the matrix in (lower, higher)
                // qubit order; `Gate::matrix` lists the qubits in argument order.
                let swap_bits = |b: usize| if qs[0] < qs[1] { b } else { ((b & 1) << 1) | (b >> 1) };
                let mut g = [[ComplexF64::ZERO; 4]; 4];
                for (r, row) in g.iter_mut().enumerate() {
                    for (c, x) in row.iter_mut().enumerate() {
                        *x = m[swap_bits(r) * 4 + swap_bits(c)];
                    }
                }
                self.apply_gate_swap_network(qs[0], qs[1], g);
                Ok(())
            }
            _ => Err(format!("{} is not supported by the MPS backend", gate)),
        }
    }

    /// The amplitude ⟨x|ψ⟩ of one basis state, `bits[q]` ∈ {0, 1} for qubit
    /// `q`: the product of the site matrices `A_q[x_q]`, left to right.
    /// O(n · χ²), so it works at any width.
    pub fn amplitude(&self, bits: &[u8]) -> Result<ComplexF64, String> {
        if bits.len() != self.n_qubits || bits.iter().any(|&b| b > 1) {
            return Err(format!(
                "amplitude needs {} bits, each 0 or 1",
                self.n_qubits
            ));
        }
        let mut row = vec![ComplexF64::ONE];
        for (q, &b) in bits.iter().enumerate() {
            let t = &self.tensors[q];
            let mut next = vec![ComplexF64::ZERO; t.bond_right];
            for (k, out) in next.iter_mut().enumerate() {
                let mut sum = ComplexF64::ZERO;
                for (j, &r) in row.iter().enumerate() {
                    sum = sum.add(r.mul_fixed(t.a[b as usize].get(j, k)));
                }
                *out = sum;
            }
            row = next;
        }
        Ok(row[0])
    }

    /// Compute the full statevector from the MPS (for verification).
    ///
    /// Warning: This is O(2^N) and should only be used for small systems.
    pub fn to_statevector(&self) -> Vec<ComplexF64> {
        let n = self.n_qubits;
        let dim = 1usize << n;
        let mut amplitudes = vec![ComplexF64::ZERO; dim];

        for basis in 0..dim {
            // Contract MPS for this basis state
            // Start with a 1×bond_right(0) row vector
            let mut vec_current: Vec<ComplexF64> = vec![ComplexF64::ZERO; 1];
            vec_current[0] = ComplexF64::ONE;

            for q in 0..n {
                let s = (basis >> q) & 1; // physical index at site q
                let t = &self.tensors[q];
                let br = t.bond_right;

                let mut vec_next = vec![ComplexF64::ZERO; br];
                for k in 0..br {
                    let mut sum = ComplexF64::ZERO;
                    for j in 0..t.bond_left {
                        sum = sum.add(vec_current[j].mul_fixed(t.a[s].get(j, k)));
                    }
                    vec_next[k] = sum;
                }
                vec_current = vec_next;
            }

            // Final result should be a single scalar
            amplitudes[basis] = vec_current[0];
        }

        amplitudes
    }

    /// Estimate memory usage in bytes.
    pub fn memory_bytes(&self) -> usize {
        let mut total = 0;
        for t in &self.tensors {
            // 2 matrices of (bond_left × bond_right), each ComplexF64 = 16 bytes
            total += 2 * t.bond_left * t.bond_right * 16;
        }
        total
    }

    // -----------------------------------------------------------------------
    // Canonical Form Normalization
    // -----------------------------------------------------------------------

    /// Left-canonicalize the MPS: sweep left-to-right, performing QR/SVD at
    /// each bond to ensure each tensor is a left-isometry (A†A = I).
    ///
    /// After this, contracting from the left gives identity matrices,
    /// which is needed for efficient expectation value computation and
    /// proper DMRG initialization.
    pub fn left_canonicalize(&mut self) {
        for i in 0..(self.n_qubits - 1) {
            self.canonicalize_bond_left(i);
        }
    }

    /// Right-canonicalize the MPS: sweep right-to-left, ensuring each tensor
    /// is a right-isometry (AA† = I).
    pub fn right_canonicalize(&mut self) {
        for i in (1..self.n_qubits).rev() {
            self.canonicalize_bond_right(i);
        }
    }

    /// Mixed-canonical form: left-canonicalize sites 0..center-1 and
    /// right-canonicalize sites center+1..N-1. The center site holds
    /// all non-trivial information (the "orthogonality center").
    pub fn mixed_canonicalize(&mut self, center: usize) {
        assert!(center < self.n_qubits, "center must be < n_qubits");
        for i in 0..center {
            self.canonicalize_bond_left(i);
        }
        for i in (center + 1..self.n_qubits).rev() {
            self.canonicalize_bond_right(i);
        }
    }

    /// Left-canonicalize site i: reshape A[i] into a tall matrix, SVD,
    /// absorb S*V† into A[i+1].
    fn canonicalize_bond_left(&mut self, i: usize) {
        let bl = self.tensors[i].bond_left;
        let br = self.tensors[i].bond_right;

        // Reshape: (bl, 2, br) → (2*bl, br) matrix
        let rows = 2 * bl;
        let cols = br;
        let mut mat = DenseMatrix::zeros(rows, cols);
        for s in 0..2 {
            for r in 0..bl {
                for c in 0..br {
                    mat.set(s * bl + r, c, self.tensors[i].a[s].get(r, c));
                }
            }
        }

        let svd = svd_sign_stabilized(&mat);
        let k = svd.s.len().min(self.max_bond);

        // New tensor i: reshape U[:, :k] back to (bl, 2, k)
        let mut new_t = MpsTensor::new(bl, k);
        for s in 0..2 {
            for r in 0..bl {
                for c in 0..k {
                    new_t.a[s].set(r, c, svd.u.get(s * bl + r, c));
                }
            }
        }
        self.tensors[i] = new_t;

        // Absorb S*V† into tensor i+1
        // SV†: k × br matrix
        let next_bl = self.tensors[i + 1].bond_left;
        let next_br = self.tensors[i + 1].bond_right;
        assert_eq!(next_bl, br, "bond dimension mismatch");

        let mut sv_mat = DenseMatrix::zeros(k, br);
        for r in 0..k {
            for c in 0..br {
                sv_mat.set(r, c, svd.vh.get(r, c).scale(svd.s[r]));
            }
        }

        // new_A[i+1][s] = SV† * A[i+1][s]
        let mut new_next = MpsTensor::new(k, next_br);
        for s in 0..2 {
            for r in 0..k {
                for c in 0..next_br {
                    let mut val = ComplexF64::ZERO;
                    for m in 0..br {
                        val = val.add(
                            sv_mat
                                .get(r, m)
                                .mul_fixed(self.tensors[i + 1].a[s].get(m, c)),
                        );
                    }
                    new_next.a[s].set(r, c, val);
                }
            }
        }
        self.tensors[i + 1] = new_next;
    }

    /// Right-canonicalize site i: reshape, SVD, absorb U*S into A[i-1].
    fn canonicalize_bond_right(&mut self, i: usize) {
        let bl = self.tensors[i].bond_left;
        let br = self.tensors[i].bond_right;

        // Reshape: (bl, 2, br) → (bl, 2*br) matrix
        let rows = bl;
        let cols = 2 * br;
        let mut mat = DenseMatrix::zeros(rows, cols);
        for s in 0..2 {
            for r in 0..bl {
                for c in 0..br {
                    mat.set(r, s * br + c, self.tensors[i].a[s].get(r, c));
                }
            }
        }

        let svd = svd_sign_stabilized(&mat);
        let k = svd.s.len().min(self.max_bond);

        // New tensor i: reshape V†[:k, :] back to (k, 2, br)
        let mut new_t = MpsTensor::new(k, br);
        for s in 0..2 {
            for r in 0..k {
                for c in 0..br {
                    new_t.a[s].set(r, c, svd.vh.get(r, s * br + c));
                }
            }
        }
        self.tensors[i] = new_t;

        // Absorb U*S into tensor i-1
        let prev_bl = self.tensors[i - 1].bond_left;
        let prev_br = self.tensors[i - 1].bond_right;
        assert_eq!(prev_br, bl, "bond dimension mismatch");

        let mut us_mat = DenseMatrix::zeros(bl, k);
        for r in 0..bl {
            for c in 0..k {
                us_mat.set(r, c, svd.u.get(r, c).scale(svd.s[c]));
            }
        }

        // new_A[i-1][s] = A[i-1][s] * US
        let mut new_prev = MpsTensor::new(prev_bl, k);
        for s in 0..2 {
            for r in 0..prev_bl {
                for c in 0..k {
                    let mut val = ComplexF64::ZERO;
                    for m in 0..bl {
                        val = val.add(
                            self.tensors[i - 1].a[s]
                                .get(r, m)
                                .mul_fixed(us_mat.get(m, c)),
                        );
                    }
                    new_prev.a[s].set(r, c, val);
                }
            }
        }
        self.tensors[i - 1] = new_prev;
    }

    // -----------------------------------------------------------------------
    // SWAP Network for Non-Adjacent Gates
    // -----------------------------------------------------------------------

    /// Apply a two-qubit gate between arbitrary (possibly non-adjacent) qubits
    /// using SWAP decomposition.
    ///
    /// Strategy: SWAP qubits closer together, apply the gate on adjacent sites,
    /// then SWAP back. This is exact but may increase bond dimension.
    pub fn apply_gate_swap_network(&mut self, q1: usize, q2: usize, gate: [[ComplexF64; 4]; 4]) {
        assert!(
            q1 < self.n_qubits && q2 < self.n_qubits && q1 != q2,
            "invalid qubit indices for SWAP network"
        );

        let (lo, hi) = if q1 < q2 { (q1, q2) } else { (q2, q1) };

        if hi - lo == 1 {
            // Already adjacent: apply directly
            self.apply_two_qubit_gate(lo, gate);
            return;
        }

        // SWAP q_hi down to lo+1
        for i in (lo + 1..hi).rev() {
            self.apply_swap_adjacent(i, i + 1);
        }

        // Now the qubits are at positions lo and lo+1
        // But we need to account for whether q1 < q2 or not
        self.apply_two_qubit_gate(lo, gate);

        // SWAP back
        for i in (lo + 1)..hi {
            self.apply_swap_adjacent(i, i + 1);
        }
    }

    /// Apply a SWAP gate between adjacent qubits i and i+1.
    fn apply_swap_adjacent(&mut self, i: usize, j: usize) {
        assert_eq!(j, i + 1, "SWAP requires adjacent qubits");
        // SWAP matrix in computational basis {|00⟩, |01⟩, |10⟩, |11⟩}:
        // [[1,0,0,0], [0,0,1,0], [0,1,0,0], [0,0,0,1]]
        let zero = ComplexF64::ZERO;
        let one = ComplexF64::ONE;
        let swap_mat = [
            [one, zero, zero, zero],
            [zero, zero, one, zero],
            [zero, one, zero, zero],
            [zero, zero, zero, one],
        ];
        self.apply_two_qubit_gate(i, swap_mat);
    }

    /// Apply a 4×4 two-qubit gate on adjacent sites (i, i+1).
    /// Contracts both tensors, applies the gate, then decomposes via SVD.
    ///
    /// Truncation. Keeping the largest `max_bond` singular values of the
    /// two-site matrix is only the optimal (least-weight-discarded) cut when
    /// the rest of the chain is in mixed-canonical form around this bond;
    /// in any other gauge the local singular values are not the Schmidt
    /// coefficients and truncating them can discard most of the state. So:
    ///
    /// - If every singular value past `max_bond` is round-off (below
    ///   `TRUNC_REL_TOL` of the largest), nothing meaningful is dropped and
    ///   the gauge does not matter; the local SVD is used as is.
    /// - Otherwise the chain is first brought into mixed-canonical form with
    ///   centre `i` (lossless, because every bond is already <= `max_bond`),
    ///   the SVD is redone, and the kept singular values are rescaled so the
    ///   state keeps its norm (the convention Qiskit Aer's MPS uses).
    fn apply_two_qubit_gate(&mut self, i: usize, gate: [[ComplexF64; 4]; 4]) {
        self.apply_two_qubit_gate_impl(i, gate, false);
    }

    fn apply_two_qubit_gate_impl(&mut self, i: usize, gate: [[ComplexF64; 4]; 4], canonical: bool) {
        let bl = self.tensors[i].bond_left;
        let br = self.tensors[i + 1].bond_right;
        let bond_mid = self.tensors[i].bond_right;

        // Contract tensors i and i+1 into a (4*bl, br) matrix:
        // Theta[s1*s2][bl_idx][br_idx] = Σ_m A[i][s1][bl_idx,m] * A[i+1][s2][m,br_idx]
        let mut theta = DenseMatrix::zeros(4 * bl, br);
        for s1 in 0..2 {
            for s2 in 0..2 {
                let s = s1 * 2 + s2;
                for r in 0..bl {
                    for c in 0..br {
                        let mut val = ComplexF64::ZERO;
                        for m in 0..bond_mid {
                            val = val.add(
                                self.tensors[i].a[s1]
                                    .get(r, m)
                                    .mul_fixed(self.tensors[i + 1].a[s2].get(m, c)),
                            );
                        }
                        theta.set(s * bl + r, c, val);
                    }
                }
            }
        }

        // Apply gate: new_theta[s'][bl_idx][br_idx] = Σ_s gate[s'][s] * theta[s][bl_idx][br_idx]
        let mut new_theta = DenseMatrix::zeros(4 * bl, br);
        for sp in 0..4 {
            for s in 0..4 {
                if gate[sp][s].re.abs() < 1e-20 && gate[sp][s].im.abs() < 1e-20 {
                    continue;
                }
                for r in 0..bl {
                    for c in 0..br {
                        let old = new_theta.get(sp * bl + r, c);
                        new_theta.set(
                            sp * bl + r,
                            c,
                            old.add(gate[sp][s].mul_fixed(theta.get(s * bl + r, c))),
                        );
                    }
                }
            }
        }

        // SVD to split back into two tensors
        // Reshape: (4*bl, br) → (2*bl, 2*br) for SVD
        let svd_rows = 2 * bl;
        let svd_cols = 2 * br;
        let mut svd_mat = DenseMatrix::zeros(svd_rows, svd_cols);
        for s1 in 0..2 {
            for s2 in 0..2 {
                let s = s1 * 2 + s2;
                for r in 0..bl {
                    for c in 0..br {
                        svd_mat.set(s1 * bl + r, s2 * br + c, new_theta.get(s * bl + r, c));
                    }
                }
            }
        }

        let svd = svd_sign_stabilized(&svd_mat);
        let nonzero = svd.s.iter().filter(|&&s| s > SVD_TOL).count();
        if !canonical && truncation_is_significant(&svd.s, self.max_bond) {
            self.mixed_canonicalize(i);
            return self.apply_two_qubit_gate_impl(i, gate, true);
        }
        let k = nonzero.min(self.max_bond).max(1);
        let sv = truncated_singular_values(&svd.s, k, canonical);

        // New tensor i: U[:, :k] reshaped to (bl, 2, k)
        let mut new_i = MpsTensor::new(bl, k);
        for s1 in 0..2 {
            for r in 0..bl {
                for c in 0..k {
                    new_i.a[s1].set(r, c, svd.u.get(s1 * bl + r, c));
                }
            }
        }

        // New tensor i+1: S*V†[:k, :] reshaped to (k, 2, br)
        let mut new_ip1 = MpsTensor::new(k, br);
        for s2 in 0..2 {
            for r in 0..k {
                for c in 0..br {
                    new_ip1.a[s2].set(r, c, svd.vh.get(r, s2 * br + c).scale(sv[r]));
                }
            }
        }

        self.tensors[i] = new_i;
        self.tensors[i + 1] = new_ip1;
    }
}

/// The first `chi` singular values. On the canonical path, when truncation
/// drops nonzero values, the kept ones are rescaled so their squares sum to
/// the squares of all of them: in mixed-canonical form that is the squared
/// norm of the state, so the truncated state keeps its norm. (Off the
/// canonical path only round-off is dropped and the values are kept as is.)
/// Sums use Kahan accumulation in index order (deterministic).
fn truncated_singular_values(s: &[f64], chi: usize, renormalize: bool) -> Vec<f64> {
    let chi = chi.min(s.len());
    let (kept, dropped) = s.split_at(chi);
    if !renormalize || dropped.iter().all(|&x| x <= SVD_TOL) {
        return kept.to_vec();
    }
    let mut total = KahanAccumulatorF64::new();
    for &x in s {
        total.add(x * x);
    }
    let mut part = KahanAccumulatorF64::new();
    for &x in kept {
        part.add(x * x);
    }
    let factor = (total.finalize() / part.finalize()).sqrt();
    kept.iter().map(|&x| x * factor).collect()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const TOL: f64 = 1e-10;
    const INV_SQRT2: f64 = std::f64::consts::FRAC_1_SQRT_2;

    fn h_matrix() -> [[ComplexF64; 2]; 2] {
        let s = ComplexF64::real(INV_SQRT2);
        let ms = ComplexF64::real(-INV_SQRT2);
        [[s, s], [s, ms]]
    }

    fn x_matrix() -> [[ComplexF64; 2]; 2] {
        [
            [ComplexF64::ZERO, ComplexF64::ONE],
            [ComplexF64::ONE, ComplexF64::ZERO],
        ]
    }

    #[test]
    fn test_mps_initial_state() {
        let mps = Mps::new(3);
        let sv = mps.to_statevector();
        // |000⟩ state
        assert!((sv[0].re - 1.0).abs() < TOL);
        for i in 1..8 {
            assert!(sv[i].norm_sq() < TOL);
        }
    }

    #[test]
    fn test_mps_single_qubit_x() {
        let mut mps = Mps::new(2);
        mps.apply_single_qubit(0, x_matrix());
        let sv = mps.to_statevector();
        // X|00⟩ = |10⟩ → bit pattern: qubit 0 = 1 → index 1
        assert!((sv[1].re - 1.0).abs() < TOL);
        assert!(sv[0].norm_sq() < TOL);
    }

    #[test]
    fn test_mps_hadamard() {
        let mut mps = Mps::new(1);
        mps.apply_single_qubit(0, h_matrix());
        let sv = mps.to_statevector();
        assert!((sv[0].re - INV_SQRT2).abs() < TOL);
        assert!((sv[1].re - INV_SQRT2).abs() < TOL);
    }

    #[test]
    fn test_mps_bell_state() {
        let mut mps = Mps::new(2);
        mps.apply_single_qubit(0, h_matrix());
        mps.apply_cnot_adjacent(0, 1);
        let sv = mps.to_statevector();
        // Bell state: (|00⟩ + |11⟩)/√2
        assert!((sv[0].re - INV_SQRT2).abs() < TOL, "sv[0] = {:?}", sv[0]);
        assert!(sv[1].norm_sq() < TOL, "sv[1] = {:?}", sv[1]);
        assert!(sv[2].norm_sq() < TOL, "sv[2] = {:?}", sv[2]);
        assert!((sv[3].re - INV_SQRT2).abs() < TOL, "sv[3] = {:?}", sv[3]);
    }

    #[test]
    fn test_mps_ghz_3() {
        let mut mps = Mps::new(3);
        mps.apply_single_qubit(0, h_matrix());
        mps.apply_cnot_adjacent(0, 1);
        mps.apply_cnot_adjacent(1, 2);
        let sv = mps.to_statevector();
        // GHZ: (|000⟩ + |111⟩)/√2
        assert!((sv[0].re - INV_SQRT2).abs() < TOL, "sv[0] = {:?}", sv[0]);
        for i in 1..7 {
            assert!(sv[i].norm_sq() < TOL, "sv[{}] = {:?}", i, sv[i]);
        }
        assert!((sv[7].re - INV_SQRT2).abs() < TOL, "sv[7] = {:?}", sv[7]);
    }

    #[test]
    fn test_svd_identity() {
        let id = DenseMatrix::identity(3);
        let svd = svd_sign_stabilized(&id);
        // Singular values should all be 1.0
        for &s in &svd.s {
            assert!((s - 1.0).abs() < TOL, "singular value {} != 1.0", s);
        }
    }

    #[test]
    fn test_svd_sign_stability() {
        // Run SVD twice on same matrix — must get bit-identical results
        let mut m = DenseMatrix::zeros(3, 2);
        m.set(0, 0, ComplexF64::new(1.0, 0.5));
        m.set(0, 1, ComplexF64::new(0.3, -0.2));
        m.set(1, 0, ComplexF64::new(-0.7, 0.1));
        m.set(1, 1, ComplexF64::new(0.9, 0.4));
        m.set(2, 0, ComplexF64::new(0.2, -0.8));
        m.set(2, 1, ComplexF64::new(-0.1, 0.6));

        let svd1 = svd_sign_stabilized(&m);
        let svd2 = svd_sign_stabilized(&m);

        for i in 0..svd1.s.len() {
            assert_eq!(
                svd1.s[i].to_bits(),
                svd2.s[i].to_bits(),
                "SVD singular value {} not bit-identical",
                i
            );
        }
        for r in 0..svd1.u.rows {
            for c in 0..svd1.u.cols {
                assert_eq!(
                    svd1.u.get(r, c).re.to_bits(),
                    svd2.u.get(r, c).re.to_bits(),
                    "U[{},{}].re not bit-identical",
                    r,
                    c
                );
                assert_eq!(
                    svd1.u.get(r, c).im.to_bits(),
                    svd2.u.get(r, c).im.to_bits(),
                    "U[{},{}].im not bit-identical",
                    r,
                    c
                );
            }
        }
    }

    #[test]
    fn test_svd_reconstruction() {
        // A = U * diag(S) * Vh
        let mut m = DenseMatrix::zeros(3, 2);
        m.set(0, 0, ComplexF64::new(1.0, 0.5));
        m.set(0, 1, ComplexF64::new(0.3, -0.2));
        m.set(1, 0, ComplexF64::new(-0.7, 0.1));
        m.set(1, 1, ComplexF64::new(0.9, 0.4));
        m.set(2, 0, ComplexF64::new(0.2, -0.8));
        m.set(2, 1, ComplexF64::new(-0.1, 0.6));

        let svd = svd_sign_stabilized(&m);
        let k = svd.s.len();

        // Reconstruct: A_approx = U * diag(S) * Vh
        for r in 0..m.rows {
            for c in 0..m.cols {
                let mut sum = ComplexF64::ZERO;
                for i in 0..k {
                    sum = sum.add(svd.u.get(r, i).scale(svd.s[i]).mul_fixed(svd.vh.get(i, c)));
                }
                let orig = m.get(r, c);
                let err = sum.add(orig.neg()).norm_sq().sqrt();
                assert!(
                    err < 1e-8,
                    "Reconstruction error at ({},{}): {} (got {:?}, expected {:?})",
                    r,
                    c,
                    err,
                    sum,
                    orig
                );
            }
        }
    }

    /// Helper for wide-matrix tests: reconstruct A from SVD and assert
    /// every entry is within `tol` of the original.
    fn assert_svd_reconstructs(m: &DenseMatrix, tol: f64) {
        let svd = svd_sign_stabilized(m);
        let k = svd.s.len();
        for r in 0..m.rows {
            for c in 0..m.cols {
                let mut sum = ComplexF64::ZERO;
                for i in 0..k {
                    sum = sum.add(svd.u.get(r, i).scale(svd.s[i]).mul_fixed(svd.vh.get(i, c)));
                }
                let orig = m.get(r, c);
                let err = sum.add(orig.neg()).norm_sq().sqrt();
                assert!(
                    err < tol,
                    "Reconstruction error at ({},{}): {} (got {:?}, expected {:?})",
                    r,
                    c,
                    err,
                    sum,
                    orig
                );
            }
        }
    }

    /// Regression test for the wide-matrix bug
    /// (cjc-quantum < 0.1.11 silently dropped dominant singular vectors
    /// when `m < n` — see the docstring on `svd_sign_stabilized`).
    ///
    /// This is the exact matrix shape that broke TT-SVD in
    /// `cjc-cana-compress::tensor_train` at step k=0 of a 3D tensor:
    /// a (2, 4) matrix lifted from real tensor entries 1..=8.
    #[test]
    fn test_svd_wide_2x4_reconstruction() {
        let mut m = DenseMatrix::zeros(2, 4);
        for r in 0..2 {
            for c in 0..4 {
                m.set(r, c, ComplexF64::real((r * 4 + c + 1) as f64));
            }
        }
        assert_svd_reconstructs(&m, 1e-9);
    }

    /// Wide-matrix SVD on a complex-valued input. Confirms the
    /// conjugate-transpose routing handles non-real entries correctly.
    #[test]
    fn test_svd_wide_complex_reconstruction() {
        let mut m = DenseMatrix::zeros(2, 5);
        m.set(0, 0, ComplexF64::new(1.0, 0.5));
        m.set(0, 1, ComplexF64::new(0.3, -0.2));
        m.set(0, 2, ComplexF64::new(-0.6, 0.7));
        m.set(0, 3, ComplexF64::new(0.4, 0.1));
        m.set(0, 4, ComplexF64::new(-0.2, -0.3));
        m.set(1, 0, ComplexF64::new(-0.7, 0.1));
        m.set(1, 1, ComplexF64::new(0.9, 0.4));
        m.set(1, 2, ComplexF64::new(0.2, -0.8));
        m.set(1, 3, ComplexF64::new(-0.1, 0.6));
        m.set(1, 4, ComplexF64::new(0.5, -0.4));
        assert_svd_reconstructs(&m, 1e-8);
    }

    /// Tall counterpart to `test_svd_wide_2x4_reconstruction` — confirms
    /// the pre-existing tall path still reconstructs after the
    /// wide-routing patch.
    #[test]
    fn test_svd_tall_4x2_still_reconstructs() {
        let mut m = DenseMatrix::zeros(4, 2);
        for r in 0..4 {
            for c in 0..2 {
                m.set(r, c, ComplexF64::real((r * 2 + c + 1) as f64));
            }
        }
        assert_svd_reconstructs(&m, 1e-9);
    }

    /// 1×N matrix — degenerate but allowed; the wide-routing path must
    /// not panic on `m == 1`.
    #[test]
    fn test_svd_wide_1xN_does_not_panic() {
        let mut m = DenseMatrix::zeros(1, 4);
        for c in 0..4 {
            m.set(0, c, ComplexF64::real((c + 1) as f64));
        }
        assert_svd_reconstructs(&m, 1e-9);
    }

    /// Wide SVD is deterministic across repeated calls (sanity-check the
    /// routing path inherits the sign-stability discipline).
    #[test]
    fn test_svd_wide_is_deterministic() {
        let mut m = DenseMatrix::zeros(3, 5);
        for r in 0..3 {
            for c in 0..5 {
                let re = ((r + 1) as f64) * ((c + 1) as f64).sqrt();
                let im = ((r as f64) - (c as f64)) * 0.1;
                m.set(r, c, ComplexF64::new(re, im));
            }
        }
        let svd1 = svd_sign_stabilized(&m);
        let svd2 = svd_sign_stabilized(&m);
        assert_eq!(svd1.s.len(), svd2.s.len());
        for i in 0..svd1.s.len() {
            assert_eq!(svd1.s[i].to_bits(), svd2.s[i].to_bits());
        }
        for r in 0..svd1.u.rows {
            for c in 0..svd1.u.cols {
                assert_eq!(svd1.u.get(r, c).re.to_bits(), svd2.u.get(r, c).re.to_bits());
                assert_eq!(svd1.u.get(r, c).im.to_bits(), svd2.u.get(r, c).im.to_bits());
            }
        }
    }

    /// SVD of A and SVD of A^H must produce the same singular values,
    /// and swapped U/V factors. Verifies the conjugate-transpose
    /// identity that the wide-routing path uses.
    #[test]
    fn test_svd_conjugate_transpose_identity() {
        let mut m = DenseMatrix::zeros(3, 2);
        m.set(0, 0, ComplexF64::new(1.0, 0.5));
        m.set(0, 1, ComplexF64::new(0.3, -0.2));
        m.set(1, 0, ComplexF64::new(-0.7, 0.1));
        m.set(1, 1, ComplexF64::new(0.9, 0.4));
        m.set(2, 0, ComplexF64::new(0.2, -0.8));
        m.set(2, 1, ComplexF64::new(-0.1, 0.6));
        let svd_a = svd_sign_stabilized(&m);

        let m_h = conj_transpose_matrix(&m);
        let svd_ah = svd_sign_stabilized(&m_h);

        // Singular values identical.
        assert_eq!(svd_a.s.len(), svd_ah.s.len());
        for i in 0..svd_a.s.len() {
            assert!(
                (svd_a.s[i] - svd_ah.s[i]).abs() < 1e-9,
                "σ[{}] mismatch: {} vs {}",
                i,
                svd_a.s[i],
                svd_ah.s[i]
            );
        }
        // SVD of A^H must reconstruct A^H within tolerance.
        assert_svd_reconstructs(&m_h, 1e-8);
    }

    #[test]
    fn test_mps_memory_scaling() {
        // For a product state, bond dim stays 1 → memory = O(N)
        let mps = Mps::new(50);
        let mem = mps.memory_bytes();
        // 50 qubits * 2 matrices * 1*1 * 16 bytes = 1600 bytes
        assert!(mem < 10_000, "Product state MPS too large: {} bytes", mem);
    }

    #[test]
    fn test_mps_ghz_bond_dimension() {
        // GHZ state should have bond dimension 2
        let mut mps = Mps::new(5);
        mps.apply_single_qubit(0, h_matrix());
        for i in 0..4 {
            mps.apply_cnot_adjacent(i, i + 1);
        }

        // Interior bonds should be 2
        for i in 0..4 {
            assert!(
                self::tensors_bond_right(&mps, i) <= 2,
                "Bond between {} and {} is {}, expected ≤ 2",
                i,
                i + 1,
                self::tensors_bond_right(&mps, i)
            );
        }
    }

    fn tensors_bond_right(mps: &Mps, site: usize) -> usize {
        mps.tensors[site].bond_right
    }
}

/// Accuracy regressions for the SVD and for truncation (found by the
/// `bench/quantum_compare` harness, which saw <Z_i> off by 0.53 against
/// Qiskit Aer on a depth-8 brickwork at chi = 16).
#[cfg(test)]
mod accuracy_tests {
    use super::*;
    use crate::circuit::Circuit;
    use crate::gates::Gate;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        }
    }

    /// Rank-r product of random complex m x r and r x n factors.
    fn low_rank(m: usize, n: usize, r: usize, seed: u64) -> DenseMatrix {
        let mut g = Lcg(seed);
        let a: Vec<ComplexF64> = (0..m * r).map(|_| ComplexF64::new(g.next(), g.next())).collect();
        let b: Vec<ComplexF64> = (0..r * n).map(|_| ComplexF64::new(g.next(), g.next())).collect();
        let mut out = DenseMatrix::zeros(m, n);
        for i in 0..m {
            for j in 0..n {
                let mut acc = ComplexF64::ZERO;
                for k in 0..r {
                    acc = acc.add(a[i * r + k].mul_fixed(b[k * n + j]));
                }
                out.set(i, j, acc);
            }
        }
        out
    }

    #[test]
    fn svd_finds_the_rank_and_an_orthonormal_u() {
        // Square, tall and wide, complex, unequal column norms: the cases the
        // wrong-sign Jacobi rotation got wrong (it only worked for aii == ajj).
        for (m, n, r) in [(8, 8, 2), (16, 16, 4), (32, 32, 8), (32, 16, 4), (16, 32, 4), (6, 5, 5)] {
            let a = low_rank(m, n, r, (m * 1000 + n * 10 + r) as u64);
            let svd = svd_sign_stabilized(&a);
            let nonzero = svd.s.iter().filter(|&&x| x > SVD_TOL).count();
            assert_eq!(nonzero, r, "{m}x{n} rank {r}: singular values {:?}", svd.s);
            for p in 0..r {
                for q in 0..r {
                    let mut dot = ComplexF64::ZERO;
                    for i in 0..m {
                        dot = dot.add(svd.u.get(i, p).conj().mul_fixed(svd.u.get(i, q)));
                    }
                    let want = if p == q { 1.0 } else { 0.0 };
                    assert!((dot.re - want).abs() < 1e-12 && dot.im.abs() < 1e-12, "{m}x{n}: U^H U[{p}][{q}] = {dot:?}");
                }
            }
            // Singular values are descending.
            assert!(svd.s.windows(2).all(|w| w[0] >= w[1]));
        }
    }

    fn ry(theta: f64) -> [[ComplexF64; 2]; 2] {
        let (c, s) = (cjc_repro::dmath::cos(theta / 2.0), cjc_repro::dmath::sin(theta / 2.0));
        [[ComplexF64::real(c), ComplexF64::real(-s)], [ComplexF64::real(s), ComplexF64::real(c)]]
    }

    /// Brickwork of Ry layers and CNOTs on alternating pairs, on the MPS and
    /// on a dense statevector. Returns max_i |<Z_i>_mps - <Z_i>_dense| and the
    /// MPS norm.
    fn brickwork_error(n: usize, depth: usize, chi: usize) -> (f64, f64) {
        let mut g = Lcg(depth as u64 * 7919 + n as u64);
        let mut mps = Mps::with_max_bond(n, chi);
        let mut circ = Circuit::new(n);
        for layer in 0..depth {
            for q in 0..n {
                let th = (g.next() + 0.5) * std::f64::consts::TAU;
                mps.apply_single_qubit(q, ry(th));
                circ.add(Gate::Ry(q, th));
            }
            let mut a = layer % 2;
            while a + 1 < n {
                mps.apply_cnot_adjacent(a, a + 1);
                circ.add(Gate::CNOT(a, a + 1));
                a += 2;
            }
        }
        let p = circ.execute().unwrap().probabilities();
        let mut err: f64 = 0.0;
        for q in 0..n {
            let dense: f64 = p.iter().enumerate().map(|(i, x)| if i >> q & 1 == 0 { *x } else { -*x }).sum();
            err = err.max((dense - crate::qml::mps_single_z_expectation(&mps, q)).abs());
        }
        let norm: f64 = mps.to_statevector().iter().map(|a| a.norm_sq()).sum();
        (err, norm)
    }

    #[test]
    fn mps_is_exact_when_chi_covers_the_schmidt_rank() {
        // Depth d crosses each cut with at most ceil(d/2) CNOTs, so the
        // Schmidt rank is <= 2^ceil(d/2); chi = 16 is exact through depth 8.
        for depth in 1..=8 {
            let (err, norm) = brickwork_error(10, depth, 16);
            assert!(err < 1e-12, "depth {depth}: max |dZ| = {err:e}");
            assert!((norm - 1.0).abs() < 1e-12, "depth {depth}: norm {norm}");
        }
    }

    #[test]
    fn truncation_error_shrinks_with_chi_and_keeps_the_norm() {
        let e: Vec<f64> = [4, 8, 16, 32].iter().map(|&chi| {
            let (err, norm) = brickwork_error(10, 10, chi);
            assert!((norm - 1.0).abs() < 1e-12, "chi {chi}: norm {norm}");
            err
        }).collect();
        assert!(e[0] > e[1] && e[1] > e[2], "{e:?}");
        assert!(e[2] < 1e-6 && e[3] < 1e-12, "{e:?}");
    }

    #[test]
    fn truncated_evolution_is_deterministic() {
        let a = brickwork_error(10, 10, 4);
        let b = brickwork_error(10, 10, 4);
        assert_eq!((a.0.to_bits(), a.1.to_bits()), (b.0.to_bits(), b.1.to_bits()));
    }
}

/// The two-pass transfer kernels (`left_env_conj` / `left_accumulate` and the
/// right-hand pair) against the four-deep O(chi^4) loops they replaced.
///
/// With small integer-valued complex entries every product and partial sum is
/// an exact integer in f64, so the result does not depend on summation order
/// and the kernels must match the reference bit for bit. That checks the index
/// mapping (which side is conjugated, which bond is summed, where the factor
/// goes) exactly. Random float inputs then bound the rounding difference.
#[cfg(test)]
mod transfer_kernel_tests {
    use super::*;

    struct SplitMix64(u64);
    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        /// Integer in [-4, 4], with ~1/4 exact zeros to exercise the skip paths.
        fn small_int(&mut self) -> f64 {
            let v = self.next_u64() % 12;
            if v < 3 { 0.0 } else { (v as i64 - 7).clamp(-4, 4) as f64 }
        }
        fn unit(&mut self) -> f64 {
            (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        }
    }

    fn rand_c(rng: &mut SplitMix64, int: bool) -> ComplexF64 {
        if int {
            ComplexF64::new(rng.small_int(), rng.small_int())
        } else {
            ComplexF64::new(rng.unit(), rng.unit())
        }
    }

    fn rand_matrix(rng: &mut SplitMix64, rows: usize, cols: usize, int: bool) -> DenseMatrix {
        let mut m = DenseMatrix::zeros(rows, cols);
        for v in m.data.iter_mut() {
            *v = rand_c(rng, int);
        }
        m
    }

    fn rand_env(rng: &mut SplitMix64, n: usize, int: bool) -> Vec<Vec<ComplexF64>> {
        (0..n).map(|_| (0..n).map(|_| rand_c(rng, int)).collect()).collect()
    }

    fn f(o: Option<ComplexF64>) -> ComplexF64 {
        o.unwrap_or(ComplexF64::new(1.0, 0.0))
    }

    /// T[a,b] = Σ_{j,j'} o · env[j][j'] · conj(bra[j,a]) · ket[j',b]  (br × br)
    fn naive_left(
        env: &[Vec<ComplexF64>],
        bra: &DenseMatrix,
        ket: &DenseMatrix,
        o: Option<ComplexF64>,
    ) -> Vec<Vec<ComplexF64>> {
        let (bl, br) = (bra.rows, bra.cols);
        let mut t = vec![vec![ComplexF64::ZERO; br]; br];
        for j in 0..bl {
            for jp in 0..bl {
                let eo = env[j][jp].mul_fixed(f(o));
                for a in 0..br {
                    let eoa = eo.mul_fixed(bra.data[j * br + a].conj());
                    for b in 0..br {
                        t[a][b] = t[a][b].add(eoa.mul_fixed(ket.data[jp * br + b]));
                    }
                }
            }
        }
        t
    }

    /// T[j,j'] = Σ_{a,a'} o · env[a][a'] · conj(bra[j,a]) · ket[j',a']  (bl × bl)
    fn naive_right(
        env: &[Vec<ComplexF64>],
        bra: &DenseMatrix,
        ket: &DenseMatrix,
        o: Option<ComplexF64>,
    ) -> Vec<Vec<ComplexF64>> {
        let (bl, br) = (bra.rows, bra.cols);
        let mut t = vec![vec![ComplexF64::ZERO; bl]; bl];
        for a in 0..br {
            for ap in 0..br {
                let eo = env[a][ap].mul_fixed(f(o));
                for j in 0..bl {
                    let eoa = eo.mul_fixed(bra.data[j * br + a].conj());
                    for jp in 0..bl {
                        t[j][jp] = t[j][jp].add(eoa.mul_fixed(ket.data[jp * br + ap]));
                    }
                }
            }
        }
        t
    }

    fn two_pass_left(
        env: &[Vec<ComplexF64>],
        bra: &DenseMatrix,
        ket: &DenseMatrix,
        o: Option<ComplexF64>,
    ) -> Vec<Vec<ComplexF64>> {
        let mut t = vec![vec![ComplexF64::ZERO; bra.cols]; bra.cols];
        let x = left_env_conj(bra, env);
        left_accumulate(&mut t, &x, ket, o);
        t
    }

    fn two_pass_right(
        env: &[Vec<ComplexF64>],
        bra: &DenseMatrix,
        ket: &DenseMatrix,
        o: Option<ComplexF64>,
    ) -> Vec<Vec<ComplexF64>> {
        let mut t = vec![vec![ComplexF64::ZERO; bra.rows]; bra.rows];
        let w = right_env_conj(bra, env);
        right_accumulate(&mut t, &w, ket, o);
        t
    }

    fn bits(t: &[Vec<ComplexF64>]) -> Vec<(u64, u64)> {
        t.iter().flatten().map(|c| (c.re.to_bits(), c.im.to_bits())).collect()
    }

    const SHAPES: [(usize, usize); 6] = [(1, 2), (2, 1), (2, 4), (4, 4), (3, 5), (8, 8)];

    fn factors() -> [Option<ComplexF64>; 5] {
        [
            None,
            Some(ComplexF64::new(-1.0, 0.0)),
            Some(ComplexF64::new(0.0, -1.0)),
            Some(ComplexF64::new(0.0, 1.0)),
            Some(ComplexF64::new(2.0, -1.0)),
        ]
    }

    #[test]
    fn integer_inputs_match_naive_loops_bit_for_bit() {
        let mut rng = SplitMix64(0x5EED_7AA5);
        for &(bl, br) in &SHAPES {
            for o in factors() {
                for _ in 0..4 {
                    // bra != ket covers the X/Y off-diagonal transfers.
                    let bra = rand_matrix(&mut rng, bl, br, true);
                    let ket = rand_matrix(&mut rng, bl, br, true);
                    let env_l = rand_env(&mut rng, bl, true);
                    let env_r = rand_env(&mut rng, br, true);
                    assert_eq!(
                        bits(&two_pass_left(&env_l, &bra, &ket, o)),
                        bits(&naive_left(&env_l, &bra, &ket, o)),
                        "left transfer, bl={bl} br={br} o={o:?}"
                    );
                    assert_eq!(
                        bits(&two_pass_right(&env_r, &bra, &ket, o)),
                        bits(&naive_right(&env_r, &bra, &ket, o)),
                        "right transfer, bl={bl} br={br} o={o:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn float_inputs_agree_with_naive_loops_to_rounding() {
        let mut rng = SplitMix64(0xF10A7);
        let mut worst: f64 = 0.0;
        for &(bl, br) in &[(4usize, 4usize), (8, 8), (16, 16), (5, 11)] {
            for o in factors() {
                let bra = rand_matrix(&mut rng, bl, br, false);
                let ket = rand_matrix(&mut rng, bl, br, false);
                let env_l = rand_env(&mut rng, bl, false);
                let env_r = rand_env(&mut rng, br, false);
                for (got, want, terms) in [
                    (two_pass_left(&env_l, &bra, &ket, o), naive_left(&env_l, &bra, &ket, o), bl * bl),
                    (two_pass_right(&env_r, &bra, &ket, o), naive_right(&env_r, &bra, &ket, o), br * br),
                ] {
                    for (g, w) in got.iter().flatten().zip(want.iter().flatten()) {
                        // |terms| <= 4·|o| each (unit entries), so bound the
                        // absolute error by terms · |o|·4 · a few ulps.
                        let scale = terms as f64 * 4.0 * (f(o).re.abs() + f(o).im.abs()) * 4.0;
                        let d = (g.re - w.re).abs().max((g.im - w.im).abs()) / scale;
                        worst = worst.max(d);
                    }
                }
            }
        }
        // Relative to the worst-case term magnitude; a few ulps of headroom
        // per term (measured worst well below this).
        assert!(worst < 1e-14, "worst scaled difference {worst:e}");
    }

    #[test]
    fn kernels_are_run_to_run_bit_identical() {
        let mut rng = SplitMix64(42);
        let bra = rand_matrix(&mut rng, 16, 16, false);
        let ket = rand_matrix(&mut rng, 16, 16, false);
        let env = rand_env(&mut rng, 16, false);
        let o = Some(ComplexF64::new(0.3, -0.7));
        assert_eq!(
            bits(&two_pass_left(&env, &bra, &ket, o)),
            bits(&two_pass_left(&env, &bra, &ket, o))
        );
        assert_eq!(
            bits(&two_pass_right(&env, &bra, &ket, o)),
            bits(&two_pass_right(&env, &bra, &ket, o))
        );
    }
}
