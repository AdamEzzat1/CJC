//! Determinism property checks for CJC (DAPP Phase 1 step 6,
//! `docs/program/PHASE1-STEP6-DESIGN.md`).
//!
//! A [`Case`] is one input to one parallel kernel. [`run_under`] runs it under
//! one [`Schedule`] (a thermal policy, or a forced worker assignment) and
//! returns an FNV-1a hash of the output bits. The contract is that the hash
//! never depends on the schedule. [`check_case`] compares a case under several
//! schedules against the serial reference.
//!
//! Used twice, so the two cannot drift apart:
//! - `tests/prop_tests/determinism_props.rs` drives it with proptest (shrinking);
//! - the `cjc-detcheck` binary drives it with SplitMix64 and prints JSON in
//!   Scholium's `CheckResult` shape, so Scholium can call it as a subprocess.

use cjc_quantum::kernels;
use cjc_repro::philox::Key;
use cjc_runtime::accumulator::{binned_sum_f64, BinnedAccumulatorF64};
use cjc_runtime::complex::ComplexF64;
use cjc_runtime::fixed_tree::fixed_tree_reduce;
use cjc_runtime::runtime_policy::{self as rp, ThermalMode};
use cjc_runtime::schedule::{for_each_unit, force_schedule, reduce_units, ForcedSchedule, Partition};
use cjc_runtime::tensor::Tensor;

// ── Kernels and cases ────────────────────────────────────────────────────────

/// A parallel code path whose bits must not depend on the schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kernel {
    /// `Tensor::matmul` above 2^24 multiply-adds: fixed row bands over threads.
    MatmulBanded,
    /// `Tensor::matmul` below the threshold (serial; repeat and policy only).
    MatmulSerial,
    /// `Tensor::bmm` with one unit per batch matrix.
    Bmm,
    /// Element-wise SIMD add above its 100 000-element parallel threshold.
    SimdAdd,
    /// `reduce_units` summing a wide-exponent vector unit by unit with `+`.
    ReduceFloat,
    /// `reduce_units` with a non-associative string combine: the tree's shape.
    ReduceShape,
    /// `reduce_units` merging binned accumulators (step 1's exact sum).
    ReduceBinned,
    /// Philox uniform fill, split into units across workers (step 5).
    PhiloxUniform,
    /// Philox normal fill, split into units across workers (step 5).
    PhiloxNormal,
    /// Quantum single-qubit and CNOT kernels (own threads; policy only).
    Quantum,
    /// `.cjcl`: matmul then a reduction, in `cjc-eval`, MIR and `--mir-opt`.
    CjclMatmul,
    /// `.cjcl`: keyed draws plus a SIMD add, in all three executors.
    CjclSimd,
    /// `.cjcl`: a short iterative update loop, in all three executors.
    CjclLoop,
}

impl Kernel {
    pub const ALL: [Kernel; 13] = [
        Kernel::MatmulBanded,
        Kernel::MatmulSerial,
        Kernel::Bmm,
        Kernel::SimdAdd,
        Kernel::ReduceFloat,
        Kernel::ReduceShape,
        Kernel::ReduceBinned,
        Kernel::PhiloxUniform,
        Kernel::PhiloxNormal,
        Kernel::Quantum,
        Kernel::CjclMatmul,
        Kernel::CjclSimd,
        Kernel::CjclLoop,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Kernel::MatmulBanded => "matmul_banded",
            Kernel::MatmulSerial => "matmul_serial",
            Kernel::Bmm => "bmm",
            Kernel::SimdAdd => "simd_add",
            Kernel::ReduceFloat => "reduce_float",
            Kernel::ReduceShape => "reduce_shape",
            Kernel::ReduceBinned => "reduce_binned",
            Kernel::PhiloxUniform => "philox_uniform",
            Kernel::PhiloxNormal => "philox_normal",
            Kernel::Quantum => "quantum",
            Kernel::CjclMatmul => "cjcl_matmul",
            Kernel::CjclSimd => "cjcl_simd",
            Kernel::CjclLoop => "cjcl_loop",
        }
    }

    pub fn from_name(s: &str) -> Option<Kernel> {
        Kernel::ALL.into_iter().find(|k| k.name() == s)
    }
}

/// One input: a kernel, a data seed and three size knobs. Any `u64` knob is
/// valid; [`Case::dims`] maps it into the kernel's range, so proptest can
/// shrink knobs freely and still get a legal case.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Case {
    pub kernel: Kernel,
    pub seed: u64,
    pub knobs: [u64; 3],
}

fn pick(knob: u64, lo: usize, hi: usize) -> usize {
    lo + (knob % (hi - lo + 1) as u64) as usize
}

impl Case {
    /// The sizes this case runs at, inside the kernel's range.
    pub fn dims(&self) -> [usize; 3] {
        let [a, b, c] = self.knobs;
        match self.kernel {
            Kernel::MatmulBanded => {
                // m > 32 rows and m·n·k ≥ 2^24, with a ragged last band.
                let m = pick(a, 33, 130);
                let n = pick(b, 48, 128);
                let k = (1usize << 24).div_ceil(m * n) + pick(c, 0, 63);
                [m, n, k]
            }
            Kernel::MatmulSerial => [pick(a, 1, 96), pick(b, 1, 96), pick(c, 1, 160)],
            // batch, m (m·k ≥ 4096 with k ≥ 64), n
            Kernel::Bmm => [pick(a, 2, 6), pick(b, 64, 96), pick(c, 1, 48)],
            Kernel::SimdAdd => [pick(a, 100_001, 180_000), 0, 0],
            Kernel::ReduceFloat | Kernel::ReduceBinned => [pick(a, 1, 120_000), pick(b, 1, 8192), 0],
            Kernel::ReduceShape => [pick(a, 1, 300), pick(b, 1, 16), 0],
            Kernel::PhiloxUniform | Kernel::PhiloxNormal => [pick(a, 1, 40_000), pick(b, 1, 4096), 0],
            // qubits, two gate seeds
            Kernel::Quantum => [pick(a, 10, 18), b as usize, c as usize],
            Kernel::CjclMatmul | Kernel::CjclSimd | Kernel::CjclLoop => [0, 0, 0],
        }
    }
}

// ── Data ─────────────────────────────────────────────────────────────────────

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Values in ±[1, 2) · 2^e with e ∈ [-30, 30]: any change in the order of
/// additions shows up in the bits.
fn wide(seed: u64, n: usize) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            let r = splitmix(&mut s);
            let mant = 1.0 + (r >> 11) as f64 / (1u64 << 53) as f64;
            let e = (r % 61) as i64 - 30;
            let scale = f64::from_bits(((e + 1023) as u64) << 52);
            if r & (1 << 10) == 0 { mant * scale } else { -mant * scale }
        })
        .collect()
}

/// FNV-1a over raw bytes.
pub fn fnv(bytes: impl IntoIterator<Item = u8>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in bytes {
        h = (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn fnv_f64(xs: &[f64]) -> u64 {
    fnv(xs.iter().flat_map(|x| x.to_bits().to_le_bytes()))
}

// ── Running a case ───────────────────────────────────────────────────────────

/// Bits of the case's output, or an error (a kernel failed, or the three
/// executors disagreed on a `.cjcl` program).
pub fn run_case(case: &Case) -> Result<u64, String> {
    let [d0, d1, d2] = case.dims();
    let s = case.seed;
    match case.kernel {
        Kernel::MatmulBanded | Kernel::MatmulSerial => {
            let (m, n, k) = (d0, d1, d2);
            let a = Tensor::from_vec(wide(s, m * k), &[m, k]).map_err(|e| e.to_string())?;
            let b = Tensor::from_vec(wide(s ^ 1, k * n), &[k, n]).map_err(|e| e.to_string())?;
            Ok(fnv_f64(&a.matmul(&b).map_err(|e| e.to_string())?.to_vec()))
        }
        Kernel::Bmm => {
            // m ≥ 64 and k ≥ 64, so m·k ≥ 4096: the per-batch parallel path.
            let (batch, m, n) = (d0, d1, d2);
            let k = 64 + (s % 33) as usize;
            let a = Tensor::from_vec(wide(s, batch * m * k), &[batch, m, k]).map_err(|e| e.to_string())?;
            let b = Tensor::from_vec(wide(s ^ 1, batch * k * n), &[batch, k, n]).map_err(|e| e.to_string())?;
            Ok(fnv_f64(&a.bmm(&b).map_err(|e| e.to_string())?.to_vec()))
        }
        Kernel::SimdAdd => {
            let x = Tensor::from_vec(wide(s, d0), &[d0]).map_err(|e| e.to_string())?;
            let y = Tensor::from_vec(wide(s ^ 1, d0), &[d0]).map_err(|e| e.to_string())?;
            Ok(fnv_f64(&x.add(&y).map_err(|e| e.to_string())?.to_vec()))
        }
        Kernel::ReduceFloat => {
            let xs = wide(s, d0);
            let p = Partition::new(d0, d1);
            let unit_sum = |u: usize| xs[p.range(u)].iter().fold(0.0, |acc, x| acc + x);
            let got = reduce_units(&p, unit_sum, |a: &f64, b: &f64| a + b).ok_or("no units")?;
            Ok(got.to_bits())
        }
        Kernel::ReduceShape => {
            let p = Partition::new(d0, d1);
            let got = reduce_units(&p, |u| u.to_string(), |l: &String, r: &String| format!("({l} {r})"))
                .ok_or("no units")?;
            // The shape itself must be the serial fixed tree's.
            if got != reduce_shape_reference(d0, d1) {
                return Err(format!("tree shape {got} is not the fixed tree"));
            }
            Ok(fnv(got.into_bytes()))
        }
        Kernel::ReduceBinned => {
            let xs = wide(s, d0);
            let p = Partition::new(d0, d1);
            let unit_acc = |u: usize| {
                let mut acc = BinnedAccumulatorF64::new();
                acc.add_slice(&xs[p.range(u)]);
                acc
            };
            let merged = reduce_units(&p, unit_acc, |a, b| {
                let mut m = a.clone();
                m.merge(b);
                m
            })
            .ok_or("no units")?;
            let got = merged.finalize();
            // Exact, so it must also equal the serial binned sum.
            let serial = binned_sum_f64(&xs);
            if got.to_bits() != serial.to_bits() {
                return Err(format!("merged binned sum {got:e} != serial {serial:e}"));
            }
            Ok(got.to_bits())
        }
        Kernel::PhiloxUniform | Kernel::PhiloxNormal => {
            let key = Key::from_seed(s);
            let p = Partition::new(d0, d1);
            let mut out = vec![0.0; d0];
            let normal = case.kernel == Kernel::PhiloxNormal;
            for_each_unit(&p, &mut out, |u, slice| {
                let start = p.range(u).start as u64;
                if normal {
                    key.fill_normal_f64(start, slice);
                } else {
                    key.fill_uniform_f64(start, slice);
                }
            });
            // Filled in parallel pieces, it must equal the one-call stream.
            let whole = if normal { key.normal_f64(d0) } else { key.uniform_f64(d0) };
            if fnv_f64(&out) != fnv_f64(&whole) {
                return Err("unit-wise Philox fill differs from the whole-stream fill".into());
            }
            Ok(fnv_f64(&out))
        }
        Kernel::Quantum => {
            let qubits = d0;
            let n = 1usize << qubits;
            let re = wide(s, n);
            let im = wide(s ^ 1, n);
            // Normalising is not needed: the kernels are linear maps.
            let mut amps: Vec<ComplexF64> = re.iter().zip(&im).map(|(&r, &i)| ComplexF64::new(r, i)).collect();
            let h = std::f64::consts::FRAC_1_SQRT_2;
            let u = [
                [ComplexF64::new(h, 0.0), ComplexF64::new(h, 0.0)],
                [ComplexF64::new(h, 0.0), ComplexF64::new(-h, 0.0)],
            ];
            let mut g = d1 as u64 ^ ((d2 as u64) << 32);
            for _ in 0..3 {
                kernels::apply_single_qubit(&mut amps, (splitmix(&mut g) % qubits as u64) as usize, u);
            }
            let ctrl = (splitmix(&mut g) % qubits as u64) as usize;
            let tgt = (ctrl + 1 + (splitmix(&mut g) % (qubits as u64 - 1)) as usize) % qubits;
            kernels::apply_cnot(&mut amps, ctrl, tgt);
            let mut bits: Vec<f64> = amps.iter().flat_map(|c| [c.re, c.im]).collect();
            bits.extend(kernels::probabilities(&amps));
            Ok(fnv_f64(&bits))
        }
        Kernel::CjclMatmul | Kernel::CjclSimd | Kernel::CjclLoop => run_cjcl(&cjcl_source(case.kernel, s)),
    }
}

/// The `.cjcl` program for a case. Sizes sit above the parallel thresholds;
/// keys come from the case seed (63-bit so it is a valid `Int` literal).
pub fn cjcl_source(kernel: Kernel, seed: u64) -> String {
    let seed = seed >> 1;
    match kernel {
        Kernel::CjclMatmul => format!(
            "fn main() -> Any {{\n\
             let k = rng_split(rng_key({seed}), 2);\n\
             let a = rng_normal(k[0], [300, 220]);\n\
             let b = rng_normal(k[1], [220, 260]);\n\
             let c = matmul(a, b);\n\
             [c.sum(), tensor_list_hash([c])]\n\
             }}\n"
        ),
        Kernel::CjclSimd => format!(
            "fn main() -> Any {{\n\
             let k = rng_split(rng_key({seed}), 2);\n\
             let x = rng_uniform(k[0], [150001]);\n\
             let y = rng_normal(k[1], [150001]);\n\
             let z = x + y;\n\
             [z.sum(), tensor_list_hash([z])]\n\
             }}\n"
        ),
        Kernel::CjclLoop => format!(
            "fn main() -> Any {{\n\
             let k = rng_split(rng_key({seed}), 2);\n\
             let a = rng_normal(k[0], [256, 256]);\n\
             let mut w = rng_uniform(k[1], [256, 256]);\n\
             let mut i = 0;\n\
             while i < 3 {{\n\
                 w = w + matmul(a, w) * 0.001;\n\
                 i = i + 1;\n\
             }}\n\
             [w.sum(), tensor_list_hash([w])]\n\
             }}\n"
        ),
        _ => unreachable!("not a .cjcl kernel"),
    }
}

/// Run a program in `cjc-eval`, the MIR executor and `--mir-opt`. All three
/// must return the same value; the hash is of that value. Programs return
/// their result instead of printing it: both executors echo `print` to stdout,
/// which is the binary's JSON channel.
pub fn run_cjcl(src: &str) -> Result<u64, String> {
    let (program, diags) = cjc_parser::parse_source(src);
    if diags.has_errors() {
        return Err(format!("parse errors in {src:?}"));
    }
    // The executor seed is irrelevant: programs draw only from keys.
    let eval = cjc_eval::Interpreter::new(42).exec(&program).map_err(|e| format!("eval: {e:?}"))?;
    let mir = cjc_mir_exec::run_program_with_executor(&program, 42)
        .map(|(v, _)| v)
        .map_err(|e| format!("mir: {e:?}"))?;
    let opt = cjc_mir_exec::run_program_optimized_with_executor(&program, 42)
        .map(|(v, _)| v)
        .map_err(|e| format!("mir-opt: {e:?}"))?;
    let (eval, mir, opt) = (format!("{eval}"), format!("{mir}"), format!("{opt}"));
    if !eval.starts_with('[') {
        return Err(format!("program returned {eval:?}, not its result array"));
    }
    if eval != mir || eval != opt {
        return Err(format!("executors disagree: eval {eval}, mir {mir}, mir-opt {opt}"));
    }
    Ok(fnv(eval.into_bytes()))
}

// ── Schedules ────────────────────────────────────────────────────────────────

/// How a run is scheduled. None of it may change a bit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Schedule {
    /// The thermal policy: mode, thread cap (0 = auto), adaptive throttle and
    /// an injected burst/sustain pattern (`None` = the wall clock).
    Policy { mode: ThermalMode, threads: usize, adaptive: bool, throttle: Option<Vec<bool>> },
    /// Workers, order and delays chosen by the test, not rayon.
    Forced(ForcedSchedule),
}

impl Schedule {
    /// The reference: one thread, no throttling, no hook.
    pub fn reference() -> Schedule {
        Schedule::Policy { mode: ThermalMode::MaxPerf, threads: 1, adaptive: false, throttle: None }
    }

    pub fn describe(&self) -> String {
        match self {
            Schedule::Policy { mode, threads, adaptive, throttle } => {
                format!("policy mode={mode:?} threads={threads} adaptive={adaptive} throttle={throttle:?}")
            }
            Schedule::Forced(f) => {
                format!("forced workers={} seed={:#x} max_delay_us={}", f.workers, f.seed, f.max_delay_us)
            }
        }
    }
}

/// Restores the default policy and clears both hooks, even on panic.
struct PolicyGuard;

impl Drop for PolicyGuard {
    fn drop(&mut self) {
        force_schedule(None);
        rp::force_throttle_pattern(None);
        rp::reset();
    }
}

/// Run `case` under `schedule` on this thread.
pub fn run_under(case: &Case, schedule: &Schedule) -> Result<u64, String> {
    with_schedule(schedule, || run_case(case))
}

/// Run `f` under `schedule` on this thread, then restore the default policy.
pub fn with_schedule<T>(schedule: &Schedule, f: impl FnOnce() -> T) -> T {
    let _guard = PolicyGuard;
    rp::reset();
    match schedule {
        Schedule::Policy { mode, threads, adaptive, throttle } => {
            rp::set_thermal_mode(*mode);
            rp::set_threads(*threads);
            rp::set_adaptive(*adaptive);
            rp::force_throttle_pattern(throttle.clone());
        }
        Schedule::Forced(forced) => {
            rp::set_threads(1);
            force_schedule(Some(*forced));
        }
    }
    f()
}

/// A case whose bits moved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mismatch {
    pub case: Case,
    pub schedule: String,
    pub want: Result<u64, String>,
    pub got: Result<u64, String>,
}

/// Run `case` under the reference, then under every schedule; the first one
/// whose result differs is returned. A reference error is itself a mismatch.
pub fn check_case(case: &Case, schedules: &[Schedule]) -> Result<u64, Mismatch> {
    let want = run_under(case, &Schedule::reference());
    if want.is_err() {
        return Err(Mismatch { case: *case, schedule: "reference".into(), want: want.clone(), got: want });
    }
    for sch in schedules {
        let got = run_under(case, sch);
        if got != want {
            return Err(Mismatch { case: *case, schedule: sch.describe(), want, got });
        }
    }
    Ok(want.expect("checked above"))
}

/// The four properties of the program text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Property {
    ThreadCount,
    Throttle,
    WorkerAssignment,
    RepeatedRuns,
}

impl Property {
    pub const ALL: [Property; 4] =
        [Property::ThreadCount, Property::Throttle, Property::WorkerAssignment, Property::RepeatedRuns];

    pub fn name(self) -> &'static str {
        match self {
            Property::ThreadCount => "determinism.thread_count",
            Property::Throttle => "determinism.throttle",
            Property::WorkerAssignment => "determinism.worker_assignment",
            Property::RepeatedRuns => "determinism.repeated_runs",
        }
    }

    /// Schedules for this property drawn from `seed` (used by the binary;
    /// proptest builds its own with shrinking strategies).
    pub fn schedules(self, seed: u64) -> Vec<Schedule> {
        let mut s = seed;
        let mut r = move || splitmix(&mut s);
        let mode = |x: u64| [ThermalMode::Cool, ThermalMode::Balanced, ThermalMode::MaxPerf][(x % 3) as usize];
        let forced = |r: &mut dyn FnMut() -> u64| {
            Schedule::Forced(ForcedSchedule {
                workers: 1 + (r() % 16) as usize,
                seed: r(),
                max_delay_us: (r() % 51) as u32,
            })
        };
        match self {
            Property::ThreadCount => (0..3)
                .map(|_| Schedule::Policy { mode: ThermalMode::MaxPerf, threads: 1 + (r() % 16) as usize, adaptive: false, throttle: None })
                .collect(),
            Property::Throttle => (0..3)
                .map(|_| {
                    let len = 1 + (r() % 8) as usize;
                    let x = r();
                    Schedule::Policy {
                        mode: mode(r()),
                        threads: (r() % 17) as usize,
                        adaptive: r() & 1 == 1,
                        throttle: Some((0..len).map(|i| x >> i & 1 == 1).collect()),
                    }
                })
                .collect(),
            Property::WorkerAssignment => (0..3).map(|_| forced(&mut r)).collect(),
            Property::RepeatedRuns => {
                // The same schedule three times, then three fresh ones.
                let one = forced(&mut r);
                vec![one.clone(), one.clone(), one, Schedule::reference(), forced(&mut r)]
            }
        }
    }
}

/// The serial fixed tree's shape for [`Kernel::ReduceShape`]: every schedule
/// must reproduce the tree itself, not just a value.
pub fn reduce_shape_reference(len: usize, unit: usize) -> String {
    let p = Partition::new(len, unit);
    let leaves: Vec<String> = (0..p.units()).map(|u| u.to_string()).collect();
    fixed_tree_reduce(&leaves, &|l: &String, r: &String| format!("({l} {r})")).unwrap_or_default()
}

/// Seed for case `i` of `kernel` under a run seed (stable across releases).
pub fn case_seed(run_seed: u64, kernel: Kernel, i: u64) -> u64 {
    let mut s = run_seed ^ (kernel as u64).wrapping_mul(0xA24B_AED4_963E_E407) ^ i.wrapping_mul(0x9FB2_1C65_1E98_DF25);
    splitmix(&mut s)
}

/// A case for `kernel` from one seed (the binary's generator).
pub fn case_from_seed(kernel: Kernel, seed: u64) -> Case {
    let mut s = seed;
    let data = splitmix(&mut s);
    Case { kernel, seed: data, knobs: [splitmix(&mut s), splitmix(&mut s), splitmix(&mut s)] }
}
