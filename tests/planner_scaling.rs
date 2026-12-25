//! The planner behind `--mir-opt` does work in proportion to the program, and the direct
//! computation of the last pressures gives what the full trajectory gives.

use std::cell::Cell;
use std::collections::BTreeMap;

use cjc_cana::cost_model::{CostEstimate, CostModel, CostQuery};
use cjc_cana::features::CanaFeatures;
use cjc_cana::legality::PerPassLegalityGate;
use cjc_cana::pass_ranker::{PassRanker, RankingReport};
use cjc_cana::pressure::{PredictOnce, PressurePredictor};
use cjc_cana::thermal_cost_model::{rank_thermal_aware, ThermalAwareCostModel};
use cjc_mir::MirProgram;
use cjc_nss::{
    adapt_mir_trace_to_cluster_trajectory, final_pressures, MirAdapterConfig, MirTraceEvent,
    PressureKind,
};

fn program(functions: usize) -> MirProgram {
    let mut src: String = (0..functions)
        .map(|i| format!("fn f{i}(n: i64) -> i64 {{ let mut s = 0; for k in 0..n {{ s = s + k * {i}; }} s }}\n"))
        .collect();
    src += "print(1);";
    let (program, diags) = cjc_parser::parse_source(&src);
    assert!(!diags.has_errors());
    cjc_mir_exec::lower_to_mir(&program)
}

/// Every function whose name ends in 1 is hot. Counts the predictions.
#[derive(Debug, Default)]
struct Counting(Cell<usize>);

impl PressurePredictor for &Counting {
    fn predict_thermal(&self, program: &MirProgram, _: &CanaFeatures) -> BTreeMap<String, f64> {
        self.0.set(self.0.get() + 1);
        program.functions.iter().map(|f| (f.name.clone(), if f.name.ends_with('1') { 0.9 } else { 0.1 })).collect()
    }
    fn predict_memory_peak(&self, _: &MirProgram, _: &CanaFeatures) -> BTreeMap<String, f64> {
        unreachable!()
    }
    fn predict_cpu_saturation(&self, _: &MirProgram, _: &CanaFeatures) -> BTreeMap<String, f64> {
        unreachable!()
    }
    fn identify_structural_hot_kernels(&self, _: &MirProgram, _: &CanaFeatures) -> Vec<String> {
        unreachable!()
    }
    fn name(&self) -> &'static str {
        "counting"
    }
    fn version(&self) -> u32 {
        1
    }
}

/// Every pass is worth a little less than twice the threshold, so the heat penalty drops it.
struct Flat;

impl CostModel for Flat {
    fn query(&self, _: &MirProgram, _: &CanaFeatures, _: &CostQuery) -> CostEstimate {
        CostEstimate::Estimated { value: 0.009, confidence: 1.0 }
    }
    fn name(&self) -> &'static str {
        "flat"
    }
}

fn rank(p: impl PressurePredictor, mir: &MirProgram, features: &CanaFeatures) -> RankingReport {
    let model = ThermalAwareCostModel::new(Flat, p);
    PassRanker::new(model, PerPassLegalityGate::new()).rank(mir, features)
}

#[test]
fn one_prediction_per_program_and_the_same_ranking() {
    let mir = program(30);
    let features = cjc_cana::analyze_program(&mir).features;

    let each = Counting::default();
    let want = rank(&each, &mir, &features);
    assert!(each.0.get() >= 30, "without the wrapper it is one per function: {}", each.0.get());

    let once = Counting::default();
    let got = rank_thermal_aware(Flat, &once, &mir, &features);
    assert_eq!(once.0.get(), 1);
    assert_eq!(format!("{got:?}"), format!("{want:?}"));

    // The predictions matter here, so equal rankings say something.
    let cold = rank(cjc_cana::pressure::NullPressurePredictor, &mir, &features);
    assert_eq!(cold.sequence.per_function["f1"].len(), want.sequence.per_function["f1"].len() + 1);
    assert_eq!(cold.sequence.per_function["f2"], want.sequence.per_function["f2"]);
}

#[test]
fn another_program_gets_its_own_prediction() {
    let (a, b) = (program(3), program(12));
    let (fa, fb) = (cjc_cana::analyze_program(&a).features, cjc_cana::analyze_program(&b).features);
    let inner = Counting::default();
    let once = PredictOnce::new(&inner, &a, &fa);
    assert_eq!(once.thermal_for(&a, &fa, "f11"), 0.0);
    assert_eq!(once.thermal_for(&b, &fb, "f11"), 0.9);
    assert_eq!(once.predict_thermal(&b, &fb), (&inner).predict_thermal(&b, &fb));
    assert_eq!(once.predict_thermal(&a, &fa), (&inner).predict_thermal(&a, &fa));
}

/// The default path of `cjcl run --mir-opt`. When it built the whole trajectory, 80 functions took
/// 4.5 s, and each doubling 15 times as long or more, so this would not finish.
#[test]
fn a_thousand_functions_can_be_planned() {
    let src: String = (0..1000).map(|i| format!("fn f{i}(n: i64) -> i64 {{ n * {i} + 1 }}\n")).collect();
    let (program, _) = cjc_parser::parse_source(&(src + "print(f999(2));"));
    let (_, exec) = cjc_mir_exec::run_program_optimized_thermal_aware_with_executor(&program, 42).unwrap();
    assert_eq!(exec.output, ["1999"]);
}

/// SplitMix64
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) % n
    }
}

#[test]
fn final_pressures_are_those_of_the_last_state() {
    let (mut fine, mut errors) = (0, 0);
    for seed in 0..600 {
        let mut r = Rng(seed);
        let cfg = MirAdapterConfig {
            events_per_tick: [1, 3, 16, 0][if r.below(20) == 0 { 3 } else { r.below(3) as usize }],
            n_blocks: 1 + r.below(6) as u32,
            initial_tick: r.below(3),
            ..Default::default()
        };
        let mut tick = r.below(40);
        let events: Vec<MirTraceEvent> = (0..r.below(60))
            .map(|_| {
                // Rarely a gap of a whole tick, a block that does not exist, or a NaN.
                tick += if r.below(150) == 0 { 40 } else { r.below(2) };
                let block = if r.below(400) == 0 { 99 } else { r.below(cfg.n_blocks as u64) as u32 };
                let mut unit = || r.below(1000) as f64 / 700.0;
                let mut e = MirTraceEvent { register_pressure: unit(), thermal_intensity: unit(), ..MirTraceEvent::minimal(tick, block) };
                if r.below(400) == 0 {
                    e.thermal_intensity = f64::NAN;
                }
                e.heap_bytes_in_use = r.below(1 << 32);
                e.call_depth = r.below(50) as u32;
                (e.branch_taken, e.io_event, e.gc_event) = (r.below(2) == 0, r.below(3) == 0, r.below(5) == 0);
                e.alloc_bytes_in_window = r.below(1 << 20);
                e
            })
            .collect();

        match (adapt_mir_trace_to_cluster_trajectory(&events, &cfg), final_pressures(&events, &cfg)) {
            (Ok(full), Ok(mut last)) => {
                fine += 1;
                let Some(state) = full.trajectory.last_state() else {
                    assert!(events.is_empty() && last.is_empty());
                    continue;
                };
                for (id, node) in &state.nodes {
                    let Some(got) = last.remove(id) else {
                        assert!(PressureKind::all().into_iter().all(|k| node.pressures.get(k).unwrap().magnitude == 0.0));
                        continue;
                    };
                    for k in PressureKind::all() {
                        let (a, b) = (node.pressures.get(k).unwrap(), got.get(k).unwrap());
                        assert_eq!(a.magnitude.to_bits(), b.magnitude.to_bits(), "seed {seed} {id:?} {k:?}");
                    }
                    assert_eq!(&node.pressures, &got, "seed {seed}");
                }
                assert!(last.is_empty(), "seed {seed}: blocks that the trajectory does not have");
            }
            (Err(a), Err(b)) => {
                errors += 1;
                assert_eq!(format!("{a:?}"), format!("{b:?}"), "seed {seed}");
            }
            (a, b) => panic!("seed {seed}: {:?} but {b:?}", a.map(|_| ())),
        }
    }
    assert!(fine > 300 && errors > 50, "{fine} {errors}");
}
