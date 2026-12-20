//! Determinism properties (DAPP Phase 1 step 6, `docs/program/PHASE1-STEP6-DESIGN.md`).
//!
//! The program text asks for "bitwise identity across thread counts, injected
//! throttling schedules, repeated runs and random worker assignments". Each
//! property below generates a case (kernel, data, sizes) and schedules, and
//! requires the output bits to equal the serial reference's. The kernels and
//! the runner live in `tools/cjc-detcheck` so the binary Scholium calls and
//! this suite test exactly the same thing.
//!
//! Seed policy: a fixed proptest seed, so CI is reproducible bit for bit. Set
//! `CJC_PROPTEST_RANDOM=1` to explore with a fresh seed; `PROPTEST_CASES`
//! changes the case count.

use cjc_detcheck::{check_case, Case, Kernel, Schedule};
use cjc_runtime::runtime_policy::ThermalMode;
use cjc_runtime::schedule::ForcedSchedule;
use proptest::prelude::*;
use proptest::test_runner::RngSeed;

fn config() -> ProptestConfig {
    // Release runs the full count; debug builds are ~20x slower on matmul.
    let default_cases = if cfg!(debug_assertions) { 12 } else { 64 };
    let cases = std::env::var("PROPTEST_CASES").ok().and_then(|s| s.parse().ok()).unwrap_or(default_cases);
    let rng_seed = if std::env::var_os("CJC_PROPTEST_RANDOM").is_some() {
        RngSeed::Random
    } else {
        RngSeed::Fixed(0x0006_5eed)
    };
    ProptestConfig { cases, rng_seed, ..ProptestConfig::default() }
}

fn case() -> impl Strategy<Value = Case> {
    (prop::sample::select(Kernel::ALL.to_vec()), any::<u64>(), any::<[u64; 3]>())
        .prop_map(|(kernel, seed, knobs)| Case { kernel, seed, knobs })
}

fn mode() -> impl Strategy<Value = ThermalMode> {
    prop::sample::select(vec![ThermalMode::Cool, ThermalMode::Balanced, ThermalMode::MaxPerf])
}

fn forced() -> impl Strategy<Value = ForcedSchedule> {
    (1usize..=16, any::<u64>(), 0u32..=50).prop_map(|(workers, seed, max_delay_us)| ForcedSchedule {
        workers,
        seed,
        max_delay_us,
    })
}

fn assert_schedule_free(case: &Case, schedules: &[Schedule]) -> Result<(), TestCaseError> {
    match check_case(case, schedules) {
        Ok(_) => Ok(()),
        Err(m) => Err(TestCaseError::fail(format!(
            "{} dims {:?} seed {:#x}: under {} got {:?}, reference {:?}",
            case.kernel.name(),
            case.dims(),
            case.seed,
            m.schedule,
            m.got,
            m.want
        ))),
    }
}

proptest! {
    #![proptest_config(config())]

    /// P1: the thread cap never changes a bit.
    #[test]
    fn p1_thread_count(case in case(), threads in prop::collection::vec(1usize..=16, 1..=3)) {
        let schedules: Vec<Schedule> = threads
            .into_iter()
            .map(|threads| Schedule::Policy { mode: ThermalMode::MaxPerf, threads, adaptive: false, throttle: None })
            .collect();
        assert_schedule_free(&case, &schedules)?;
    }

    /// P2: thermal mode, adaptive throttling and any injected burst/sustain
    /// pattern never change a bit.
    #[test]
    fn p2_throttle(
        case in case(),
        mode in mode(),
        threads in 0usize..=16,
        adaptive in any::<bool>(),
        pattern in prop::collection::vec(any::<bool>(), 1..=8),
    ) {
        let schedules = [Schedule::Policy { mode, threads, adaptive, throttle: Some(pattern) }];
        assert_schedule_free(&case, &schedules)?;
    }

    /// P3: which worker runs which unit, in what order and with what delays,
    /// never changes a bit.
    #[test]
    fn p3_worker_assignment(case in case(), schedules in prop::collection::vec(forced(), 1..=3)) {
        let schedules: Vec<Schedule> = schedules.into_iter().map(Schedule::Forced).collect();
        assert_schedule_free(&case, &schedules)?;
    }

    /// P4: the same case run again (same schedule three times, then a fresh
    /// one, then the reference) gives the same bits every time.
    #[test]
    fn p4_repeated_runs(case in case(), one in forced(), other in forced()) {
        let schedules = [
            Schedule::Forced(one),
            Schedule::Forced(one),
            Schedule::Forced(one),
            Schedule::Forced(other),
            Schedule::reference(),
        ];
        assert_schedule_free(&case, &schedules)?;
    }
}

/// Every kernel is reachable and its reference run succeeds, so a property
/// cannot pass because a kernel errors out identically on every schedule.
#[test]
fn every_kernel_runs() {
    for kernel in Kernel::ALL {
        let case = Case { kernel, seed: 1, knobs: [3, 5, 7] };
        let r = cjc_detcheck::run_under(&case, &Schedule::reference());
        assert!(r.is_ok(), "{}: {r:?}", kernel.name());
    }
}
