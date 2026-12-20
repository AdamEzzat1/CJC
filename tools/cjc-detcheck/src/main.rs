//! `cjc-detcheck`: determinism property checks Scholium can call.
//!
//! ```text
//! cjc-detcheck [--seed N] [--cases N] [--kernel NAME] [--property NAME] [--json]
//! ```
//!
//! Prints one result per property (thread count, throttle, worker assignment,
//! repeated runs). With `--json`, one JSON object per line in Scholium's
//! `CheckResult` shape: `{"check", "verdict", "detail", "evidence"}`.
//! Exit codes follow Scholium's CLI: 0 accept, 1 fail, 2 usage error.

use cjc_detcheck::{case_from_seed, case_seed, check_case, fnv, Kernel, Property};
use serde_json::json;

const USAGE: &str = "usage: cjc-detcheck [--seed N] [--cases N] [--kernel NAME] [--property NAME] [--json]";

struct Args {
    seed: u64,
    cases: u64,
    kernels: Vec<Kernel>,
    properties: Vec<Property>,
    json: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args { seed: 0x5eed, cases: 8, kernels: Kernel::ALL.to_vec(), properties: Property::ALL.to_vec(), json: false };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--seed" => a.seed = parse_u64(&value()?)?,
            "--cases" => a.cases = parse_u64(&value()?)?,
            "--kernel" => {
                let v = value()?;
                a.kernels = vec![Kernel::from_name(&v).ok_or_else(|| {
                    let names: Vec<_> = Kernel::ALL.iter().map(|k| k.name()).collect();
                    format!("unknown kernel {v:?}; one of {}", names.join(", "))
                })?];
            }
            "--property" => {
                let v = value()?;
                a.properties = vec![Property::ALL
                    .into_iter()
                    .find(|p| p.name() == v || p.name().trim_start_matches("determinism.") == v)
                    .ok_or_else(|| format!("unknown property {v:?}"))?];
            }
            "--json" => a.json = true,
            "-h" | "--help" => return Err(String::new()),
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    if a.cases == 0 {
        return Err("--cases must be at least 1".into());
    }
    Ok(a)
}

fn parse_u64(s: &str) -> Result<u64, String> {
    let r = match s.strip_prefix("0x") {
        Some(hex) => u64::from_str_radix(hex, 16),
        None => s.parse(),
    };
    r.map_err(|_| format!("not a number: {s:?}"))
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            if !e.is_empty() {
                eprintln!("cjc-detcheck: {e}");
            }
            eprintln!("{USAGE}");
            std::process::exit(2);
        }
    };

    let mut all_pass = true;
    for prop in &args.properties {
        let mut per_kernel = serde_json::Map::new();
        let mut failure = None;
        let mut runs = 0u64;
        // A digest of every reference hash, so two passing runs can be compared.
        let mut digest = Vec::new();
        'kernels: for &kernel in &args.kernels {
            for i in 0..args.cases {
                let seed = case_seed(args.seed, kernel, i);
                let case = case_from_seed(kernel, seed);
                let schedules = prop.schedules(seed ^ 0x5c4e_d01e);
                runs += 1 + schedules.len() as u64;
                match check_case(&case, &schedules) {
                    Ok(h) => digest.extend(h.to_le_bytes()),
                    Err(m) => {
                        failure = Some(json!({
                            "kernel": kernel.name(),
                            "case_seed": format!("{seed:#x}"),
                            "dims": case.dims(),
                            "schedule": m.schedule,
                            "want": format!("{:?}", m.want),
                            "got": format!("{:?}", m.got),
                        }));
                        per_kernel.insert(kernel.name().into(), json!("fail"));
                        break 'kernels;
                    }
                }
            }
            per_kernel.insert(kernel.name().into(), json!("pass"));
        }

        let (verdict, detail, evidence) = match failure {
            None => (
                "pass",
                format!("{} cases x {} kernels bit-identical under {} runs", args.cases, args.kernels.len(), runs),
                json!({"seed": args.seed, "cases": args.cases, "kernels": per_kernel, "digest": format!("{:#018x}", fnv(digest))}),
            ),
            Some(f) => {
                all_pass = false;
                ("fail", "output bits depend on the schedule".to_string(), json!({"seed": args.seed, "kernels": per_kernel, "first_failure": f}))
            }
        };
        if args.json {
            println!("{}", json!({"check": prop.name(), "verdict": verdict, "detail": detail, "evidence": evidence}));
        } else {
            println!("{:<32} {:<5} {}", prop.name(), verdict, detail);
            if verdict == "fail" {
                println!("  {}", evidence["first_failure"]);
            }
        }
    }
    std::process::exit(if all_pass { 0 } else { 1 });
}
