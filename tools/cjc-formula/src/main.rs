//! `cjc-formula`: see `src/lib.rs`.

use std::process::ExitCode;

use cjc_evolve::Genome;
use cjc_formula::search::{evolve, random, Budget, Outcome};
use cjc_formula::target::{points, regions, score, target, ulps, Point, Target, TARGETS};
use cjc_formula::Formula;

const USAGE: &str = "\
usage:
  cjc-formula search TARGET|all POINTS [--first-seed N] [--seeds N] [--generations N] [--out FILE]
  cjc-formula score  TARGET POINTS [FORMULA]

search  evolve today's formula, beside random search with as many proposals, and print both
        Pareto fronts next to today's formula and the one a person found
score   lost bits per region, and the largest error in ulps, of FORMULA or of the known two
POINTS  a file from oracles/formula_refs.py";

/// Good enough everywhere: about 1.3 ulp in the worst region, after the condition number.
const GOOD: f64 = 1.2;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let result = match args[..] {
        ["search", name, file, ref rest @ ..] => search(name, file, rest),
        ["score", name, file, ref rest @ ..] if rest.len() < 2 => show(name, file, rest.first().copied()),
        _ => Err(USAGE.into()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::from(2)
        }
    }
}

fn load(name: &str, file: &str) -> Result<(&'static Target, Vec<Point>), String> {
    let t = target(name).ok_or(format!("no target {name}"))?;
    let text = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
    Ok((t, points(&text, name)?))
}

fn line(label: &str, f: &Formula, points: &[Point]) -> String {
    let s = score(f, points).map(|s| s.objectives).unwrap_or_default();
    format!("  {label:8} {:6.2} bits, cost {:4.1}  {f}", s[0], s[1])
}

fn search(name: &str, file: &str, rest: &[&str]) -> Result<(), String> {
    let (mut first, mut seeds, mut generations, mut out) = (0, 3, 300, None);
    for pair in rest.chunks(2) {
        let [flag, value] = pair else { return Err(USAGE.into()) };
        let number = || value.parse::<usize>().map_err(|e| format!("{flag}: {e}"));
        match *flag {
            "--first-seed" => first = number()?,
            "--seeds" => seeds = number()?,
            "--generations" => generations = number()?,
            "--out" => out = Some(*value),
            _ => return Err(USAGE.into()),
        }
    }
    let b = Budget { islands: 4, generations, size: 100, threads: 4 };
    let mut log = String::new();
    for t in TARGETS.iter().filter(|t| name == "all" || t.name == name) {
        let (t, points) = load(t.name, file)?;
        let start: Formula = t.today.parse()?;
        println!("{}\n{}\n{}", t.name, line("today", &start, &points), line("known", &t.known.parse()?, &points));
        for seed in first as u64..(first + seeds) as u64 {
            let runs: [(&str, Outcome); 2] =
                [("evolved", evolve(&start, &points, seed, b)), ("random", random(&start, &points, seed, b))];
            for (label, o) in runs {
                println!(" seed {seed}, {label}: {} proposals, {} scored", o.log.len(), o.evaluated);
                let good = o.front.iter().filter(|s| s.fitness.objectives[0] <= GOOD).map(|s| s.fitness.objectives[1]);
                match good.min_by(f64::total_cmp) {
                    Some(c) => println!("  cheapest with at most {GOOD} lost bits: {c}"),
                    None => println!("  none with at most {GOOD} lost bits"),
                }
                for s in &o.front {
                    println!("{}", line("", &s.genome, &points));
                }
                for e in &o.log {
                    let outcome = match &e.outcome {
                        Ok(f) => format!("pass {} {}", f.objectives[0], f.objectives[1]),
                        Err(r) => format!("tier {}: {}", r.tier, r.reason),
                    };
                    log += &format!("{}\t{label}\t{seed}\t{}\t{outcome}\t{}\n", t.name, e.generation, e.genome);
                }
            }
        }
    }
    match out {
        Some(f) => std::fs::write(f, log).map_err(|e| format!("{f}: {e}")),
        None => Ok(()),
    }
}

fn show(name: &str, file: &str, formula: Option<&str>) -> Result<(), String> {
    let (t, points) = load(name, file)?;
    for (label, text) in formula.map_or(vec![("today", t.today), ("known", t.known)], |f| vec![("given", f)]) {
        let f: Formula = text.parse()?;
        println!("{}", line(label, &f, &points));
        println!("    lost bits per region: {:.2?}", regions(&f, &points));
        let worst = points.iter().max_by(|a, b| ulps(f.eval(a.x), a).total_cmp(&ulps(f.eval(b.x), b))).expect("points");
        println!("    largest error: {:.3e} ulp at x = {:?}, condition number {:.1}", ulps(f.eval(worst.x), worst), worst.x, worst.condition);
        debug_assert_eq!(f.text().parse::<Formula>(), Ok(f));
    }
    Ok(())
}
