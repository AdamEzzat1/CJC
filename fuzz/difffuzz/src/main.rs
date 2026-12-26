//! `cjc-difffuzz`: see `fuzz/difffuzz/README.md`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use cjc_difffuzz::{archive, ast::Program, gen, grad, numeric, rules, run, shrink, sweep, teach, tidy};

mod supervise;

const USAGE: &str = "\
usage:
  cjc-difffuzz run [--seed N] [--count N] [--profile all|mixed|scalar|tensor|parallel|stats]
                   [--with-gaps] [--first] [--no-shrink] [--out DIR] [--trace FILE]
  cjc-difffuzz evolve [--seed N] [--count N] [--guide rare|any|none] [--with-gaps] [--first]
                      [--no-shrink] [--out DIR] [--limit SECONDS]
  cjc-difffuzz show --seed N [--profile P] [--with-gaps]
  cjc-difffuzz probe FILE
  cjc-difffuzz cases --profile teacher|tidy --out FILE [--seed N] [--count N]
  cjc-difffuzz grad --out FILE [--seed N] [--count N]
  cjc-difffuzz rules --out FILE
  cjc-difffuzz numeric|values [--seed N] [--count N]
  cjc-difffuzz kinds [--profile P] [--seed N] [--count N] | kinds FILE
  cjc-difffuzz sweep [ROOT]
  cjc-difffuzz archive --profile P|all --out FILE [--seed N] [--count N]

run    check seeds N, N+1, ... and print one minimized program per bug.
       `all` leaves out `stats`, so that its seeds keep their programs
evolve like `run --profile all`, but most programs are edits of rare earlier ones. It runs in a
       child process: a program that crashes it or takes longer than --limit (60 s) is reported,
       and the search goes on. `--guide any` edits any earlier program, `none` only generates
show   print the program for a seed
probe  run one .cjcl file in every executor, side by side (tier A only)
cases  write what CJC computed, one operation per line, for oracles/fuzz.py
grad   check random gradient graphs against themselves, and write them for
       oracles/grad.py
numeric  check programs of numeric functions, also with register code; stop at
       the first disagreement. It also fails if a function is not compiled
values   the same with arrays, tensors, strings and output, and calls to and from
         functions that cannot be compiled
kinds    compare the kind of value that the optimizer infers for each expression with
         the real value, in generated programs or in one .cjcl file
sweep    compare cjc-eval and MIR on every program in the repository ROOT, also those
         inside Rust code, and on a call of every builtin, method and cast
archive  count the kinds of programs a profile reaches, and write the
       smallest program of each kind
--with-gaps  also generate programs that hit known gaps
--first      stop at the first disagreement; implies --no-shrink
--no-shrink  print each disagreement without its program
--trace      write each program to FILE before running it (finds hard crashes)

exit code: 0 no disagreement, 1 disagreement found, 2 usage or input error";

struct Args {
    seed: u64,
    count: u64,
    profile: gen::Profile,
    avoid_gaps: bool,
    out: Option<PathBuf>,
    trace: Option<PathBuf>,
    first: bool,
    no_shrink: bool,
}

fn parse(args: &[String]) -> Result<Args, String> {
    let mut a = Args {
        seed: 0,
        count: 1000,
        profile: gen::PROFILES[0].clone(),
        avoid_gaps: true,
        out: None,
        trace: None,
        first: false,
        no_shrink: false,
    };
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--with-gaps" => a.avoid_gaps = false,
            "--no-shrink" => a.no_shrink = true,
            "--first" => (a.first, a.no_shrink) = (true, true),
            _ => {}
        }
        if ["--with-gaps", "--no-shrink", "--first"].contains(&flag.as_str()) {
            continue;
        }
        let v = it.next().ok_or(format!("{flag} needs a value"))?;
        let number = || v.parse().map_err(|_| format!("{flag}: not a number: {v}"));
        match flag.as_str() {
            "--seed" => a.seed = number()?,
            "--count" => a.count = number()?,
            "--profile" => a.profile = gen::profile(v).ok_or(format!("no profile {v}"))?,
            "--out" => a.out = Some(v.into()),
            "--trace" => a.trace = Some(v.into()),
            _ => return Err(format!("unknown option {flag}")),
        }
    }
    Ok(a)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("run") => parse(&args[1..]).and_then(|a| run_many(&a)),
        Some("evolve") => supervise::evolve(&args[1..]),
        Some("show") => parse(&args[1..]).map(|a| {
            print!("{}", gen::generate(a.seed, &a.profile, a.avoid_gaps).source());
            false
        }),
        Some("cases") => cases(&args[1..]),
        Some("grad") => gradients(&args[1..]),
        Some("rules") if args.len() == 3 && args[1] == "--out" => {
            std::panic::set_hook(Box::new(|_| {}));
            std::fs::write(&args[2], rules::all()).map_err(|e| format!("{}: {e}", args[2])).map(|_| false)
        }
        Some("numeric") => cjc_runtime::call_stack::with_deep_stack(|| parse(&args[1..]).and_then(|a| functions(&a, numeric::generate))),
        Some("values") => cjc_runtime::call_stack::with_deep_stack(|| parse(&args[1..]).and_then(|a| functions(&a, numeric::generate_values))),
        Some("kinds") => cjc_runtime::call_stack::with_deep_stack(|| match &args[1..] {
            [file] if !file.starts_with("--") => {
                let src = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
                check_kinds([src].into_iter())
            }
            rest => {
                let a = parse(rest)?;
                std::panic::set_hook(Box::new(|_| {}));
                let programs = a.seed..a.seed.saturating_add(a.count);
                check_kinds(programs.map(|s| gen::generate(s, &a.profile, a.avoid_gaps).source()))
            }
        }),
        Some("archive") => archive(&args[1..]),
        Some("sweep") => sweep::main(&args[1..]),
        Some("probe") if args.len() == 2 => probe(Path::new(&args[1])),
        _ => Err(USAGE.into()),
    };
    match result {
        Ok(false) => ExitCode::SUCCESS,
        Ok(true) => ExitCode::from(1),
        Err(e) => {
            eprintln!("{e}");
            ExitCode::from(2)
        }
    }
}

fn functions(a: &Args, generate: fn(u64) -> numeric::Program) -> Result<bool, String> {
    let start = Instant::now();
    let mut r = numeric::Report::default();
    let mut seed = a.seed;
    while seed < a.seed.saturating_add(a.count) && r.found.is_none() {
        numeric::check(&generate(seed), &mut r)
            .map_err(|e| format!("seed {seed} does not parse (generator bug): {e}"))?;
        seed += 1;
    }
    println!(
        "seeds {}..{seed}: {} runs, {} to a value; {} of {} functions compiled, {:.1} s",
        a.seed, r.runs, r.values, r.compiled, r.functions, start.elapsed().as_secs_f64()
    );
    if let Some(found) = &r.found {
        println!("seed {}\n{found}", seed - 1);
    }
    if r.compiled < r.functions {
        // Agreement would mean little: those functions never ran as register code.
        println!("not every function was compiled: {}", r.missed.as_deref().unwrap_or(""));
    }
    Ok(r.found.is_some() || r.compiled < r.functions)
}

/// Prints what was compared. True if a kind was wrong, or if nothing was compared.
fn check_kinds(programs: impl Iterator<Item = String>) -> Result<bool, String> {
    use cjc_mir_exec::kind_check::{self, KindReport, LEVELS};
    let (mut total, mut count, mut values) = (KindReport::default(), 0, 0);
    for src in programs {
        let (program, diags) = cjc_parser::parse_source(&src);
        if diags.has_errors() {
            return Err(diags.render_all_short(&src, "program"));
        }
        count += 1;
        for passes in [&[][..], cjc_mir::optimize::DEFAULT_PASS_SEQUENCE, &["egraph"]] {
            let run = || kind_check::run(&program, 42, passes);
            let Ok((result, report)) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) else { continue };
            values += usize::from(result.is_ok());
            if total.examples.is_empty() && !report.examples.is_empty() {
                println!("{src}");
            }
            total.add(report);
        }
    }
    println!("{count} programs, {values} runs to a value, {} calls, {} off their annotations", total.calls, total.calls_off_annotation);
    for (i, level) in LEVELS.iter().enumerate() {
        println!("{level:9} {} compared, {} wrong", total.checks[i], total.wrong[i]);
    }
    total.examples.iter().take(5).for_each(|e| println!("{e}"));
    Ok(total.wrong != [0; 3] || total.checks == [0; 3])
}

fn probe(file: &Path) -> Result<bool, String> {
    let src = std::fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))?;
    let outcomes = run::run_all(&src)?;
    for (name, o) in run::EXECUTORS.iter().zip(&outcomes) {
        println!("{name:8} {o:?}");
    }
    let found = run::disagreement(&outcomes);
    println!("{}", found.as_ref().map_or("AGREE".into(), |s| format!("DISAGREE {s}")));
    Ok(found.is_some())
}

/// Cases for the teachers. Data-frame chains also go through tier A, which no
/// other profile does for them.
/// Tier E. Prints the smallest graph per kind of disagreement.
fn gradients(args: &[String]) -> Result<bool, String> {
    let a = parse(args)?;
    let out = a.out.as_ref().ok_or("grad needs --out FILE")?;
    std::panic::set_hook(Box::new(|_| {}));
    let (mut text, mut graphs, mut scripts) = (String::new(), 0, 0);
    let mut found: BTreeMap<(String, String), (usize, usize, String)> = BTreeMap::new();
    for seed in a.seed..a.seed.saturating_add(a.count) {
        let made = std::panic::catch_unwind(|| grad::generate(seed));
        let Ok(made) = made else {
            let e = found.entry(("forward".into(), "panic".into())).or_insert((0, 0, format!("seed {seed}")));
            e.0 += 1;
            continue;
        };
        let Some(g) = made else { continue };
        graphs += 1;
        let bad = match g.run() {
            Err(e) => vec![e],
            Ok(r) => {
                writeln!(text, "{{\"id\":\"{seed}\",{}}}", g.case(&r)).expect("writing to a String");
                scripts += usize::from(g.source().is_some());
                g.check(&r)
            }
        };
        for d in bad {
            let what = d.split(':').next().unwrap_or("").to_string();
            let size = g.case(&grad::Run { value: (vec![], vec![]), grads: vec![], hvps: vec![] }).len();
            let shown = format!("seed {seed}: {d}\n{g:?}");
            let e = found.entry((what, g.kernel())).or_insert((0, usize::MAX, String::new()));
            e.0 += 1;
            if size < e.1 {
                *e = (e.0, size, shown);
            }
        }
    }
    std::fs::write(out, text).map_err(|e| format!("{}: {e}", out.display()))?;
    println!("{graphs} graphs, {scripts} also as scripts, {} new kinds of disagreement", found.len());
    for ((what, kernel), (n, _, shown)) in &found {
        println!("\n## {what} ({kernel}), {n} graphs\n{shown}");
    }
    Ok(!found.is_empty())
}

/// Runs the same checks as `run`, so that its time and its cells belong together.
fn archive(args: &[String]) -> Result<bool, String> {
    let a = parse(args)?;
    let out = a.out.as_ref().ok_or("archive needs --out FILE")?;
    std::panic::set_hook(Box::new(|_| {}));
    let (start, mut ran, mut bad) = (Instant::now(), 0, 0);
    let mut kept = archive::Archive::default();
    println!("| Programs | Seconds | Cells |\n|---|---|---|");
    let mut next = 100.min(a.count);
    for i in 0..a.count {
        let program = gen::generate(a.seed + i, &a.profile, a.avoid_gaps);
        let report = run::check(&program, a.avoid_gaps)?;
        bad += usize::from(report.found.is_some());
        if report.ran && report.found.is_none() {
            ran += 1;
            kept.add(program);
        }
        if i + 1 == next {
            println!("| {next} | {:.1} | {} |", start.elapsed().as_secs_f64(), kept.cells.len());
            next = if next == a.count { 0 } else { (next * 2).min(a.count) };
        }
    }
    let once = kept.cells.values().filter(|e| e.count == 1).count();
    println!(
        "\nprofile {}, {ran} programs ran, {bad} disagreements, {} cells of at most {}, {once} seen only once",
        a.profile.name,
        kept.cells.len(),
        archive::CELLS
    );
    std::fs::write(out, kept.corpus()).map_err(|e| format!("{}: {e}", out.display()))?;
    Ok(bad > 0)
}

fn cases(args: &[String]) -> Result<bool, String> {
    let mut args = args.to_vec();
    let tidy = args.iter().position(|a| a == "tidy");
    if let Some(i) = tidy {
        args[i] = gen::TEACHER.name.into();
    }
    let a = parse(&args)?;
    let out = a.out.as_ref().ok_or("cases needs --out FILE")?;
    std::panic::set_hook(Box::new(|_| {}));
    let mut seen = BTreeSet::new();
    let mut text = String::new();
    let mut skipped: BTreeMap<String, usize> = BTreeMap::new();
    let mut apart = 0;
    for seed in a.seed..a.seed.saturating_add(a.count) {
        let made = if tidy.is_some() {
            let chain = tidy::generate(seed);
            let outcomes = run::run_all(&chain.source)?;
            if let Some(d) = run::disagreement(&outcomes) {
                apart += 1;
                println!("seed {seed}: {d}\n{}", chain.source);
            }
            chain.case(&outcomes[1]).map(|c| vec![c])
        } else {
            teach::cases(&gen::generate(seed, &gen::TEACHER, a.avoid_gaps))
        };
        match made {
            Ok(lines) => {
                for (i, line) in lines.into_iter().enumerate() {
                    if seen.insert(line.clone()) {
                        writeln!(text, "{{\"id\":\"{seed}.{i}\",{line}}}").expect("writing to a String");
                    }
                }
            }
            Err(e) => *skipped.entry(e.chars().take(120).collect()).or_default() += 1,
        }
    }
    std::fs::write(out, text).map_err(|e| format!("{}: {e}", out.display()))?;
    println!("{} programs, {} distinct cases, {apart} executor disagreements", a.count, seen.len());
    for (why, n) in &skipped {
        println!("skipped {n}: {why}");
    }
    Ok(apart > 0)
}

struct Found {
    count: usize,
    seed: u64,
    program: Program,
}

fn run_many(a: &Args) -> Result<bool, String> {
    // Panics are caught and reported as outcomes; keep them off the terminal.
    std::panic::set_hook(Box::new(|_| {}));
    let start = Instant::now();
    let end = a.seed.saturating_add(a.count);
    let mut bugs: BTreeMap<String, Found> = BTreeMap::new();
    let (mut ok, mut schedules, mut rewrites) = (0, 0, 0);
    for seed in a.seed..end {
        let program = gen::generate(seed, &a.profile, a.avoid_gaps);
        let src = program.source();
        if let Some(t) = &a.trace {
            std::fs::write(t, &src).map_err(|e| format!("{}: {e}", t.display()))?;
        }
        let report = run::check(&program, a.avoid_gaps)
            .map_err(|e| format!("seed {seed} does not parse (generator bug): {e}\n{src}"))?;
        ok += usize::from(report.ran);
        schedules += report.schedules;
        rewrites += report.rewrites;
        if let Some(signature) = report.found {
            bugs.entry(signature).or_insert(Found { count: 0, seed, program }).count += 1;
            if a.first {
                break;
            }
        }
    }
    println!(
        "{} programs, profile {}, seeds {}..{end}: {ok} ran to a value in eval, {schedules} schedules, {rewrites} rewrites, {} distinct disagreements, {:.1} s",
        a.count,
        a.profile.name,
        a.seed,
        bugs.len(),
        start.elapsed().as_secs_f64()
    );
    for (i, (signature, found)) in bugs.iter().enumerate() {
        if a.no_shrink {
            println!("#{i} x{} first seed {} | {}", found.count, found.seed, signature.replace('\n', " "));
            continue;
        }
        let min = shrink::shrink(found.program.clone(), |p| {
            matches!(run::check(p, a.avoid_gaps), Ok(r) if r.found.as_ref() == Some(signature))
        });
        println!("\n#{i} x{} first seed {}\n{signature}\n{}", found.count, found.seed, min.source());
        if let Some(dir) = &a.out {
            let gaps = if a.avoid_gaps { "" } else { " --with-gaps" };
            let head = format!(
                "// cjc-difffuzz show --seed {} --profile {}{gaps}\n// {signature}\n",
                found.seed, a.profile.name
            );
            let write = |name: String, p: &Program| {
                std::fs::create_dir_all(dir)
                    .and_then(|()| std::fs::write(dir.join(name), format!("{head}{}", p.source())))
                    .map_err(|e| format!("{}: {e}", dir.display()))
            };
            write(format!("{i:02}-min.cjcl"), &min)?;
            write(format!("{i:02}-original.cjcl"), &found.program)?;
        }
    }
    Ok(!bugs.is_empty())
}
