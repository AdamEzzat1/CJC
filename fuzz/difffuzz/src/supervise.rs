//! `evolve`: the search runs in a child process, and this one watches it.
//!
//! The child announces every program before it runs it. If it dies or goes quiet, the last program
//! announced is the reason. The search is then started again without that program; as it depends
//! only on its seed, it repeats what it did before and goes on.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use cjc_difffuzz::ast::Program;
use cjc_difffuzz::evolve::{Guide, Search, GROUPS};
use cjc_difffuzz::{run, shrink};

#[derive(Clone)]
struct Args {
    seed: u64,
    count: u64,
    /// `None`: only the generator.
    guide: Option<Guide>,
    avoid_gaps: bool,
    first: bool,
    no_shrink: bool,
    out: Option<PathBuf>,
    limit: u64,
    /// Set in the child: programs not to run.
    skip: Option<BTreeSet<u64>>,
}

fn parse(args: &[String]) -> Result<Args, String> {
    let mut a = Args {
        seed: 0,
        count: 1000,
        guide: Some(Guide::Rare),
        avoid_gaps: true,
        first: false,
        no_shrink: false,
        out: None,
        limit: 60,
        skip: None,
    };
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or(format!("{flag} needs a value"));
        let number = |v: &String| v.parse().map_err(|_| format!("{flag}: not a number: {v}"));
        match flag.as_str() {
            "--with-gaps" => a.avoid_gaps = false,
            "--no-shrink" => a.no_shrink = true,
            "--first" => (a.first, a.no_shrink) = (true, true),
            "--seed" => a.seed = number(value()?)?,
            "--count" => a.count = number(value()?)?,
            "--limit" => a.limit = number(value()?)?,
            "--out" => a.out = Some(value()?.into()),
            "--guide" => {
                a.guide = match value()?.as_str() {
                    "rare" => Some(Guide::Rare),
                    "any" => Some(Guide::Any),
                    "none" => None,
                    v => return Err(format!("no guide {v}")),
                }
            }
            "--child" => {
                a.skip = Some(value()?.split(',').filter(|s| !s.is_empty()).map(|s| number(&s.into())).collect::<Result<_, _>>()?)
            }
            _ => return Err(format!("unknown option {flag}")),
        }
    }
    Ok(a)
}

pub fn evolve(args: &[String]) -> Result<bool, String> {
    let a = parse(args)?;
    if a.skip.is_some() {
        return cjc_runtime::call_stack::with_deep_stack(|| child(&a)).map(|()| false);
    }
    watch(args, &a)
}

/// Starts a line that announces a program: number and length, then the source.
const RUNS: &str = "@runs ";
/// Starts a line for a disagreement: number and signature.
const FOUND: &str = "@found ";
const DONE: &str = "@done";

struct Bug {
    count: usize,
    number: u64,
    program: Program,
}

fn child(a: &Args) -> Result<(), String> {
    std::panic::set_hook(Box::new(|_| {}));
    let skip = a.skip.as_ref().expect("only the child calls this");
    let mut out = std::io::stdout();
    let mut announce = |i: u64, src: &str| {
        write!(out, "{RUNS}{i} {}\n{src}", src.lines().count()).and_then(|()| out.flush()).map_err(|e| e.to_string())
    };
    let mut search = Search::new(a.seed, a.guide, a.avoid_gaps);
    let mut bugs: BTreeMap<String, Bug> = BTreeMap::new();
    let mut ran = 0;
    for i in 0..a.count {
        let program = search.next();
        if skip.contains(&i) {
            continue;
        }
        let src = program.source();
        announce(i, &src)?;
        misbehave(i);
        let report = run::check(&program, a.avoid_gaps)
            .map_err(|e| format!("program {i} does not parse (a bug of the fuzzer): {e}\n{src}"))?;
        ran += usize::from(report.ran);
        if let Some(signature) = &report.found {
            let bug = Bug { count: 0, number: i, program: program.clone() };
            bugs.entry(signature.clone()).or_insert(bug).count += 1;
            if a.first {
                break;
            }
        }
        search.learn(program, &report);
    }
    for (signature, bug) in &bugs {
        println!("{FOUND}{} x{} | {}", bug.number, bug.count, signature.replace('\n', " "));
        if a.no_shrink {
            continue;
        }
        let small = shrink::shrink(bug.program.clone(), |p| {
            // A smaller program may crash where this one does not.
            announce(bug.number, &p.source()).is_ok()
                && matches!(run::check(p, a.avoid_gaps), Ok(r) if r.found.as_ref() == Some(signature))
        });
        println!("{}", small.source());
        if let Some(dir) = &a.out {
            save(dir, bug.number, signature, &bug.program.source(), &small.source())?;
        }
    }
    let kinds: Vec<String> = GROUPS.iter().zip(search.found()).map(|(g, n)| format!("{n} {g}")).collect();
    println!("{DONE} {ran} ran to a value; kinds seen: {}", kinds.join(", "));
    Ok(())
}

/// For the test of [`watch`]: die or stop at a program that the environment names.
fn misbehave(i: u64) {
    let named = |var| std::env::var(var).is_ok_and(|v| v.split(',').any(|n| n == i.to_string()));
    if named("DIFFFUZZ_CRASH") {
        std::process::abort();
    }
    while named("DIFFFUZZ_HANG") {
        std::thread::sleep(Duration::from_secs(1));
    }
}

fn save(dir: &Path, number: u64, what: &str, original: &str, small: &str) -> Result<(), String> {
    let write = |name: String, src: &str| std::fs::write(dir.join(name), format!("// {what}\n{src}"));
    std::fs::create_dir_all(dir)
        .and_then(|()| write(format!("{number:06}-original.cjcl"), original))
        .and_then(|()| write(format!("{number:06}-min.cjcl"), small))
        .map_err(|e| format!("{}: {e}", dir.display()))
}

fn watch(args: &[String], a: &Args) -> Result<bool, String> {
    let start = Instant::now();
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut skip: BTreeMap<u64, String> = BTreeMap::new();
    loop {
        let list: Vec<String> = skip.keys().map(u64::to_string).collect();
        let mut child = Command::new(&exe)
            .arg("evolve")
            .args(args)
            .args(["--child", &list.join(",")])
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| format!("cannot start the child: {e}"))?;
        let stdout = child.stdout.take().expect("piped above");
        let (send, lines) = mpsc::channel();
        std::thread::spawn(move || {
            // An overflowing stack may cut a line in half, also inside a character.
            for line in BufReader::new(stdout).split(b'\n').map_while(Result::ok) {
                if send.send(String::from_utf8_lossy(&line).into_owned()).is_err() {
                    return;
                }
            }
        });
        let (mut number, mut source, mut left) = (None, String::new(), 0);
        let mut report = Vec::new();
        let why = loop {
            match lines.recv_timeout(Duration::from_secs(a.limit)) {
                Ok(line) if left > 0 => {
                    left -= 1;
                    source += &(line + "\n");
                }
                Ok(line) => match line.strip_prefix(RUNS) {
                    Some(rest) => {
                        let mut n = rest.split(' ').map(|x| x.parse::<u64>().unwrap_or(0));
                        (number, left) = (n.next(), n.next().unwrap_or(0));
                        source.clear();
                    }
                    None => report.push(line),
                },
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    // Fails only if the child has just ended by itself.
                    let _ = child.kill();
                    break format!("no answer within {} s", a.limit);
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break String::new(),
            }
        };
        let status = child.wait().map_err(|e| e.to_string())?;
        if status.code() == Some(2) {
            return Err("the child stopped with an error".into());
        }
        let done = report.iter().any(|l| l.starts_with(DONE));
        if !done {
            let number = number.ok_or("the child ended before its first program")?;
            let why = if why.is_empty() { format!("the process died: {status}") } else { why };
            if skip.contains_key(&number) {
                return Err(format!("program {number} is skipped and still ends the child"));
            }
            if let Some(dir) = &a.out {
                save(dir, number, &why, &source, &source)?;
            }
            skip.insert(number, format!("{why}\n{source}"));
            if !a.first {
                continue;
            }
        }
        for (n, what) in &skip {
            println!("{FOUND}{n} x1 | {what}");
        }
        report.iter().for_each(|l| println!("{l}"));
        println!("{} programs from seed {}, {:.1} s", a.count, a.seed, start.elapsed().as_secs_f64());
        return Ok(!skip.is_empty() || report.iter().any(|l| l.starts_with(FOUND)));
    }
}
