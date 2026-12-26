//! `sweep`: do `cjc-eval` and MIR agree on every program that the repository contains, and on a
//! call of every builtin and method?
//!
//! The other commands generate programs from a grammar, so they cannot find what the grammar does
//! not know. This one reads the names from the source code of the executors.

use std::collections::BTreeSet;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use cjc_runtime::call_stack::with_deep_stack;

/// A worker that reports nothing for this long is stuck in one program.
const PATIENCE: Duration = Duration::from_secs(20);

pub struct Program {
    /// The file, or the call that was generated
    pub origin: String,
    pub source: String,
}

/// Values to call every method on.
const RECEIVERS: &[&str] = &[
    "Some(3)", "None", "Ok(3)", "Err(\"e\")", "Map.new()", "Complex(1.0, 2.0)", "GradGraph.new()",
    "Scratchpad.new(2, 2)", "PagedKvCache.new(4, 2)", "b\"ab\"", "true", "P { x: 1 }", "|x: i64| x", "NA", "7",
    "Csv.parse(\"a,b\\n1,2\\n3,4\")", "Csv.parse(\"a,b\\n1,2\\n3,4\").view()",
    "Csv.parse(\"a,b\\n1,2\\n3,4\").view().group_by([\"a\"])", "Adam.new(2, 0.1)", "f64_to_f16(1.5)",
    "vizor_plot([1.0, 2.0], [1.0, 2.0])", "\"ab\".as_bytes()", "AlignedByteSlice.from_bytes(b\"abcdefgh\")",
    "Tensor.ones([2, 2])", "[3, 1, 2]", "[]", "\"a b\"", "2.5",
];
const METHOD_ARGS: &[&str] = &["", "0", "\"a\"", "[\"a\"]", "1.0, 2.0", "|x: i64| Some(x)", "|x: i64, y: i64| x"];
const BUILTIN_ARGS: &[&str] = &[
    "", "1", "2.5", "\"ab\"", "[1.0, 2.0, 3.0]", "Tensor.from_vec([1.0, 2.0, 3.0, 4.0], [2, 2])",
    "[1.0, 2.0], [3.0, 4.5]", "Tensor.ones([2, 2]), Tensor.ones([2, 2])", "Tensor.ones([2, 2]), 1", "1.5, 2.5",
    "0.5, 1.0, 2.0",
];
const CASTS: &[&str] = &["i64", "f64", "bool", "String", "u8", "Int", "Float", "string"];

/// Programs with one of these may write files, wait, or depend on the machine.
const NOT_RUN: &[&str] = &[
    "file_", "write", "save", "load", "sleep", "input", "read_line", "exit", "clock", "now", "rss",
];

fn safe(text: &str) -> bool {
    !NOT_RUN.iter().any(|x| text.contains(x))
}

/// The contents of the string literals of Rust code, with their escapes resolved.
fn literals(code: &str) -> Vec<String> {
    let c: Vec<char> = code.chars().collect();
    let (mut out, mut i) = (Vec::new(), 0);
    while i < c.len() {
        let word_before = i > 0 && (c[i - 1].is_alphanumeric() || c[i - 1] == '_');
        match c[i] {
            '/' if c.get(i + 1) == Some(&'/') => {
                while i < c.len() && c[i] != '\n' {
                    i += 1;
                }
            }
            // A character, not a lifetime
            '\'' if c.get(i + 1) == Some(&'\\') => i += 4,
            '\'' if c.get(i + 2) == Some(&'\'') => i += 3,
            'r' if !word_before && matches!(c.get(i + 1), Some('"' | '#')) => {
                let hashes = c[i + 1..].iter().take_while(|x| **x == '#').count();
                let start = i + 2 + hashes;
                if c.get(start - 1) != Some(&'"') {
                    i += 1;
                    continue;
                }
                let closes = |j: usize| c[j] == '"' && c[j + 1..].iter().take_while(|x| **x == '#').count() >= hashes;
                let end = (start..c.len()).find(|j| closes(*j)).unwrap_or(c.len());
                out.push(c[start..end].iter().collect());
                i = end + 1 + hashes;
            }
            '"' => {
                let mut text = String::new();
                i += 1;
                while i < c.len() && c[i] != '"' {
                    if c[i] == '\\' {
                        i += 1;
                        match c.get(i) {
                            Some('n') => text.push('\n'),
                            Some('t') => text.push('\t'),
                            // The line goes on after the spaces
                            Some('\n' | '\r') => {
                                while c.get(i + 1).is_some_and(|x| x.is_whitespace()) {
                                    i += 1;
                                }
                            }
                            Some(x) => text.push(*x),
                            None => {}
                        }
                    } else {
                        text.push(c[i]);
                    }
                    i += 1;
                }
                out.push(text);
                i += 1;
            }
            _ => i += 1,
        }
    }
    out
}

fn is_name(text: &str) -> bool {
    text.len() > 1
        && text.starts_with(|x: char| x.is_ascii_alphabetic() || x == '_')
        && text.chars().all(|x| x.is_ascii_alphanumeric() || x == '_' || x == '.')
        && !text.ends_with('.')
}

fn read(root: &Path, file: &str) -> Result<String, String> {
    std::fs::read_to_string(root.join(file)).map(|s| s.replace("\r\n", "\n")).map_err(|e| format!("{file}: {e}"))
}

const EVAL: &str = "crates/cjc-eval/src/lib.rs";
const MIR: &str = "crates/cjc-mir-exec/src/lib.rs";
const TIDY: &str = "crates/cjc-data/src/tidy_dispatch.rs";
const VIZOR: &str = "crates/cjc-vizor/src/dispatch.rs";

/// Every name that could be a method: each string in the code that dispatches methods.
pub fn methods(root: &Path) -> Result<BTreeSet<String>, String> {
    let mut code = String::new();
    for file in [EVAL, MIR] {
        let text = read(root, file)?;
        let start = text.find("    fn dispatch_method(").ok_or(format!("{file}: no `dispatch_method`"))?;
        let end = text[start..].find("\n    }\n").ok_or(format!("{file}: `dispatch_method` has no end"))?;
        code += &text[start..start + end];
    }
    for file in ["crates/cjc-runtime/src/methods.rs", TIDY, VIZOR] {
        code += &read(root, file)?;
    }
    // A keyword is no method.
    let parses = |x: &String| !cjc_parser::parse_source(&format!("let r = x.{x}();")).1.has_errors();
    Ok(literals(&code).into_iter().filter(|x| is_name(x) && !x.contains('.') && safe(x) && parses(x)).collect())
}

fn builtins(root: &Path) -> Result<BTreeSet<String>, String> {
    let mut names = BTreeSet::new();
    for file in [EVAL, MIR, "crates/cjc-runtime/src/builtins.rs", TIDY, VIZOR] {
        names.extend(literals(&read(root, file)?).into_iter().filter(|x| is_name(x) && safe(x)));
    }
    Ok(names)
}

/// A call of every method on every kind of receiver, with each of `args`.
pub fn method_calls(root: &Path, args: &[&str]) -> Result<Vec<Program>, String> {
    let mut out = Vec::new();
    for name in methods(root)? {
        for receiver in RECEIVERS {
            for arg in args {
                let import = if receiver.contains("vizor") { "import vizor\n" } else { "" };
                out.push(Program {
                    origin: format!("{receiver}.{name}({arg})"),
                    source: format!(
                        "{import}struct P {{ x: i64 }}\nlet x = {receiver}; let r = x.{name}({arg}); print(r); print(x);"
                    ),
                });
            }
        }
    }
    Ok(out)
}

/// Every cast of every kind of value.
pub fn casts() -> Vec<Program> {
    let values = RECEIVERS.iter().chain(&["0", "0.0", "-1.5", "1e300", "0.0 / 0.0", "false", "\"5\""]);
    values
        .flat_map(|value| CASTS.iter().map(move |target| (value, target)))
        .map(|(value, target)| Program {
            origin: format!("{value} as {target}"),
            source: format!("import vizor\nstruct P {{ x: i64 }}\nlet x = {value}; print(x as {target});"),
        })
        .collect()
}

fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for path in entries.flatten().map(|e| e.path()) {
        let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        if path.is_dir() {
            if !name.starts_with('.') && name != "target" && name != "node_modules" {
                files(&path, out);
            }
        } else if name.ends_with(".cjcl") || name.ends_with(".rs") {
            out.push(path);
        }
    }
}

/// All programs, in the same order each time, and how many are left out because of [`NOT_RUN`].
pub fn programs(root: &Path) -> Result<(Vec<Program>, usize), String> {
    let mut paths = Vec::new();
    files(root, &mut paths);
    paths.sort();
    let (mut out, mut seen, mut left_out) = (Vec::new(), BTreeSet::new(), 0);
    for path in paths {
        let origin = path.strip_prefix(root).unwrap_or(&path).to_string_lossy().replace('\\', "/");
        let text = String::from_utf8_lossy(&std::fs::read(&path).map_err(|e| format!("{origin}: {e}"))?).into_owned();
        let found = if origin.ends_with(".cjcl") {
            vec![text]
        } else {
            // In a format string, `{{` stands for `{`.
            let program = |x: &String| ["fn ", "let ", "print(", "return "].iter().any(|w| x.contains(w));
            literals(&text)
                .into_iter()
                .filter(program)
                .flat_map(|x| [x.replace("{{", "{").replace("}}", "}"), x])
                .collect()
        };
        for source in found {
            if seen.insert(source.clone()) {
                if safe(&source) {
                    out.push(Program { origin: origin.clone(), source });
                } else {
                    left_out += 1;
                }
            }
        }
    }
    for name in builtins(root)? {
        for arg in BUILTIN_ARGS {
            out.push(Program {
                origin: format!("{name}({arg})"),
                source: format!("let r = {name}({arg}); print(r);"),
            });
        }
    }
    out.extend(method_calls(root, METHOD_ARGS)?);
    out.extend(casts());
    Ok((out, left_out))
}

/// The lines printed, and the result or the error.
type Seen = (Vec<String>, String);

fn guard(run: impl FnOnce() -> Seen) -> Seen {
    catch_unwind(AssertUnwindSafe(run)).unwrap_or_else(|p| {
        let text = p.downcast_ref::<String>().cloned().or(p.downcast_ref::<&str>().map(|x| x.to_string()));
        (Vec::new(), format!("panic: {}", text.unwrap_or_default()))
    })
}

fn eval(program: &cjc_ast::Program) -> Seen {
    guard(|| {
        let mut e = cjc_eval::Interpreter::new(42);
        let result = e.exec(program);
        (std::mem::take(&mut e.output), result.map_or_else(|e| format!("error: {e}"), |v| format!("result: {v}")))
    })
}

fn mir(program: &cjc_ast::Program) -> Seen {
    guard(|| {
        let mut mir = cjc_mir_exec::lower_to_mir(program);
        cjc_mir::escape::annotate_program(&mut mir);
        let mut e = cjc_mir_exec::MirExecutor::new(42);
        e.scan_ast_imports(program);
        let result = e.exec(&mir);
        (std::mem::take(&mut e.output), result.map_or_else(|e| format!("error: {e}"), |v| format!("result: {v}")))
    })
}

/// `None` if the text is not a program or does not give the same result twice; otherwise whether
/// the executors agree, and both results if not. Call it on a deep stack.
pub fn compare(source: &str) -> Option<Result<(), String>> {
    let parsed = catch_unwind(|| cjc_parser::parse_source(source)).ok()?;
    let (program, errors) = parsed;
    if errors.has_errors() || program.declarations.is_empty() {
        return None;
    }
    let (a, b) = (eval(&program), mir(&program));
    if a == b {
        return Some(Ok(()));
    }
    if eval(&program) != a {
        return None;
    }
    let show = |(lines, end): &Seen| {
        let tail: Vec<&str> = lines.iter().rev().take(3).rev().map(String::as_str).collect();
        format!("{} lines, last {:?}, {end}", lines.len(), tail).chars().take(300).collect::<String>()
    };
    Some(Err(format!("  cjc-eval: {}\n  MIR:      {}", show(&a), show(&b))))
}

/// Compare the programs `from`, `from + step`, .. and append a line for each to `report`. In a
/// file, because the programs write to stdout.
fn work(root: &Path, report: &Path, from: usize, step: usize) -> Result<bool, String> {
    use std::io::Write;
    let (all, _) = programs(root)?;
    let mut out = std::fs::OpenOptions::new().append(true).create(true).open(report).map_err(|e| e.to_string())?;
    std::panic::set_hook(Box::new(|_| {}));
    with_deep_stack(|| {
        for i in (from..all.len()).step_by(step) {
            let mut say = |line: String| out.write_all(line.as_bytes()).map_err(|e| e.to_string());
            say(format!("start {i}\n"))?;
            match compare(&all[i].source) {
                None => say("skip\n".into())?,
                Some(Ok(())) => say("same\n".into())?,
                Some(Err(text)) => say(format!("DIFFERENT {i}\n{text}\n"))?,
            }
        }
        Ok(false)
    })
}

/// One part of the programs, in processes of its own: a program may crash or never end.
fn part(root: &Path, dir: &Path, k: usize, jobs: usize, total: usize) -> Result<(String, Vec<usize>), String> {
    let report = dir.join(format!("part{k}.txt"));
    std::fs::write(&report, "").map_err(|e| e.to_string())?;
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let (mut from, mut stuck) = (k, Vec::new());
    loop {
        let mut child = Command::new(&exe)
            .args(["sweep", "--worker"])
            .args([root, &report])
            .args([from.to_string(), jobs.to_string()])
            .current_dir(dir)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| e.to_string())?;
        let (mut size, mut since) = (0, Instant::now());
        let done = loop {
            if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
                break status.success();
            }
            let now = std::fs::metadata(&report).map_or(0, |m| m.len());
            if now != size {
                (size, since) = (now, Instant::now());
            } else if since.elapsed() > PATIENCE {
                let _ = child.kill();
                let _ = child.wait();
                break false;
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        let text = String::from_utf8_lossy(&std::fs::read(&report).map_err(|e| e.to_string())?).into_owned();
        if done {
            return Ok((text, stuck));
        }
        let last = text.lines().rev().find_map(|l| l.strip_prefix("start ")).and_then(|n| n.parse().ok());
        let last: usize = last.filter(|n| *n >= from).ok_or("a worker did not start")?;
        stuck.push(last);
        from = last + jobs;
        if from >= total {
            return Ok((text, stuck));
        }
    }
}

/// `sweep [ROOT]`. True if the executors disagree somewhere.
pub fn main(args: &[String]) -> Result<bool, String> {
    if let [flag, root, report, from, step] = args {
        if flag == "--worker" {
            let number = |x: &String| x.parse::<usize>().map_err(|e| e.to_string());
            return work(Path::new(root), Path::new(report), number(from)?, number(step)?);
        }
    }
    let root = match args {
        [] => PathBuf::from("."),
        [root] if !root.starts_with("--") => PathBuf::from(root),
        _ => return Err("sweep [ROOT]".into()),
    };
    let root = root.canonicalize().map_err(|e| e.to_string())?;
    let (all, left_out) = programs(&root)?;
    let jobs = std::thread::available_parallelism().map_or(1, |n| n.get() / 2).clamp(1, 6);
    // Own directory, in case a program writes a file after all.
    let dir = std::env::temp_dir().join(format!("cjc-sweep-{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let parts: Vec<_> = std::thread::scope(|s| {
        let run = |k| {
            let (root, dir, total) = (&root, &dir, all.len());
            s.spawn(move || part(root, dir, k, jobs, total))
        };
        let handles: Vec<_> = (0..jobs).map(run).collect();
        handles.into_iter().map(|h| h.join().unwrap_or(Err("a thread failed".into()))).collect()
    });
    let _ = std::fs::remove_dir_all(&dir);
    let (mut same, mut skipped, mut different) = (0, 0, 0);
    for part in parts {
        let (text, stuck) = part?;
        let mut lines = text.lines();
        while let Some(line) = lines.next() {
            match line {
                "same" => same += 1,
                "skip" => skipped += 1,
                _ => {
                    let Some(i) = line.strip_prefix("DIFFERENT ").and_then(|i| i.parse::<usize>().ok()) else { continue };
                    different += 1;
                    let start: String = all[i].source.chars().take(200).collect();
                    println!("{}\n{}\n{}", all[i].origin, start, lines.by_ref().take(2).collect::<Vec<_>>().join("\n"));
                }
            }
        }
        for i in stuck {
            println!("not compared, it crashed or takes too long: {}", all[i].origin);
        }
    }
    println!(
        "{} programs: {same} same, {different} different; {skipped} are no program or not repeatable; \
         {left_out} more left out, they may write files or depend on the machine",
        all.len()
    );
    Ok(different > 0)
}
