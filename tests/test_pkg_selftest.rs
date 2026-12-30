//! `cjcl pkg selftest` (Run 2, step A6; journal 0106), and whether it would notice a bad checker.

use std::path::Path;
use std::process::Command;

use cjc_cli::pkg::selftest::{report, run, Outcome};
use cjc_cli::pkg::tools;

fn cjcl(args: &[&str]) -> (i32, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_cjcl")).arg("pkg").args(args).output().unwrap();
    (out.status.code().unwrap(), String::from_utf8(out.stdout).unwrap() + &String::from_utf8(out.stderr).unwrap())
}

/// The real `cjcl`; in a test, `current_exe` is the test.
fn real(args: &[&str], folder: &Path, cache: &Path) -> Result<(i32, String), String> {
    let mut command = Command::new(env!("CARGO_BIN_EXE_cjcl"));
    let out = command.arg("pkg").args(args).arg(folder).env("CJC_CACHE_DIR", cache).output().unwrap();
    let text = |bytes: Vec<u8>| String::from_utf8(bytes).unwrap();
    Ok((out.status.code().unwrap(), text(out.stdout) + &text(out.stderr)))
}

#[test]
fn every_damaged_library_is_refused() {
    let (code, out) = cjcl(&["selftest"]);
    let missing = usize::from(tools::lean().is_err());
    let last = format!("14 cases: {} refused, {missing} not run, 0 wrong\n", 14 - missing);
    assert!(code == 0 && out.ends_with(&last), "{out}");
    // Nothing else is printed, also not by the programs that the cases run.
    assert!(out.starts_with(" 1. a proof file") && out.lines().count() == 15, "{out}");
    assert_eq!(cjcl(&["selftest", "--require-tools"]).0, missing as i32);
    assert_eq!(cjcl(&["selftest", "folder"]).0, 2);
}

/// A checker that accepts everything: every case that uses it fails.
#[test]
fn a_checker_that_accepts_everything_is_noticed() {
    let all = run(&|args, folder, cache| match args[0] {
        "verify" => {
            // The commands that prepare a case still have to work.
            real(args, folder, cache).map(|(_, text)| (0, text))
        }
        _ => real(args, folder, cache),
    })
    .unwrap();
    for (at, (what, outcome)) in all.iter().enumerate() {
        match at {
            // This case compares outputs without starting `cjcl`.
            12 => assert_eq!(outcome, &Outcome::Refused, "{what}"),
            1 if tools::lean().is_err() => assert!(matches!(outcome, Outcome::NotRun(_)), "{what}"),
            _ => assert_eq!(outcome, &Outcome::Accepted, "{what}"),
        }
    }
    let (text, fine) = report(&all, false);
    assert!(!fine && text.contains("2. ") && text.contains(": ACCEPTED\n"), "{text}");
}

/// A checker that refuses everything is no better.
#[test]
fn a_checker_that_refuses_everything_is_noticed() {
    let e = run(&|args, folder, cache| match args[0] {
        "verify" => Ok((1, "no".into())),
        _ => real(args, folder, cache),
    });
    assert_eq!(e.unwrap_err(), "the undamaged library is refused by verify: no");
    // It accepts the good library, and refuses all others without saying why.
    let all = run(&|args, folder, cache| match args[0] {
        "verify" if !folder.to_string_lossy().contains("good") => Ok((1, "no".into())),
        _ => real(args, folder, cache),
    });
    // The last case needs a real `verify` that fills the cache, so the test itself cannot work.
    assert!(all.unwrap_err().starts_with("case 14, a cache entry with an invented result and another key: "));
}

#[test]
fn the_report_counts() {
    let all = [
        ("a", Outcome::Refused),
        ("b", Outcome::OtherReason("no".into())),
        ("c", Outcome::NotRun("no lean".into())),
        ("d", Outcome::Accepted),
    ];
    let (text, fine) = report(&all, false);
    assert!(!fine);
    let lines = [" 1. a: refused", " 2. b: REFUSED FOR ANOTHER REASON (no)", " 3. c: NOT RUN (no lean)", " 4. d: ACCEPTED"];
    assert_eq!(text, format!("{}\n4 cases: 1 refused, 1 not run, 2 wrong\n", lines.join("\n")));
    assert_eq!((report(&all[..1], true).1, report(&all[..2], false).1), (true, false));
    let skipped = [all[0].clone(), all[2].clone()];
    assert_eq!((report(&skipped, false).1, report(&skipped, true).1), (true, false));
    assert!(!report(&[], false).1);
}
