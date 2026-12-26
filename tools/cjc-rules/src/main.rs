use std::collections::BTreeSet;
use std::process::ExitCode;

use cjc_rules::search::{candidates, counterexamples, enumerate, follows, literals, samples, select, Rule};
use cjc_rules::uses::{count, Uses};

const USAGE: &str = "\
usage:
  cjc-rules search [--nodes N] [--saving] [--inputs FILE]    rules of up to N nodes (3), smallest first
  cjc-rules follow RULES FROM                                the rules of one file that do not follow from another
  cjc-rules uses RULES FILE.cjcl ...                         where the rules could apply in programs

`search` prints equalities that held on samples. `oracles/rule_cert.py` proves or refutes them; its
output is an `--inputs` file, whose counterexamples become samples. `--saving` leaves out the rules
between terms of equal cost, which are still used to derive others.";

fn read(path: &str) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))
}

/// One rule per line, also in the output of `rule_cert.py`, of which only the proved ones count.
fn rules(path: &str) -> Result<Vec<Rule>, String> {
    let text = read(path)?;
    let lines = text.lines().filter(|l| !l.is_empty() && !l.starts_with('#'));
    lines
        .filter(|l| !l.starts_with("refuted") && !l.starts_with("unknown"))
        .map(|l| Rule::parse(l.strip_prefix("proved | ").unwrap_or(l)))
        .collect()
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::from(2)
        }
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    match words[..] {
        ["search", ref rest @ ..] => {
            let (mut nodes, mut saving, mut inputs) = (3, false, samples(1));
            let mut it = rest.iter();
            while let Some(&flag) = it.next() {
                match flag {
                    "--nodes" => nodes = it.next().and_then(|n| n.parse().ok()).ok_or("--nodes needs a number")?,
                    "--saving" => saving = true,
                    "--inputs" => inputs.extend(counterexamples(&read(it.next().ok_or("--inputs needs a file")?)?)),
                    _ => return Err(format!("unknown option {flag}\n{USAGE}")),
                }
            }
            let groups = enumerate(nodes, &literals(), &inputs);
            let all = candidates(&groups, 3, &inputs);
            let kept = select(&all);
            println!("# {} terms, {} groups, {} equalities, {} rules, {} samples", groups.built, groups.groups.len(), all.len(), kept.len(), inputs.len());
            kept.iter().filter(|r| !saving || r.saves() > 0).for_each(|r| println!("{r}"));
            Ok(())
        }
        ["follow", a, b] => {
            let (a, b) = (rules(a)?, rules(b)?);
            let open: Vec<&Rule> = a.iter().filter(|r| !follows(r, &b)).collect();
            open.iter().for_each(|r| println!("{r}"));
            println!("# {} of {} follow", a.len() - open.len(), a.len());
            Ok(())
        }
        ["uses", path, ref files @ ..] if !files.is_empty() => {
            let rules = rules(path)?;
            let (mut uses, mut skipped) = (Uses::default(), 0);
            for f in files.iter().collect::<BTreeSet<_>>() {
                let (program, diags) = cjc_parser::parse_source(&read(f)?);
                if diags.has_errors() {
                    skipped += 1;
                    continue;
                }
                count(&program, &rules, &mut uses);
            }
            println!("# {} files, {skipped} of them do not parse; {} operators", files.len(), uses.operators);
            println!("# places where a rule applies: {} today, at most {} if all kinds were known", uses.places.0, uses.places.1);
            let mut rows: Vec<_> = uses.rules.iter().zip(&rules).filter(|(u, _)| u.1 > 0).collect();
            rows.sort_by_key(|(u, r)| (std::cmp::Reverse(u.1), *r));
            rows.iter().for_each(|(u, r)| println!("{:5} {:5}  {r}", u.0, u.1));
            Ok(())
        }
        _ => Err(USAGE.into()),
    }
}
