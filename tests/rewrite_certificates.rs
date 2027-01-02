//! DAPP Phase 4 step 4: every rule the `"egraph"` pass applies has a certificate, and every
//! certificate is for a rule the pass applies.
//!
//! `tests/refs/rewrite_certificates.jsonl` is the output of Scholium's
//! `tools/smt/rewrite_cert.py` over `specs/rewrite/*.json` (one Z3 record per rule form and
//! per kind of `x` its condition admits). Regenerate it there when the rule table changes:
//!   python -I tools/smt/rewrite_cert.py --revision <cjc sha> specs/rewrite/*.json
//! In Scholium's model whole numbers wrap around. In CJC they overflow with an error since 2027-01;
//! `oracles/rule_cert.py`, which CI runs, models that and proves the same rules again. The Int form of
//! R14 no longer holds, so its record was taken out of the file.
//! Z3 is pinned in `oracles/teachers.lock.json` (`z3`); the Lean proofs of the ring and Bool
//! identities are in Scholium's `lean/ScholiumProofs/Rewrite.lean`.

use std::collections::{BTreeMap, BTreeSet};

fn field<'a>(line: &'a str, key: &str) -> &'a str {
    // The records are flat enough that the first `"key": "value"` is the record's own.
    let pat = format!("\"{key}\": \"");
    let start = line.find(&pat).unwrap_or_else(|| panic!("no {key} in {line}")) + pat.len();
    &line[start..start + line[start..].find('"').unwrap()]
}

#[test]
fn every_rule_has_a_passing_certificate_and_no_certificate_is_orphaned() {
    let text = include_str!("refs/rewrite_certificates.jsonl");
    let mut kinds: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let op = field(line, "op").strip_prefix("rewrite::").expect("a rewrite record").to_string();
        assert_eq!(field(line, "verdict"), "pass", "{op}: {line}");
        assert!(line.contains("\"check\": \"rewrite_certificate\""), "{op}");
        assert!(line.contains("\"result\": \"unsat\""), "{op}: a proof is `unsat` (no counterexample)");
        kinds.entry(op).or_default().insert(field(line, "case").to_string());
    }
    let rules: BTreeSet<String> = cjc_mir::egraph_pass::rules().iter().map(|r| r.name.clone()).collect();
    let certified: BTreeSet<String> = kinds.keys().cloned().collect();
    assert_eq!(
        rules.difference(&certified).collect::<Vec<_>>(),
        Vec::<&String>::new(),
        "rules applied without a certificate"
    );
    assert_eq!(
        certified.difference(&rules).collect::<Vec<_>>(),
        Vec::<&String>::new(),
        "certificates for rules the pass does not have"
    );
    // A rule whose condition admits Int and Float needs both certified: Float is where the
    // traps are (-0.0, NaN, rounding).
    for numeric in ["R2 x-0", "R4 x*1", "R4 1*x", "R6 x/1", "R9 x*2"] {
        assert_eq!(kinds[numeric].len(), 2, "{numeric}: {:?}", kinds[numeric]);
    }
    assert_eq!(kinds["R14 --x"], BTreeSet::from(["x: float".to_string()]), "`-` fails for the smallest Int");
}
