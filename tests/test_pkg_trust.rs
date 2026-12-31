//! What is a declared level still worth? (Run 2, step A3; `effective_trust` in
//! `crates/cjc-cli/src/pkg/certificate.rs`.)

use std::collections::BTreeMap;

use cjc_cli::pkg::certificate::{effective_trust, Certificate, Kind, Now};
use cjc_cli::pkg::manifest::Trust::{self, *};

fn map(name: &str, hash: &str) -> BTreeMap<String, String> {
    BTreeMap::from([(name.to_string(), hash.to_string())])
}

/// A certificate for `m.f` that fits `now()`.
fn cert(kind: Kind) -> Certificate {
    Certificate {
        kind,
        functions: map("m.f", "code"),
        runtime_hash: "runtime".into(),
        tool: "cjcl".into(),
        evidence: format!("certs/{}", kind.name()),
        evidence_hash: "evidence".into(),
        result_hash: "result".into(),
        theorems: Vec::new(),
    }
}

fn now() -> Now {
    let evidence = Kind::ALL.iter().map(|k| (format!("certs/{}", k.name()), "evidence".to_string())).collect();
    Now { functions: map("m.f", "code"), runtime_hash: "runtime".into(), evidence }
}

fn worth(declared: Trust, now: &Now, certificates: &[Certificate]) -> Trust {
    effective_trust("m.f", declared, now, certificates)
}

fn tested() -> Vec<Certificate> {
    vec![cert(Kind::Parity), cert(Kind::Tests)]
}

#[test]
fn valid_evidence_keeps_the_level() {
    assert_eq!(worth(Tested, &now(), &tested()), Tested);
    let with = |kind| [tested(), vec![cert(kind)]].concat();
    assert_eq!(worth(Checked, &now(), &with(Kind::Scholium)), Checked);
    assert_eq!(worth(Bounded, &now(), &with(Kind::Bound)), Bounded);
    // Without a comparison with other results, nothing else counts.
    let repeated = [cert(Kind::Parity), cert(Kind::Replay), cert(Kind::Bound)];
    assert_eq!(worth(Bounded, &now(), &repeated), Unverified);
}

#[test]
fn no_evidence_is_worth_nothing() {
    for declared in Trust::DECLARED {
        assert_eq!(worth(declared, &now(), &[]), Unverified);
        assert_eq!(worth(declared, &now(), &[cert(Kind::Parity)]), Unverified);
    }
}

#[test]
fn a_changed_function_loses_everything() {
    let mut now = now();
    now.functions = map("m.f", "new code");
    let all = Kind::ALL.map(cert);
    for declared in Trust::DECLARED {
        assert_eq!(worth(declared, &now, &all), Unverified);
    }
}

/// Decision 3 of the design.
#[test]
fn a_changed_runtime_loses_everything() {
    let mut now = now();
    now.runtime_hash = "new runtime".into();
    assert_eq!(worth(Tested, &now, &tested()), Unverified);
}

#[test]
fn changed_or_missing_evidence_does_not_count() {
    let mut changed = now();
    changed.evidence.insert("certs/tests".into(), "new evidence".into());
    assert_eq!(worth(Tested, &changed, &tested()), Unverified);
    let mut missing = now();
    missing.evidence.remove("certs/tests");
    assert_eq!(worth(Tested, &missing, &tested()), Unverified);
}

/// One old certificate takes away only the levels that need it.
#[test]
fn the_rest_of_the_evidence_still_counts() {
    let mut old = cert(Kind::Scholium);
    old.functions = map("m.f", "old code");
    assert_eq!(worth(Checked, &now(), &[tested(), vec![old]].concat()), Tested);
    let mut old = cert(Kind::Replay);
    old.runtime_hash = "old runtime".into();
    let certificates = [cert(Kind::Parity), old, cert(Kind::Tests)];
    assert_eq!(worth(Tested, &now(), &certificates), Tested, "no level needs `replay`");
}

#[test]
fn a_certificate_of_another_function_does_not_count() {
    let mut other = cert(Kind::Tests);
    other.functions = map("m.g", "code");
    assert_eq!(worth(Tested, &now(), &[cert(Kind::Parity), other]), Unverified);
}

/// A function that no longer exists has no hash. That is not "the same as in the certificate".
#[test]
fn a_function_without_code_is_worth_nothing() {
    let mut now = now();
    now.functions.clear();
    assert_eq!(worth(Tested, &now, &tested()), Unverified);
    let mut empty = tested();
    empty.iter_mut().for_each(|c| c.functions.clear());
    assert_eq!(worth(Tested, &now, &empty), Unverified);
}

#[test]
fn the_result_is_never_more_than_declared() {
    let all = Kind::ALL.map(cert);
    assert_eq!(worth(Tested, &now(), &all), Tested);
    assert_eq!(worth(Checked, &now(), &all), Checked);
    // Nothing here supports Proven-Code; the strongest level below it is left.
    assert_eq!(worth(ProvenCode, &now(), &all), ProvenModel);
}
