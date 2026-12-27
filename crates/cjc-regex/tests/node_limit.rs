//! RGX-1: the early check refuses exactly the patterns that the check at the
//! end refused. The limit is 65,536 nodes, with the final `Accept` node.

use cjc_regex::{is_match, regex_explain};

fn nodes(pattern: &str) -> Result<usize, String> {
    let text = regex_explain(pattern, "")?;
    let line = text.lines().find(|l| l.contains("Nodes")).unwrap();
    Ok(line.rsplit(' ').next().unwrap().parse().unwrap())
}

#[test]
fn rgx1_the_limit_itself_is_allowed() {
    // An empty group is one node, `a` is two, `Accept` is one.
    assert_eq!(nodes("(?:){65535}"), Ok(65536));
    assert!(nodes("(?:){65536}").is_err());
    assert_eq!(nodes("a{32767}(?:)"), Ok(65536));
    assert!(nodes("a{32768}").is_err());
    // The last copy just fits; there would be no room for one more.
    assert_eq!(nodes("(?:)a{32767}"), Ok(65536));
    // The copies fit, but what follows them does not.
    assert!(nodes("a{32767}(?:)(?:)").is_err());
}

#[test]
fn rgx1_optional_and_open_repeats_have_the_same_limit() {
    // Each optional copy of `a` is four nodes; three more nodes around them,
    // and the original of `a`, which is not used, is two.
    assert_eq!(nodes("a{0,16383}"), Ok(65536));
    assert!(nodes("a{0,16384}").is_err());
    // `{n,}` is n copies, one for the loop, a split and an end.
    assert_eq!(nodes("a{32765,}"), Ok(65535));
    assert!(nodes("a{32766,}").is_err());
}

#[test]
fn rgx1_large_repeats_below_the_limit_still_match() {
    let text = "a".repeat(5000);
    assert!(is_match("^a{5000}$", "", text.as_bytes()));
    assert!(!is_match("^a{5001}$", "", text.as_bytes()));
    assert!(is_match("^(?:a{10}){500}$", "", text.as_bytes()));
}
