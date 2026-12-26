//! A search for rewrite rules (DAPP Phase 6 step 4, `docs/program/PHASE6-DESIGN.md`).
//!
//! 1. [`search::enumerate`] builds every small term and groups the terms that give the same result
//!    on all sample inputs.
//! 2. [`search::select`] keeps the equalities that do not follow from smaller ones.
//! 3. `oracles/rule_cert.py` asks Z3 for a counterexample to each. Only that proves a rule.
//!
//! Two sides of a rule must agree on more than the value. An operand can be a call that prints or
//! fails, so the rule also needs the same operands evaluated in the same order, or the condition
//! that those operands are pure. [`term::Term::run`] therefore records which variables it reads.

pub mod search;
pub mod term;
pub mod uses;
