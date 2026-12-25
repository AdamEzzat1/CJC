//! Searches for a formula that computes the same function with less rounding error or fewer
//! operations (DAPP Phase 6 step 2, `docs/program/PHASE6-DESIGN.md`).
//!
//! A candidate is a [`Formula`]: data that this crate interprets with CJC's own math
//! functions. New ones come from [`rules`], identities of real numbers, and from [`fraction`],
//! which collects like terms, applied to a random place. Rounding breaks both, and nobody has
//! to trust them: every candidate is scored against a high-precision reference ([`target`]).

pub mod expr;
pub mod fraction;
pub mod rules;
pub mod search;
pub mod target;

pub use expr::{Expr, Formula};
