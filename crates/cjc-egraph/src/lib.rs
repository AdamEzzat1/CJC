//! A deterministic e-graph for CJC-Lang (DAPP Phase 4, ADR-0062).
//!
//! An e-graph stores many equal expressions at once. Each **e-class** is a set of
//! **e-nodes** (an operator applied to child e-classes) that are known to be equal.
//! Rewrites only *add* equalities, so the order in which they fire does not change
//! what is finally known; the cheapest equal expression is chosen at the end.
//!
//! The parts:
//! - hash-consing: [`EGraph::add`] returns the existing id for a node already present;
//! - union-find: [`EGraph::union`] merges classes, the smaller id staying the representative;
//! - rebuild: [`EGraph::rebuild`] restores congruence (`a ≡ b` implies `f(a) ≡ f(b)`);
//! - bounded saturation: [`saturate`] with iteration and node limits, never time;
//! - extraction: [`extract`] picks the cheapest node per class, ties broken by node order;
//! - explanations: every union records why, and [`EGraph::explain`] returns the chain.
//!
//! Determinism: every map is a `BTreeMap`, matches are collected in class-id order, and
//! no decision depends on hashing, addresses or time. No dependencies.
//!
//! References, read and not depended on: egg (Willsey et al., POPL 2021) and Cranelift's
//! aegraphs.

mod egraph;
mod extract;
mod rewrite;

pub use egraph::{EClass, EGraph, Id, Node, Step, Why};
pub use extract::{extract, AstSize, Cost, RecExpr};
pub use rewrite::{saturate, Limits, Pattern, Report, Rewrite, Stop, Subst};
