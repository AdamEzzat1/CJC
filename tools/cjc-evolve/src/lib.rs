//! A small evolutionary search engine. It knows nothing about what it searches.
//!
//! - [`Genome`]: a candidate, as data.
//! - [`Mutator`]: makes a candidate from parents. [`Proposals`] reads them from a text, for
//!   example one that an LLM wrote.
//! - [`Evaluator`]: scores a candidate or rejects it with a tier and a reason.
//! - [`Selector`]: decides who survives and who becomes a parent: [`Nsga2`], [`MapElites`],
//!   [`Lexicase`].
//! - [`Search`] runs them; [`islands`] runs several searches that exchange members.
//!
//! **Reproducible:** with a deterministic evaluator, the same seed gives the same candidates, the
//! same survivors and the same log at any thread count. Candidates are made one after another,
//! only their evaluation runs in parallel, and results are taken in the order of the candidates.
//!
//! Design: `docs/program/PHASE6-DESIGN.md`.

mod pareto;
mod rng;
mod search;
mod select;

pub use pareto::{crowding, dominates, first_front, fronts};
pub use rng::Rng;
pub use search::{islands, Entry, Search};
pub use select::{Lexicase, MapElites, Nsga2, Selector};

/// A candidate. The order is only used to recognise duplicates and to break ties, so any
/// total order will do.
pub trait Genome: Clone + Ord + Send + Sync {
    /// One line for the log, from which a person can rebuild the candidate.
    fn text(&self) -> String;
}

/// Smaller is better, everywhere.
#[derive(Debug, Clone, PartialEq)]
pub struct Fitness {
    /// What the search trades off, such as error and cost.
    pub objectives: Vec<f64>,
    /// One error per test case, for [`Lexicase`]; may be empty.
    pub cases: Vec<f64>,
    /// The kind of behaviour, for [`MapElites`]; may be empty.
    pub cell: Vec<u32>,
}

impl Fitness {
    pub fn new(objectives: Vec<f64>) -> Fitness {
        Fitness { objectives, cases: vec![], cell: vec![] }
    }
}

/// Why a candidate is out. There is no way back in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reject {
    /// The stage of evaluation that refused it, from 1.
    pub tier: u8,
    pub reason: String,
}

impl Reject {
    pub fn new(tier: u8, reason: impl Into<String>) -> Reject {
        Reject { tier, reason: reason.into() }
    }
}

pub trait Mutator<G> {
    fn name(&self) -> &str;
    /// A new candidate, or `None` if there is none from these parents. `parents` holds two
    /// members, or none while the population is empty.
    fn propose(&mut self, parents: &[&G], rng: &mut Rng) -> Option<Result<G, Reject>>;
}

/// `Sync`, because candidates are scored in parallel.
pub trait Evaluator<G>: Sync {
    fn evaluate(&self, genome: &G) -> Result<Fitness, Reject>;
}

impl<G, F: Fn(&G) -> Result<Fitness, Reject> + Sync> Evaluator<G> for F {
    fn evaluate(&self, genome: &G) -> Result<Fitness, Reject> {
        self(genome)
    }
}

/// A candidate that passed, with its score.
#[derive(Debug, Clone, PartialEq)]
pub struct Scored<G> {
    pub genome: G,
    pub fitness: Fitness,
}

/// Candidates from a text, one per line; empty lines and lines starting with `#` are skipped.
/// The text is only data: a line that does not parse is a tier 1 reject.
pub struct Proposals<P> {
    name: String,
    lines: std::vec::IntoIter<String>,
    parse: P,
}

impl<P> Proposals<P> {
    pub fn new(name: &str, text: &str, parse: P) -> Proposals<P> {
        let lines: Vec<String> =
            text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).map(String::from).collect();
        Proposals { name: name.into(), lines: lines.into_iter(), parse }
    }
}

impl<G, P: Fn(&str) -> Result<G, String>> Mutator<G> for Proposals<P> {
    fn name(&self) -> &str {
        &self.name
    }
    fn propose(&mut self, _: &[&G], _: &mut Rng) -> Option<Result<G, Reject>> {
        let line = self.lines.next()?;
        Some((self.parse)(&line).map_err(|e| Reject::new(1, format!("does not parse: {e}: {line}"))))
    }
}
