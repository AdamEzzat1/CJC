use std::collections::BTreeSet;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::{Evaluator, Fitness, Genome, Mutator, Reject, Rng, Scored, Selector};

/// What happened to one candidate. The log holds every one of them, accepted or not.
#[derive(Debug, Clone, PartialEq)]
pub struct Entry {
    pub generation: usize,
    pub mutator: String,
    /// The candidate's text; empty if it did not parse.
    pub genome: String,
    pub outcome: Result<Fitness, Reject>,
}

pub struct Search<G, S> {
    pub selector: S,
    rng: Rng,
    seen: BTreeSet<G>,
    log: Vec<Entry>,
    generation: usize,
    evaluated: usize,
}

impl<G: Genome, S: Selector<G>> Search<G, S> {
    pub fn new(seed: u64, selector: S) -> Search<G, S> {
        Search { selector, rng: Rng::new(seed), seen: BTreeSet::new(), log: Vec::new(), generation: 0, evaluated: 0 }
    }

    pub fn log(&self) -> &[Entry] {
        &self.log
    }

    /// How often the evaluator ran. This is the budget to compare searches by.
    pub fn evaluated(&self) -> usize {
        self.evaluated
    }

    /// One generation: `size` proposals, scored on `threads` threads. Returns how many
    /// candidates passed.
    pub fn generation(
        &mut self,
        mutator: &mut impl Mutator<G>,
        evaluator: &impl Evaluator<G>,
        size: usize,
        threads: usize,
    ) -> usize {
        let mut fresh = Vec::new();
        // Where each fresh candidate's entry is, as its outcome comes later.
        let mut entries = Vec::new();
        for _ in 0..size {
            let parents: Vec<&G> =
                (0..2).filter_map(|_| self.selector.parent(&mut self.rng)).map(|s| &s.genome).collect();
            let Some(proposal) = mutator.propose(&parents, &mut self.rng) else { continue };
            let (genome, outcome) = match proposal {
                Err(r) => (String::new(), Err(r)),
                Ok(g) => {
                    let text = g.text();
                    if self.seen.insert(g.clone()) {
                        entries.push(self.log.len());
                        fresh.push(g);
                    }
                    // Replaced below for a fresh candidate.
                    (text, Err(Reject::new(1, "seen before")))
                }
            };
            self.log.push(Entry { generation: self.generation, mutator: mutator.name().into(), genome, outcome });
        }
        let outcomes = evaluate_all(&fresh, evaluator, threads);
        self.evaluated += fresh.len();
        let mut passed = Vec::new();
        for ((genome, entry), outcome) in fresh.into_iter().zip(entries).zip(outcomes) {
            if let Ok(fitness) = &outcome {
                passed.push(Scored { genome, fitness: fitness.clone() });
            }
            self.log[entry].outcome = outcome;
        }
        let n = passed.len();
        self.selector.update(passed, &mut self.rng);
        self.generation += 1;
        n
    }
}

/// Outcomes in the order of `genomes`, whatever the threads do.
fn evaluate_all<G: Genome>(genomes: &[G], evaluator: &impl Evaluator<G>, threads: usize) -> Vec<Result<Fitness, Reject>> {
    let next = AtomicUsize::new(0);
    let worker = || {
        let mut done = Vec::new();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some(g) = genomes.get(i) else { return done };
            done.push((i, evaluate(g, evaluator)));
        }
    };
    let mut done: Vec<(usize, Result<Fitness, Reject>)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads.clamp(1, genomes.len().max(1))).map(|_| s.spawn(worker)).collect();
        handles.into_iter().flat_map(|h| h.join().expect("panics are caught")).collect()
    });
    done.sort_by_key(|(i, _)| *i);
    done.into_iter().map(|(_, r)| r).collect()
}

fn evaluate<G>(genome: &G, evaluator: &impl Evaluator<G>) -> Result<Fitness, Reject> {
    let fitness = catch_unwind(AssertUnwindSafe(|| evaluator.evaluate(genome)))
        .unwrap_or_else(|_| Err(Reject::new(1, "the evaluator panicked")))?;
    // No order holds for NaN, so it could win by accident.
    if fitness.objectives.iter().chain(&fitness.cases).any(|x| x.is_nan()) {
        return Err(Reject::new(1, "the score is NaN"));
    }
    Ok(fitness)
}

/// Copy the first `count` members of every search to the next one, in a ring. Between two calls
/// the searches are independent, so they explore different regions.
pub fn islands<G: Genome, S: Selector<G>>(searches: &mut [Search<G, S>], count: usize) {
    let leaving: Vec<Vec<Scored<G>>> =
        searches.iter().map(|s| s.selector.members().into_iter().take(count).cloned().collect()).collect();
    let n = searches.len();
    for (from, group) in leaving.into_iter().enumerate() {
        let to = &mut searches[(from + 1) % n];
        // A search takes in nothing it has seen, as for its own candidates.
        let group = group.into_iter().filter(|s| to.seen.insert(s.genome.clone())).collect();
        to.selector.update(group, &mut to.rng);
    }
}
