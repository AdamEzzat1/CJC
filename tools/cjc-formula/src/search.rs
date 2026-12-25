use cjc_evolve::{islands, Entry, Lexicase, MapElites, Mutator, Nsga2, Reject, Rng, Scored, Search, Selector};

use crate::rules::rewrite;
use crate::target::{score, Point};
use crate::Formula;

/// Apply up to `most` rules to one branch; or make, mix or drop a branch.
pub struct Rewriter {
    pub start: Formula,
    pub most: usize,
}

fn rewrites(f: &Formula, times: usize, rng: &mut Rng) -> Formula {
    let mut f = f.clone();
    for _ in 0..times {
        match &mut f.pos {
            Some(p) if rng.below(2) == 0 => *p = rewrite(p, rng),
            _ => f.neg = rewrite(&f.neg, rng),
        }
    }
    f
}

impl Mutator<Formula> for Rewriter {
    fn name(&self) -> &str {
        "rewrite"
    }
    fn propose(&mut self, parents: &[&Formula], rng: &mut Rng) -> Option<Result<Formula, Reject>> {
        let [a, b] = parents else { return Some(Ok(self.start.clone())) };
        let f = match rng.below(10) {
            // One parent for negative x, the other for the rest.
            0 | 1 => Formula { neg: a.neg.clone(), pos: Some(b.pos.as_ref().unwrap_or(&b.neg).clone()) },
            2 => Formula { neg: a.neg.clone(), pos: None },
            3 => Formula { neg: a.pos.as_ref().unwrap_or(&a.neg).clone(), pos: None },
            _ => (*a).clone(),
        };
        let times = 1 + rng.below(self.most);
        Some(Ok(rewrites(&f, times, rng)))
    }
}

/// The baseline: the same rules and the same branches, from today's formula every time, with
/// no selection.
pub struct RandomWalk {
    pub start: Formula,
    pub most: usize,
}

impl Mutator<Formula> for RandomWalk {
    fn name(&self) -> &str {
        "random"
    }
    fn propose(&mut self, _: &[&Formula], rng: &mut Rng) -> Option<Result<Formula, Reject>> {
        let mut f = self.start.clone();
        if rng.below(2) == 0 {
            f.pos = Some(f.neg.clone());
        }
        let times = 1 + rng.below(self.most);
        Some(Ok(rewrites(&f, times, rng)))
    }
}

/// Proposals per search, so that both spend the same.
#[derive(Debug, Clone, Copy)]
pub struct Budget {
    pub islands: usize,
    pub generations: usize,
    pub size: usize,
    pub threads: usize,
}

pub struct Outcome {
    /// The Pareto front, most accurate first.
    pub front: Vec<Scored<Formula>>,
    pub log: Vec<Entry>,
    pub evaluated: usize,
}

fn front<'a>(members: impl Iterator<Item = &'a Scored<Formula>>) -> Vec<Scored<Formula>> {
    let mut all: Vec<Scored<Formula>> = members.cloned().collect();
    all.sort_by(|a, b| {
        let key = |s: &Scored<Formula>| (s.fitness.objectives[0], s.fitness.objectives[1]);
        key(a).partial_cmp(&key(b)).expect("no NaN").then_with(|| a.genome.cmp(&b.genome))
    });
    let mut out: Vec<Scored<Formula>> = Vec::new();
    for s in all {
        // Sorted by error, so a member is on the front if it is cheaper than all before it.
        if out.last().is_none_or(|l| s.fitness.objectives[1] < l.fitness.objectives[1]) {
            out.push(s);
        }
    }
    out
}

/// Two stages. In the first, half of the islands look for specialists of single regions
/// (lexicase) and half for the best formula of every kind (MAP-Elites): each finds things the
/// other one misses. The second starts from all of them and trades error against cost (NSGA-II).
pub fn evolve(start: &Formula, points: &[Point], seed: u64, b: Budget) -> Outcome {
    let judge = |f: &Formula| score(f, points);
    let mut mutator = Rewriter { start: start.clone(), most: 3 };
    let half = b.islands / 2;
    let seeds = |from: usize, to: usize| (from..to).map(move |i| seed.wrapping_mul(1000) + i as u64);
    let mut lexicase: Vec<_> = seeds(0, half).map(|s| Search::new(s, Lexicase::new(b.size))).collect();
    let mut elites: Vec<_> = seeds(half, b.islands).map(|s| Search::new(s, MapElites::new())).collect();
    let first = b.generations / 2;
    run(&mut lexicase, &mut mutator, &judge, first, b);
    run(&mut elites, &mut mutator, &judge, first, b);

    let found: Vec<Scored<Formula>> = members(&lexicase).chain(members(&elites)).cloned().collect();
    let mut second: Vec<_> = seeds(100, 100 + b.islands).map(|s| Search::new(s, Nsga2::new(b.size))).collect();
    for s in &mut second {
        s.selector.update(found.clone(), &mut Rng::new(seed));
    }
    run(&mut second, &mut mutator, &judge, b.generations - first, b);

    let mut log = Vec::new();
    let mut evaluated = 0;
    collect(&lexicase, &mut log, &mut evaluated);
    collect(&elites, &mut log, &mut evaluated);
    collect(&second, &mut log, &mut evaluated);
    Outcome { front: front(found.iter().chain(members(&second))), log, evaluated }
}

fn members<S: Selector<Formula>>(group: &[Search<Formula, S>]) -> impl Iterator<Item = &Scored<Formula>> {
    group.iter().flat_map(|s| s.selector.members())
}

fn collect<S: Selector<Formula>>(group: &[Search<Formula, S>], log: &mut Vec<Entry>, evaluated: &mut usize) {
    for s in group {
        log.extend_from_slice(s.log());
        *evaluated += s.evaluated();
    }
}

fn run<S: Selector<Formula>>(
    group: &mut [Search<Formula, S>],
    mutator: &mut Rewriter,
    judge: &(impl Fn(&Formula) -> Result<cjc_evolve::Fitness, Reject> + Sync),
    generations: usize,
    b: Budget,
) {
    for g in 1..=generations {
        for s in group.iter_mut() {
            s.generation(mutator, judge, b.size, b.threads);
        }
        if g % 10 == 0 {
            islands(group, b.size / 10);
        }
    }
}

/// Random search with as many proposals.
pub fn random(start: &Formula, points: &[Point], seed: u64, b: Budget) -> Outcome {
    let judge = |f: &Formula| score(f, points);
    let mut s = Search::new(seed, Nsga2::new(b.size));
    s.generation(&mut Rewriter { start: start.clone(), most: 1 }, &judge, 1, 1);
    for _ in 0..b.generations * b.islands {
        s.generation(&mut RandomWalk { start: start.clone(), most: 12 }, &judge, b.size, b.threads);
    }
    Outcome { front: front(s.selector.members().into_iter()), log: s.log().to_vec(), evaluated: s.evaluated() }
}
