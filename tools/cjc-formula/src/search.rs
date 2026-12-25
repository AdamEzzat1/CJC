use cjc_evolve::{islands, Entry, Lexicase, MapElites, Mutator, Nsga2, Reject, Rng, Scored, Search, Selector};

use crate::rules::rewrite;
use crate::target::{score, Point};
use crate::Formula;

/// Changes a parent, by one to `most` rewrites. In `leaps` of 100 cases it does what random
/// search does instead: some answers are one long walk away from today's formula, through steps
/// that no selection would keep.
pub struct Rewriter {
    pub start: Formula,
    pub most: usize,
    pub leaps: usize,
}

/// Longest walk from today's formula, in rewrites.
const WALK: usize = 12;

/// The baseline: the same rules, but from today's formula every time, with no selection.
pub struct RandomWalk {
    pub start: Formula,
}

fn rewrites(f: &Formula, most: usize, rng: &mut Rng) -> Formula {
    let times = 1 + rng.below(most);
    Formula { neg: (0..times).fold(f.neg.clone(), |e, _| rewrite(&e, rng)), pos: None }
}

impl Mutator<Formula> for Rewriter {
    fn name(&self) -> &str {
        "rewrite"
    }
    fn propose(&mut self, parents: &[&Formula], rng: &mut Rng) -> Option<Result<Formula, Reject>> {
        let Some(parent) = parents.first() else { return Some(Ok(self.start.clone())) };
        let leap = rng.below(100) < self.leaps;
        Some(Ok(if leap { rewrites(&self.start, WALK, rng) } else { rewrites(parent, self.most, rng) }))
    }
}

impl Mutator<Formula> for RandomWalk {
    fn name(&self) -> &str {
        "random"
    }
    fn propose(&mut self, _: &[&Formula], rng: &mut Rng) -> Option<Result<Formula, Reject>> {
        Some(Ok(rewrites(&self.start, WALK, rng)))
    }
}

/// Proposals per search, half of them for each sign of x, so that both searches spend the same.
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

/// What one search found for one sign of x.
struct Side {
    members: Vec<Scored<Formula>>,
    log: Vec<Entry>,
    evaluated: usize,
}

/// The branches for x < 0 and for the rest never see each other's inputs, so each is searched on
/// its own points. Then every pair from the two fronts, and every formula alone, is scored on all
/// points.
fn by_sign(points: &[Point], search: impl Fn(&[Point]) -> Side) -> Outcome {
    let (neg, pos): (Vec<Point>, Vec<Point>) = points.iter().partition(|p| p.x < 0.0);
    let sides = [search(&neg), search(&pos)];
    let [negs, poss] = [0, 1].map(|i| front(sides[i].members.iter()));
    let pairs = negs.iter().flat_map(|n| poss.iter().map(|p| Formula { neg: n.genome.neg.clone(), pos: Some(p.genome.neg.clone()) }));
    let alone = sides.iter().flat_map(|s| s.members.iter().map(|m| m.genome.clone()));
    let all: Vec<Scored<Formula>> =
        pairs.chain(alone).filter_map(|genome| Some(Scored { fitness: score(&genome, points).ok()?, genome })).collect();
    let evaluated = sides.iter().map(|s| s.evaluated).sum();
    Outcome { front: front(all.iter()), log: sides.into_iter().flat_map(|s| s.log).collect(), evaluated }
}

/// Two stages for each sign of x. In the first, half of the islands look for specialists of
/// single regions (lexicase) and half for the best formula of every kind (MAP-Elites): each finds
/// things the other one misses. The second starts from all of them; half of its islands trade
/// error against cost (NSGA-II). The others stay with lexicase, which keeps a formula that got
/// worse in most regions on the way to something better.
pub fn evolve(start: &Formula, points: &[Point], seed: u64, b: Budget) -> Outcome {
    by_sign(points, |points| evolve_side(start, points, seed, Budget { generations: b.generations / 2, ..b }))
}

fn evolve_side(start: &Formula, points: &[Point], seed: u64, b: Budget) -> Side {
    let judge = |f: &Formula| score(f, points);
    let mut mutator = Rewriter { start: start.clone(), most: 5, leaps: 25 };
    let half = b.islands / 2;
    let seeds = |from: usize, to: usize| (from..to).map(move |i| seed.wrapping_mul(1000) + i as u64);
    let mut lexicase: Vec<_> = seeds(0, half).map(|s| Search::new(s, Lexicase::new(b.size))).collect();
    let mut elites: Vec<_> = seeds(half, b.islands).map(|s| Search::new(s, MapElites::new())).collect();
    let first = b.generations / 2;
    run(&mut lexicase, &mut mutator, &judge, first, b);
    run(&mut elites, &mut mutator, &judge, first, b);
    mutator.leaps = 0;

    let mut found: Vec<Scored<Formula>> = members(&lexicase).chain(members(&elites)).cloned().collect();
    let mut trade: Vec<_> = seeds(100, 100 + half).map(|s| Search::new(s, Nsga2::new(b.size))).collect();
    let mut special: Vec<_> = seeds(100 + half, 100 + b.islands).map(|s| Search::new(s, Lexicase::new(b.size))).collect();
    trade.iter_mut().for_each(|s| s.selector.update(found.clone(), &mut Rng::new(seed)));
    special.iter_mut().for_each(|s| s.selector.update(found.clone(), &mut Rng::new(seed)));
    run(&mut trade, &mut mutator, &judge, b.generations - first, b);
    run(&mut special, &mut mutator, &judge, b.generations - first, b);

    found.extend(members(&trade).chain(members(&special)).cloned());
    let (mut log, mut evaluated) = (Vec::new(), 0);
    collect(&lexicase, &mut log, &mut evaluated);
    collect(&elites, &mut log, &mut evaluated);
    collect(&trade, &mut log, &mut evaluated);
    collect(&special, &mut log, &mut evaluated);
    Side { members: found, log, evaluated }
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

/// Random search with as many proposals, and the same split by sign.
pub fn random(start: &Formula, points: &[Point], seed: u64, b: Budget) -> Outcome {
    by_sign(points, |points| {
        let judge = |f: &Formula| score(f, points);
        let mut s = Search::new(seed, Nsga2::new(b.size));
        s.generation(&mut Rewriter { start: start.clone(), most: 1, leaps: 0 }, &judge, 1, 1);
        for _ in 0..b.generations / 2 * b.islands {
            s.generation(&mut RandomWalk { start: start.clone() }, &judge, b.size, b.threads);
        }
        Side { members: s.selector.members().into_iter().cloned().collect(), log: s.log().to_vec(), evaluated: s.evaluated() }
    })
}
