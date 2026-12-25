use std::collections::{BTreeMap, BTreeSet};

use crate::{crowding, fronts, Genome, Rng, Scored};

/// Who survives, and who becomes a parent.
pub trait Selector<G> {
    /// Take in the candidates of one generation that passed, none of them seen before.
    fn update(&mut self, batch: Vec<Scored<G>>, rng: &mut Rng);
    /// The survivors, in a fixed order.
    fn members(&self) -> Vec<&Scored<G>>;
    /// A parent, or `None` while there are no members.
    fn parent(&self, rng: &mut Rng) -> Option<&Scored<G>>;
}

/// NSGA-II: whole Pareto fronts survive first, and the last one that fits only in part keeps its
/// least crowded points.
pub struct Nsga2<G> {
    capacity: usize,
    /// Best first: by front, then by crowding distance.
    members: Vec<Scored<G>>,
}

impl<G> Nsga2<G> {
    pub fn new(capacity: usize) -> Nsga2<G> {
        Nsga2 { capacity, members: Vec::new() }
    }
}

impl<G: Genome> Selector<G> for Nsga2<G> {
    fn update(&mut self, batch: Vec<Scored<G>>, _: &mut Rng) {
        let mut all = std::mem::take(&mut self.members);
        all.extend(batch);
        // The result must not depend on who came first.
        all.sort_by(|a, b| a.genome.cmp(&b.genome));
        let points: Vec<&[f64]> = all.iter().map(|s| &s.fitness.objectives[..]).collect();
        let mut keep = Vec::new();
        for front in fronts(&points, self.capacity) {
            let distance = crowding(&front.iter().map(|&i| points[i]).collect::<Vec<_>>());
            let mut order: Vec<usize> = (0..front.len()).collect();
            order.sort_by(|&i, &j| distance[j].total_cmp(&distance[i]).then(i.cmp(&j)));
            keep.extend(order.into_iter().map(|i| front[i]));
        }
        keep.truncate(self.capacity);
        let mut all: Vec<Option<Scored<G>>> = all.into_iter().map(Some).collect();
        self.members = keep.into_iter().map(|i| all[i].take().expect("each position once")).collect();
    }

    fn members(&self) -> Vec<&Scored<G>> {
        self.members.iter().collect()
    }

    /// The better of two drawn at random.
    fn parent(&self, rng: &mut Rng) -> Option<&Scored<G>> {
        let n = self.members.len();
        (n > 0).then(|| &self.members[rng.below(n).min(rng.below(n))])
    }
}

/// MAP-Elites: the best candidate of every cell. A cell is a kind of behaviour, so the archive
/// keeps variety even where it does not score well.
pub struct MapElites<G> {
    /// Cell to its elite and the number of candidates that fell into it.
    cells: BTreeMap<Vec<u32>, (Scored<G>, usize)>,
}

impl<G> MapElites<G> {
    pub fn new() -> MapElites<G> {
        MapElites { cells: BTreeMap::new() }
    }
}

impl<G> Default for MapElites<G> {
    fn default() -> Self {
        Self::new()
    }
}

/// Objectives in order of importance, then the genome, so that the winner never depends on
/// who came first.
fn better<G: Genome>(a: &Scored<G>, b: &Scored<G>) -> bool {
    let by_objective = a.fitness.objectives.iter().zip(&b.fitness.objectives).map(|(x, y)| x.total_cmp(y));
    by_objective.fold(std::cmp::Ordering::Equal, |o, c| o.then(c)).then_with(|| a.genome.cmp(&b.genome)).is_lt()
}

impl<G: Genome> Selector<G> for MapElites<G> {
    fn update(&mut self, batch: Vec<Scored<G>>, _: &mut Rng) {
        for s in batch {
            match self.cells.get_mut(&s.fitness.cell) {
                None => drop(self.cells.insert(s.fitness.cell.clone(), (s, 1))),
                Some((elite, count)) => {
                    *count += 1;
                    if better(&s, elite) {
                        *elite = s;
                    }
                }
            }
        }
    }

    fn members(&self) -> Vec<&Scored<G>> {
        self.cells.values().map(|(s, _)| s).collect()
    }

    /// Of two cells drawn at random, the elite of the one that was reached less often.
    fn parent(&self, rng: &mut Rng) -> Option<&Scored<G>> {
        let cells: Vec<&(Scored<G>, usize)> = self.cells.values().collect();
        if cells.is_empty() {
            return None;
        }
        let (a, b) = (cells[rng.below(cells.len())], cells[rng.below(cells.len())]);
        Some(if b.1 < a.1 { &b.0 } else { &a.0 })
    }
}

/// Lexicase selection: go through the test cases in random order and each time keep only the
/// best on that case. It finds specialists that an average would hide.
pub struct Lexicase<G> {
    capacity: usize,
    members: Vec<Scored<G>>,
}

impl<G> Lexicase<G> {
    pub fn new(capacity: usize) -> Lexicase<G> {
        Lexicase { capacity, members: Vec::new() }
    }
}

/// `first`: the case to begin with; the others follow in random order.
fn lexicase<G>(pool: &[Scored<G>], first: Option<usize>, rng: &mut Rng) -> usize {
    let mut cases: Vec<usize> = (0..pool[0].fitness.cases.len()).collect();
    rng.shuffle(&mut cases);
    if let Some(c) = first {
        cases.insert(0, c);
    }
    let mut left: Vec<usize> = (0..pool.len()).collect();
    for c in cases {
        if left.len() == 1 {
            break;
        }
        let best = left.iter().map(|&i| pool[i].fitness.cases[c]).min_by(f64::total_cmp).expect("not empty");
        left.retain(|&i| pool[i].fitness.cases[c] == best);
    }
    left[rng.below(left.len())]
}

impl<G: Genome> Selector<G> for Lexicase<G> {
    /// The best on each case survives, as far as there is room. Lexicase fills the rest.
    fn update(&mut self, batch: Vec<Scored<G>>, rng: &mut Rng) {
        let mut pool = std::mem::take(&mut self.members);
        pool.extend(batch);
        pool.sort_by(|a, b| a.genome.cmp(&b.genome));
        if pool.len() <= self.capacity {
            self.members = pool;
            return;
        }
        let mut cases: Vec<usize> = (0..pool[0].fitness.cases.len()).collect();
        rng.shuffle(&mut cases);
        let mut keep = BTreeSet::new();
        for c in cases {
            if keep.len() < self.capacity {
                keep.insert(lexicase(&pool, Some(c), rng));
            }
        }
        for &i in keep.iter().rev() {
            self.members.push(pool.remove(i));
        }
        while self.members.len() < self.capacity {
            let i = lexicase(&pool, None, rng);
            self.members.push(pool.remove(i));
        }
    }

    fn members(&self) -> Vec<&Scored<G>> {
        self.members.iter().collect()
    }

    fn parent(&self, rng: &mut Rng) -> Option<&Scored<G>> {
        (!self.members.is_empty()).then(|| &self.members[lexicase(&self.members, None, rng)])
    }
}
