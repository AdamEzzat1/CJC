//! The engine on problems with a known answer, with two unrelated kinds of genome.

use std::collections::BTreeSet;

use cjc_evolve::*;

// ----- genome 1: bits ----------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Bits(Vec<bool>);

impl Genome for Bits {
    fn text(&self) -> String {
        self.0.iter().map(|&b| if b { '1' } else { '0' }).collect()
    }
}

fn bits(s: &str) -> Bits {
    Bits(s.chars().map(|c| c == '1').collect())
}

/// Length of the bit strings, unless a test says otherwise.
const N: usize = 16;

fn random_bits(n: usize, rng: &mut Rng) -> Bits {
    Bits((0..n).map(|_| rng.below(2) == 1).collect())
}

/// Join the parents at one point and flip about one bit.
struct Flip(usize);
impl Mutator<Bits> for Flip {
    fn name(&self) -> &str {
        "flip"
    }
    fn propose(&mut self, parents: &[&Bits], rng: &mut Rng) -> Option<Result<Bits, Reject>> {
        let [a, b] = parents else { return Some(Ok(random_bits(self.0, rng))) };
        let cut = rng.below(self.0 + 1);
        let mut child = [&a.0[..cut], &b.0[cut..]].concat();
        for bit in child.iter_mut() {
            *bit ^= rng.below(self.0) == 0;
        }
        Some(Ok(Bits(child)))
    }
}

/// The baseline every search has to beat.
struct Random(usize);
impl Mutator<Bits> for Random {
    fn name(&self) -> &str {
        "random"
    }
    fn propose(&mut self, _: &[&Bits], rng: &mut Rng) -> Option<Result<Bits, Reject>> {
        Some(Ok(random_bits(self.0, rng)))
    }
}

/// Many ones at the start against many zeros at the end. The best trade-offs are known: the
/// N + 1 strings `1..10..0`.
fn trade_off(g: &Bits) -> Result<Fitness, Reject> {
    let ones = g.0.iter().take_while(|&&b| b).count();
    let zeros = g.0.iter().rev().take_while(|&&b| !b).count();
    Ok(Fitness::new(vec![(N - ones) as f64, (N - zeros) as f64]))
}

fn optimal(members: &[&Scored<Bits>]) -> usize {
    members.iter().filter(|s| s.fitness.objectives.iter().sum::<f64>() == N as f64).count()
}

#[test]
fn nsga2_finds_the_whole_known_front_and_random_search_does_not() {
    for seed in 0..5 {
        let mut evolved = Search::new(seed, Nsga2::new(40));
        let mut random = Search::new(seed, Nsga2::new(40));
        for _ in 0..160 {
            evolved.generation(&mut Flip(N), &trade_off, 50, 4);
        }
        // Random search repeats itself less, so it even gets more evaluations.
        for _ in 0..160 {
            random.generation(&mut Random(N), &trade_off, 50, 4);
        }
        assert!(random.evaluated() >= evolved.evaluated());
        assert_eq!(optimal(&evolved.selector.members()), N + 1, "seed {seed}");
        assert!(optimal(&random.selector.members()) <= 3, "seed {seed}");
    }
}

// ----- genome 2: a tour --------------------------------------------------------------------

/// Nothing in common with bits but the trait: the engine is reusable.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Tour(Vec<usize>);

impl Genome for Tour {
    fn text(&self) -> String {
        format!("{:?}", self.0)
    }
}

/// Reverse a random part.
struct Reverse;
impl Mutator<Tour> for Reverse {
    fn name(&self) -> &str {
        "reverse"
    }
    fn propose(&mut self, parents: &[&Tour], rng: &mut Rng) -> Option<Result<Tour, Reject>> {
        let Some(parent) = parents.first() else {
            let mut t: Vec<usize> = (0..10).collect();
            rng.shuffle(&mut t);
            return Some(Ok(Tour(t)));
        };
        let mut t = parent.0.clone();
        let (i, j) = (rng.below(10), rng.below(10));
        t[i.min(j)..=i.max(j)].reverse();
        Some(Ok(Tour(t)))
    }
}

#[test]
fn a_second_genome_ten_cities_on_a_circle() {
    let step = |a: usize, b: usize| a.abs_diff(b).min(10 - a.abs_diff(b)) as f64;
    let length = |t: &Tour| Ok(Fitness::new(vec![(0..10).map(|i| step(t.0[i], t.0[(i + 1) % 10])).sum()]));
    let mut s = Search::new(1, Nsga2::new(20));
    for _ in 0..100 {
        s.generation(&mut Reverse, &length, 40, 4);
    }
    assert_eq!(s.selector.members()[0].fitness.objectives, [10.0], "around the circle");
}

// ----- the other selectors -----------------------------------------------------------------

fn scored(name: &str, objectives: &[f64], cases: &[f64], cell: &[u32]) -> Scored<Bits> {
    Scored {
        genome: bits(name),
        fitness: Fitness { objectives: objectives.to_vec(), cases: cases.to_vec(), cell: cell.to_vec() },
    }
}

#[test]
fn map_elites_keeps_the_best_of_each_cell() {
    let mut m = MapElites::new();
    let batch = vec![
        scored("000", &[2.0], &[], &[0]),
        scored("001", &[1.0], &[], &[0]),
        scored("010", &[9.0], &[], &[1]),
        scored("011", &[1.0], &[], &[0]),
    ];
    let mut reversed = batch.clone();
    reversed.reverse();
    m.update(batch, &mut Rng::new(0));
    let names = |m: &MapElites<Bits>| m.members().iter().map(|s| s.genome.text()).collect::<Vec<_>>();
    assert_eq!(names(&m), ["001", "010"], "a tie goes to the smaller genome");
    let mut other = MapElites::new();
    other.update(reversed, &mut Rng::new(0));
    assert_eq!(names(&other), names(&m), "whatever the order");
    // Cell 0 was reached three times, cell 1 once: the rare one is drawn in 3 of 4 cases.
    let mut rng = Rng::new(3);
    let rare = (0..4000).filter(|_| m.parent(&mut rng).unwrap().fitness.cell == [1]).count();
    assert!((2850..3150).contains(&rare), "{rare}");
}

/// Ones in the first half and in the second half: 13 x 13 cells, most of them rare by chance.
#[test]
fn map_elites_fills_more_cells_than_random_search() {
    let kind = |g: &Bits| {
        let ones = |b: &[bool]| b.iter().filter(|&&b| b).count() as u32;
        Ok(Fitness { objectives: vec![0.0], cases: vec![], cell: vec![ones(&g.0[..12]), ones(&g.0[12..])] })
    };
    for seed in 0..5 {
        let mut evolved = Search::new(seed, MapElites::new());
        let mut random = Search::new(seed, MapElites::new());
        for _ in 0..40 {
            evolved.generation(&mut Flip(24), &kind, 50, 4);
            random.generation(&mut Random(24), &kind, 50, 4);
        }
        let (e, r) = (evolved.selector.members().len(), random.selector.members().len());
        assert!(e >= r + 20, "seed {seed}: {e} and {r} cells");
    }
}

#[test]
fn lexicase_picks_specialists_and_never_the_average() {
    let pool = vec![
        scored("00", &[], &[0.0, 9.0], &[]),
        scored("01", &[], &[9.0, 0.0], &[]),
        scored("10", &[], &[1.0, 1.0], &[]),
    ];
    let mut l = Lexicase::new(3);
    let mut rng = Rng::new(5);
    l.update(pool.clone(), &mut rng);
    let mut count = [0; 3];
    for _ in 0..2000 {
        let p = l.parent(&mut rng).unwrap();
        count[pool.iter().position(|s| s.genome == p.genome).unwrap()] += 1;
    }
    assert!(count[0] > 850 && count[1] > 850 && count[2] == 0, "{count:?}");
    for seed in 0..50 {
        let mut small = Lexicase::new(2);
        small.update(pool.clone(), &mut Rng::new(seed));
        let mut left: Vec<String> = small.members().iter().map(|s| s.genome.text()).collect();
        left.sort();
        assert_eq!(left, ["00", "01"], "the specialists survive, seed {seed}");
    }
}

#[test]
fn nsga2_keeps_the_ends_and_the_least_crowded_of_a_front() {
    let batch = vec![
        scored("000", &[0.0, 10.0], &[], &[]),
        scored("001", &[1.0, 9.0], &[], &[]),
        scored("010", &[1.1, 8.9], &[], &[]),
        scored("011", &[5.0, 5.0], &[], &[]),
        scored("100", &[10.0, 0.0], &[], &[]),
        scored("101", &[11.0, 11.0], &[], &[]),
    ];
    let mut n = Nsga2::new(3);
    n.update(batch, &mut Rng::new(0));
    let names: Vec<String> = n.members().iter().map(|s| s.genome.text()).collect();
    assert_eq!(names, ["000", "100", "011"], "best first");
}

#[test]
fn nsga2_does_not_depend_on_the_order_of_a_batch() {
    let mut rng = Rng::new(9);
    let mut batch: Vec<Scored<Bits>> = (0..200)
        .map(|_| random_bits(N, &mut rng))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(|genome| Scored { fitness: trade_off(&genome).unwrap(), genome })
        .collect();
    let mut first = Nsga2::new(15);
    first.update(batch.clone(), &mut rng);
    for _ in 0..10 {
        rng.shuffle(&mut batch);
        let mut again = Nsga2::new(15);
        again.update(batch.clone(), &mut rng);
        assert_eq!(again.members(), first.members());
    }
    assert_eq!(first.members().len(), 15);
}

// ----- reproducible ------------------------------------------------------------------------

/// Slower for some candidates than for others, so that threads finish out of order.
fn uneven(g: &Bits) -> Result<Fitness, Reject> {
    let work = g.0.iter().take(6).filter(|&&b| b).count() * 3000;
    std::hint::black_box((0..work).fold(0u64, |a, b| a ^ std::hint::black_box(b as u64)));
    let ones = g.0.iter().filter(|&&b| b).count() as f64;
    if g.0[0] && g.0[1] {
        return Err(Reject::new(2, "starts with 11"));
    }
    let cases = g.0.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
    Ok(Fitness { objectives: vec![ones, N as f64 - ones], cases, cell: vec![ones as u32] })
}

fn run<S: Selector<Bits>>(seed: u64, threads: usize, make: impl Fn() -> S) -> (Vec<Entry>, Vec<Scored<Bits>>) {
    let mut group: Vec<Search<Bits, S>> = (0..3).map(|i| Search::new(seed + i, make())).collect();
    for g in 0..12 {
        for s in group.iter_mut() {
            s.generation(&mut Flip(N), &uneven, 30, threads);
        }
        if g % 4 == 3 {
            islands(&mut group, 2);
        }
    }
    let log = group.iter().flat_map(|s| s.log().to_vec()).collect();
    (log, group.iter().flat_map(|s| s.selector.members().into_iter().cloned().collect::<Vec<_>>()).collect())
}

#[test]
fn the_same_seed_gives_the_same_run_at_any_thread_count() {
    let (a, b, c) = (run(1, 1, || Nsga2::new(20)), run(1, 1, MapElites::new), run(1, 1, || Lexicase::new(20)));
    for threads in [2, 3, 8, 64] {
        assert!(run(1, threads, || Nsga2::new(20)) == a, "NSGA-II, {threads} threads");
        assert!(run(1, threads, MapElites::new) == b, "MAP-Elites, {threads} threads");
        assert!(run(1, threads, || Lexicase::new(20)) == c, "lexicase, {threads} threads");
    }
    assert!(run(2, 1, || Nsga2::new(20)) != a, "another seed is another run");
}

// ----- rejects and proposals ---------------------------------------------------------------

#[test]
fn every_candidate_is_logged_with_its_reason() {
    let parse = |line: &str| {
        if line.chars().all(|c| "01".contains(c)) { Ok(bits(line)) } else { Err("only 0 and 1".to_string()) }
    };
    let text = "# written by an LLM\n0001\n\n  0011  \nrm -rf\n0001\n1111\n1010\n0110\n";
    let mut proposals = Proposals::new("file", text, parse);
    let score = |g: &Bits| match g.text().as_str() {
        "1111" => panic!("on purpose"),
        "1010" => Ok(Fitness::new(vec![f64::NAN])),
        "0110" => Err(Reject::new(3, "a held-out input")),
        _ => Ok(Fitness::new(vec![1.0])),
    };
    let mut s = Search::new(0, Nsga2::new(10));
    assert_eq!(s.generation(&mut proposals, &score, 20, 2), 2, "0001 and 0011 pass");
    let got: Vec<(&str, u8, &str)> = s
        .log()
        .iter()
        .map(|e| match &e.outcome {
            Ok(_) => (&e.genome[..], 0, ""),
            Err(r) => (&e.genome[..], r.tier, &r.reason[..]),
        })
        .collect();
    let want = [
        ("0001", 0, ""),
        ("0011", 0, ""),
        ("", 1, "does not parse: only 0 and 1: rm -rf"),
        ("0001", 1, "seen before"),
        ("1111", 1, "the evaluator panicked"),
        ("1010", 1, "the score is NaN"),
        ("0110", 3, "a held-out input"),
    ];
    assert_eq!(got, want);
    assert_eq!(s.evaluated(), 5, "a duplicate is not scored again");
    assert!(s.log().iter().all(|e| e.mutator == "file"));
    assert_eq!(s.generation(&mut proposals, &score, 20, 2), 0, "the text is used up");
}

#[test]
fn islands_pass_members_on_once() {
    let one = |line: &'static str| Proposals::new("file", line, |l: &str| Ok(bits(l)));
    let count = |g: &Bits| Ok(Fitness::new(vec![g.0.iter().filter(|&&b| b).count() as f64]));
    let mut group: Vec<_> = (0..3).map(|i| Search::new(i, Nsga2::new(5))).collect();
    for (s, line) in group.iter_mut().zip(["111", "011", "001"]) {
        s.generation(&mut one(line), &count, 1, 1);
    }
    islands(&mut group, 1);
    let names = |s: &Search<Bits, Nsga2<Bits>>| s.selector.members().iter().map(|m| m.genome.text()).collect::<Vec<_>>();
    assert_eq!([names(&group[0]), names(&group[1]), names(&group[2])], [["001", "111"], ["011", "111"], ["001", "011"]]);
    islands(&mut group, 1);
    assert_eq!(names(&group[1]), ["001", "011", "111"]);
    for _ in 0..5 {
        islands(&mut group, 5);
    }
    for s in &group {
        assert_eq!(names(s), ["001", "011", "111"], "each arrives once, however often it is sent");
    }
    let evaluated: usize = group.iter().map(|s| s.evaluated()).sum();
    assert_eq!(evaluated, 3, "moving is not scoring");
}

#[test]
fn the_generator_is_splitmix64_and_below_is_fair() {
    let mut r = Rng::new(0);
    assert_eq!([r.next(), r.next()], [0xE220_A839_7B1D_CDAF, 0x6E78_9E6A_A1B9_65F4]);
    let mut count = [0; 6];
    for _ in 0..60_000 {
        count[r.below(6)] += 1;
    }
    assert!(count.iter().all(|c| (9_600..10_400).contains(c)), "{count:?}");
}
