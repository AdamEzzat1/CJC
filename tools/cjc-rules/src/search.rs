//! Enumerating terms, and choosing the equalities worth keeping.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::rc::Rc;

use cjc_egraph::{saturate, EGraph, Id, Limits, Node, Pattern, Rewrite, Subst, Why};
use cjc_repro::Rng;

use crate::term::{apply, Kind, Op, Term, Value, BINOPS, UNOPS};

/// Two variables of each kind. A rule rarely needs three, and associativity is not exact for floats.
pub const VARS: [Op; 6] = [
    Op::Var(Kind::Int, 0),
    Op::Var(Kind::Int, 1),
    Op::Var(Kind::Float, 0),
    Op::Var(Kind::Float, 1),
    Op::Var(Kind::Bool, 0),
    Op::Var(Kind::Bool, 1),
];

fn slot(v: Op) -> usize {
    VARS.iter().position(|&x| x == v).expect("a variable")
}

/// Negative literals are the negation of these, as in the parser.
pub fn literals() -> Vec<Op> {
    let f = |x: f64| Op::Float(x.to_bits());
    vec![Op::Int(0), Op::Int(1), Op::Int(2), f(0.0), f(1.0), f(2.0), Op::Bool(false), Op::Bool(true)]
}

/// Inputs: a value for each of [`VARS`].
pub type Sample = [Value; 6];

/// Every pair of special values for the two variables of a kind, random ones, and random ones where
/// `y` is close to `x`, half of it or twice as large, or an Int is close to a Float.
pub fn samples(seed: u64) -> Vec<Sample> {
    let ints: Vec<i64> = (-8..=8).chain([63, 64, 1 << 53, (1 << 53) + 1, 1 << 62, i64::MAX, i64::MIN, i64::MIN + 1]).collect();
    let (up, down) = (|x: f64| f64::from_bits(x.to_bits() + 1), |x: f64| f64::from_bits(x.to_bits() - 1));
    let mut floats = vec![0.0, 5e-324, f64::MIN_POSITIVE, 0.5, 1.0, up(1.0), down(1.0), 1.5, 2.0, up(2.0), down(2.0), 4.0];
    floats.extend([1e16, f64::MAX, f64::INFINITY]);
    floats.extend(floats.clone().iter().map(|x| -x));
    floats.push(f64::NAN);
    let mut rng = Rng::seeded(seed);
    let mut out = Vec::new();
    for i in 0..floats.len() * floats.len() {
        let (a, b) = (i / floats.len(), i % floats.len());
        let int = |k: usize| Value::Int(ints[k % ints.len()]);
        let flag = |k: usize| Value::Bool(k % 2 == 0);
        out.push([int(a), int(b), Value::float(floats[a]), Value::float(floats[b]), flag(a), flag(b)]);
    }
    for i in 0..800 {
        let x = rng.next_u64() as i64 >> (rng.next_u64() % 64);
        let bits = rng.next_u64();
        // Any exponent for half of them, a moderate one for the others.
        let u = f64::from_bits(if i % 2 == 0 { bits } else { bits & !(0x7ff << 52) | (1003 + rng.next_u64() % 40) << 52 });
        let near = |k: i64| x.wrapping_add(k);
        // Also an Int and a Float with the same value, or nearly.
        let u = match i / 2 % 8 {
            4 | 6 => x as f64,
            7 => x as f64 + [0.5, -0.5][i % 2],
            _ => u,
        };
        let (y, v) = match i / 2 % 8 {
            0 => (near(1), up(u)),
            1 => (near(-1), -u),
            2 => (x.wrapping_mul(2), u * 2.0),
            3 => (x >> 1, u / 2.0),
            4 => (x.wrapping_neg(), -u),
            6 | 7 => (near(1), up(u)),
            _ => (rng.next_u64() as i64 >> (rng.next_u64() % 64), f64::from_bits(rng.next_u64())),
        };
        out.push([Value::Int(x), Value::Int(y), Value::float(u), Value::float(v), Value::Bool(i % 3 == 0), Value::Bool(i % 5 < 2)]);
    }
    out
}

/// The inputs that `oracles/rule_cert.py` found for refuted rules: `refuted | RULE | xi=3 yf=0x3ff...`.
/// Every variable without a value gets that of a plain sample.
pub fn counterexamples(certified: &str) -> Vec<Sample> {
    let mut out = Vec::new();
    for line in certified.lines().filter(|l| l.starts_with("refuted")) {
        let mut s = [Value::Int(3), Value::Int(-5), Value::float(1.5), Value::float(-0.25), Value::Bool(true), Value::Bool(false)];
        for (name, v) in line.rsplit(" | ").next().unwrap_or("").split(' ').filter_map(|p| p.split_once('=')) {
            let Some(i) = VARS.iter().position(|&op| Term { op, kids: vec![] }.to_string() == name) else { continue };
            s[i] = match VARS[i].kind() {
                Kind::Int => Value::Int(v.parse().expect("an integer")),
                Kind::Bool => Value::Bool(v == "true"),
                Kind::Float if v == "nan" => Value::float(f64::NAN),
                Kind::Float => Value::Float(u64::from_str_radix(v.trim_start_matches("0x"), 16).expect("bits")),
            };
        }
        out.push(s);
    }
    out
}

/// Terms with the same result on every sample. The first is the cheapest.
pub struct Groups {
    pub groups: Vec<Vec<Rc<Term>>>,
    /// Terms built.
    pub built: usize,
}

/// All terms of up to `max` nodes whose operands are the cheapest of their group. A larger term with
/// another operand follows from the equality of that operand.
pub fn enumerate(max: usize, literals: &[Op], samples: &[Sample]) -> Groups {
    struct Rep {
        term: Rc<Term>,
        values: Vec<Value>,
    }
    fn hash(values: &[Value]) -> u128 {
        let mut h = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
        for v in values {
            let (tag, bits) = match *v {
                Value::Int(i) => (1, i as u64),
                Value::Float(b) => (2, b),
                Value::Bool(b) => (3, b as u64),
                Value::DivError => (4, 0),
                Value::ModError => (5, 0),
                Value::Overflow => (6, 0),
            };
            h = (h ^ (u128::from(bits) << 3 | tag)).wrapping_mul(0x0000_0000_0100_0000_0000_0000_0000_013b);
            h ^= h >> 67;
        }
        h
    }
    let mut groups: Vec<Vec<Rc<Term>>> = Vec::new();
    // Only looked up, never walked.
    let mut index: HashMap<u128, usize> = HashMap::new();
    // By size: the cheapest term of each group that was new at that size.
    let mut reps: Vec<Vec<Rep>> = vec![vec![]];
    let mut built = 0;
    for size in 1..=max {
        let mut new: BTreeMap<usize, Vec<Value>> = BTreeMap::new();
        let mut add = |term: Rc<Term>, values: Vec<Value>| {
            built += 1;
            if values.iter().all(|v| v.failed()) {
                return;
            }
            let g = *index.entry(hash(&values)).or_insert_with(|| {
                groups.push(vec![]);
                // Operands of larger terms need their values, the largest terms are no operands.
                new.insert(groups.len() - 1, if size < max { values } else { vec![] });
                groups.len() - 1
            });
            groups[g].push(term);
        };
        if size == 1 {
            for &v in &VARS {
                add(Term::new(v, vec![]), samples.iter().map(|s| s[slot(v)]).collect());
            }
            for &l in literals {
                let v = Term::new(l, vec![]).run(&|_| unreachable!("a literal"), &mut vec![]);
                add(Term::new(l, vec![]), vec![v; samples.len()]);
            }
        } else {
            for a in &reps[size - 1] {
                for (op, _) in UNOPS {
                    let Some(op) = Op::un(op, a.term.op.kind()) else { continue };
                    add(Term::new(op, vec![a.term.clone()]), a.values.iter().map(|&v| apply(op, v, v)).collect());
                }
            }
            for left in 1..size.saturating_sub(1) {
                for a in &reps[left] {
                    for b in &reps[size - 1 - left] {
                        for (op, _) in BINOPS {
                            let Some(op) = Op::bin(op, a.term.op.kind(), b.term.op.kind()) else { continue };
                            let values = a.values.iter().zip(&b.values).map(|(&x, &y)| apply(op, x, y)).collect();
                            add(Term::new(op, vec![a.term.clone(), b.term.clone()]), values);
                        }
                    }
                }
            }
        }
        for g in new.keys() {
            groups[*g].sort_by_cached_key(|t| (t.cost(), t.size(), (**t).clone()));
        }
        reps.push(new.into_iter().map(|(g, values)| Rep { term: groups[g][0].clone(), values }).collect());
    }
    for g in &mut groups {
        g.sort_by_cached_key(|t| (t.cost(), t.size(), (**t).clone()));
    }
    Groups { groups, built }
}

/// `lhs = rhs` for all inputs, if the operands in `pure` cannot fail and have no effects.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Rule {
    pub lhs: Rc<Term>,
    pub rhs: Rc<Term>,
    pub pure: Vec<Op>,
}

impl fmt::Display for Rule {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{} -> {}", self.lhs, self.rhs)?;
        for (i, v) in self.pure.iter().enumerate() {
            write!(f, "{}{}", if i == 0 { " | pure " } else { " " }, Term { op: *v, kids: vec![] })?;
        }
        Ok(())
    }
}

/// The smallest set of variables that must be pure for the two sides to read the others alike.
/// `None` if the values differ on a sample.
pub fn purity(lhs: &Term, rhs: &Term, samples: &[Sample]) -> Option<Vec<Op>> {
    let mut vars = lhs.vars();
    vars.extend(rhs.vars().into_iter().filter(|v| !lhs.vars().contains(v)));
    vars.sort();
    // For each sample: what each side reads.
    let mut reads = BTreeSet::new();
    for s in samples {
        let (mut l, mut r) = (vec![], vec![]);
        let env = |v| s[slot(v)];
        if lhs.run(&env, &mut l) != rhs.run(&env, &mut r) {
            return None;
        }
        reads.insert((l, r));
    }
    let mut sets: Vec<Vec<Op>> = (0..1usize << vars.len())
        .map(|m| vars.iter().enumerate().filter(|(i, _)| m >> i & 1 == 1).map(|(_, &v)| v).collect())
        .collect();
    sets.sort_by_key(|s: &Vec<Op>| s.len());
    sets.into_iter().find(|set| {
        reads.iter().all(|(l, r)| l.iter().filter(|v| !set.contains(v)).eq(r.iter().filter(|v| !set.contains(v))))
    })
}

/// The variables renamed so that the left side reads `x` of a kind before `y`.
fn canonical(lhs: &Rc<Term>, rhs: &Rc<Term>) -> (Rc<Term>, Rc<Term>) {
    let mut order = lhs.vars();
    order.extend(rhs.vars().into_iter().filter(|v| !lhs.vars().contains(v)));
    let name = |v: Op| match v {
        Op::Var(k, _) => {
            let same: Vec<_> = order.iter().filter(|o| matches!(o, Op::Var(j, _) if *j == k)).collect();
            Op::Var(k, same.iter().position(|&&o| o == v).expect("collected above") as u8)
        }
        _ => v,
    };
    fn rename(t: &Term, name: &dyn Fn(Op) -> Op) -> Rc<Term> {
        Term::new(name(t.op), t.kids.iter().map(|k| rename(k, name)).collect())
    }
    (rename(lhs, &name), rename(rhs, &name))
}

/// Every equality of the groups as a rule from the dearer to the cheaper side, smallest first.
/// Between terms of equal cost only those of up to `equal` nodes.
pub fn candidates(groups: &Groups, equal: usize, samples: &[Sample]) -> Vec<Rule> {
    let mut out = BTreeSet::new();
    for g in &groups.groups {
        for t in &g[1..] {
            let (lhs, rhs) = canonical(t, &g[0]);
            // Without variables it is arithmetic, which constant folding does.
            if lhs.vars().is_empty() || lhs.cost() == rhs.cost() && lhs.size() > equal {
                continue;
            }
            if rhs.vars().iter().any(|v| !lhs.vars().contains(v)) || lhs == rhs {
                continue;
            }
            // With the names exchanged, a sample may tell them apart after all.
            let Some(pure) = purity(&lhs, &rhs, samples) else { continue };
            out.insert((lhs.size(), rhs.size(), pure.len(), Rule { lhs, rhs, pure }));
        }
    }
    out.into_iter().map(|c| c.3).collect()
}

/// A node of the e-graph; `true` for a variable that is known to be pure.
type EOp = (Op, bool);

fn pattern(t: &Term) -> Pattern<EOp> {
    match t.op {
        Op::Var(..) => Pattern::Var(Term { op: t.op, kids: vec![] }.to_string()),
        op => Pattern::Node((op, false), t.kids.iter().map(|k| pattern(k)).collect()),
    }
}

/// Whether some member of the class is built from literals, pure variables and operators that do not
/// fail. All members are equal, so then none can fail.
fn class_pure(eg: &EGraph<EOp>, id: Id, path: &mut BTreeSet<Id>) -> bool {
    let id = eg.find(id);
    if !path.insert(id) {
        return false;
    }
    let pure = eg.class(id).nodes.iter().any(|n| match n.op {
        (Op::Var(..), pure) => pure,
        (op, _) => !op.can_fail() && n.children.iter().all(|&c| class_pure(eg, c, path)),
    });
    path.remove(&id);
    pure
}

fn rewrites(rules: &[Rule]) -> Vec<Rewrite<EOp>> {
    let mut out = Vec::new();
    for r in rules {
        let pure: Vec<String> = r.pure.iter().map(|&op| Term { op, kids: vec![] }.to_string()).collect();
        let mut add = |l: &Term, r: &Term| {
            let pure = pure.clone();
            let holds = move |eg: &EGraph<EOp>, s: &Subst| pure.iter().all(|v| class_pure(eg, s[v], &mut BTreeSet::new()));
            out.push(Rewrite::new("", pattern(l), pattern(r)).when(holds));
        };
        add(&r.lhs, &r.rhs);
        if r.lhs.cost() == r.rhs.cost() && r.lhs.vars().len() == r.rhs.vars().len() {
            add(&r.rhs, &r.lhs);
        }
    }
    out
}

/// Limits of one derivation. Too small only means a rule more than needed.
const ROUNDS: usize = 4;
const NODES: usize = 300;

/// Whether `rule` follows from the others and from arithmetic on literals.
pub fn follows(rule: &Rule, from: &[Rule]) -> bool {
    derives(rule, &rewrites(from))
}

fn derives(rule: &Rule, rules: &[Rewrite<EOp>]) -> bool {
    fn add(eg: &mut EGraph<EOp>, t: &Term, pure: &[Op]) -> Id {
        let kids = t.kids.iter().map(|k| add(eg, k, pure)).collect();
        eg.add(Node::new((t.op, pure.contains(&t.op)), kids))
    }
    let mut eg = EGraph::new();
    let (l, r) = (add(&mut eg, &rule.lhs, &rule.pure), add(&mut eg, &rule.rhs, &rule.pure));
    for _ in 0..ROUNDS {
        fold(&mut eg);
        if eg.find(l) == eg.find(r) {
            return true;
        }
        let report = saturate(&mut eg, rules, Limits { iterations: 1, nodes: NODES });
        if eg.find(l) == eg.find(r) {
            return true;
        }
        if eg.node_count() > NODES || report.rule_unions == [0] {
            break;
        }
    }
    false
}

/// Join every operation on literals with its result.
fn fold(eg: &mut EGraph<EOp>) {
    loop {
        eg.rebuild();
        let literal = |eg: &EGraph<EOp>, id: Id| {
            eg.class(id).nodes.iter().find_map(|n| match n.op.0 {
                Op::Int(i) => Some(Value::Int(i)),
                Op::Float(b) => Some(Value::Float(b)),
                Op::Bool(b) => Some(Value::Bool(b)),
                _ => None,
            })
        };
        let mut found = Vec::new();
        for (id, class) in eg.classes() {
            if literal(eg, id).is_some() {
                continue;
            }
            for n in &class.nodes {
                let kids: Option<Vec<Value>> = n.children.iter().map(|&c| literal(eg, c)).collect();
                let Some(kids) = kids.filter(|k| !k.is_empty()) else { continue };
                let op = match apply(n.op.0, kids[0], kids[kids.len() - 1]) {
                    Value::Int(i) => Op::Int(i),
                    Value::Float(b) => Op::Float(b),
                    Value::Bool(b) => Op::Bool(b),
                    _ => continue,
                };
                found.push((id, op));
                break;
            }
        }
        if found.is_empty() {
            return;
        }
        for (id, op) in found {
            let l = eg.add(Node::leaf((op, false)));
            eg.union(id, l, Why::Given("arithmetic".into()));
        }
    }
}

impl Rule {
    /// Cost of the left side minus that of the right.
    pub fn saves(&self) -> usize {
        self.lhs.cost() - self.rhs.cost()
    }

    /// The inverse of `Display`.
    pub fn parse(line: &str) -> Result<Rule, String> {
        let (body, cond) = line.split_once(" | pure ").unwrap_or((line, ""));
        let (l, r) = body.split_once(" -> ").ok_or_else(|| format!("no `->` in {line}"))?;
        let pure = cond.split_whitespace().map(|v| Term::parse(v).map(|t| t.op)).collect::<Result<_, _>>()?;
        Ok(Rule { lhs: Term::parse(l)?, rhs: Term::parse(r)?, pure })
    }
}

/// Go through the candidates, smallest first, and keep each that does not follow from those kept.
/// Then drop those that follow from the rest.
pub fn select(candidates: &[Rule]) -> Vec<Rule> {
    let mut kept: Vec<Rule> = Vec::new();
    let mut rules = Vec::new();
    for c in candidates {
        if !derives(c, &rules) {
            kept.push(c.clone());
            rules = rewrites(&kept);
        }
    }
    let mut i = kept.len();
    while i > 0 {
        i -= 1;
        let mut rest = kept.clone();
        let c = rest.remove(i);
        if follows(&c, &rest) {
            kept = rest;
        }
    }
    kept
}
