//! cjc-egraph behaviour: hash-consing, union-find, rebuild (congruence), saturation,
//! extraction, explanations and determinism.

use cjc_egraph::*;

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Op {
    Num(i64),
    Sym(String),
    Add,
    Mul,
    Div,
    Shl,
    F,
    G,
}

fn op_of(head: &str) -> Op {
    match head {
        "+" => Op::Add,
        "*" => Op::Mul,
        "/" => Op::Div,
        "<<" => Op::Shl,
        "f" => Op::F,
        "g" => Op::G,
        _ => match head.parse::<i64>() {
            Ok(n) => Op::Num(n),
            Err(_) => Op::Sym(head.to_string()),
        },
    }
}

fn head_of(op: &Op) -> String {
    match op {
        Op::Num(n) => n.to_string(),
        Op::Sym(s) => s.clone(),
        Op::Add => "+".into(),
        Op::Mul => "*".into(),
        Op::Div => "/".into(),
        Op::Shl => "<<".into(),
        Op::F => "f".into(),
        Op::G => "g".into(),
    }
}

/// A tiny s-expression reader: `(* (/ a 2) 2)`, `?x` for pattern variables.
fn tokens(src: &str) -> Vec<String> {
    src.replace('(', " ( ").replace(')', " ) ").split_whitespace().map(String::from).collect()
}

fn pattern(src: &str) -> Pattern<Op> {
    fn go(t: &[String], i: &mut usize) -> Pattern<Op> {
        let tok = &t[*i];
        *i += 1;
        if tok == "(" {
            let head = op_of(&t[*i]);
            *i += 1;
            let mut kids = Vec::new();
            while t[*i] != ")" {
                kids.push(go(t, i));
            }
            *i += 1;
            Pattern::Node(head, kids)
        } else if let Some(v) = tok.strip_prefix('?') {
            Pattern::var(v)
        } else {
            Pattern::Node(op_of(tok), vec![])
        }
    }
    go(&tokens(src), &mut 0)
}

fn add(eg: &mut EGraph<Op>, src: &str) -> Id {
    pattern(src).instantiate(eg, &Subst::new())
}

fn rule(name: &str, lhs: &str, rhs: &str) -> Rewrite<Op> {
    Rewrite::new(name, pattern(lhs), pattern(rhs))
}

fn show(e: &RecExpr<Op>) -> String {
    fn go(e: &RecExpr<Op>, i: usize) -> String {
        let n = &e.nodes[i];
        if n.children.is_empty() {
            head_of(&n.op)
        } else {
            let kids: Vec<String> = n.children.iter().map(|c| go(e, c.0 as usize)).collect();
            format!("({} {})", head_of(&n.op), kids.join(" "))
        }
    }
    go(e, e.nodes.len() - 1)
}

fn same(eg: &EGraph<Op>, a: Id, b: Id) -> bool {
    eg.find(a) == eg.find(b)
}

// ----- hash-consing and union-find --------------------------------------------------------

#[test]
fn adding_a_node_twice_returns_the_same_id() {
    let mut eg = EGraph::new();
    let a = add(&mut eg, "(+ x (* y 2))");
    let b = add(&mut eg, "(+ x (* y 2))");
    let c = add(&mut eg, "(+ (* y 2) x)");
    assert_eq!(a, b);
    assert_ne!(a, c);
    assert_eq!(eg.node_count(), 6); // x, y, 2, (* y 2), and the two sums
    assert_eq!(eg.class_count(), 6);
}

#[test]
fn the_smaller_id_stays_the_representative_whatever_the_order() {
    for flip in [false, true] {
        let mut eg = EGraph::new();
        let (x, y, z) = (add(&mut eg, "x"), add(&mut eg, "y"), add(&mut eg, "z"));
        if flip {
            eg.union(z, y, Why::Given("zy".into()));
            eg.union(y, x, Why::Given("yx".into()));
        } else {
            eg.union(x, y, Why::Given("xy".into()));
            eg.union(y, z, Why::Given("yz".into()));
        }
        assert_eq!(eg.find(z), x);
        assert!(!eg.union(x, z, Why::Given("again".into())));
    }
}

// ----- rebuild ----------------------------------------------------------------------------

#[test]
fn rebuild_makes_congruent_parents_equal() {
    let mut eg = EGraph::new();
    let (fa, fb) = (add(&mut eg, "(f a)"), add(&mut eg, "(f b)"));
    let (gfa, gfb) = (add(&mut eg, "(g (f a))"), add(&mut eg, "(g (f b))"));
    let (a, b) = (add(&mut eg, "a"), add(&mut eg, "b"));
    eg.union(a, b, Why::Given("a=b".into()));
    assert!(!same(&eg, fa, fb), "union alone does not restore congruence");
    assert_eq!(eg.rebuild(), 2);
    assert!(same(&eg, fa, fb) && same(&eg, gfa, gfb));
    assert!(eg.is_clean());
    assert_eq!(eg.rebuild(), 0, "a second rebuild has nothing to do");
}

#[test]
fn rebuild_finds_congruence_through_a_chain_of_merges() {
    // f(a, b) and f(c, d) with a=c in one union and b=d in another.
    let mut eg = EGraph::new();
    let (l, r) = (add(&mut eg, "(f a b)"), add(&mut eg, "(f c d)"));
    let ids: Vec<Id> = ["a", "b", "c", "d"].iter().map(|s| add(&mut eg, s)).collect();
    eg.union(ids[0], ids[2], Why::Given("a=c".into()));
    eg.rebuild();
    assert!(!same(&eg, l, r));
    eg.union(ids[1], ids[3], Why::Given("b=d".into()));
    eg.rebuild();
    assert!(same(&eg, l, r));
}

/// SplitMix64, so the random cases are the same on every run.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn random_term(rng: &mut Rng, depth: u32) -> String {
    let leaves = ["a", "b", "c", "1", "2"];
    if depth == 0 || rng.below(3) == 0 {
        return leaves[rng.below(5) as usize].to_string();
    }
    match rng.below(4) {
        0 => format!("(f {})", random_term(rng, depth - 1)),
        1 => format!("(g {})", random_term(rng, depth - 1)),
        2 => format!("(+ {} {})", random_term(rng, depth - 1), random_term(rng, depth - 1)),
        _ => format!("(* {} {})", random_term(rng, depth - 1), random_term(rng, depth - 1)),
    }
}

/// The congruence closure computed the slow, obvious way over all node ids.
fn naive_closure(eg: &EGraph<Op>, given: &[(Id, Id)]) -> Vec<usize> {
    let n = eg.node_count();
    let mut rep: Vec<usize> = (0..n).collect();
    fn root(rep: &[usize], mut i: usize) -> usize {
        while rep[i] != i {
            i = rep[i];
        }
        i
    }
    let join = |rep: &mut Vec<usize>, a: usize, b: usize| {
        let (ra, rb) = (root(rep, a), root(rep, b));
        if ra != rb {
            rep[ra.max(rb)] = ra.min(rb);
            true
        } else {
            false
        }
    };
    for &(a, b) in given {
        join(&mut rep, a.0 as usize, b.0 as usize);
    }
    loop {
        let mut changed = false;
        for i in 0..n {
            for j in i + 1..n {
                let (p, q) = (eg.node(Id(i as u32)), eg.node(Id(j as u32)));
                if p.op == q.op
                    && p.children.len() == q.children.len()
                    && p.children.iter().zip(&q.children).all(|(x, y)| root(&rep, x.0 as usize) == root(&rep, y.0 as usize))
                {
                    changed |= join(&mut rep, i, j);
                }
            }
        }
        if !changed {
            return (0..n).map(|i| root(&rep, i)).collect();
        }
    }
}

fn check_invariants(eg: &EGraph<Op>) {
    assert!(eg.is_clean());
    let mut seen = std::collections::BTreeMap::new();
    for (id, class) in eg.classes() {
        assert_eq!(eg.find(id), id, "classes are keyed by representative");
        let mut sorted = class.nodes.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted, class.nodes, "class nodes sorted, no duplicates");
        for node in &class.nodes {
            assert_eq!(&eg.canonicalize(node), node, "class nodes are canonical");
            if let Some(other) = seen.insert(node.clone(), id) {
                panic!("{node:?} in classes {other:?} and {id:?}: congruence broken");
            }
        }
    }
    for i in 0..eg.node_count() {
        let id = Id(i as u32);
        let found = eg.lookup(eg.node(id)).expect("every node is in the hash-cons table");
        assert!(same(eg, found, id), "memo points into the node's own class");
    }
}

#[test]
fn rebuild_agrees_with_a_naive_congruence_closure() {
    let mut rng = Rng(20261221);
    for case in 0..150 {
        let mut eg = EGraph::new();
        let mut roots = Vec::new();
        for _ in 0..1 + rng.below(6) {
            roots.push(add(&mut eg, &random_term(&mut rng, 3)));
        }
        let mut given = Vec::new();
        for _ in 0..rng.below(5) {
            let n = eg.node_count() as u64;
            let (a, b) = (Id(rng.below(n) as u32), Id(rng.below(n) as u32));
            eg.union(a, b, Why::Given("random".into()));
            given.push((a, b));
            if rng.below(2) == 0 {
                eg.rebuild(); // rebuild sometimes between unions, sometimes in one batch
            }
        }
        eg.rebuild();
        check_invariants(&eg);
        let oracle = naive_closure(&eg, &given);
        for i in 0..eg.node_count() {
            for j in 0..eg.node_count() {
                assert_eq!(
                    same(&eg, Id(i as u32), Id(j as u32)),
                    oracle[i] == oracle[j],
                    "case {case}: nodes {i} and {j}"
                );
            }
        }
    }
}

// ----- saturation and extraction ----------------------------------------------------------

fn div_rules() -> Vec<Rewrite<Op>> {
    vec![
        rule("mul-two-shl", "(* ?a 2)", "(<< ?a 1)"),
        rule("assoc-div", "(/ (* ?a ?b) ?c)", "(* ?a (/ ?b ?c))"),
        rule("div-self", "(/ ?a ?a)", "1"),
        rule("mul-one", "(* ?a 1)", "?a"),
    ]
}

#[test]
fn saturation_finds_that_a_times_two_over_two_is_a() {
    let mut eg = EGraph::new();
    let root = add(&mut eg, "(/ (* a 2) 2)");
    let report = saturate(&mut eg, &div_rules(), Limits::default());
    assert_eq!(report.stop, Stop::Saturated);
    check_invariants(&eg);
    let (cost, best) = extract(&eg, root, &AstSize);
    assert_eq!((cost, show(&best).as_str()), (1, "a"));
}

#[test]
fn the_result_does_not_depend_on_rule_order() {
    let mut forward = EGraph::new();
    let r1 = add(&mut forward, "(/ (* a 2) 2)");
    saturate(&mut forward, &div_rules(), Limits::default());
    let mut backward = EGraph::new();
    let r2 = add(&mut backward, "(/ (* a 2) 2)");
    let mut rules = div_rules();
    rules.reverse();
    saturate(&mut backward, &rules, Limits::default());
    assert_eq!(show(&extract(&forward, r1, &AstSize).1), show(&extract(&backward, r2, &AstSize).1));
    assert_eq!(forward.class_count(), backward.class_count());
}

#[test]
fn a_false_condition_stops_a_rule() {
    let mut eg = EGraph::new();
    let root = add(&mut eg, "(* x 1)");
    let never = vec![rule("mul-one", "(* ?a 1)", "?a").when(|_, _| false)];
    saturate(&mut eg, &never, Limits::default());
    assert_eq!(show(&extract(&eg, root, &AstSize).1), "(* x 1)");
    let always = vec![rule("mul-one", "(* ?a 1)", "?a")];
    saturate(&mut eg, &always, Limits::default());
    assert_eq!(show(&extract(&eg, root, &AstSize).1), "x");
}

#[test]
fn a_condition_sees_the_match() {
    // Fire only when ?a is the symbol `x`.
    let mut eg = EGraph::new();
    let (rx, ry) = (add(&mut eg, "(* x 1)"), add(&mut eg, "(* y 1)"));
    let only_x = vec![rule("mul-one", "(* ?a 1)", "?a")
        .when(|eg, s| eg.class(s["a"]).nodes.iter().any(|n| n.op == Op::Sym("x".into())))];
    saturate(&mut eg, &only_x, Limits::default());
    assert_eq!(show(&extract(&eg, rx, &AstSize).1), "x");
    assert_eq!(show(&extract(&eg, ry, &AstSize).1), "(* y 1)");
}

fn ac_rules() -> Vec<Rewrite<Op>> {
    vec![
        rule("comm-add", "(+ ?a ?b)", "(+ ?b ?a)"),
        rule("assoc-add", "(+ ?a (+ ?b ?c))", "(+ (+ ?a ?b) ?c)"),
    ]
}

#[test]
fn a_node_limit_is_reported_and_the_run_is_repeatable() {
    let run = || {
        let mut eg = EGraph::new();
        let root = add(&mut eg, "(+ a (+ b (+ c (+ d (+ e f)))))");
        let report = saturate(&mut eg, &ac_rules(), Limits { iterations: 50, nodes: 300 });
        let best = show(&extract(&eg, root, &AstSize).1);
        (report, eg.node_count(), eg.class_count(), best)
    };
    let first = run();
    assert_eq!(first.0.stop, Stop::NodeLimit);
    assert!(first.1 > 300);
    assert_eq!(first, run());
}

#[test]
fn an_iteration_limit_is_reported() {
    let mut eg = EGraph::new();
    add(&mut eg, "(+ a (+ b (+ c (+ d (+ e f)))))");
    let report = saturate(&mut eg, &ac_rules(), Limits { iterations: 2, nodes: 1_000_000 });
    assert_eq!((report.stop, report.iterations), (Stop::IterationLimit, 2));
}

#[test]
fn extraction_breaks_ties_by_node_order() {
    // (+ a b) and (+ b a) cost the same; the smaller node, by Node's order, wins.
    let mut eg = EGraph::new();
    let root = add(&mut eg, "(+ b a)");
    saturate(&mut eg, &[rule("comm-add", "(+ ?a ?b)", "(+ ?b ?a)")], Limits::default());
    let (cost, best) = extract(&eg, root, &AstSize);
    assert_eq!(cost, 3);
    // `b` was added before `a`, so its id is smaller, and (+ b a) sorts first.
    assert_eq!(show(&best), "(+ b a)");
}

#[test]
fn shared_subterms_are_emitted_once() {
    let mut eg = EGraph::new();
    let root = add(&mut eg, "(+ (f x) (f x))");
    eg.rebuild();
    let (_, best) = extract(&eg, root, &AstSize);
    assert_eq!(best.nodes.len(), 3); // x, (f x), the sum
}

// ----- explanations -----------------------------------------------------------------------

/// Check that `steps` is a valid chain from `a` to `b`: each rule step is an instance of
/// the named rule (in one direction or the other), each congruence step joins nodes with
/// the same operator whose children are equal (checked recursively), and given steps are
/// accepted.
fn check_chain(eg: &EGraph<Op>, rules: &[Rewrite<Op>], a: Id, b: Id, steps: &[Step]) {
    if a == b {
        assert!(steps.is_empty());
        return;
    }
    assert_eq!(steps.first().unwrap().from, a);
    assert_eq!(steps.last().unwrap().to, b);
    for w in steps.windows(2) {
        assert_eq!(w[0].to, w[1].from, "the chain is connected");
    }
    for s in steps {
        let (p, q) = (eg.node(s.from), eg.node(s.to));
        match &s.why {
            Why::Given(_) => {}
            Why::Congruence => {
                assert_eq!((&p.op, p.children.len()), (&q.op, q.children.len()));
                for (&x, &y) in p.children.iter().zip(&q.children) {
                    let sub = eg.explain(x, y).expect("congruent children are equal");
                    check_chain(eg, rules, x, y, &sub);
                }
            }
            Why::Rule(name) => {
                let r = rules.iter().find(|r| &r.name == name).expect("a known rule");
                let fits = |l: &Node<Op>, rhs_id: Id| {
                    r.lhs.match_node(eg, l, &Subst::new()).iter().any(|sub| {
                        let mut probe = eg.clone();
                        let made = r.rhs.instantiate(&mut probe, sub);
                        probe.find(made) == probe.find(rhs_id)
                    })
                };
                assert!(fits(p, s.to) || fits(q, s.from), "step {s:?} is an instance of `{name}`");
            }
        }
    }
}

#[test]
fn every_explanation_replays_as_rule_instances_and_congruences() {
    let rules = div_rules();
    let mut eg = EGraph::new();
    let root = add(&mut eg, "(/ (* a 2) 2)");
    let a = add(&mut eg, "a");
    saturate(&mut eg, &rules, Limits::default());
    let steps = eg.explain(root, a).expect("equal");
    assert!(!steps.is_empty());
    check_chain(&eg, &rules, root, a, &steps);
    let names: Vec<String> = steps.iter().filter_map(|s| match &s.why {
        Why::Rule(n) => Some(n.clone()),
        _ => None,
    }).collect();
    assert!(names.contains(&"assoc-div".to_string()) && names.contains(&"mul-one".to_string()), "{names:?}");
    // Every pair of equal nodes has a valid explanation.
    for i in 0..eg.node_count() {
        for j in 0..eg.node_count() {
            let (x, y) = (Id(i as u32), Id(j as u32));
            if let Some(chain) = eg.explain(x, y) {
                check_chain(&eg, &rules, x, y, &chain);
            }
        }
    }
}

#[test]
fn unequal_nodes_have_no_explanation() {
    let mut eg = EGraph::new();
    let (x, y) = (add(&mut eg, "x"), add(&mut eg, "y"));
    assert!(eg.explain(x, y).is_none());
    eg.union(x, y, Why::Given("x=y".into()));
    assert_eq!(eg.explain(y, x).unwrap(), vec![Step { from: y, to: x, why: Why::Given("x=y".into()) }]);
}

#[test]
fn explanations_survive_rerooting() {
    // Unions in an order that forces the proof forest to re-root.
    let mut eg = EGraph::new();
    let ids: Vec<Id> = ["p", "q", "r", "s"].iter().map(|s| add(&mut eg, s)).collect();
    eg.union(ids[0], ids[1], Why::Given("pq".into()));
    eg.union(ids[2], ids[3], Why::Given("rs".into()));
    eg.union(ids[3], ids[1], Why::Given("sq".into()));
    for &x in &ids {
        for &y in &ids {
            let chain = eg.explain(x, y).unwrap();
            check_chain(&eg, &[], x, y, &chain);
        }
    }
    assert_eq!(eg.explain(ids[0], ids[2]).unwrap().len(), 3);
}
