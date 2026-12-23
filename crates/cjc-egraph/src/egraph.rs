//! The e-graph core: ids, nodes, union-find, hash-consing, rebuild, explanations.

use std::collections::BTreeMap;
use std::fmt::Debug;

/// An e-node id. Every distinct node gets one when first added; a class is named by the
/// id of its representative node (the smallest id in it).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Id(pub u32);

impl Id {
    fn idx(self) -> usize {
        self.0 as usize
    }
}

/// An operator applied to child classes. `O` is the language's operator type; it must be
/// totally ordered, so nodes can key a `BTreeMap`.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Node<O> {
    pub op: O,
    pub children: Vec<Id>,
}

impl<O> Node<O> {
    pub fn new(op: O, children: Vec<Id>) -> Self {
        Node { op, children }
    }
    pub fn leaf(op: O) -> Self {
        Node { op, children: Vec::new() }
    }
}

/// Why two nodes were made equal.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Why {
    /// The caller asserted it (tests, or facts from outside the e-graph).
    Given(String),
    /// A rewrite rule fired; the name is the rule's.
    Rule(String),
    /// Two nodes with the same operator and equal children.
    Congruence,
}

/// One step of an explanation: node `from` equals node `to` because of `why`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Step {
    pub from: Id,
    pub to: Id,
    pub why: Why,
}

/// One equivalence class.
#[derive(Clone, Debug)]
pub struct EClass<O> {
    /// The class's nodes, canonical (children are representatives), sorted, no duplicates,
    /// after every [`EGraph::rebuild`].
    pub nodes: Vec<Node<O>>,
    /// Nodes that have this class as a child, with their node ids. May hold stale
    /// (non-canonical) forms until the next rebuild.
    pub(crate) parents: Vec<(Node<O>, Id)>,
}

/// The e-graph.
#[derive(Clone, Debug)]
pub struct EGraph<O> {
    /// Union-find over node ids.
    parent: Vec<Id>,
    /// Each node as it was added, by node id (for explanations).
    added: Vec<Node<O>>,
    /// The proof forest: an edge per union, re-rooted so that each tree is undirected in
    /// effect. Distinct from `parent`, which is compressed and loses the history.
    proof: Vec<Option<(Id, Why)>>,
    /// Hash-cons table: canonical node → the id of a node with that form.
    memo: BTreeMap<Node<O>, Id>,
    /// Classes by representative id.
    classes: BTreeMap<Id, EClass<O>>,
    /// Classes merged since the last rebuild, whose parents may break congruence.
    pending: Vec<Id>,
}

impl<O: Clone + Ord + Debug> Default for EGraph<O> {
    fn default() -> Self {
        Self::new()
    }
}

impl<O: Clone + Ord + Debug> EGraph<O> {
    pub fn new() -> Self {
        EGraph {
            parent: Vec::new(),
            added: Vec::new(),
            proof: Vec::new(),
            memo: BTreeMap::new(),
            classes: BTreeMap::new(),
            pending: Vec::new(),
        }
    }

    // ----- union-find ------------------------------------------------------------------

    /// The representative of `id`'s class.
    pub fn find(&self, mut id: Id) -> Id {
        while self.parent[id.idx()] != id {
            id = self.parent[id.idx()];
        }
        id
    }

    /// [`find`](Self::find) with path compression. Compression only shortens paths; it
    /// never changes which id is the representative.
    fn find_mut(&mut self, id: Id) -> Id {
        let root = self.find(id);
        let mut cur = id;
        while cur != root {
            let next = self.parent[cur.idx()];
            self.parent[cur.idx()] = root;
            cur = next;
        }
        root
    }

    /// `node` with every child replaced by its representative.
    pub fn canonicalize(&self, node: &Node<O>) -> Node<O> {
        Node { op: node.op.clone(), children: node.children.iter().map(|&c| self.find(c)).collect() }
    }

    // ----- adding and merging ----------------------------------------------------------

    /// Add `node`, or return the id of an equal node already present (hash-consing).
    /// The result is a node id; call [`find`](Self::find) for its class.
    pub fn add(&mut self, node: Node<O>) -> Id {
        let node = self.canonicalize(&node);
        if let Some(&id) = self.memo.get(&node) {
            return id;
        }
        let id = Id(u32::try_from(self.parent.len()).expect("more than u32::MAX nodes"));
        self.parent.push(id);
        self.added.push(node.clone());
        self.proof.push(None);
        for &c in &node.children {
            let c = self.find(c);
            self.classes.get_mut(&c).expect("child class exists").parents.push((node.clone(), id));
        }
        self.classes.insert(id, EClass { nodes: vec![node.clone()], parents: Vec::new() });
        self.memo.insert(node, id);
        id
    }

    /// Merge the classes of `a` and `b`, recording `why`. Returns `false` if they were
    /// already one class. The smaller representative id survives. Congruence is restored
    /// only by [`rebuild`](Self::rebuild).
    pub fn union(&mut self, a: Id, b: Id, why: Why) -> bool {
        let (ra, rb) = (self.find_mut(a), self.find_mut(b));
        if ra == rb {
            return false;
        }
        self.reroot(a);
        self.proof[a.idx()] = Some((b, why));

        let (root, other) = if ra < rb { (ra, rb) } else { (rb, ra) };
        self.parent[other.idx()] = root;
        let merged = self.classes.remove(&other).expect("class exists");
        let class = self.classes.get_mut(&root).expect("class exists");
        class.nodes.extend(merged.nodes);
        class.parents.extend(merged.parents);
        self.pending.push(root);
        true
    }

    /// Make `x` the root of its proof tree by reversing the edges on its path to the root.
    fn reroot(&mut self, x: Id) {
        let mut cur = x;
        let mut carried: Option<(Id, Why)> = None;
        loop {
            let next = self.proof[cur.idx()].take();
            self.proof[cur.idx()] = carried;
            match next {
                None => break,
                Some((p, why)) => {
                    carried = Some((cur, why));
                    cur = p;
                }
            }
        }
    }

    // ----- rebuild: the learning gate --------------------------------------------------

    /// Restore the congruence invariant after a batch of unions.
    ///
    /// **Contract.** After `rebuild` returns:
    /// 1. `pending` is empty.
    /// 2. *Congruence:* no two different classes hold nodes with the same canonical form;
    ///    whenever two nodes' canonical forms are equal, they are in one class (merged with
    ///    [`Why::Congruence`], so explanations can cite it).
    /// 3. *Hash-cons:* `memo` maps every node's canonical form to a node id in its class.
    /// 4. Every class's `nodes` are canonical, sorted and without duplicates.
    ///
    /// Returns the number of congruence unions it performed.
    ///
    /// **How (egg's deferred congruence closure).** Only a merged class's *parents* can have
    /// become congruent, and every node whose child changed sits in the `parents` of a
    /// class on `pending`. So for each pending class ("repair" it): take its parents, drop
    /// their stale forms from `memo`, canonicalize each, and if two parents, or a parent
    /// and an existing `memo` entry, now have the same form, `union` them with
    /// [`Why::Congruence`]; then put the deduplicated parents back on the (possibly new)
    /// representative.
    ///
    /// **Determinism.** Process merged classes in ascending representative order, one batch
    /// at a time, and parents in the order the class stores them. Unions made here push
    /// more classes onto `pending`, so loop until it is empty.
    pub fn rebuild(&mut self) -> usize {
        let mut unions = 0;
        while !self.pending.is_empty() {
            let mut todo = std::mem::take(&mut self.pending);
            for id in todo.iter_mut() {
                *id = self.find_mut(*id);
            }
            todo.sort();
            todo.dedup();
            for id in todo {
                unions += self.repair(id);
            }
        }
        let ids: Vec<Id> = self.classes.keys().copied().collect();
        for id in ids {
            let stale = std::mem::take(&mut self.classes.get_mut(&id).expect("class").nodes);
            let mut nodes: Vec<Node<O>> = stale.iter().map(|n| self.canonicalize(n)).collect();
            nodes.sort();
            nodes.dedup();
            self.classes.get_mut(&id).expect("class").nodes = nodes;
        }
        unions
    }

    /// Re-canonicalize the parents of class `id`, merging the ones that became congruent.
    fn repair(&mut self, id: Id) -> usize {
        let id = self.find_mut(id);
        let parents = std::mem::take(&mut self.classes.get_mut(&id).expect("class").parents);
        for (node, _) in &parents {
            self.memo.remove(node);
        }
        let mut unions = 0;
        let mut kept: BTreeMap<Node<O>, Id> = BTreeMap::new();
        for (node, pid) in parents {
            let canon = self.canonicalize(&node);
            // Merged classes concatenate their parent lists, so two parents that became
            // congruent always meet in `kept` below; this check against `memo` is defence
            // in depth (removing it fails no test, journal 0054). The insert is required.
            match self.memo.get(&canon) {
                Some(&other) => {
                    if self.union(other, pid, Why::Congruence) {
                        unions += 1;
                    }
                }
                None => {
                    self.memo.insert(canon.clone(), pid);
                }
            }
            match kept.get(&canon) {
                Some(&other) => {
                    if self.union(other, pid, Why::Congruence) {
                        unions += 1;
                    }
                }
                None => {
                    kept.insert(canon, pid);
                }
            }
        }
        let root = self.find_mut(id);
        self.classes.get_mut(&root).expect("class").parents.extend(kept);
        unions
    }

    // ----- reading ---------------------------------------------------------------------

    /// Classes by representative id, in ascending order.
    pub fn classes(&self) -> impl Iterator<Item = (Id, &EClass<O>)> {
        self.classes.iter().map(|(&id, c)| (id, c))
    }

    /// The class whose representative is `id` (pass a representative, or call `find`).
    pub fn class(&self, id: Id) -> &EClass<O> {
        &self.classes[&self.find(id)]
    }

    /// Number of node ids ever created.
    pub fn node_count(&self) -> usize {
        self.added.len()
    }

    /// Number of classes.
    pub fn class_count(&self) -> usize {
        self.classes.len()
    }

    /// The node with id `id`, as it was added.
    pub fn node(&self, id: Id) -> &Node<O> {
        &self.added[id.idx()]
    }

    /// The id of a node with this form, if present (children are canonicalized first).
    pub fn lookup(&self, node: &Node<O>) -> Option<Id> {
        self.memo.get(&self.canonicalize(node)).copied()
    }

    /// True if no unions are waiting for a rebuild.
    pub fn is_clean(&self) -> bool {
        self.pending.is_empty()
    }

    // ----- explanations ----------------------------------------------------------------

    /// Why `a` and `b` are equal: a chain of steps from `a` to `b`, each a given fact, a
    /// rule instance or a congruence. `None` if they are not in one class.
    ///
    /// Ids name nodes, not terms: once `p = q`, `f(p)` and `f(q)` are one node and their
    /// chain is empty. To explain a whole term, explain each child against its own id too.
    pub fn explain(&self, a: Id, b: Id) -> Option<Vec<Step>> {
        if self.find(a) != self.find(b) {
            return None;
        }
        let up = |mut x: Id| {
            let mut path = vec![x];
            while let Some((p, _)) = &self.proof[x.idx()] {
                x = *p;
                path.push(x);
            }
            path
        };
        let (pa, pb) = (up(a), up(b));
        let lca = *pa.iter().find(|x| pb.contains(x)).expect("same proof tree");
        let mut steps = Vec::new();
        for &x in pa.iter().take_while(|&&x| x != lca) {
            let (to, why) = self.proof[x.idx()].clone().expect("edge");
            steps.push(Step { from: x, to, why });
        }
        let mut down = Vec::new();
        for &y in pb.iter().take_while(|&&y| y != lca) {
            let (from, why) = self.proof[y.idx()].clone().expect("edge");
            down.push(Step { from, to: y, why });
        }
        steps.extend(down.into_iter().rev());
        Some(steps)
    }
}
