//! A `LazyView` gives what the same steps give when each runs at once, for `collect` and for
//! `collect_batched` (docs/journal/0030).

use cjc_data::lazy::{JoinType, LazyView};
use cjc_data::{ArrangeKey, Column, DBinOp, DExpr, DataFrame, TidyAgg, TidyError, TidyFrame};
use cjc_repro::Rng;

#[derive(Clone, Debug)]
enum Step {
    Filter(DExpr),
    Select(Vec<String>),
    Mutate(String, DExpr),
    Arrange(String, bool),
    /// Key, column, and the names of the two new columns.
    Summarise(String, String, [String; 2]),
    Distinct(String),
    Join(JoinType, String, DataFrame, Vec<Step>),
}

/// Run one step now.
fn direct(f: TidyFrame, step: &Step) -> Result<TidyFrame, TidyError> {
    let v = f.view();
    let df = match step {
        Step::Filter(p) => v.filter(p)?.materialize()?,
        Step::Select(c) => v.select(&c.iter().map(|s| s.as_str()).collect::<Vec<_>>())?.materialize()?,
        Step::Mutate(name, e) => return v.mutate(&[(name, e.clone())]),
        Step::Arrange(c, down) => v.arrange(&[ArrangeKey { col_name: c.clone(), descending: *down }])?.materialize()?,
        Step::Summarise(k, c, [n, first]) => {
            return v.group_by(&[k])?.summarise(&[(n, TidyAgg::Count), (first, TidyAgg::First(c.clone()))]);
        }
        Step::Distinct(c) => v.distinct(&[c])?.materialize()?,
        Step::Join(kind, key, right, steps) => {
            let r = all_direct(right, steps)?.view();
            let on = [(key.as_str(), "rk")];
            match kind {
                JoinType::Inner => return v.inner_join(&r, &on),
                JoinType::Left => return v.left_join(&r, &on),
                JoinType::Semi => v.semi_join(&r, &on)?.materialize()?,
                JoinType::Anti => v.anti_join(&r, &on)?.materialize()?,
            }
        }
    };
    Ok(TidyFrame::from_df(df))
}

fn all_direct(df: &DataFrame, steps: &[Step]) -> Result<TidyFrame, TidyError> {
    steps.iter().try_fold(TidyFrame::from_df(df.clone()), direct)
}

fn lazy(df: &DataFrame, steps: &[Step]) -> LazyView {
    steps.iter().fold(LazyView::from_df(df.clone()), |v, step| match step.clone() {
        Step::Filter(p) => v.filter(p),
        Step::Select(c) => v.select(c),
        Step::Mutate(name, e) => v.mutate(vec![(name, e)]),
        Step::Arrange(c, down) => v.arrange(vec![ArrangeKey { col_name: c, descending: down }]),
        // `First` keeps it off the streaming path, which has its own order of groups.
        Step::Summarise(k, c, [n, first]) => {
            v.group_summarise(vec![k], vec![(n, TidyAgg::Count), (first, TidyAgg::First(c))])
        }
        Step::Distinct(c) => v.distinct(vec![c]),
        Step::Join(kind, key, right, steps) => v.join(lazy(&right, &steps), vec![(key, "rk".into())], kind),
    })
}

/// Names, types and cells. A frame without rows has only names: a computed column without
/// rows is Float, whatever it holds otherwise.
fn text(f: Result<TidyFrame, TidyError>) -> Result<String, String> {
    let f = f.map_err(|e| format!("{e:?}"))?;
    let df = f.borrow();
    let column = |(name, c): &(String, Column)| match c {
        _ if df.nrows() == 0 => name.clone(),
        Column::Float(v) => format!("{name}: {:x?}", v.iter().map(|x| x.to_bits()).collect::<Vec<_>>()),
        c => format!("{name}: {c:?}"),
    };
    Ok(df.columns.iter().map(column).collect::<Vec<_>>().join("\n"))
}

fn col(name: &str) -> DExpr {
    DExpr::Col(name.into())
}

fn op(op: DBinOp, left: DExpr, right: DExpr) -> DExpr {
    DExpr::BinOp { op, left: Box::new(left), right: Box::new(right) }
}

fn frame(columns: Vec<(&str, Column)>) -> DataFrame {
    DataFrame::from_columns(columns.into_iter().map(|(n, c)| (n.to_string(), c)).collect()).unwrap()
}

fn same(df: &DataFrame, steps: &[Step]) {
    let want = text(all_direct(df, steps)).expect("the steps are valid");
    for (how, got) in [("collect", lazy(df, steps).collect()), ("collect_batched", lazy(df, steps).collect_batched())] {
        assert_eq!(text(got).as_ref(), Ok(&want), "{how}: {steps:?}");
    }
}

fn left() -> DataFrame {
    frame(vec![("k", Column::Int(vec![1, 2, 3])), ("x", Column::Int(vec![30, 10, 20]))])
}

fn right() -> DataFrame {
    frame(vec![("rk", Column::Int(vec![1, 2])), ("r", Column::Int(vec![5, 8]))])
}

fn join(kind: JoinType) -> Step {
    Step::Join(kind, "k".into(), right(), vec![])
}

#[test]
fn a_filter_on_the_right_side_stays_above_a_left_join() {
    same(&left(), &[join(JoinType::Left), Step::Filter(op(DBinOp::Gt, col("r"), DExpr::LitInt(6)))]);
}

#[test]
fn a_filter_before_a_left_join_would_change_the_type_of_the_right_side() {
    // With the row k = 3 in the join, r has a missing cell and is Float, and 5 / 2 is 2.5.
    let below = Step::Filter(op(DBinOp::Lt, col("k"), DExpr::LitInt(3)));
    same(&left(), &[join(JoinType::Left), below, Step::Mutate("half".into(), op(DBinOp::Div, col("r"), DExpr::LitInt(2)))]);
}

#[test]
fn a_filter_on_a_column_that_the_join_drops_is_an_error() {
    for (kind, name) in [(JoinType::Semi, "r"), (JoinType::Anti, "r"), (JoinType::Inner, "rk"), (JoinType::Left, "rk")] {
        let steps = [join(kind), Step::Filter(op(DBinOp::Gt, col(name), DExpr::LitInt(1)))];
        assert!(all_direct(&left(), &steps).is_err());
        assert!(lazy(&left(), &steps).collect().is_err(), "{kind:?} {name}");
        assert!(lazy(&left(), &steps).collect_batched().is_err(), "{kind:?} {name}");
    }
}

#[test]
fn a_filter_stays_above_a_window_function() {
    let keep = Step::Filter(op(DBinOp::Gt, col("k"), DExpr::LitInt(1)));
    same(&left(), &[Step::Mutate("sum".into(), DExpr::CumSum(Box::new(col("x")))), keep]);
}

#[test]
fn a_filter_protects_the_next_one_from_a_division_by_zero() {
    let df = frame(vec![("x", Column::Int(vec![6, 6])), ("y", Column::Int(vec![0, 2]))]);
    let ratio = op(DBinOp::Gt, op(DBinOp::Div, col("x"), col("y")), DExpr::LitInt(1));
    same(&df, &[Step::Filter(op(DBinOp::Ne, col("y"), DExpr::LitInt(0))), Step::Filter(ratio)]);
    // Here an inner join removes the row with k = 0.
    let df = frame(vec![("k", Column::Int(vec![0, 2]))]);
    let ratio = op(DBinOp::Gt, op(DBinOp::Div, DExpr::LitInt(6), col("k")), DExpr::LitInt(1));
    same(&df, &[join(JoinType::Inner), Step::Filter(ratio)]);
}

#[test]
fn a_select_keeps_the_order_of_its_columns() {
    same(&left(), &[Step::Select(vec!["x".into(), "k".into()])]);
}

#[test]
fn batches_do_not_cut_a_window_and_keep_the_columns_of_an_empty_result() {
    let df = frame(vec![("k", Column::Int((0..5000).collect()))]);
    for e in [DExpr::RowNumber, DExpr::CumSum(Box::new(col("k"))), DExpr::Lag(Box::new(col("k")), 1)] {
        same(&df, &[Step::Mutate("w".into(), e)]);
    }
    let none = Step::Filter(op(DBinOp::Lt, col("k"), DExpr::LitInt(0)));
    same(&df, &[none, Step::Mutate("z".into(), col("k"))]);
    assert!(lazy(&df, &[Step::Select(vec!["k".into(), "nope".into()])]).collect_batched().is_err());
}

struct Gen {
    rng: Rng,
    made: usize,
}

impl Gen {
    fn below(&mut self, n: usize) -> usize {
        (self.rng.next_u64() % n as u64) as usize
    }

    fn pick<'a>(&mut self, from: &[&'a str]) -> &'a str {
        from[self.below(from.len())]
    }

    /// A frame with the key `key`, an Int, a Float with NaN, and a Str, named after `tag`.
    fn frame(&mut self, key: &str, tag: &str, rows: usize) -> DataFrame {
        let ints = |g: &mut Gen, n: usize| (0..rows).map(|_| g.below(n) as i64).collect::<Vec<_>>();
        let (k, i, f, s) = (ints(self, 6), ints(self, 9), ints(self, 7), ints(self, 3));
        let float = f.iter().map(|&x| if x == 6 { f64::NAN } else { x as f64 / 2.0 - 1.0 }).collect();
        let name = |c: &str| format!("{tag}{c}");
        frame(vec![
            (key, Column::Int(k)),
            (&name("i"), Column::Int(i)),
            (&name("f"), Column::Float(float)),
            (&name("s"), Column::Str(s.iter().map(|x| format!("v{x}")).collect())),
        ])
    }

    /// Steps that are valid on `df`, found by running each one.
    fn steps(&mut self, df: &DataFrame, n: usize, joins: bool) -> Vec<Step> {
        let mut steps: Vec<Step> = Vec::new();
        let mut now = TidyFrame::from_df(df.clone());
        while steps.len() < n {
            let step = {
                let df = now.borrow();
                let names: Vec<&str> = df.columns.iter().map(|c| c.0.as_str()).collect();
                let numeric: Vec<&str> =
                    df.columns.iter().filter(|c| !matches!(c.1, Column::Str(_))).map(|c| c.0.as_str()).collect();
                if numeric.is_empty() {
                    return steps;
                }
                self.step(&names, &numeric, joins)
            };
            let next = direct(now.clone(), &step);
            if let Ok(next) = next {
                now = next;
                steps.push(step);
            }
        }
        steps
    }

    fn step(&mut self, names: &[&str], numeric: &[&str], joins: bool) -> Step {
        let (a, b) = (self.pick(numeric), self.pick(numeric));
        match self.below(if joins { 14 } else { 10 }) {
            0..=3 => Step::Filter(self.predicate(a, b)),
            4 => {
                let mut cols: Vec<String> = names.iter().map(|s| s.to_string()).collect();
                for i in (1..cols.len()).rev() {
                    cols.swap(i, self.below(i + 1));
                }
                let n = if self.below(2) == 0 { cols.len() } else { 1 + self.below(cols.len()) };
                cols.truncate(n);
                Step::Select(cols)
            }
            5 | 6 => {
                self.made += 1;
                let name = if self.below(4) == 0 { self.pick(names).to_string() } else { format!("m{}", self.made) };
                let of = Box::new(col(a));
                Step::Mutate(name, match self.below(7) {
                    0 => DExpr::CumSum(of),
                    1 => DExpr::Lag(of, 1),
                    2 => DExpr::Rank(of),
                    3 => DExpr::RowNumber,
                    4 => op(DBinOp::Div, col(a), col(b)),
                    5 => col(self.pick(names)),
                    _ => op(DBinOp::Add, col(a), col(b)),
                })
            }
            7 => Step::Arrange(self.pick(names).into(), self.below(2) == 0),
            8 => Step::Distinct(self.pick(names).into()),
            9 => {
                self.made += 1;
                Step::Summarise(self.pick(names).into(), a.into(), ["n", "first"].map(|c| format!("{c}{}", self.made)))
            }
            _ => {
                let kind = [JoinType::Inner, JoinType::Left, JoinType::Semi, JoinType::Anti][self.below(4)];
                self.made += 1;
                let (tag, rows) = (format!("r{}", self.made), self.below(8));
                let right = self.frame("rk", &tag, rows);
                let n = self.below(3);
                let mut steps = self.steps(&right, n, false);
                // A computed column without rows is Float. Computed before the last row went, it
                // has its own type, and a left join shows the difference. This is a known limit.
                if all_direct(&right, &steps).unwrap().borrow().nrows() == 0 {
                    steps.retain(|s| !matches!(s, Step::Mutate(..)));
                }
                Step::Join(kind, a.into(), right, steps)
            }
        }
    }

    fn predicate(&mut self, a: &str, b: &str) -> DExpr {
        let cmp = [DBinOp::Gt, DBinOp::Le, DBinOp::Eq, DBinOp::Ne][self.below(4)];
        let lit = DExpr::LitInt(self.below(5) as i64);
        match self.below(6) {
            0 => op(cmp, col(a), col(b)),
            1 => op(cmp, op(DBinOp::Div, col(b), col(a)), lit),
            2 => op(DBinOp::Or, op(cmp, col(a), lit.clone()), op(DBinOp::Gt, col(b), lit)),
            _ => op(cmp, col(a), lit),
        }
    }
}

#[test]
fn random_steps_give_the_direct_result() {
    let count = std::env::var("LAZY_CASES").map_or(3000, |n| n.parse().unwrap());
    let mut g = Gen { rng: Rng::seeded(30), made: 0 };
    let (mut wrong, mut first, mut rows) = (0, None, 0);
    for case in 0..count {
        let n = if case % 50 == 0 { 4500 } else { g.below(12) };
        let df = g.frame("k", "", n);
        let len = 1 + g.below(6);
        // Two joins of 4,500 rows would be slow.
        let steps = g.steps(&df, len, n < 100);
        let direct = all_direct(&df, &steps);
        rows += direct.as_ref().map_or(0, |f| f.borrow().nrows());
        let want = text(direct);
        let got = [text(lazy(&df, &steps).collect()), text(lazy(&df, &steps).collect_batched())];
        if got.iter().any(|g| *g != want) {
            wrong += 1;
            if n < 100 && first.as_ref().map_or(true, |(len, _)| steps.len() < *len) {
                first = Some((steps.len(), format!("{df:?}\n{steps:?}\nwant {want:?}\ngot {got:?}")));
            }
        }
    }
    assert!(rows > count, "only {rows} rows in {count} cases");
    assert_eq!(wrong, 0, "of {count} cases. The shortest: {}", first.map_or(String::new(), |f| f.1));
}
