//! The archive of step 5: cells describe programs correctly, and the saved
//! programs still give one answer in every executor.

use cjc_difffuzz::archive::{self, cell, Archive, MAX_RANK};
use cjc_difffuzz::ast::{Expr, Op, Program, Ty};
use cjc_difffuzz::gen;

fn tensor(shape: &[usize]) -> Expr {
    Expr::default_of(&Ty::Tensor(shape.to_vec()))
}

fn program(outputs: Vec<Expr>) -> Program {
    Program { helpers: vec![], body: vec![], outputs, top_level: false, schedule_seed: 0 }
}

fn add(a: Expr, b: Expr, shape: &[usize]) -> Expr {
    Expr::new(Op::Bin("+"), vec![a, b], Ty::Tensor(shape.to_vec()))
}

#[test]
fn a_cell_names_what_the_program_does() {
    let name = |e: Expr| cell(&program(vec![e])).to_string();
    assert_eq!(
        name(Expr::default_of(&Ty::Int)),
        "scalar | rank 0 | broadcast none | depth 1 | memory none"
    );
    assert_eq!(
        name(add(tensor(&[4, 4]), tensor(&[4, 4]), &[4, 4])),
        "tensor arithmetic | rank 2 | broadcast none | depth 2 | memory to 16"
    );
    assert_eq!(
        name(add(tensor(&[3, 1]), tensor(&[3, 7]), &[3, 7])),
        "tensor arithmetic | rank 2 | broadcast stretch | depth 2 | memory to 4095"
    );
    assert_eq!(
        name(add(tensor(&[2, 3, 3]), tensor(&[3]), &[2, 3, 3])),
        "tensor arithmetic | rank 3 | broadcast rank | depth 2 | memory to 4095"
    );
    assert_eq!(
        name(add(tensor(&[2, 3]), tensor(&[1]), &[2, 3])),
        "tensor arithmetic | rank 2 | broadcast stretch and rank | depth 2 | memory to 16"
    );
    assert_eq!(
        name(add(tensor(&[64, 64]), Expr::default_of(&Ty::Float), &[64, 64])),
        "tensor arithmetic | rank 2 | broadcast scalar | depth 2 | memory parallel"
    );
    let product = Expr::new(Op::Method("matmul"), vec![tensor(&[2, 2]); 2], Ty::Tensor(vec![2, 2]));
    let sum = Expr::new(Op::Method("sum"), vec![product], Ty::Float);
    assert_eq!(name(sum), "matmul | rank 2 | broadcast none | depth 3-4 | memory to 16", "a tie goes to the rarer kind");
}

#[test]
fn the_smallest_program_of_a_cell_stays() {
    let of = |n: usize| program(vec![add(tensor(&[2, 2]), tensor(&[2, 2]), &[2, 2]); n]);
    let mut a = Archive::default();
    for n in [2, 1, 3] {
        a.add(of(n));
    }
    let elite = a.cells.values().next().unwrap();
    assert_eq!((a.cells.len(), elite.count, &elite.program), (1, 3, &of(1)));
}

/// Otherwise the number of possible cells is wrong.
#[test]
fn no_program_is_outside_the_grid() {
    for p in gen::PROFILES.iter().chain([&gen::PARALLEL]) {
        for seed in 0..500 {
            assert!(cell(&gen::generate(seed, p, true)).rank <= MAX_RANK);
        }
    }
}

/// `corpus/cells.cjcl`, written by `cjc-difffuzz archive --profile all`.
#[test]
fn every_saved_program_gives_one_answer() {
    let corpus = archive::read_corpus(include_str!("../corpus/cells.cjcl"));
    assert!(corpus.len() > 200, "{} programs", corpus.len());
    for (cell, source) in corpus {
        assert!(archive::runs(source), "{cell}\n{source}");
    }
}
