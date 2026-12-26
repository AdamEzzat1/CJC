//! Typed differential fuzzer for CJC-Lang (DAPP Phase 2,
//! `docs/program/PHASE2-DESIGN.md`).
//!
//! `gen` builds a typed program from a seed and a profile, `ast` prints it as
//! CJC source, `run` executes it in every executor and under several schedules,
//! `meta` rewrites it in ways that must not change the result, and `shrink` reduces a failing program
//! while it keeps failing the same way. `teach` and `tidy` write cases that
//! `oracles/fuzz.py` gives to NumPy, Julia and R. `grad` does the same for
//! gradients, with PyTorch and JAX. `numeric` compares register code with the
//! interpreters. `archive` measures how varied programs are, and `evolve` breeds new programs from
//! rare ones with the edits of `mutate`.

pub mod archive;
pub mod ast;
pub mod evolve;
pub mod gen;
pub mod grad;
pub mod meta;
pub mod mutate;
pub mod numeric;
pub mod rng;
pub mod rules;
pub mod run;
pub mod shrink;
pub mod stats;
pub mod sweep;
pub mod teach;
pub mod tidy;
