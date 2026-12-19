//! Typed differential fuzzer for CJC-Lang (DAPP Phase 2,
//! `docs/program/PHASE2-DESIGN.md`).
//!
//! `gen` builds a typed program from a seed and a profile, `ast` prints it as
//! CJC source, `run` executes it in every executor and under several schedules,
//! `meta` rewrites it in ways that must not change the result, and `shrink` reduces a failing program while it keeps failing
//! the same way.

pub mod ast;
pub mod gen;
pub mod meta;
pub mod rng;
pub mod run;
pub mod shrink;
