//! Packages: what a library claims about its functions, and whether that is so.
//!
//! Design: `docs/program/PHASE-A-DESIGN.md`. Steps A1 and A2 have the manifest, its comparison
//! with the files, and the hashes. Certificates and `cjcl pkg verify` follow in A3 and A4.

pub mod exports;
pub mod hashes;
pub mod manifest;
