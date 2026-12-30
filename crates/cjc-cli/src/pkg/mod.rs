//! Packages: what a library claims about its functions, and whether that is so.
//!
//! Design: `docs/program/PHASE-A-DESIGN.md`. Steps A1 to A4 have the manifest, its comparison
//! with the files, the hashes, the certificates and `cjcl pkg verify`.

pub mod attest;
pub mod audit;
pub mod certificate;
pub mod exports;
pub mod hashes;
pub mod manifest;
pub mod references;
pub mod tools;
pub mod tree;
pub mod verify;
