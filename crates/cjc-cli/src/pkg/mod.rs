//! Packages: what a library claims about its functions, and whether that is so.
//!
//! Design: `docs/program/PHASE-A-DESIGN.md`. Steps A1 to A3 have the manifest, its comparison
//! with the files, the hashes and the certificates. `cjcl pkg verify` follows in A4.

pub mod attest;
pub mod certificate;
pub mod exports;
pub mod hashes;
pub mod manifest;
