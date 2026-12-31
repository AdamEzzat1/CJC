#!/usr/bin/env bash
# Prove the statement in proofs/kani/add.rs about the Rust accumulator (journal 0111). About 2 minutes.
#
#   bash scripts/check_kani.sh [ACCUMULATOR.rs]
#
# Exit 0 only if the proof holds and the interesting cases are possible under its assumptions.
# Linux or macOS, with Kani 0.69.0:
#   cargo install --locked kani-verifier --version 0.69.0 && cargo kani setup
set -euo pipefail

want='Kani Rust Verifier 0.69.0'
root=$(cd "$(dirname "$0")/.." && pwd)
code=$(realpath "${1:-$root/crates/cjc-runtime/src/accumulator.rs}")

# Not in the repository: its rust-toolchain.toml asks for a Rust that Kani does not use.
work=$(mktemp -d)
cd "$work"
version=$(cargo kani --version)
case $version in
    "$want"*) ;;
    *) echo "FAIL: this needs $want, found $version"; exit 1 ;;
esac

mkdir src
# The f64 half of the file. The f32 half needs other parts of the runtime.
grep -q '^// f32 BinnedAccumulator' "$code" || { echo "FAIL: no heading of the f32 half in $code"; exit 1; }
sed -e '/^\/\/ f32 BinnedAccumulator/,$d' -e '/^use cjc_repro::/d' "$code" | cat - "$root/proofs/kani/add.rs" > src/lib.rs
cat > Cargo.toml <<TOML
[package]
name = "kani-add"
version = "0.0.0"
edition = "2021"

[workspace]
TOML

# A wrong statement shows up here within seconds.
cargo test --quiet --lib the_statement_holds_for_a_sample
cargo kani --output-format terse 2>&1 | tee kani.txt
grep -q '4 of 4 cover properties satisfied' kani.txt || { echo 'FAIL: the assumptions rule out a case'; exit 1; }
grep -q '1 successfully verified harnesses, 0 failures, 1 total' kani.txt || { echo 'FAIL: not one proof'; exit 1; }
echo 'OK: one call of add does what the Lean model says'
