//! Computes `runtime_hash`: SHA-256 over the sources of every crate that runs a program.
//!
//! A library function calls builtins written in Rust. If one of them changes, the function changes
//! too, and no CJC-Lang file shows it (`docs/program/PHASE-A-DESIGN.md`, section 4).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::{env, fs};

/// The executors; what they need is found in their `Cargo.toml`.
const ROOTS: [&str; 3] = ["cjc-eval", "cjc-mir-exec", "cjc-module"];

fn main() {
    let here = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let crates = here.join("..");
    println!("cargo:rerun-if-changed=build.rs");
    let (hash, names) = if ROOTS.iter().all(|c| crates.join(c).join("Cargo.toml").is_file()) {
        let names = needed(&crates);
        (format!("sha256:{}", hex(&sha256(&listing(&crates, &names)))), names)
    } else {
        // A released crate has no neighbours. The release writes the value into this file.
        println!("cargo:rerun-if-changed=runtime_hash.txt");
        let text = fs::read_to_string(here.join("runtime_hash.txt")).unwrap_or_default();
        (text.trim().to_string(), BTreeSet::new())
    };
    println!("cargo:rustc-env=CJC_RUNTIME_HASH={hash}");
    println!("cargo:rustc-env=CJC_RUNTIME_CRATES={}", names.into_iter().collect::<Vec<_>>().join(" "));
}

/// `ROOTS` and all their dependencies in this repository.
fn needed(crates: &Path) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    let mut open: Vec<String> = ROOTS.iter().map(|c| c.to_string()).collect();
    while let Some(name) = open.pop() {
        let Ok(text) = fs::read_to_string(crates.join(&name).join("Cargo.toml")) else { continue };
        if !names.insert(name) {
            continue;
        }
        let mut inside = false;
        for line in text.lines().map(str::trim) {
            if line.starts_with('[') {
                inside = line == "[dependencies]";
            } else if inside {
                open.extend(line.split(['.', '=', ' ']).next().filter(|n| !n.is_empty()).map(str::to_string));
            }
        }
    }
    names
}

/// Every file with its name and length. Windows line ends become `\n`, or two checkouts of the same
/// commit would differ.
fn listing(crates: &Path, names: &BTreeSet<String>) -> Vec<u8> {
    let mut files = BTreeMap::new();
    for name in names {
        for part in ["Cargo.toml", "build.rs", "src"] {
            let path = crates.join(name).join(part);
            if path.exists() {
                println!("cargo:rerun-if-changed={}", path.display());
                collect(&path, format!("{name}/{part}"), &mut files);
            }
        }
    }
    let mut out = Vec::new();
    for (name, text) in files {
        out.extend(format!("{name}\n{}\n", text.len()).bytes());
        out.extend(text);
    }
    out
}

fn collect(path: &Path, name: String, files: &mut BTreeMap<String, Vec<u8>>) {
    if path.is_dir() {
        for entry in fs::read_dir(path).unwrap() {
            let entry = entry.unwrap();
            collect(&entry.path(), format!("{name}/{}", entry.file_name().to_string_lossy()), files);
        }
    } else {
        let bytes = fs::read(path).unwrap();
        let crlf = |i: usize| bytes[i] == b'\r' && bytes.get(i + 1) == Some(&b'\n');
        files.insert(name, (0..bytes.len()).filter(|i| !crlf(*i)).map(|i| bytes[i]).collect());
    }
}

fn hex(hash: &[u8]) -> String {
    hash.iter().map(|b| format!("{b:02x}")).collect()
}

/// SHA-256 once more: with `cjc_snap::hash` as a build dependency, the runtime would be compiled
/// twice. A test compares the two.
fn sha256(data: &[u8]) -> Vec<u8> {
    // The first 32 bits of the fractional parts of the cube roots (k) and square roots (h) of the
    // first primes, by integer arithmetic.
    let primes: Vec<u128> = (2u128..).filter(|n| (2..*n).all(|d| n % d != 0)).take(64).collect();
    let root = |value: u128, power: u32| {
        let (mut low, mut high) = (0u128, 1u128 << 40);
        while high - low > 1 {
            let middle = (low + high) / 2;
            if middle.pow(power) <= value { low = middle } else { high = middle }
        }
        low as u32
    };
    let k: Vec<u32> = primes.iter().map(|p| root(p << 96, 3)).collect();
    let mut h: Vec<u32> = primes[..8].iter().map(|p| root(p << 64, 2)).collect();

    let mut message = data.to_vec();
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend((data.len() as u64 * 8).to_be_bytes());
    let mut w = [0u32; 64];
    for block in message.chunks_exact(64) {
        for (word, bytes) in w.iter_mut().zip(block.chunks_exact(4)) {
            *word = u32::from_be_bytes(bytes.try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let mut v: [u32; 8] = h[..].try_into().unwrap();
        for i in 0..64 {
            let [a, b, c, d, e, f, g, last] = v;
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let t1 = last.wrapping_add(s1).wrapping_add((e & f) ^ (!e & g)).wrapping_add(k[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let t2 = s0.wrapping_add((a & b) ^ (a & c) ^ (b & c));
            v = [t1.wrapping_add(t2), a, b, c, d.wrapping_add(t1), e, f, g];
        }
        for (sum, new) in h.iter_mut().zip(v) {
            *sum = sum.wrapping_add(new);
        }
    }
    h.iter().flat_map(|word| word.to_be_bytes()).collect()
}
