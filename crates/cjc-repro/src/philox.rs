//! Philox4x32-10 counter-based RNG with JAX-style explicit, splittable keys.
//!
//! Philox (Salmon, Moraes, Dror, Shaw, "Parallel random numbers: as easy as
//! 1, 2, 3", SC'11) maps a 128-bit counter and a 64-bit key to 128 random
//! bits through ten rounds of 32x32->64 multiplies and XORs. It has no state:
//! the output for counter `c` is a pure function of `(key, c)`. That is what
//! makes it fit for parallel streams. Element `i` of a draw can be computed
//! by any worker, in any order, and the bits do not depend on the schedule
//! (the same rule as the thermal-layer contract, ADR-0060).
//!
//! # Keys
//!
//! A [`Key`] is two 32-bit words. The API follows JAX's `jax.random`:
//!
//! * [`Key::from_seed`] makes a root key;
//! * [`Key::split`] derives `n` independent child keys;
//! * [`Key::fold_in`] derives one key from a key and an integer (a step
//!   number, a worker id);
//! * [`Key::bits`], [`Key::uniform_f64`], [`Key::normal_f64`] draw data.
//!
//! The counter's last word is a domain tag, so splitting, folding in and
//! drawing data never evaluate Philox at the same counter. Without the tag a
//! key's first split child would equal the first block of its data.
//!
//! Everything here is integer arithmetic except the final conversion to
//! `f64` and the Box–Muller transform, which uses [`crate::dmath`], so every
//! value is bit-identical on every platform.
//!
//! Pinned by the Random123 known-answer vectors (`tests/kat_vectors` in the
//! Random123 distribution); see the unit tests below.

use crate::dmath;

const M0: u32 = 0xD251_1F53;
const M1: u32 = 0xCD9E_8D57;
const W0: u32 = 0x9E37_79B9;
const W1: u32 = 0xBB67_AE85;

/// Domain tags, stored in counter word 3.
const TAG_BITS: u32 = 0;
const TAG_SPLIT: u32 = 1;
const TAG_FOLD: u32 = 2;

#[inline(always)]
fn mulhilo(a: u32, b: u32) -> (u32, u32) {
    let p = (a as u64) * (b as u64);
    ((p >> 32) as u32, p as u32)
}

/// One Philox4x32 round.
#[inline(always)]
fn round(ctr: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    let (hi0, lo0) = mulhilo(M0, ctr[0]);
    let (hi1, lo1) = mulhilo(M1, ctr[2]);
    [hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0]
}

/// Philox4x32 with ten rounds: the Random123 `philox4x32_10` function.
#[inline]
pub fn philox4x32_10(mut ctr: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    for r in 0..10 {
        if r > 0 {
            key[0] = key[0].wrapping_add(W0);
            key[1] = key[1].wrapping_add(W1);
        }
        ctr = round(ctr, key);
    }
    ctr
}

/// A Philox key: the whole state of a random stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Key(pub [u32; 2]);

impl Key {
    /// Root key from a 64-bit seed: low word first.
    pub fn from_seed(seed: u64) -> Key {
        Key([seed as u32, (seed >> 32) as u32])
    }

    /// The key packed into an `i64` (high word in the high half), the form
    /// `.cjcl` programs hold it in.
    pub fn to_i64(self) -> i64 {
        (((self.0[1] as u64) << 32) | self.0[0] as u64) as i64
    }

    /// Inverse of [`Key::to_i64`].
    pub fn from_i64(v: i64) -> Key {
        Key::from_seed(v as u64)
    }

    #[inline]
    fn eval(self, index: u64, tag: u32) -> [u32; 4] {
        philox4x32_10([index as u32, (index >> 32) as u32, 0, tag], self.0)
    }

    /// Child key `j` of a split; independent of how many children are taken.
    pub fn child(self, j: u64) -> Key {
        let o = self.eval(j, TAG_SPLIT);
        Key([o[0], o[1]])
    }

    /// `n` child keys. `split(n)[j] == child(j)` for every `n > j`.
    pub fn split(self, n: usize) -> Vec<Key> {
        (0..n as u64).map(|j| self.child(j)).collect()
    }

    /// A key derived from this key and `data`.
    pub fn fold_in(self, data: u64) -> Key {
        let o = self.eval(data, TAG_FOLD);
        Key([o[0], o[1]])
    }

    /// Block `block` of this key's data stream: 128 bits.
    pub fn bits(self, block: u64) -> [u32; 4] {
        self.eval(block, TAG_BITS)
    }

    /// The `index`-th 64-bit word of the data stream (two per block).
    #[inline]
    pub fn word(self, index: u64) -> u64 {
        let b = self.bits(index >> 1);
        let k = (index & 1) as usize * 2;
        ((b[k] as u64) << 32) | b[k + 1] as u64
    }

    /// The `index`-th uniform `f64` in `[0, 1)`: the top 53 bits of
    /// [`Key::word`], the same mapping as [`crate::Rng::next_f64`].
    #[inline]
    pub fn uniform_at(self, index: u64) -> f64 {
        (self.word(index) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// The `index`-th standard normal. Box–Muller on block `index / 2`:
    /// `r = sqrt(-2 ln(1 - u1))`, `t = 2 pi u2`; even indices take
    /// `r cos t`, odd ones `r sin t`. `1 - u1` lies in `(0, 1]`, so the log
    /// is finite.
    #[inline]
    pub fn normal_at(self, index: u64) -> f64 {
        let b = self.bits(index >> 1);
        let u1 = ((((b[0] as u64) << 32) | b[1] as u64) >> 11) as f64 / (1u64 << 53) as f64;
        let u2 = ((((b[2] as u64) << 32) | b[3] as u64) >> 11) as f64 / (1u64 << 53) as f64;
        let r = (-2.0 * dmath::ln(1.0 - u1)).sqrt();
        let (s, c) = dmath::sin_cos(2.0 * std::f64::consts::PI * u2);
        if index & 1 == 0 { r * c } else { r * s }
    }

    /// Fill `out` with uniforms `start .. start + out.len()`. Any partition
    /// of an index range into calls gives the same bits as one call.
    pub fn fill_uniform_f64(self, start: u64, out: &mut [f64]) {
        for (i, x) in out.iter_mut().enumerate() {
            *x = self.uniform_at(start + i as u64);
        }
    }

    /// Fill `out` with normals `start .. start + out.len()`.
    pub fn fill_normal_f64(self, start: u64, out: &mut [f64]) {
        for (i, x) in out.iter_mut().enumerate() {
            *x = self.normal_at(start + i as u64);
        }
    }

    /// `n` uniforms in `[0, 1)`.
    pub fn uniform_f64(self, n: usize) -> Vec<f64> {
        let mut v = vec![0.0; n];
        self.fill_uniform_f64(0, &mut v);
        v
    }

    /// `n` standard normals.
    pub fn normal_f64(self, n: usize) -> Vec<f64> {
        let mut v = vec![0.0; n];
        self.fill_normal_f64(0, &mut v);
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Random123 `tests/kat_vectors`, philox4x32 10 rounds:
    // https://github.com/DEShawResearch/random123/blob/main/tests/kat_vectors
    const KAT: [([u32; 4], [u32; 2], [u32; 4]); 3] = [
        ([0, 0, 0, 0], [0, 0], [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]),
        (
            [0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff],
            [0xffffffff, 0xffffffff],
            [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd],
        ),
        (
            [0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344],
            [0xa4093822, 0x299f31d0],
            [0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1],
        ),
    ];

    #[test]
    fn random123_known_answers() {
        for (ctr, key, want) in KAT {
            assert_eq!(philox4x32_10(ctr, key), want, "ctr {ctr:08x?} key {key:08x?}");
        }
    }

    #[test]
    fn key_packs_round_trip() {
        for s in [0u64, 1, 42, u64::MAX, 0x8000_0000_0000_0000, 0x1234_5678_9abc_def0] {
            let k = Key::from_seed(s);
            assert_eq!(Key::from_i64(k.to_i64()), k);
            assert_eq!(k.to_i64() as u64, s);
        }
    }

    #[test]
    fn split_prefix_stable_and_domains_disjoint() {
        let k = Key::from_seed(42);
        let a = k.split(3);
        let b = k.split(10);
        assert_eq!(a[..], b[..3]);
        let mut all: Vec<[u32; 2]> = b.iter().map(|c| c.0).collect();
        all.push(k.fold_in(0).0);
        all.push(k.fold_in(1).0);
        let d = k.bits(0);
        all.push([d[0], d[1]]);
        all.push(k.0);
        let n = all.len();
        all.sort();
        all.dedup();
        assert_eq!(all.len(), n, "split children, fold-ins, data and parent must differ");
    }

    #[test]
    fn uniform_in_range_and_normal_finite() {
        let k = Key::from_seed(7);
        for i in 0..10_000 {
            let u = k.uniform_at(i);
            assert!((0.0..1.0).contains(&u));
            assert!(k.normal_at(i).is_finite());
        }
    }
}
