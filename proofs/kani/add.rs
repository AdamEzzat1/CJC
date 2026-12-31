
// Kani: one call of `BinnedAccumulatorF64::add` does what `Reduce.add` in
// `lib/reduce/certs/exact_sum.lean` does, for every f64 and every state that the Lean invariant allows
// (journal 0111). `scripts/check_kani.sh` puts this text behind the f64 half of
// `crates/cjc-runtime/src/accumulator.rs`, in a copy, because the fields are private.
//
// Not proved: the call that also carries digits over, once every 2^30 values (no answer after 25
// minutes), `merge` and `finalize`. A person must see that this statement and the Lean model agree.

/// What `add` must do.
#[allow(dead_code)]
mod statement {
    use super::*;

    /// `Below ((pending + 1) * 2^32) limbs` and `pending < 2^30` from `exact_sum.lean`.
    pub fn allowed(a: &BinnedAccumulatorF64) -> bool {
        let bound = (a.pending as i64 + 1) << 32;
        a.pending < F64_PENDING_LIMIT && a.limbs[..F64_LIMBS - 1].iter().all(|&x| -bound < x && x < bound)
    }

    /// `Reduce.add` from `exact_sum.lean`, for a state that is not normalised by this call.
    pub fn check(old: &BinnedAccumulatorF64, bits: u64, watched: usize) {
        let mut new = old.clone();
        new.add(f64::from_bits(bits));
        let (expo, frac, negative) = ((bits >> 52) % 2048, bits % (1 << 52), bits >> 63 == 1);
        let (mut nan, mut pos, mut neg, mut pending) = (old.has_nan, old.pos_inf_count, old.neg_inf_count, old.pending);
        let mut delta = 0i64;
        if expo == 2047 {
            if frac != 0 {
                nan = true;
            } else if negative {
                neg = neg.saturating_add(1);
            } else {
                pos = pos.saturating_add(1);
            }
        } else {
            let mant = if expo == 0 { frac } else { frac + (1 << 52) };
            let place = if expo == 0 { 0 } else { expo - 1 } as usize;
            if mant != 0 {
                let w = (mant as u128) << (place % 32);
                let digit = match watched.wrapping_sub(place / 32) {
                    0 => w % (1 << 32),
                    1 => (w >> 32) % (1 << 32),
                    2 => w >> 64,
                    _ => 0,
                };
                delta = if negative { -(digit as i64) } else { digit as i64 };
                pending += 1;
            }
        }
        assert!(new.limbs[watched] == old.limbs[watched] + delta);
        assert!(new.pending == pending && new.has_nan == nan);
        assert!(new.pos_inf_count == pos && new.neg_inf_count == neg);
        assert!(new.total_count == old.total_count.saturating_add(1));
        // The invariant holds again, for the limb we watch.
        let bound = (new.pending as i64 + 1) << 32;
        assert!(watched == F64_LIMBS - 1 || (-bound < new.limbs[watched] && new.limbs[watched] < bound));
    }
}

#[cfg(kani)]
mod proof {
    use super::*;

    #[kani::proof]
    #[kani::unwind(69)]
    fn add_does_what_the_model_says() {
        let old = BinnedAccumulatorF64 {
            limbs: kani::any(),
            pending: kani::any(),
            pos_inf_count: kani::any(),
            neg_inf_count: kani::any(),
            has_nan: kani::any(),
            total_count: kani::any(),
        };
        kani::assume(statement::allowed(&old) && old.pending < F64_PENDING_LIMIT - 1);
        let watched: usize = kani::any();
        kani::assume(watched < F64_LIMBS);
        let bits: u64 = kani::any();
        // The assumptions leave the interesting cases possible.
        kani::cover!(old.pending == F64_PENDING_LIMIT - 2 && old.limbs[watched] < 0 && bits >> 63 == 1);
        kani::cover!((bits >> 52) % 2048 == 2046 && watched == 65);
        kani::cover!((bits >> 52) % 2048 == 0 && bits % (1 << 52) != 0);
        kani::cover!((bits >> 52) % 2048 == 2047 && old.neg_inf_count == u32::MAX);
        statement::check(&old, bits, watched);
    }
}

#[cfg(test)]
mod sampled {
    use super::*;

    #[test]
    fn the_statement_holds_for_a_sample() {
        let mut s = 7u64;
        let mut next = || {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let z = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        for i in 0..200_000u64 {
            let pending = if i % 4 == 0 { F64_PENDING_LIMIT - 2 } else { (next() % (F64_PENDING_LIMIT as u64 - 1)) as u32 };
            let bound = (pending as i64 + 1) << 32;
            let mut limbs = [0i64; F64_LIMBS];
            for x in limbs.iter_mut() {
                *x = match next() % 4 { 0 => bound - 1, 1 => 1 - bound, _ => (next() as i64) % bound };
            }
            let count = if i % 3 == 0 { u32::MAX } else { next() as u32 };
            let old = BinnedAccumulatorF64 { limbs, pending, pos_inf_count: count, neg_inf_count: count,
                has_nan: i % 2 == 0, total_count: if i % 5 == 0 { u64::MAX } else { next() } };
            assert!(statement::allowed(&old));
            let (sign, expo) = (next() << 63, i % 2048);
            let frac = match next() % 4 { 0 => 0, 1 => F64_FRAC_MASK, _ => next() & F64_FRAC_MASK };
            for watched in 0..F64_LIMBS {
                statement::check(&old, sign | expo << 52 | frac, watched);
            }
        }
    }
}
