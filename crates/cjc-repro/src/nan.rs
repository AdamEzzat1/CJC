//! No signaling NaNs in CJC values (ADR-0062).
//!
//! Arithmetic never produces a signaling NaN, but decoding raw bytes can
//! (`Tensor.from_bytes`, `snap_load`, typed storage). Every decoder that turns
//! bytes into an `f64` a program can see passes the result through
//! [`quiet_nan`]. With that, every NaN a program holds is quiet, and the
//! optimizer's `x * 1 → x`, `x / 1 → x` and `x - 0 → x` keep every bit: IEEE
//! arithmetic on a quiet NaN returns it unchanged on CJC's targets.
//!
//! Quieting sets one bit (the top mantissa bit) and keeps the sign and payload,
//! which is what x86-64 and AArch64 do when arithmetic meets a signaling NaN.

/// The quiet bit of an IEEE-754 binary64 NaN: the top bit of the mantissa.
pub const QUIET_BIT: u64 = 0x0008_0000_0000_0000;

/// `x` with its quiet bit set if it is a NaN; any other value, bit for bit.
#[inline]
pub fn quiet_nan(x: f64) -> f64 {
    if x.is_nan() {
        f64::from_bits(x.to_bits() | QUIET_BIT)
    } else {
        x
    }
}

/// `f64::from_bits` for decoders: the same, except a signaling NaN is quieted.
#[inline]
pub fn f64_from_bits_quiet(bits: u64) -> f64 {
    quiet_nan(f64::from_bits(bits))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_nan_values_keep_every_bit() {
        for x in [0.0, -0.0, 1.0, -1.5, f64::INFINITY, f64::NEG_INFINITY, f64::MIN_POSITIVE,
                  f64::from_bits(1), f64::MAX, f64::MIN] {
            assert_eq!(quiet_nan(x).to_bits(), x.to_bits(), "{x:e}");
        }
    }

    #[test]
    fn a_signaling_nan_becomes_quiet_with_its_sign_and_payload() {
        let s = 0xfff0_0000_0000_0005u64; // negative, signaling, payload 5
        assert_eq!(f64_from_bits_quiet(s).to_bits(), 0xfff8_0000_0000_0005);
    }

    #[test]
    fn a_quiet_nan_is_unchanged() {
        for bits in [0x7ff8_0000_0000_0000u64, 0x7ff8_0000_0000_0123, 0xfff8_0000_0000_0000] {
            assert_eq!(f64_from_bits_quiet(bits).to_bits(), bits);
        }
    }

    #[test]
    fn quieting_matches_the_hardware_on_this_target() {
        let s = f64::from_bits(0x7ff0_0000_0000_0001);
        let by_hardware = std::hint::black_box(s) * std::hint::black_box(1.0);
        assert_eq!(quiet_nan(s).to_bits(), by_hardware.to_bits());
    }
}
