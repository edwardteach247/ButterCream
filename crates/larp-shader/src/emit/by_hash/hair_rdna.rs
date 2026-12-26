//! Audit & IEEE-754 bitwise-finite contract for the 4 `60-vodka-rdna` hair-strand
//! compute kernels (`0abf2eb` + `7bbe590`, `NS3-5.1` Wave 2 Lane 3).
//!
//! Verified directly against `created-shaders.bin` (all 4 present):
//! - `1ea7e2dbf731c8dc` (`len = 2752`, `fnv = 0xa328_35c1_bc29_fbe6`): repacks 32
//!   independent strands per Wave32 (`[numthreads(32,1,1)]`), removing 1,536 B LDS
//!   and 2 barriers, **requiring host `Dispatch X / 32`** scaling in
//!   `larp-gpu/{draw,indirect}.rs` (plus 3 `isfinite()` checks in reference HLSL).
//!   `INFEASIBLE_WITHOUT_HLSL` (+ host dispatch divisor).
//! - `889d32cc4e668148` (`len = 2880`, `fnv = 0x2d0f_d4c5_7bcd_bda7`): repacks
//!   8-lane groups to 32-lane groups, skips unchanged flags/prev_pos writes, and
//!   uses `f32tof16`/`f16tof32`, **requiring host `Dispatch X / 4`** scaling in
//!   `larp-gpu/{draw,indirect}.rs`. `INFEASIBLE_WITHOUT_HLSL` (+ host divisor).
//! - `4a05640ec16718ad` (`len = 9280`, `fnv = 0x7725_4950_a07c_a3d1`): full
//!   1,127-line structured rewrite eliminating 22 exec-mask blocks, 282 loop
//!   selects, 116 legacy-mul guards, 2x i64 div/mod, and 7x `v_sin_f32` wrappers.
//!   `INFEASIBLE_WITHOUT_HLSL`.
//! - `4115dd63f99a09d7` (`len = 384`, `fnv = 0x841c_2da0_2919_b737`): already issues
//!   coalesced `Load2` before `s_waitcnt lgkmcnt(0)` in retail GFX10; reference win
//!   is solely forcing `[WaveSize(64)]` (no per-hash wave64 override in `by_hash`).
//!   `INFEASIBLE_WITHOUT_HLSL`.
//!
//! Zero SM6 `isfinite()` anywhere: any future pure-Rust finite guard MUST use the
//! bitwise IEEE-754 exponent check [`is_finite_f32_bits`].

/// Bitwise IEEE-754 single-precision finiteness test (exponent != `0xFF`).
/// Replaces banned SM6 `isfinite()` intrinsics with zero special-float ops.
#[inline]
#[allow(dead_code)]
pub(crate) const fn is_finite_f32_bits(bits: u32) -> bool {
    (bits & 0x7F80_0000) != 0x7F80_0000
}

#[allow(dead_code)]
pub(crate) const KERNELS: &[(u64, usize, u64, u32, &str)] = &[
    (0x1ea7_e2db_f731_c8dc, 2752, 0xa328_35c1_bc29_fbe6, 32, "INFEASIBLE_WITHOUT_HLSL"),
    (0x889d_32cc_4e66_8148, 2880, 0x2d0f_d4c5_7bcd_bda7, 4, "INFEASIBLE_WITHOUT_HLSL"),
    (0x4a05_640e_c167_18ad, 9280, 0x7725_4950_a07c_a3d1, 1, "INFEASIBLE_WITHOUT_HLSL"),
    (0x4115_dd63_f99a_09d7, 384, 0x841c_2da0_2919_b737, 1, "INFEASIBLE_WITHOUT_HLSL"),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitwise_ieee754_finite_matches_all_special_values() {
        for v in [0.0f32, -0.0, 1.0, -1.0, f32::MIN_POSITIVE, f32::MAX, f32::from_bits(1)] {
            assert!(is_finite_f32_bits(v.to_bits()), "{v:?}");
        }
        for bits in [
            f32::INFINITY.to_bits(),
            f32::NEG_INFINITY.to_bits(),
            f32::NAN.to_bits(),
            0x7F80_0001, // signaling NaN
            0xFFFF_FFFF, // negative quiet NaN
        ] {
            assert!(!is_finite_f32_bits(bits), "{bits:#010x}");
        }
    }
}
