// SPDX-License-Identifier: GPL-3.0-or-later
// Adapted from `09-darner` `1dd25551` (owner-approved `WL7` / `WL-S02`).
//! Exact multiples of three for ray-list offsets past `2^24` at 4K (`3840x2160`).
//!
//! Each reflection/ray-trace hit occupies three consecutive dwords in a flat list.
//! The console title computes a pixel's list offset in f32 as `u32((x + y * width) * 3.0)`,
//! which represents every integer exactly only up to `2^24` (`16,777,216`). At 4K with
//! one ray per pixel (Ray Reconstruction), row `1456` crosses `2^24`, rounding offsets
//! by ±1 so neighbouring pixels overwrite each other's records and sever reflections
//! horizontally.
//!
//! Up to `2^25`, a rounded multiple of three lies within `±1` of the true multiple of
//! three, so `((r + 1) / 3) * 3` recovers the exact offset for `r >= 2^24` while leaving
//! every offset below `2^24` unchanged. This table covers all 31 ray-list writer and
//! reader programs as a pure-IR fallback alongside `by_hash::WHOLE_RECORDS` /
//! `by_hash::WHOLE_PLACES`.

/// `(shader_hash, v_cvt_u32_f32 byte offset)` for all 31 ray-list writers and readers.
const PLACES: [(u64, usize); 31] = [
    (0x0494_59e0_c78e_0d50, 0x0ba0), // CS_RayPrePass_Water
    (0x06bb_6e72_8c7c_99bf, 0x03dc), // CS_RayMiss
    (0x0873_f80d_d84a_3c5c, 0x032c), // CS_RaytraceShadows_Mixed
    (0x08e5_0a38_1bf0_a55d, 0x6bd0), // CS_RaytraceVBuffer_RayBinning_ShaderBinning_Shared
    (0x0fa0_a1fc_b90a_8d21, 0x6cb0), // CS_RaytraceVBuffer_ShaderBinning
    (0x1127_6d0c_8bbe_180a, 0x16a4), // CS_RayPrePass_Water_SSR
    (0x130d_3d04_172e_5456, 0x04b4), // CS_ResolveScreenSpace
    (0x381b_0f53_73ee_35d4, 0x0210), // CS_ResolveVBuffer
    (0x381e_f164_94cc_782d, 0xd470), // CS_RaytraceVBuffer_ShaderBinning_WithFar
    (0x3b91_b8b7_fbd3_6f87, 0x0190), // CS_ResolveGBuffer_Water
    (0x41d9_4341_5588_0e8a, 0x5de8), // CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed
    (0x47c4_6db3_87f3_0d7e, 0x1f60), // CS_DeferredGather_Shared_Wave32
    (0x4be5_9685_cba3_5bdf, 0x0554), // CS_ResolveScreenSpace_GBufferSSR
    (0x51ad_a146_938b_49a2, 0x032c), // CS_RaytraceShadows_Shared
    (0x526c_8481_8961_beb6, 0x1bf8), // CS_RaytraceVBuffer_Voxels
    (0x6254_3c14_e97e_7ed7, 0x07b8), // CS_DeferredGather_Fallback
    (0x645f_9200_02a6_a43f, 0x1b38), // CS_DeferredGather_Mixed_Wave32
    (0x697f_2629_f7dc_5be0, 0x1b20), // CS_RaytraceVBuffer_Voxels_RayBinning
    (0x6d7f_e774_5ab9_c6d8, 0xb400), // CS_RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar
    (0x7168_dd78_1ca7_efb9, 0x2d44), // CS_RayPrePass_Opaque_SSR
    (0x89ed_0b98_1f99_573c, 0x0840), // CS_ResolveVolumetrics
    (0x8e5d_070d_8d47_93ea, 0xd378), // CS_RaytraceVBuffer_RayBinning_ShaderBinning_Shared_WithFar
    (0xa647_8bc7_f371_1c07, 0x0190), // CS_ResolveGBuffer_Opaque
    (0xbb85_ae39_b748_72a7, 0x0190), // CS_ResolveGBuffer_Alpha
    (0xbe1e_7049_f0bd_75d0, 0x1b40), // CS_DeferredGather_Shared
    (0xc446_97c4_f620_d86e, 0x1b40), // CS_DeferredGather_Mixed
    (0xd1dd_30f4_25ea_54d4, 0x0388), // CS_ResolveVBuffer
    (0xd2b1_69b8_2f67_ec5b, 0x0f30), // CS_RayPrePass_Alpha
    (0xedb8_e662_37fc_38e6, 0x1680), // CS_RayPrePass_Alpha_SSR
    (0xf8f7_1293_0c60_6707, 0x00ac), // CS_DeferredFallback_BVH
    (0xfd83_93c7_f4e0_e3da, 0x2230), // CS_RayPrePass_Opaque
];

/// Returns the `v_cvt_u32_f32` byte offset where `hash` computes a ray-list index, if listed.
pub(crate) fn place_for(hash: u64) -> Option<usize> {
    PLACES
        .binary_search_by_key(&hash, |&(h, _)| h)
        .ok()
        .map(|i| PLACES[i].1)
}

/// Whether `hash` is one of the 31 ray-list writer/reader programs covered by `WL-S02`.
#[allow(dead_code)] // Re-exported via `emit/mod.rs` by integrator for scoped cache keys.
pub fn has_thirds(hash: u64) -> bool {
    place_for(hash).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snap_thirds(at: u32) -> u32 {
        if at < (1 << 24) {
            at
        } else {
            (at + 1) / 3 * 3
        }
    }

    #[test]
    fn places_table_is_sorted_unique_and_aligned() {
        assert_eq!(PLACES.len(), 31);
        for w in PLACES.windows(2) {
            assert!(
                w[0].0 < w[1].0,
                "PLACES must be strictly sorted by hash: {:#018x} >= {:#018x}",
                w[0].0,
                w[1].0
            );
        }
        for &(hash, offset) in &PLACES {
            assert_eq!(offset & 3, 0, "offset {offset:#x} for {hash:#018x} must be dword-aligned");
            assert_eq!(place_for(hash), Some(offset));
            assert!(has_thirds(hash));
        }
        // Verify the 6 programs not covered by `by_hash::WHOLE_PLACES`.
        for (hash, offset) in [
            (0x1127_6d0c_8bbe_180a, 0x16a4),
            (0x526c_8481_8961_beb6, 0x1bf8),
            (0x697f_2629_f7dc_5be0, 0x1b20),
            (0x89ed_0b98_1f99_573c, 0x0840),
            (0xd2b1_69b8_2f67_ec5b, 0x0f30),
            (0xedb8_e662_37fc_38e6, 0x1680),
        ] {
            assert_eq!(place_for(hash), Some(offset));
        }
        assert_eq!(place_for(0xdead_beef_cafe_babe), None);
        assert!(!has_thirds(0xdead_beef_cafe_babe));
    }

    #[test]
    fn snap_thirds_recovers_exact_4k_ray_offsets_without_changing_below_2_24() {
        const FIRST: u32 = 1 << 24;
        // Representative points across <2^24, the 2^24 boundary, 4K row 1456, 4K max, and 2^25 limit.
        let boundary = FIRST / 3;
        let row_1456 = 1456 * 3840;
        let samples = [
            0,
            1,
            1000,
            1920 * 1080 - 1,
            2560 * 1440 - 1,
            boundary - 1,
            boundary,
            boundary + 1,
            boundary + 2,
            boundary + 3,
            row_1456,
            row_1456 + 1,
            row_1456 + 2,
            3840 * 2160 - 2,
            3840 * 2160 - 1,
            11_184_809,
        ];
        for n in samples {
            let rounded = (n as f32 * 3.0) as u32;
            assert_eq!(snap_thirds(rounded), 3 * n, "failed for pixel index {n}");
            if 3 * n < FIRST {
                assert_eq!(rounded, 3 * n, "below 2^24 float must already be exact");
            }
        }
        // Exhaustive check across 4K row 1456..1458 (including both even and odd pixels).
        for n in row_1456..row_1456 + 2 * 3840 {
            let rounded = (n as f32 * 3.0) as u32;
            assert_eq!(snap_thirds(rounded), 3 * n, "4K row seam failed for {n}");
        }
    }
}
