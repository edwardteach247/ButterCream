//! AMD GPU generation classification and isolated AMD-only translation policy.
//!
//! Intentionally excluded from [`crate::sources()`]: `larp-gpu`'s `shader_cache`
//! mixes [`host`] and [`source`] into the cache key **only** on AMD hosts, so
//! future AMD-only policy edits trigger zero NVIDIA/Intel shader rebuilds.
//!
//! Clean-room module adapted from `42-yotikz` (`f695c57`, GPL-3.0-or-later;
//! findings origin: `VODKA-RDNA`).

use std::sync::atomic::{AtomicU8, Ordering};

/// AMD GPU architectures distinguished by translation policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Generation {
    /// Non-AMD GPU (or not yet identified).
    NotAmd = 0,
    /// RDNA 1 and older.
    Older = 1,
    Rdna2 = 2,
    Rdna3 = 3,
    Rdna4 = 4,
    /// Any other AMD device ID (newer generation or integrated GPU).
    Other = 5,
}

/// AMD PCI vendor ID.
pub const AMD: u32 = 0x1002;

const UNSET: u8 = u8::MAX;
static HOST: AtomicU8 = AtomicU8::new(UNSET);

/// Classifies an AMD GPU's generation from its PCI `vendor` and `device` IDs.
pub fn generation_of(vendor: u32, device: u32) -> Generation {
    if vendor != AMD {
        return Generation::NotAmd;
    }
    match device {
        // Navi 48 / Navi 44 (RX 9070, RX 9060).
        0x7550..=0x755F | 0x7590..=0x759F => Generation::Rdna4,
        // Navi 33 mobile (RX 7600M XT), below the main RDNA 3 range.
        0x73F0 => Generation::Rdna3,
        // Navi 31 / 32 / 33 (RX 7900, 7800, 7700, 7600).
        0x7440..=0x74FF => Generation::Rdna3,
        // Navi 21 / 22 / 23 / 24 (RX 6900..6400), plus Rembrandt APU
        // (Radeon 680M/660M, gfx1035; L10-univied ff0ef27/cc95a47, GPL-3.0-or-later).
        0x73A0..=0x743F | 0x1681 => Generation::Rdna2,
        // Navi 10 / 12 / 14 (RX 5700, 5600, 5500).
        0x7310..=0x731F | 0x7340..=0x734F | 0x7360..=0x736F => Generation::Older,
        _ => Generation::Other,
    }
}

/// Records the host GPU's PCI vendor and device IDs before the first translation.
pub fn set_host_gpu(vendor: u32, device: u32) {
    HOST.store(generation_of(vendor, device) as u8, Ordering::Relaxed);
}

/// Active host AMD generation. Falls back to `host_amd()` / `host_rdna2()` when
/// [`set_host_gpu`] has not been called yet.
pub fn host() -> Generation {
    #[cfg(test)]
    if let Some(amd) = super::lower::test_host_amd() {
        return if !amd {
            Generation::NotAmd
        } else if super::host_rdna2() {
            Generation::Rdna2
        } else {
            Generation::Other
        };
    }
    match HOST.load(Ordering::Relaxed) {
        0 => Generation::NotAmd,
        1 => Generation::Older,
        2 => Generation::Rdna2,
        3 => Generation::Rdna3,
        4 => Generation::Rdna4,
        5 => Generation::Other,
        _ => {
            if !super::host_amd() {
                Generation::NotAmd
            } else if super::host_rdna2() {
                Generation::Rdna2
            } else {
                Generation::Other
            }
        }
    }
}

/// Whether the active host is an AMD GPU.
pub fn on() -> bool {
    #[cfg(test)]
    if let Some(amd) = super::lower::test_host_amd() {
        return amd;
    }
    host() != Generation::NotAmd || super::host_amd()
}

/// Whether `generation` is AMD RDNA 2 or RDNA 3 (`W14D-8`, `80-vcrr` #24).
pub(crate) fn is_rdna2_or_3_gen(generation: Generation) -> bool {
    matches!(generation, Generation::Rdna2 | Generation::Rdna3)
}

/// Whether the active host GPU is AMD RDNA 2 or RDNA 3 (`W14D-8`, `80-vcrr` #24).
pub(crate) fn is_rdna2_or_3() -> bool {
    is_rdna2_or_3_gen(host())
}

/// Programs whose texture size queries keep the texture's own heap handle on AMD hosts
/// (`Lower::size_view_handle`), as on every other host (`47-clancy-larp 220be5e`, `W12D-1`).
/// `amdxc64` crashes compiling pipelines for these four ray-traced ped-head resolves
/// (`ped_standard_head` and `ped_standard_lod_head`) when `getDimensions` takes a separate
/// non-uniform handle. Must remain sorted for `binary_search`.
const SHARED_TEXTURE_SIZES: &[u64] = &[
    0x203f_78ef_ece5_bbdf, // ped_standard_lod_head:CS_RaytracingResolve_b1139868
    0x4e69_dc87_70bf_27fc, // ped_standard_lod_head:CS_RaytracingResolve_ae7b7f3c
    0xa126_6cc7_391a_e0d6, // ped_standard_head:CS_RaytracingResolve_b1139868
    0xa732_84b6_0aa3_03ed, // ped_standard_head:CS_RaytracingResolve_ae7b7f3c
];

/// Whether program `hash` must keep the texture's own heap handle for `getDimensions` on AMD.
pub fn shared_texture_sizes(hash: u64) -> bool {
    SHARED_TEXTURE_SIZES.binary_search(&hash).is_ok()
}

/// Whether texture `getDimensions` queries take a dedicated non-uniform heap handle on the
/// active host: enabled on AMD RDNA 3/4, disabled on RDNA 2 (where `amdxc64` crashes on 16+
/// RX 6000 RT resolve compute pipelines) and non-AMD hosts (`47-clancy-larp b5137d1` +
/// `04-jaxe 519df9f`, `W12D-1`).
///
/// Paired with `opt::Module::localize_heap_handles_rdna` (`134-doomsday 6b30a65`, `W23D-2(c)`),
/// which localizes dynamic heap handles per block while keeping `nonUniformIndex = false`
/// inside explicit `waveReadLaneFirst.i32` waterfall loops so RDNA2 avoids nested-waterfall
/// PBQP crashes and RDNA4 still gets dedicated non-uniform handles on divergent `getDimensions`.
pub fn separate_texture_size_handles() -> bool {
    on() && !super::host_rdna2() && host() != Generation::Rdna2
}

/// Raw source text of this module, hashed into the shader cache key only on AMD hosts.
pub fn source() -> &'static str {
    include_str!("amd.rs")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pci_ids_map_to_expected_generations() {
        assert_eq!(generation_of(0x10DE, 0x2882), Generation::NotAmd);
        assert_eq!(generation_of(0x8086, 0xE20B), Generation::NotAmd);
        assert_eq!(generation_of(AMD, 0x7590), Generation::Rdna4);
        assert_eq!(generation_of(AMD, 0x7550), Generation::Rdna4);
        assert_eq!(generation_of(AMD, 0x744C), Generation::Rdna3);
        assert_eq!(generation_of(AMD, 0x73F0), Generation::Rdna3);
        assert_eq!(generation_of(AMD, 0x73BF), Generation::Rdna2);
        assert_eq!(generation_of(AMD, 0x1681), Generation::Rdna2);
        assert_eq!(generation_of(AMD, 0x731F), Generation::Older);
        assert_eq!(generation_of(AMD, 0x15BF), Generation::Other);
    }

    #[test]
    fn is_rdna2_or_3_matches_only_rdna2_and_rdna3() {
        assert!(!is_rdna2_or_3_gen(Generation::NotAmd));
        assert!(!is_rdna2_or_3_gen(Generation::Older));
        assert!(is_rdna2_or_3_gen(Generation::Rdna2));
        assert!(is_rdna2_or_3_gen(Generation::Rdna3));
        assert!(!is_rdna2_or_3_gen(Generation::Rdna4));
        assert!(!is_rdna2_or_3_gen(Generation::Other));

        let check = |amd: bool, rdna2: bool| {
            let prev_amd = super::super::lower::TEST_HOST_AMD.replace(Some(amd));
            let prev_rdna2 = super::super::lower::TEST_HOST_RDNA2.replace(Some(rdna2));
            let res = is_rdna2_or_3();
            super::super::lower::TEST_HOST_RDNA2.set(prev_rdna2);
            super::super::lower::TEST_HOST_AMD.set(prev_amd);
            res
        };
        assert!(!check(false, false));
        assert!(!check(false, true));
        assert!(check(true, true));
        assert!(!check(true, false));
    }

    #[test]
    fn separate_texture_size_handles_skips_rdna2_non_amd_and_ped_head_resolves() {
        assert!(SHARED_TEXTURE_SIZES.windows(2).all(|w| w[0] < w[1]));
        for hash in [
            0xa126_6cc7_391a_e0d6u64,
            0xa732_84b6_0aa3_03ed,
            0x203f_78ef_ece5_bbdf,
            0x4e69_dc87_70bf_27fc,
        ] {
            assert!(shared_texture_sizes(hash), "missing {hash:#018x}");
        }
        assert!(!shared_texture_sizes(0x0123_4567_89ab_cdef));

        let check = |amd: bool, rdna2: bool| {
            let prev_amd = super::super::lower::TEST_HOST_AMD.replace(Some(amd));
            let prev_rdna2 = super::super::lower::TEST_HOST_RDNA2.replace(Some(rdna2));
            let res = separate_texture_size_handles();
            super::super::lower::TEST_HOST_RDNA2.set(prev_rdna2);
            super::super::lower::TEST_HOST_AMD.set(prev_amd);
            res
        };
        assert!(!check(false, false));
        assert!(!check(false, true));
        assert!(!check(true, true));
        assert!(check(true, false));
    }
}
