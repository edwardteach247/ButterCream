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
        // Navi 21 / 22 / 23 / 24 (RX 6900..6400).
        0x73A0..=0x743F => Generation::Rdna2,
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
    host() != Generation::NotAmd || super::host_amd()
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
        assert_eq!(generation_of(AMD, 0x731F), Generation::Older);
        assert_eq!(generation_of(AMD, 0x15BF), Generation::Other);
    }
}
