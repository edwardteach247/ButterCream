//! Centralized retail `1.0.2.1` RVA & preferred-VA tables split by owning
//! crate (`NS3-4.4`) so zero raw `0x14...` literals or `base + 0x...` offset
//! arithmetic remain outside `crates/larp-titledb/`.

/// Preferred retail `1.0.2.1` `game_scarlett_master.exe` image base (`0x140000000`).
pub const RETAIL_1_0_2_1_IMAGE_BASE: usize = 0x1_4000_0000;
/// `u64` form of [`RETAIL_1_0_2_1_IMAGE_BASE`] for 64-bit address tables and offline tools.
pub const RETAIL_1_0_2_1_IMAGE_BASE_U64: u64 = 0x1_4000_0000;

/// Resolves a retail `1.0.2.1` RVA against a runtime image base.
#[inline(always)]
pub const fn resolve_rva(base: usize, rva: usize) -> usize {
    base.wrapping_add(rva)
}

/// Resolves a retail `1.0.2.1` `u32` RVA against a runtime image base.
#[inline(always)]
pub const fn resolve_rva_u32(base: usize, rva: u32) -> usize {
    base.wrapping_add(rva as usize)
}

/// Resolves a retail `1.0.2.1` RVA against a runtime `u64` image base.
#[inline(always)]
pub const fn resolve_rva_u64(base: u64, rva: u64) -> u64 {
    base.wrapping_add(rva)
}

/// Computes the preferred retail `1.0.2.1` virtual address (`0x140000000 + rva`).
#[inline(always)]
pub const fn retail_va(rva: usize) -> usize {
    RETAIL_1_0_2_1_IMAGE_BASE + rva
}

/// Computes the preferred retail `1.0.2.1` `u64` virtual address (`0x140000000 + rva`).
#[inline(always)]
pub const fn retail_va_u64(rva: u64) -> u64 {
    RETAIL_1_0_2_1_IMAGE_BASE_U64 + rva
}

pub mod apps;
pub mod gpu;
pub mod hle;
pub mod native_sync;
pub mod ns3_95;
pub mod ns4_4c;
pub mod recomp;
pub mod steady_reflections;
pub mod w24;
pub mod w26;
pub mod wl7_safety;
pub mod wl_s08;
