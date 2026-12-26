//! Pure-Rust Single-Truth VRAM data structures & interval/ring planners (`FN2-ARC.2`).
//!
//! Zero `windows` / D3D12 COM imports and zero `unsafe` code:
//! - [`readback_ring`]: fence-tagged `ReadbackRing<R>` slot allocator (`FN2-MEM.6`)
//! - [`geometry_slab`]: `GeometrySlabIndex` interval deduplication core (`FN2-MEM.2`)
//! - [`virtual_mip`]: `VirtualMipLedger` & subresource tile-plan math (`FN2-MEM.1`)
//! - [`transient_alias`]: `TransientAliasPacker` interval colorer (`FN2-MEM.5`)

#![forbid(unsafe_code)]

pub mod geometry_slab;
pub mod readback_ring;
pub mod transient_alias;
pub mod virtual_mip;

pub use geometry_slab::{
    DedupMiss, GEOMETRY_UNIT, GeometrySlabIndex, MasterEntry, SlabProbe,
    is_gpu_only_decommit_bind, is_gpu_writable_bind, is_interval_dedup_eligible_flags,
};
pub use readback_ring::{OVERFLOW_SLOT, ReadbackRing, RingSlot, RingStats, RingTotals};
pub use transient_alias::{
    TRANSIENT_PAGE_BYTES, TransientAliasPacker, TransientAliasPlan, TransientInterval,
    is_dlss_rr_gbuffer_rgba8, pack_transient_intervals,
};
pub use virtual_mip::{
    DualTileArenaStats, FINE_MIP_CUTOFF, StandardMipTiling, TexTileArena, TexTilePlan,
    TileArenaCounters, TileCoord, VIRTUAL_MIPS_HIGH_VRAM_BYTES, VIRTUAL_MIPS_LOW_MAX_VRAM_BYTES,
    VIRTUAL_MIPS_MID_ENTER_PCT, VIRTUAL_MIPS_MID_LIMIT_PCT, VIRTUAL_MIPS_MID_MIN_VRAM_BYTES,
    VIRTUAL_MIPS_MIN_TILES_HIGH, VIRTUAL_MIPS_MIN_TILES_MID, VIRTUAL_MIPS_TILE_BYTES,
    VIRTUAL_SHELL_LRU_CAP, VirtualMipLedger, VirtualMipState, VirtualMipsMode, VirtualMipsPolicy,
    VirtualMipsTier, VirtualShellKey, classify_tex_tile_arena, parse_virtual_mips_mode,
    resolve_virtual_mips_policy, split_tile_chunks, standard_mip_keys, tile_start_coord_xyz,
    validate_tex_tile_plan, virtual_mips_headroom_step,
};
