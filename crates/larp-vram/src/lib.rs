//! Pure-Rust Single-Truth VRAM data structures & interval/ring planners (`FN2-ARC.2`).
//!
//! Zero `windows` / D3D12 COM imports and zero `unsafe` code:
//! - [`readback_ring`]: fence-tagged `ReadbackRing<R>` slot allocator (`FN2-MEM.6`)
//! - [`geometry_slab`]: `GeometrySlabIndex` interval deduplication core (`FN2-MEM.2`)
//! - [`virtual_mip`]: `VirtualMipLedger` & subresource tile-plan math (`FN2-MEM.1`)
//! - [`transient_alias`]: `TransientAliasPacker` interval colorer (`FN2-MEM.5`)

#![forbid(unsafe_code)]

mod geometry_slab;
mod readback_ring;
mod transient_alias;
mod virtual_mip;

pub use geometry_slab::{
    DedupMiss, GeometrySlabIndex, MasterEntry, SlabProbe, is_gpu_only_decommit_bind,
    is_gpu_writable_bind, is_interval_dedup_eligible_flags,
};
pub use readback_ring::{OVERFLOW_SLOT, ReadbackRing, RingStats, RingTotals};
pub use transient_alias::{
    TRANSIENT_PAGE_BYTES, TransientAliasPacker, TransientAliasPlan, TransientInterval,
    is_dlss_rr_gbuffer_rgba8,
};
pub use virtual_mip::{
    DualTileArenaStats, FINE_TILE_DEFRAG_MIN_FREE_TILES, FINE_TILE_HEAP_HIGH_BYTES,
    FINE_TILE_HEAP_LOW_BYTES, StandardMipTiling, TexTileArena, TexTilePlan, TileArenaCounters,
    TileCoord, VIRTUAL_SHELL_LRU_CAP, VirtualMipLedger, VirtualMipState, VirtualMipsMode,
    VirtualMipsPolicy, VirtualMipsTier, VirtualShellKey, classify_tex_tile_arena,
    fine_tile_defrag_pressure, fine_tile_heap_bytes_for_vram, parse_virtual_mips_mode,
    resolve_virtual_mips_policy, should_reclaim_empty_fine_heap, split_tile_chunks,
    standard_mip_keys, tile_start_coord_xyz, validate_tex_tile_plan, virtual_mips_headroom_step,
};
