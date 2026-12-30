//! Pure virtual/tiled mip layout planner & tile residency state ledger (`FN2-MEM.1`).

use std::collections::BTreeMap;

/// Default maximum number of zero-VRAM `VirtualTex` `ReservedResource` shells
/// retained in `mips::Store`'s immortal shell LRU (`NS3-2.2`).
pub const VIRTUAL_SHELL_LRU_CAP: usize = 4_096;

/// Mip-level boundary splitting lifetime-segregated texture tile arenas (`NS3-2.2`):
/// `mip 0..FINE_MIP_CUTOFF` (`0..=2`) are transient streamed fine mips routed to
/// `CardTexTilesFine`; `mip >= FINE_MIP_CUTOFF` and packed mip tails are long-lived
/// base mips routed to `CardTexTilesBase`.
const FINE_MIP_CUTOFF: u32 = 3;

/// Standard D3D12 tiled-resource tile size in bytes (`64 KiB`).
const VIRTUAL_MIPS_TILE_BYTES: u64 = 64 << 10;
/// Minimum standard tile count for Tier High (`>= 10 GiB` VRAM, `256 KiB`).
const VIRTUAL_MIPS_MIN_TILES_HIGH: u32 = 4;
/// Minimum standard tile count for Tier Mid / explicit `mid` (`6..9.9 GiB`, `1 MiB`).
const VIRTUAL_MIPS_MIN_TILES_MID: u32 = 16;
/// Dedicated VRAM threshold (`10 GiB`) for default-ON High-tier virtual mips.
const VIRTUAL_MIPS_HIGH_VRAM_BYTES: u64 = 10 << 30;
/// Smaller `CardTexTilesFine` arena block size on `>= 10 GiB` GPUs (`NS3-2.2`,
/// replacing `32 MiB` blocks that stranded `+1,418 MiB` of free tiles).
pub const FINE_TILE_HEAP_HIGH_BYTES: u64 = 8 << 20;
/// Smaller `CardTexTilesFine` arena block size on `< 10 GiB` GPUs (`NS3-2.2`).
pub const FINE_TILE_HEAP_LOW_BYTES: u64 = 4 << 20;
/// Minimum free tiles (`128 * 64 KiB = 8 MiB`) before `CardTexTilesFine`
/// defrag/reclaim backpressure activates above a 50% free-tile ratio.
pub const FINE_TILE_DEFRAG_MIN_FREE_TILES: u64 = 128;
/// Absolute stranded-free ceiling (`4096 * 64 KiB = 256 MiB`) that activates
/// `CardTexTilesFine` defrag/reclaim backpressure even while `free <= live`
/// (e.g. `BNT-141`: `12,806` free / `800 MiB` vs `13,690` live / `856 MiB`).
pub const FINE_TILE_DEFRAG_ABS_FREE_TILES: u64 = 4_096;

/// Returns the `CardTexTilesFine` arena block size (`8 MiB` on `>= 10 GiB`,
/// `4 MiB` on `< 10 GiB`) so transient fine mips return whole empty heaps
/// promptly instead of stranding `32 MiB` blocks (`NS3-2.2`).
#[inline]
pub const fn fine_tile_heap_bytes_for_vram(dedicated_vram_bytes: u64) -> u64 {
    if dedicated_vram_bytes >= VIRTUAL_MIPS_HIGH_VRAM_BYTES {
        FINE_TILE_HEAP_HIGH_BYTES
    } else {
        FINE_TILE_HEAP_LOW_BYTES
    }
}

/// Returns `true` when `CardTexTilesFine` holds at least
/// [`FINE_TILE_DEFRAG_MIN_FREE_TILES`] (`8 MiB`) free tiles AND either exceeds a
/// `50%` free-tile ratio (`free_tiles > live_tiles`) or reaches the absolute
/// [`FINE_TILE_DEFRAG_ABS_FREE_TILES`] (`256 MiB`) stranded-free ceiling
/// (`BNT-141`), signalling immediate empty-arena reclaim (respecting
/// `creation_cooldown`) and `Tight` live-unmap cadence.
#[inline]
pub const fn fine_tile_defrag_pressure(live_tiles: u64, free_tiles: u64) -> bool {
    free_tiles >= FINE_TILE_DEFRAG_MIN_FREE_TILES
        && (free_tiles > live_tiles || free_tiles >= FINE_TILE_DEFRAG_ABS_FREE_TILES)
}

/// Returns `true` when an empty `CardTexTilesFine` arena heap should be released
/// immediately back to DXGI rather than retained as a warm spare.
#[inline]
pub const fn should_reclaim_empty_fine_heap(
    empty_count: usize,
    live_tiles: u64,
    free_tiles: u64,
    pressure: bool,
) -> bool {
    empty_count > 0
        && (pressure || empty_count > 1 || fine_tile_defrag_pressure(live_tiles, free_tiles))
}
/// Lower dedicated VRAM bound (`6 GiB`) for Mid-tier (`6..9.9 GiB`) virtual mips.
const VIRTUAL_MIPS_MID_MIN_VRAM_BYTES: u64 = 6 << 30;
/// Upper dedicated VRAM bound (`4.5 GiB` = `4,608 MiB`) for Low-tier GPUs.
#[cfg(test)]
const VIRTUAL_MIPS_LOW_MAX_VRAM_BYTES: u64 = 9 << 29;
/// DXGI used-percentage threshold blocking new Mid-tier `VirtualTex` creations.
const VIRTUAL_MIPS_MID_LIMIT_PCT: u32 = 85;
/// DXGI used-percentage recovery threshold re-enabling Mid-tier admissions (5% band).
const VIRTUAL_MIPS_MID_ENTER_PCT: u32 = 80;

/// LOD-agnostic key identifying a persistent `VirtualTex` `ReservedResource` shell
/// independent of its current `ResourceMinLODClamp` (`NS3-2.2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VirtualShellKey {
    pub path: u32,
    pub index: u32,
    pub format: u32,
    pub base_w: u64,
    pub base_h: u32,
}

impl VirtualShellKey {
    #[inline]
    pub const fn new(path: u32, index: u32, format: u32, base_w: u64, base_h: u32) -> Self {
        Self { path, index, format, base_w, base_h }
    }
}

/// Lifetime-segregated sparse texture tile arena (`NS3-2.2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TexTileArena {
    /// Persistent packed tails and coarse/mid mips (`mip >= FINE_MIP_CUTOFF`).
    Base,
    /// Transient streamed fine mips (`mip 0..FINE_MIP_CUTOFF`).
    Fine,
}

/// Routes packed tails and `mip >= FINE_MIP_CUTOFF` to [`TexTileArena::Base`],
/// and transient fine mips (`0..FINE_MIP_CUTOFF`) to [`TexTileArena::Fine`].
#[inline]
pub const fn classify_tex_tile_arena(is_packed_tail: bool, mip: u32) -> TexTileArena {
    if !is_packed_tail && mip < FINE_MIP_CUTOFF {
        TexTileArena::Fine
    } else {
        TexTileArena::Base
    }
}

/// Live vs free tile counts and reclaimed empty-heap count for one tile arena.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TileArenaCounters {
    pub live_tiles: u64,
    pub free_tiles: u64,
    pub empty_heaps_reclaimed: u64,
}

/// Combined counters across `CardTexTilesBase` and `CardTexTilesFine`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DualTileArenaStats {
    pub base: TileArenaCounters,
    pub fine: TileArenaCounters,
}

impl DualTileArenaStats {
    #[inline]
    pub const fn from_snapshots(base: TileArenaCounters, fine: TileArenaCounters) -> Self {
        Self { base, fine }
    }
}

/// Parsed `LARP_VIRTUAL_MIPS` override mode (`auto` default).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VirtualMipsMode {
    Auto,
    Off,
    Mid,
    On,
}

/// Parses `LARP_VIRTUAL_MIPS` (`auto` default; `0|off|false|no`, `mid`, `1|on|true|yes`).
#[inline]
pub fn parse_virtual_mips_mode(raw: Option<&str>) -> VirtualMipsMode {
    let Some(v) = raw else {
        return VirtualMipsMode::Auto;
    };
    match v.trim().to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" => VirtualMipsMode::Off,
        "mid" => VirtualMipsMode::Mid,
        "1" | "on" | "true" | "yes" => VirtualMipsMode::On,
        _ => VirtualMipsMode::Auto,
    }
}

/// Hardware VRAM tier classification for `VirtualMipPool v2` (`NS3-2.2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VirtualMipsTier {
    /// `<= 4.5 GiB` (or unknown / `4.5..6 GiB`): default OFF (4 MiB placed pools).
    Low,
    /// `6..9.9 GiB`: auto-gated OFF until fleet A/B; `=mid`/`=1` uses 1 MiB floor + `<85%` hysteresis.
    Mid,
    /// `>= 10 GiB`: auto-ON on Tier 3+ GPUs (`NS3-2.2` 4K `100% IndFlip` A-B-A-B:
    /// `+0.8 FPS / +2.3%`, `GPUBusy -0.68 ms`, `DisplayLatency -2.28 ms`, kept mips
    /// `363 -> 15 MiB`, `whole_tex_swaps 1599 -> 3`) with `256 KiB` (`4` tiles) floor.
    /// `sparse.rs` still vendor-gates `Auto` OFF on AMD until verified on `pc-6700xt`;
    /// explicit `=0` disables.
    High,
}

impl VirtualMipsTier {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Mid => "mid",
            Self::High => "high",
        }
    }
}

/// Resolved `VirtualMipPool v2` admission policy for the active GPU & env override.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VirtualMipsPolicy {
    pub tier: VirtualMipsTier,
    pub enabled: bool,
    pub min_tiles: u32,
    pub min_bytes: u64,
    pub headroom_hysteresis: bool,
}

/// Resolves hardware-tier auto-policy for `LARP_VIRTUAL_MIPS`.
#[inline]
pub const fn resolve_virtual_mips_policy(
    mode: VirtualMipsMode,
    dedicated_vram_bytes: u64,
    tiled_tier_ok: bool,
) -> VirtualMipsPolicy {
    let tier = if dedicated_vram_bytes >= VIRTUAL_MIPS_HIGH_VRAM_BYTES {
        VirtualMipsTier::High
    } else if dedicated_vram_bytes >= VIRTUAL_MIPS_MID_MIN_VRAM_BYTES {
        VirtualMipsTier::Mid
    } else {
        VirtualMipsTier::Low
    };
    let (enabled, min_tiles, headroom_hysteresis) = match mode {
        VirtualMipsMode::Off => (false, VIRTUAL_MIPS_MIN_TILES_HIGH, false),
        VirtualMipsMode::Auto => match tier {
            VirtualMipsTier::High => (tiled_tier_ok, VIRTUAL_MIPS_MIN_TILES_HIGH, false),
            VirtualMipsTier::Mid | VirtualMipsTier::Low => (false, VIRTUAL_MIPS_MIN_TILES_MID, true),
        },
        VirtualMipsMode::Mid => (tiled_tier_ok, VIRTUAL_MIPS_MIN_TILES_MID, true),
        VirtualMipsMode::On => match tier {
            VirtualMipsTier::High => (tiled_tier_ok, VIRTUAL_MIPS_MIN_TILES_HIGH, false),
            VirtualMipsTier::Mid | VirtualMipsTier::Low => (tiled_tier_ok, VIRTUAL_MIPS_MIN_TILES_MID, true),
        },
    };
    VirtualMipsPolicy {
        tier,
        enabled,
        min_tiles,
        min_bytes: min_tiles as u64 * VIRTUAL_MIPS_TILE_BYTES,
        headroom_hysteresis,
    }
}

/// DXGI headroom hysteresis gate for Mid/Low-tier virtual mip admissions (`< 85%`,
/// re-enabling once usage drops below `80%`). Returns `(next_blocked, admit_allowed)`.
#[inline]
pub const fn virtual_mips_headroom_step(was_blocked: bool, used_pct: Option<u32>) -> (bool, bool) {
    let Some(pct) = used_pct else {
        return (false, true);
    };
    let blocked = if was_blocked {
        pct >= VIRTUAL_MIPS_MID_ENTER_PCT
    } else {
        pct >= VIRTUAL_MIPS_MID_LIMIT_PCT
    };
    (blocked, !blocked)
}

/// One standard (non-packed) mip level's tile geometry from `GetResourceTiling`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StandardMipTiling {
    pub width_in_tiles: u32,
    pub height_in_tiles: u32,
    pub tile_count: u32,
}

/// Pure COM-free equivalent of `D3D12_TILED_RESOURCE_COORDINATE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileCoord {
    pub x: u32,
    pub y: u32,
    pub z: u32,
    pub subresource: u32,
}

/// Subresource tile layout plan for a 2D / 2D-Array `CreateReservedResource` texture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TexTilePlan {
    pub mip_levels: u32,
    pub array_size: u32,
    pub num_standard_mips: u32,
    pub num_packed_mips: u32,
    pub num_tiles_for_packed: u32,
    pub standard: Vec<StandardMipTiling>,
}

impl TexTilePlan {
    #[inline]
    pub fn subresource(&self, mip: u32, slice: u32) -> u32 {
        slice * self.mip_levels + mip
    }

    /// Total tiles required across all standard mips in `[first_mip, num_standard_mips)`.
    pub fn standard_tiles_from(&self, first_mip: u32) -> u32 {
        if first_mip >= self.num_standard_mips || self.array_size == 0 {
            return 0;
        }
        let per_slice: u32 = self.standard[first_mip as usize..]
            .iter()
            .fold(0u32, |acc, s| acc.saturating_add(s.tile_count));
        per_slice.saturating_mul(self.array_size)
    }
}

/// Validates a `TexTilePlan` queried from `GetResourceTiling` so callers fail
/// closed on inconsistent driver tiling metadata.
pub fn validate_tex_tile_plan(plan: &TexTilePlan) -> bool {
    if plan.mip_levels < 2 || plan.array_size == 0 {
        return false;
    }
    if plan.num_standard_mips.saturating_add(plan.num_packed_mips) != plan.mip_levels {
        return false;
    }
    if plan.num_packed_mips > 0 && plan.num_tiles_for_packed == 0 {
        return false;
    }
    if plan.standard.len() != plan.num_standard_mips as usize {
        return false;
    }
    plan.standard.iter().all(|s| {
        s.width_in_tiles > 0
            && s.height_in_tiles > 0
            && s.width_in_tiles.checked_mul(s.height_in_tiles) == Some(s.tile_count)
            && s.tile_count > 0
    })
}

/// Splits `total_tiles` into contiguous chunks each at most `max_chunk_tiles`.
pub fn split_tile_chunks(mut total_tiles: u32, max_chunk_tiles: u32) -> Vec<u32> {
    if total_tiles == 0 || max_chunk_tiles == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(total_tiles.div_ceil(max_chunk_tiles) as usize);
    while total_tiles > 0 {
        let take = total_tiles.min(max_chunk_tiles);
        out.push(take);
        total_tiles -= take;
    }
    out
}

/// Computes the raster-order start coordinate inside `subresource` for linear
/// tile offset `tile_offset`.
#[inline]
pub fn tile_start_coord_xyz(subresource: u32, width_in_tiles: u32, tile_offset: u32) -> TileCoord {
    let w = width_in_tiles.max(1);
    TileCoord {
        x: tile_offset % w,
        y: tile_offset / w,
        z: 0,
        subresource,
    }
}

/// Returns the `(mip, slice)` keys for standard mips in `[desired_first, num_standard_mips)`.
pub fn standard_mip_keys(
    desired_first: u32,
    num_standard_mips: u32,
    array_size: u32,
) -> Vec<(u32, u32)> {
    if desired_first >= num_standard_mips || array_size == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(((num_standard_mips - desired_first) * array_size) as usize);
    for mip in desired_first..num_standard_mips {
        for slice in 0..array_size {
            out.push((mip, slice));
        }
    }
    out
}

/// Residency state for a single virtual mip handle tracked inside [`VirtualMipLedger`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VirtualMipState {
    pub handle: u64,
    pub plan: TexTilePlan,
    pub current_first_mip: u32,
    pub mapped_subresources: BTreeMap<(u32, u32), Option<u64>>,
    pub updates: u64,
}

/// Pure fence-aware tile-residency ledger tracking active virtual mip handles,
/// planned mip-in allocations, deferred post-fence mip-out evictions, and
/// tile counters without touching D3D12 COM objects.
#[derive(Clone, Debug, Default)]
pub struct VirtualMipLedger {
    handles: BTreeMap<u64, VirtualMipState>,
    pub tiles_mapped: u64,
    pub tiles_unmapped: u64,
    pub updates_total: u64,
}

impl VirtualMipLedger {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn active_handles(&self) -> usize {
        self.handles.len()
    }

    /// Registers a handle starting at `initial_first` (returns `false` on invalid plan).
    pub fn register(&mut self, handle: u64, plan: TexTilePlan, initial_first: u32) -> bool {
        if !validate_tex_tile_plan(&plan) {
            return false;
        }
        let mut mapped = BTreeMap::new();
        for key @ (mip, _) in standard_mip_keys(initial_first, plan.num_standard_mips, plan.array_size) {
            mapped.insert(key, None);
            self.tiles_mapped += u64::from(plan.standard[mip as usize].tile_count);
        }
        self.handles.insert(
            handle,
            VirtualMipState {
                handle,
                plan,
                current_first_mip: initial_first,
                mapped_subresources: mapped,
                updates: 0,
            },
        );
        true
    }

    /// Plans a mip-in to `target_first`, mapping only missing standard mip levels.
    /// Returns the newly mapped `(mip, slice)` keys.
    pub fn mip_in(&mut self, handle: u64, target_first: u32) -> Vec<(u32, u32)> {
        let Some(state) = self.handles.get_mut(&handle) else {
            return Vec::new();
        };
        let mut newly_mapped = Vec::new();
        for key @ (mip, _) in
            standard_mip_keys(target_first, state.plan.num_standard_mips, state.plan.array_size)
        {
            match state.mapped_subresources.get_mut(&key) {
                Some(evict_fence) => {
                    // Cancel any pending mip-out eviction if re-promoted before retirement.
                    *evict_fence = None;
                }
                None => {
                    state.mapped_subresources.insert(key, None);
                    self.tiles_mapped += u64::from(state.plan.standard[mip as usize].tile_count);
                    newly_mapped.push(key);
                }
            }
        }
        state.current_first_mip = state.current_first_mip.min(target_first);
        if !newly_mapped.is_empty() {
            state.updates += 1;
            self.updates_total += 1;
        }
        newly_mapped
    }

    /// Schedules eviction of mips finer than `keep_from` once `completed_fence >= unmap_after`.
    pub fn schedule_mip_out(&mut self, handle: u64, keep_from: u32, unmap_after: u64) -> usize {
        let Some(state) = self.handles.get_mut(&handle) else {
            return 0;
        };
        let mut scheduled = 0usize;
        for (&(mip, _slice), fence_opt) in &mut state.mapped_subresources {
            if mip < keep_from && fence_opt.is_none() {
                *fence_opt = Some(unmap_after);
                scheduled += 1;
            }
        }
        state.current_first_mip = state.current_first_mip.max(keep_from);
        if scheduled > 0 {
            state.updates += 1;
            self.updates_total += 1;
        }
        scheduled
    }

    /// Reclaims every evicted standard mip subresource whose fence has retired.
    pub fn retire_unmaps(&mut self, completed_fence: u64) -> u64 {
        let mut reclaimed_tiles = 0u64;
        for state in self.handles.values_mut() {
            let plan = &state.plan;
            state.mapped_subresources.retain(|&(mip, _), fence_opt| {
                if fence_opt.is_some_and(|f| f <= completed_fence) {
                    reclaimed_tiles += u64::from(plan.standard[mip as usize].tile_count);
                    false
                } else {
                    true
                }
            });
        }
        self.tiles_unmapped += reclaimed_tiles;
        reclaimed_tiles
    }

    pub fn unregister(&mut self, handle: u64) -> Option<VirtualMipState> {
        self.handles.remove(&handle)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    impl DualTileArenaStats {
        fn slot_mut(&mut self, arena: TexTileArena) -> &mut TileArenaCounters {
            match arena {
                TexTileArena::Base => &mut self.base,
                TexTileArena::Fine => &mut self.fine,
            }
        }

        fn record_alloc(&mut self, arena: TexTileArena, tiles: u64) {
            let s = self.slot_mut(arena);
            s.live_tiles = s.live_tiles.saturating_add(tiles);
            s.free_tiles = s.free_tiles.saturating_sub(tiles);
        }

        fn record_free(&mut self, arena: TexTileArena, tiles: u64) {
            let s = self.slot_mut(arena);
            s.live_tiles = s.live_tiles.saturating_sub(tiles);
            s.free_tiles = s.free_tiles.saturating_add(tiles);
        }

        fn record_reclaimed(&mut self, arena: TexTileArena, heaps: u64) {
            let s = self.slot_mut(arena);
            s.empty_heaps_reclaimed = s.empty_heaps_reclaimed.saturating_add(heaps);
        }
    }

    fn sample_plan() -> TexTilePlan {
        TexTilePlan {
            mip_levels: 9,
            array_size: 2,
            num_standard_mips: 5,
            num_packed_mips: 4,
            num_tiles_for_packed: 2,
            standard: vec![
                StandardMipTiling { width_in_tiles: 8, height_in_tiles: 8, tile_count: 64 },
                StandardMipTiling { width_in_tiles: 4, height_in_tiles: 4, tile_count: 16 },
                StandardMipTiling { width_in_tiles: 2, height_in_tiles: 2, tile_count: 4 },
                StandardMipTiling { width_in_tiles: 1, height_in_tiles: 1, tile_count: 1 },
                StandardMipTiling { width_in_tiles: 1, height_in_tiles: 1, tile_count: 1 },
            ],
        }
    }

    #[test]
    fn tile_plan_math_and_ledger_lifecycle() {
        let plan = sample_plan();
        assert!(validate_tex_tile_plan(&plan));
        assert_eq!(plan.subresource(2, 1), 11);
        assert_eq!(plan.standard_tiles_from(3), 4);
        assert_eq!(split_tile_chunks(1200, 512), vec![512, 512, 176]);
        assert_eq!(
            tile_start_coord_xyz(0, 16, 35),
            TileCoord { x: 3, y: 2, z: 0, subresource: 0 }
        );

        let mut bad = plan.clone();
        bad.num_tiles_for_packed = 0;
        assert!(!validate_tex_tile_plan(&bad));

        let mut ledger = VirtualMipLedger::new();
        assert!(ledger.register(42, plan, 3));
        assert_eq!(ledger.active_handles(), 1);
        assert_eq!(ledger.tiles_mapped, 4);

        let added = ledger.mip_in(42, 1);
        assert_eq!(added, vec![(1, 0), (1, 1), (2, 0), (2, 1)]);
        assert_eq!(ledger.tiles_mapped, 44);

        assert_eq!(ledger.schedule_mip_out(42, 3, 100), 4);
        assert_eq!(ledger.retire_unmaps(99), 0);
        // Re-promoting mip 2 cancels eviction before fence 100 lands.
        assert!(ledger.mip_in(42, 2).is_empty());
        assert_eq!(ledger.retire_unmaps(100), 32); // only mip 1 (16 * 2) reclaimed!
        assert_eq!(ledger.tiles_unmapped, 32);
    }

    #[test]
    fn dual_tile_arena_classification_and_counters() {
        assert_eq!(classify_tex_tile_arena(true, 0), TexTileArena::Base);
        assert_eq!(classify_tex_tile_arena(true, 1), TexTileArena::Base);
        assert_eq!(classify_tex_tile_arena(false, 0), TexTileArena::Fine);
        assert_eq!(classify_tex_tile_arena(false, 1), TexTileArena::Fine);
        assert_eq!(classify_tex_tile_arena(false, 2), TexTileArena::Fine);
        assert_eq!(classify_tex_tile_arena(false, 3), TexTileArena::Base);
        assert_eq!(classify_tex_tile_arena(false, 6), TexTileArena::Base);

        let mut stats = DualTileArenaStats::from_snapshots(
            TileArenaCounters { live_tiles: 10, free_tiles: 54, empty_heaps_reclaimed: 0 },
            TileArenaCounters { live_tiles: 0, free_tiles: 64, empty_heaps_reclaimed: 0 },
        );
        stats.record_alloc(TexTileArena::Base, 4);
        stats.record_alloc(TexTileArena::Fine, 32);
        stats.record_free(TexTileArena::Fine, 32);
        stats.record_reclaimed(TexTileArena::Fine, 1);
        assert_eq!(stats.base, TileArenaCounters { live_tiles: 14, free_tiles: 50, empty_heaps_reclaimed: 0 });
        assert_eq!(stats.fine, TileArenaCounters { live_tiles: 0, free_tiles: 64, empty_heaps_reclaimed: 1 });
        assert_eq!(VIRTUAL_SHELL_LRU_CAP, 4_096);
    }

    #[test]
    fn virtual_mips_tier_policy_and_headroom_hysteresis() {
        const GIB: u64 = 1 << 30;
        assert_eq!(parse_virtual_mips_mode(None), VirtualMipsMode::Auto);
        assert_eq!(parse_virtual_mips_mode(Some("")), VirtualMipsMode::Auto);
        assert_eq!(parse_virtual_mips_mode(Some(" AUTO ")), VirtualMipsMode::Auto);
        assert_eq!(parse_virtual_mips_mode(Some("0")), VirtualMipsMode::Off);
        assert_eq!(parse_virtual_mips_mode(Some("off")), VirtualMipsMode::Off);
        assert_eq!(parse_virtual_mips_mode(Some("mid")), VirtualMipsMode::Mid);
        assert_eq!(parse_virtual_mips_mode(Some(" MID ")), VirtualMipsMode::Mid);
        assert_eq!(parse_virtual_mips_mode(Some("1")), VirtualMipsMode::On);
        assert_eq!(parse_virtual_mips_mode(Some("yes")), VirtualMipsMode::On);

        // >= 10 GiB (3080 Ti 12 GB, 5060 Ti 16 GB): auto ON on Tier 3+ (`NS3-2.2`
        // 256 KiB / 4-tile floor); fails closed when `tiled_tier_ok=false` (Tier < 3
        // or AMD `Auto` vendor gate in `sparse.rs`).
        for vram in [10 * GIB, 12 * GIB, 16 * GIB] {
            let p = resolve_virtual_mips_policy(VirtualMipsMode::Auto, vram, true);
            assert_eq!(p.tier, VirtualMipsTier::High);
            assert!(p.enabled);
            assert_eq!(p.min_tiles, 4);
            assert_eq!(p.min_bytes, 256 << 10);
            assert!(!p.headroom_hysteresis);
            // AMD auto vendor gate (or Tier < 3) passes `tiled_tier_ok=false` -> disabled.
            assert!(!resolve_virtual_mips_policy(VirtualMipsMode::Auto, vram, false).enabled);
            let on = resolve_virtual_mips_policy(VirtualMipsMode::On, vram, true);
            assert!(on.enabled);
            assert_eq!(on.min_tiles, 4);
            assert_eq!(on.min_bytes, 256 << 10);
            assert!(!on.headroom_hysteresis);
            // Tier < 3 still fails closed even on explicit =1.
            assert!(!resolve_virtual_mips_policy(VirtualMipsMode::On, vram, false).enabled);
            // Explicit =0 disables.
            assert!(!resolve_virtual_mips_policy(VirtualMipsMode::Off, vram, true).enabled);
        }

        // 6..9.9 GiB (GTX 1080 8 GB, Laptop-5060 8 GB): auto OFF; =mid / =1 ON with 1 MiB / 16 tiles + <85% hysteresis.
        for vram in [6 * GIB, 8 * GIB, (10 * GIB) - (100 << 20)] {
            let auto = resolve_virtual_mips_policy(VirtualMipsMode::Auto, vram, true);
            assert_eq!(auto.tier, VirtualMipsTier::Mid);
            assert!(!auto.enabled);
            assert_eq!(auto.min_tiles, 16);
            assert_eq!(auto.min_bytes, 1 << 20);
            assert!(auto.headroom_hysteresis);
            for mode in [VirtualMipsMode::Mid, VirtualMipsMode::On] {
                let on = resolve_virtual_mips_policy(mode, vram, true);
                assert!(on.enabled);
                assert_eq!(on.min_tiles, 16);
                assert_eq!(on.min_bytes, 1 << 20);
                assert!(on.headroom_hysteresis);
            }
            assert!(!resolve_virtual_mips_policy(VirtualMipsMode::Mid, vram, false).enabled);
        }

        // <= 4.5 GiB (Laptop-970M 3 GB) & unknown 0: auto OFF; explicit =1/=mid still respected on Tier 3+.
        for vram in [0, 3 * GIB, VIRTUAL_MIPS_LOW_MAX_VRAM_BYTES] {
            let auto = resolve_virtual_mips_policy(VirtualMipsMode::Auto, vram, true);
            assert_eq!(auto.tier, VirtualMipsTier::Low);
            assert!(!auto.enabled);
            let on = resolve_virtual_mips_policy(VirtualMipsMode::On, vram, true);
            assert!(on.enabled);
            assert_eq!(on.min_tiles, 16);
            assert!(on.headroom_hysteresis);
        }

        // Hysteresis: blocks at >=85%, stays blocked at 80..84%, resumes below 80%.
        assert_eq!(virtual_mips_headroom_step(false, None), (false, true));
        assert_eq!(virtual_mips_headroom_step(false, Some(84)), (false, true));
        assert_eq!(virtual_mips_headroom_step(false, Some(85)), (true, false));
        assert_eq!(virtual_mips_headroom_step(true, Some(84)), (true, false));
        assert_eq!(virtual_mips_headroom_step(true, Some(80)), (true, false));
        assert_eq!(virtual_mips_headroom_step(true, Some(79)), (false, true));
    }

    #[test]
    fn fine_tile_arena_shrink_and_empty_reclaim_under_churn() {
        const GIB: u64 = 1 << 30;
        assert_eq!(fine_tile_heap_bytes_for_vram(0), 4 << 20);
        assert_eq!(fine_tile_heap_bytes_for_vram(8 * GIB), 4 << 20);
        assert_eq!(fine_tile_heap_bytes_for_vram(10 * GIB - 1), 4 << 20);
        assert_eq!(fine_tile_heap_bytes_for_vram(10 * GIB), 8 << 20);
        assert_eq!(fine_tile_heap_bytes_for_vram(12 * GIB), 8 << 20);
        assert_eq!(fine_tile_heap_bytes_for_vram(16 * GIB), 8 << 20);

        // Below 8 MiB free (127 tiles): no defrag pressure even when live == 0.
        assert!(!fine_tile_defrag_pressure(0, 127));
        // Exactly 8 MiB free (128 tiles) and >50% free (live < free): triggers pressure.
        assert!(fine_tile_defrag_pressure(64, 128));
        assert!(!fine_tile_defrag_pressure(128, 128));
        assert!(!fine_tile_defrag_pressure(256, 192));
        // BNT-141: >=256 MiB (4096 tiles) stranded free triggers pressure even while free <= live,
        // without triggering churn below 256 MiB on healthy large live pools.
        assert!(!fine_tile_defrag_pressure(13_690, FINE_TILE_DEFRAG_ABS_FREE_TILES - 1));
        assert!(fine_tile_defrag_pressure(13_690, FINE_TILE_DEFRAG_ABS_FREE_TILES));
        assert!(fine_tile_defrag_pressure(13_690, 12_806));

        // Empty-arena immediate release prevents stranding under churn.
        assert!(!should_reclaim_empty_fine_heap(0, 0, 256, true));
        assert!(should_reclaim_empty_fine_heap(1, 0, 64, true));
        assert!(should_reclaim_empty_fine_heap(2, 512, 128, false));
        assert!(should_reclaim_empty_fine_heap(1, 64, 128, false));
        assert!(!should_reclaim_empty_fine_heap(1, 256, 64, false));

        // Simulate 40 fine-mip allocate/free churn cycles at 8 MiB arena size:
        // freeing all fine mips leaves 0 live tiles and triggers immediate reclaim.
        let arena_tiles = FINE_TILE_HEAP_HIGH_BYTES / VIRTUAL_MIPS_TILE_BYTES;
        assert_eq!(arena_tiles, 128);
        let mut live = 0u64;
        let mut free = 0u64;
        let mut empty_arenas = 0usize;
        let mut reclaimed = 0u64;
        for _ in 0..40 {
            live += arena_tiles;
            live -= arena_tiles;
            free += arena_tiles;
            empty_arenas += 1;
            if should_reclaim_empty_fine_heap(empty_arenas, live, free, false) {
                empty_arenas -= 1;
                free = free.saturating_sub(arena_tiles);
                reclaimed += 1;
            }
        }
        assert_eq!((live, free, empty_arenas, reclaimed), (0, 0, 0, 40));
    }
}
