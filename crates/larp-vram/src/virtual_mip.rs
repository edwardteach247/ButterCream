//! Pure virtual/tiled mip layout planner & tile residency state ledger (`FN2-MEM.1`).

use std::collections::BTreeMap;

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
}
