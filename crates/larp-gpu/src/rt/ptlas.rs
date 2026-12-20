//! DXR 1.2 Partitioned Top-Level Acceleration Structure (PTLAS) manager (`W13F-1`).
//!
//! Splits a large world TLAS into discrete static vs dynamic partitions so open-world
//! streaming and moving actors update only dirty partitions instead of rebuilding or
//! refitting the entire scene graph every frame.
//!
//! Strictly opt-in (`LARP_PTLAS=1`, default OFF) and fail-closed unless:
//! - the host reports DXR Tier 1.2 (`D3D12_RAYTRACING_TIER_1_2 == 12`), AND
//! - the device/driver reports native Partitioned TLAS feature support.
//!
//! Note on preview ABI: this module keeps only spec-verified constants
//! (`D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_PARTITIONED_TOP_LEVEL = 6`) and
//! implements the complete host-side partitioning, dirty-bit tracking, per-frame
//! update-budget planner, and generation-safe commit protocol. GPU submission via
//! `GetRTASOperationPrebuildInfo` / `ExecuteIndirectRTASOperations` plugs in behind
//! [`active`] once Agility SDK 1.722+ PTLAS headers are vendored.

#![allow(dead_code)]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Spec-verified DXR 1.2 / PTLAS constants from Microsoft `d3d12.h`.
pub(crate) mod d3d12 {
    /// `D3D12_RAYTRACING_TIER_1_2`.
    pub(crate) const RAYTRACING_TIER_1_2: i32 = 12;
    /// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_PARTITIONED_TOP_LEVEL`.
    pub(crate) const TYPE_PARTITIONED_TOP_LEVEL: i32 = 6;
    /// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE`.
    pub(crate) const BUILD_FLAG_ALLOW_UPDATE: u32 = 0x1;
    /// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE`.
    pub(crate) const BUILD_FLAG_PREFER_FAST_TRACE: u32 = 0x4;
    /// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD`.
    pub(crate) const BUILD_FLAG_PREFER_FAST_BUILD: u32 = 0x8;
}

/// Default partition layout:
/// - `0..DYNAMIC_PARTITION_COUNT`: per-frame dynamic/transient partitions (fast build / refit).
/// - `DYNAMIC_PARTITION_COUNT..DEFAULT_PARTITION_COUNT`: static world spatial cells (fast trace).
pub(crate) const DEFAULT_PARTITION_COUNT: usize = 64;
/// Dedicated dynamic partition slot for moving actors, vehicles, peds, and projectiles.
pub(crate) const PARTITION_DYNAMIC_ACTORS: u32 = 0;
/// Dedicated dynamic partition slot for alpha-tested / OMM-animated foliage.
pub(crate) const PARTITION_DYNAMIC_FOLIAGE: u32 = 1;
/// Number of leading partitions reserved for dynamic entities.
pub(crate) const DYNAMIC_PARTITION_COUNT: u32 = 2;
/// Hard cap on tracked partitions (`64 * 64 = 4,096` partitions via fixed bitmask words).
pub(crate) const MAX_DIRTY_WORDS: usize = 64;
pub(crate) const MAX_PARTITIONS: usize = MAX_DIRTY_WORDS * 64;

/// Default maximum static partitions rebuilt/updated per frame when streaming.
pub(crate) const DEFAULT_STATIC_UPDATE_BUDGET: usize = 8;

static ACTIVE: AtomicBool = AtomicBool::new(false);
static STATS: PtlasStats = PtlasStats::new();

/// Lock-free telemetry counters for PTLAS partition decisions.
pub(crate) struct PtlasStats {
    pub(crate) skipped: AtomicU64,
    pub(crate) updated: AtomicU64,
    pub(crate) rebuilt: AtomicU64,
    pub(crate) deferred: AtomicU64,
}

impl PtlasStats {
    const fn new() -> Self {
        Self {
            skipped: AtomicU64::new(0),
            updated: AtomicU64::new(0),
            rebuilt: AtomicU64::new(0),
            deferred: AtomicU64::new(0),
        }
    }

    /// Snapshots `(skipped, updated, rebuilt, deferred)`.
    pub(crate) fn snapshot(&self) -> (u64, u64, u64, u64) {
        (
            self.skipped.load(Ordering::Relaxed),
            self.updated.load(Ordering::Relaxed),
            self.rebuilt.load(Ordering::Relaxed),
            self.deferred.load(Ordering::Relaxed),
        )
    }
}

/// Parses `LARP_PTLAS` (default OFF; only `1|on|true|yes` enables).
#[inline]
pub(crate) fn parse_ptlas_enabled(raw: Option<&str>) -> bool {
    matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true" | "yes")
    )
}

/// Whether `LARP_PTLAS=1` was requested in the environment.
pub(crate) fn requested() -> bool {
    static REQ: OnceLock<bool> = OnceLock::new();
    *REQ.get_or_init(|| parse_ptlas_enabled(std::env::var("LARP_PTLAS").ok().as_deref()))
}

/// Pure activation gate combining env opt-in, DXR Tier 1.2, and driver PTLAS support bit.
#[inline]
pub(crate) const fn can_activate(env_enabled: bool, rt_tier: i32, driver_supports_ptlas: bool) -> bool {
    env_enabled && rt_tier >= d3d12::RAYTRACING_TIER_1_2 && driver_supports_ptlas
}

/// Records the probed device capabilities once during RT initialization (`rt.rs`).
pub(crate) fn note_device(rt_tier: i32, driver_supports_ptlas: bool) -> bool {
    let env_on = requested();
    let on = can_activate(env_on, rt_tier, driver_supports_ptlas);
    ACTIVE.store(on, Ordering::Relaxed);
    if env_on {
        tracing::info!(
            active = on,
            rt_tier,
            driver_supports_ptlas,
            ptlas_type = d3d12::TYPE_PARTITIONED_TOP_LEVEL,
            "rt::ptlas: DXR 1.2 Partitioned TLAS gate (LARP_PTLAS=1)"
        );
    }
    on
}

/// Hot-path single-load activation check (`false` unless `LARP_PTLAS=1`, DXR 1.2,
/// and native driver PTLAS capability bit are all present).
#[inline(always)]
pub(crate) fn active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// Returns shared PTLAS telemetry counters.
#[inline]
pub(crate) fn stats() -> &'static PtlasStats {
    &STATS
}

/// Logical partition classification for an instance entering a PTLAS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PartitionClass {
    DynamicActors,
    DynamicFoliage,
    StaticCell(u32),
}

impl PartitionClass {
    /// Returns the flat partition ID within `0..partition_count`.
    #[inline]
    pub(crate) const fn partition_id(self, partition_count: u32) -> u32 {
        match self {
            Self::DynamicActors => PARTITION_DYNAMIC_ACTORS,
            Self::DynamicFoliage => {
                if partition_count > PARTITION_DYNAMIC_FOLIAGE {
                    PARTITION_DYNAMIC_FOLIAGE
                } else {
                    PARTITION_DYNAMIC_ACTORS
                }
            }
            Self::StaticCell(cell_hash) => {
                if partition_count <= DYNAMIC_PARTITION_COUNT {
                    PARTITION_DYNAMIC_ACTORS
                } else {
                    let static_span = partition_count - DYNAMIC_PARTITION_COUNT;
                    DYNAMIC_PARTITION_COUNT + (cell_hash % static_span)
                }
            }
        }
    }

    /// Recommended DXR build flags for this partition class.
    #[inline]
    pub(crate) const fn build_flags(self) -> u32 {
        match self {
            Self::DynamicActors | Self::DynamicFoliage => {
                d3d12::BUILD_FLAG_ALLOW_UPDATE | d3d12::BUILD_FLAG_PREFER_FAST_BUILD
            }
            Self::StaticCell(_) => {
                d3d12::BUILD_FLAG_ALLOW_UPDATE | d3d12::BUILD_FLAG_PREFER_FAST_TRACE
            }
        }
    }
}

/// Classifies an instance into a stable PTLAS partition ID.
#[inline]
pub(crate) const fn classify_instance(
    is_dynamic: bool,
    is_omm_foliage: bool,
    cell_hash: u32,
    partition_count: u32,
) -> u32 {
    let class = if is_omm_foliage {
        PartitionClass::DynamicFoliage
    } else if is_dynamic {
        PartitionClass::DynamicActors
    } else {
        PartitionClass::StaticCell(cell_hash)
    };
    class.partition_id(partition_count)
}

/// Action required for a single partition on the current frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PartitionUpdateKind {
    Skip,
    UpdateTransforms,
    Rebuild,
}

#[derive(Clone, Copy, Debug, Default)]
struct PartitionState {
    generation: u64,
    last_built_gen: u64,
    instance_count: u32,
    last_content_hash: u64,
    is_static: bool,
    needs_full_build: bool,
    has_ever_built: bool,
}

/// Planned partition build/refit work emitted for a single frame.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PtlasBuildPlan {
    /// `(partition_id, generation)` pairs needing a full partition build.
    pub(crate) full_builds: Vec<(u32, u64)>,
    /// `(partition_id, generation)` pairs needing a transform-only refit/update.
    pub(crate) transform_updates: Vec<(u32, u64)>,
    /// Clean partitions skipped with zero GPU work.
    pub(crate) unchanged_count: usize,
    /// Dirty static partitions deferred to a subsequent frame due to budget.
    pub(crate) deferred_count: usize,
}

/// Multi-word dirty-bit tracker managing static vs dynamic PTLAS partitions.
///
/// Guarantees generation safety: if a partition is mutated while a frame's build
/// plan is in flight, [`commit_partition`] will only clear the dirty state when
/// `built_gen == current generation`, preserving the newer mutation for the next frame.
pub(crate) struct PartitionDirtyTracker {
    partition_count: usize,
    words_in_use: usize,
    dirty_bits: [u64; MAX_DIRTY_WORDS],
    states: Vec<PartitionState>,
}

impl PartitionDirtyTracker {
    /// Creates a new tracker for `partition_count` partitions (clamped to `1..=MAX_PARTITIONS`).
    pub(crate) fn new(partition_count: usize) -> Self {
        let count = partition_count.clamp(1, MAX_PARTITIONS);
        let words_in_use = count.div_ceil(64);
        let mut states = Vec::with_capacity(count);
        for id in 0..count {
            states.push(PartitionState {
                is_static: (id as u32) >= DYNAMIC_PARTITION_COUNT,
                ..PartitionState::default()
            });
        }
        Self {
            partition_count: count,
            words_in_use,
            dirty_bits: [0u64; MAX_DIRTY_WORDS],
            states,
        }
    }

    #[inline]
    pub(crate) fn partition_count(&self) -> usize {
        self.partition_count
    }

    #[inline]
    fn set_bit(&mut self, id: usize) {
        self.dirty_bits[id >> 6] |= 1u64 << (id & 63);
    }

    #[inline]
    fn clear_bit(&mut self, id: usize) {
        self.dirty_bits[id >> 6] &= !(1u64 << (id & 63));
    }

    #[inline]
    pub(crate) fn is_dirty(&self, id: u32) -> bool {
        let idx = id as usize;
        if idx >= self.partition_count {
            return false;
        }
        (self.dirty_bits[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    /// Marks partition `id` dirty; `topology_changed = true` forces a full rebuild.
    pub(crate) fn mark_dirty(&mut self, id: u32, topology_changed: bool) -> bool {
        let idx = id as usize;
        if idx >= self.partition_count {
            return false;
        }
        let st = &mut self.states[idx];
        st.generation = st.generation.wrapping_add(1).max(1);
        if topology_changed || !st.has_ever_built {
            st.needs_full_build = true;
        }
        self.set_bit(idx);
        true
    }

    /// Marks every partition dirty (e.g. after device reset or global BLAS arena churn).
    pub(crate) fn mark_all_dirty(&mut self, topology_changed: bool) {
        for idx in 0..self.partition_count {
            let st = &mut self.states[idx];
            st.generation = st.generation.wrapping_add(1).max(1);
            if topology_changed || !st.has_ever_built {
                st.needs_full_build = true;
            }
            self.set_bit(idx);
        }
    }

    /// Synchronizes a partition's observed contents and classifies whether it can be
    /// skipped, transform-refit, or fully rebuilt.
    pub(crate) fn sync_partition(
        &mut self,
        id: u32,
        is_static: bool,
        instance_count: u32,
        content_hash: u64,
        topology_changed: bool,
    ) -> PartitionUpdateKind {
        let idx = id as usize;
        if idx >= self.partition_count {
            return PartitionUpdateKind::Skip;
        }
        let (kind, should_set_dirty) = {
            let st = &mut self.states[idx];
            st.is_static = is_static;
            if !st.has_ever_built || topology_changed || instance_count != st.instance_count {
                st.instance_count = instance_count;
                st.last_content_hash = content_hash;
                st.generation = st.generation.wrapping_add(1).max(1);
                st.needs_full_build = true;
                (PartitionUpdateKind::Rebuild, true)
            } else if content_hash != st.last_content_hash {
                st.last_content_hash = content_hash;
                st.generation = st.generation.wrapping_add(1).max(1);
                let k = if st.needs_full_build {
                    PartitionUpdateKind::Rebuild
                } else {
                    PartitionUpdateKind::UpdateTransforms
                };
                (k, true)
            } else if st.generation != st.last_built_gen {
                let k = if st.needs_full_build {
                    PartitionUpdateKind::Rebuild
                } else {
                    PartitionUpdateKind::UpdateTransforms
                };
                (k, true)
            } else {
                (PartitionUpdateKind::Skip, false)
            }
        };
        if should_set_dirty {
            self.set_bit(idx);
        }
        kind
    }

    /// Returns all currently dirty partition IDs in ascending order.
    pub(crate) fn dirty_partitions(&self) -> Vec<u32> {
        let mut out = Vec::new();
        for w_idx in 0..self.words_in_use {
            let mut word = self.dirty_bits[w_idx];
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                word &= word - 1;
                let id = (w_idx << 6) + bit;
                if id < self.partition_count {
                    out.push(id as u32);
                }
            }
        }
        out
    }

    /// Plans this frame's PTLAS work:
    /// - All dirty **dynamic** partitions are always scheduled immediately.
    /// - Dirty **static** partitions are capped at `max_static_updates` per frame;
    ///   excess static partitions keep their dirty bit set for subsequent frames.
    pub(crate) fn build_partition_plan(&mut self, max_static_updates: usize) -> PtlasBuildPlan {
        let mut plan = PtlasBuildPlan::default();
        let mut static_scheduled = 0usize;
        let mut dirty_total = 0usize;
        let dirty_ids = self.dirty_partitions();
        for id in dirty_ids {
            dirty_total += 1;
            let idx = id as usize;
            let st = self.states[idx];
            if st.is_static && static_scheduled >= max_static_updates {
                plan.deferred_count += 1;
                continue;
            }
            if st.is_static {
                static_scheduled += 1;
            }
            if st.needs_full_build || !st.has_ever_built {
                plan.full_builds.push((id, st.generation));
            } else {
                plan.transform_updates.push((id, st.generation));
            }
        }
        plan.unchanged_count = self.partition_count.saturating_sub(dirty_total);
        STATS.skipped.fetch_add(plan.unchanged_count as u64, Ordering::Relaxed);
        STATS.updated.fetch_add(plan.transform_updates.len() as u64, Ordering::Relaxed);
        STATS.rebuilt.fetch_add(plan.full_builds.len() as u64, Ordering::Relaxed);
        STATS.deferred.fetch_add(plan.deferred_count as u64, Ordering::Relaxed);
        plan
    }

    /// Commits completion of a scheduled build/update for `(id, built_gen)`.
    /// Clears the dirty bit **only** if no newer mutation incremented `generation`
    /// after the plan snapshot was taken.
    pub(crate) fn commit_partition(&mut self, id: u32, built_gen: u64) -> bool {
        let idx = id as usize;
        if idx >= self.partition_count {
            return false;
        }
        let cleared = {
            let st = &mut self.states[idx];
            if built_gen < st.last_built_gen {
                return false;
            }
            st.last_built_gen = built_gen;
            st.has_ever_built = true;
            if st.generation == built_gen {
                st.needs_full_build = false;
                true
            } else {
                false
            }
        };
        if cleared {
            self.clear_bit(idx);
        }
        cleared
    }

    /// Clears all dirty flags and generation state (e.g. level unload).
    pub(crate) fn reset(&mut self) {
        self.dirty_bits = [0u64; MAX_DIRTY_WORDS];
        for (id, st) in self.states.iter_mut().enumerate() {
            *st = PartitionState {
                is_static: (id as u32) >= DYNAMIC_PARTITION_COUNT,
                ..PartitionState::default()
            };
        }
    }
}

/// Per-instance classification record tracked by [`InstancePartitionTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct InstancePartitionEntry {
    pub(crate) partition_id: u32,
    pub(crate) is_dynamic: bool,
    pub(crate) is_omm_foliage: bool,
    pub(crate) cell_hash: u32,
    pub(crate) transform_hash: u64,
}

impl InstancePartitionEntry {
    #[inline]
    pub(crate) const fn is_static(self) -> bool {
        !self.is_dynamic && !self.is_omm_foliage
    }
}

/// Tracks static-vs-dynamic world instance membership on top of [`PartitionDirtyTracker`].
///
/// Automatically handles:
/// - initial placement into dynamic actor, dynamic foliage, or static spatial-cell partitions,
/// - transform-only updates (marks partition dirty with `topology_changed = false`),
/// - dynamic <-> static migration and cell-boundary crossing (marks BOTH old and new
///   partitions dirty with `topology_changed = true`), and
/// - removals (marks the vacated partition dirty with `topology_changed = true`).
pub(crate) struct InstancePartitionTable {
    entries: std::collections::HashMap<u64, InstancePartitionEntry>,
    partition_counts: Vec<u32>,
    tracker: PartitionDirtyTracker,
}

impl InstancePartitionTable {
    /// Creates an empty table covering `partition_count` partitions (clamped to `1..=MAX_PARTITIONS`).
    pub(crate) fn new(partition_count: usize) -> Self {
        let tracker = PartitionDirtyTracker::new(partition_count);
        let count = tracker.partition_count();
        Self {
            entries: std::collections::HashMap::new(),
            partition_counts: vec![0u32; count],
            tracker,
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub(crate) fn partition_instance_count(&self, partition_id: u32) -> u32 {
        self.partition_counts.get(partition_id as usize).copied().unwrap_or(0)
    }

    #[inline]
    pub(crate) fn entry(&self, instance_id: u64) -> Option<&InstancePartitionEntry> {
        self.entries.get(&instance_id)
    }

    #[inline]
    pub(crate) fn tracker(&self) -> &PartitionDirtyTracker {
        &self.tracker
    }

    #[inline]
    pub(crate) fn tracker_mut(&mut self) -> &mut PartitionDirtyTracker {
        &mut self.tracker
    }

    /// Inserts or updates `instance_id`, returning its assigned `partition_id` and
    /// updating dirty bits on affected partition(s).
    pub(crate) fn upsert_instance(
        &mut self,
        instance_id: u64,
        is_dynamic: bool,
        is_omm_foliage: bool,
        cell_hash: u32,
        transform_hash: u64,
    ) -> u32 {
        let partition_count = self.tracker.partition_count() as u32;
        let new_pid = classify_instance(is_dynamic, is_omm_foliage, cell_hash, partition_count);
        let next = InstancePartitionEntry {
            partition_id: new_pid,
            is_dynamic,
            is_omm_foliage,
            cell_hash,
            transform_hash,
        };
        match self.entries.insert(instance_id, next) {
            None => {
                self.partition_counts[new_pid as usize] =
                    self.partition_counts[new_pid as usize].saturating_add(1);
                self.tracker.mark_dirty(new_pid, true);
            }
            Some(prev) if prev.partition_id != new_pid => {
                self.partition_counts[prev.partition_id as usize] =
                    self.partition_counts[prev.partition_id as usize].saturating_sub(1);
                self.partition_counts[new_pid as usize] =
                    self.partition_counts[new_pid as usize].saturating_add(1);
                self.tracker.mark_dirty(prev.partition_id, true);
                self.tracker.mark_dirty(new_pid, true);
            }
            Some(prev) if prev.transform_hash != transform_hash => {
                self.tracker.mark_dirty(new_pid, false);
            }
            Some(_) => {}
        }
        new_pid
    }

    /// Removes `instance_id`, marking its vacated partition dirty for rebuild.
    pub(crate) fn remove_instance(&mut self, instance_id: u64) -> Option<InstancePartitionEntry> {
        let prev = self.entries.remove(&instance_id)?;
        self.partition_counts[prev.partition_id as usize] =
            self.partition_counts[prev.partition_id as usize].saturating_sub(1);
        self.tracker.mark_dirty(prev.partition_id, true);
        Some(prev)
    }

    /// Clears all tracked instances and resets dirty-bit state.
    pub(crate) fn reset(&mut self) {
        self.entries.clear();
        self.partition_counts.fill(0);
        self.tracker.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activation_requires_env_tier_1_2_and_driver_bit() {
        assert!(!parse_ptlas_enabled(None));
        assert!(!parse_ptlas_enabled(Some("0")));
        assert!(!parse_ptlas_enabled(Some("off")));
        assert!(!parse_ptlas_enabled(Some("bogus")));
        assert!(parse_ptlas_enabled(Some("1")));
        assert!(parse_ptlas_enabled(Some("ON")));
        assert!(parse_ptlas_enabled(Some("true")));
        assert!(parse_ptlas_enabled(Some("yes")));

        assert_eq!(d3d12::TYPE_PARTITIONED_TOP_LEVEL, 6);
        assert!(!can_activate(false, 12, true));
        assert!(!can_activate(true, 11, true));
        assert!(!can_activate(true, 12, false));
        assert!(can_activate(true, 12, true));
    }

    #[test]
    fn classification_separates_dynamic_foliage_and_static_cells() {
        let count = 64;
        assert_eq!(classify_instance(true, false, 999, count), PARTITION_DYNAMIC_ACTORS);
        assert_eq!(classify_instance(false, true, 999, count), PARTITION_DYNAMIC_FOLIAGE);
        let static_id = classify_instance(false, false, 123, count);
        assert!(static_id >= DYNAMIC_PARTITION_COUNT && static_id < count);
        assert_eq!(static_id, classify_instance(false, false, 123, count));

        // Tiny partition counts never panic or go out of bounds.
        assert_eq!(classify_instance(false, false, 7, 1), 0);
        assert_eq!(classify_instance(false, true, 7, 1), 0);
        assert_eq!(classify_instance(false, false, 7, 2), 0);

        // Static cells request FAST_TRACE; dynamic slots request FAST_BUILD.
        assert_ne!(
            PartitionClass::StaticCell(0).build_flags() & d3d12::BUILD_FLAG_PREFER_FAST_TRACE,
            0
        );
        assert_ne!(
            PartitionClass::DynamicActors.build_flags() & d3d12::BUILD_FLAG_PREFER_FAST_BUILD,
            0
        );
    }

    #[test]
    fn dirty_bit_tracking_refit_vs_rebuild_and_budget_deferral() {
        let mut t = PartitionDirtyTracker::new(10);
        // First observation always triggers full rebuild.
        assert_eq!(t.sync_partition(0, false, 100, 0xAA, false), PartitionUpdateKind::Rebuild);
        assert_eq!(t.sync_partition(2, true, 500, 0xBB, false), PartitionUpdateKind::Rebuild);
        assert_eq!(t.sync_partition(3, true, 600, 0xCC, false), PartitionUpdateKind::Rebuild);
        assert_eq!(t.sync_partition(4, true, 700, 0xDD, false), PartitionUpdateKind::Rebuild);
        assert_eq!(t.dirty_partitions(), vec![0, 2, 3, 4]);

        // Static budget of 1 schedules dynamic partition 0 + static 2, deferring 3 and 4.
        let plan1 = t.build_partition_plan(1);
        assert_eq!(plan1.full_builds.len(), 2);
        assert_eq!(plan1.full_builds[0].0, 0);
        assert_eq!(plan1.full_builds[1].0, 2);
        assert!(plan1.transform_updates.is_empty());
        assert_eq!(plan1.deferred_count, 2);
        assert_eq!(plan1.unchanged_count, 6);

        // Commit scheduled builds; deferred 3 & 4 remain dirty.
        for (id, built_gen) in plan1.full_builds {
            assert!(t.commit_partition(id, built_gen));
        }
        assert!(!t.is_dirty(0));
        assert!(!t.is_dirty(2));
        assert!(t.is_dirty(3));
        assert!(t.is_dirty(4));

        // Same hash/count on partition 2 skips cleanly; new hash on 0 requests transform refit.
        assert_eq!(t.sync_partition(2, true, 500, 0xBB, false), PartitionUpdateKind::Skip);
        assert_eq!(
            t.sync_partition(0, false, 100, 0xAB, false),
            PartitionUpdateKind::UpdateTransforms
        );
        // Count change on partition 2 triggers full rebuild.
        assert_eq!(t.sync_partition(2, true, 501, 0xAB, false), PartitionUpdateKind::Rebuild);

        let plan2 = t.build_partition_plan(4);
        assert_eq!(plan2.transform_updates.iter().map(|&(id, _)| id).collect::<Vec<_>>(), vec![0]);
        assert_eq!(plan2.full_builds.iter().map(|&(id, _)| id).collect::<Vec<_>>(), vec![2, 3, 4]);
        assert_eq!(plan2.deferred_count, 0);
    }

    #[test]
    fn stale_commit_preserves_concurrent_mutation_and_multiword_bits_work() {
        let mut t = PartitionDirtyTracker::new(130);
        assert!(t.mark_dirty(0, true));
        assert!(t.mark_dirty(63, true));
        assert!(t.mark_dirty(64, true));
        assert!(t.mark_dirty(129, true));
        assert!(!t.mark_dirty(130, true)); // out of range rejected
        assert_eq!(t.dirty_partitions(), vec![0, 63, 64, 129]);

        let plan = t.build_partition_plan(16);
        let (_, gen_64) = *plan.full_builds.iter().find(|&&(id, _)| id == 64).unwrap();

        // Simulate a newer transform mutation arriving before the GPU build commits.
        assert!(t.mark_dirty(64, false));
        assert!(!t.commit_partition(64, gen_64), "stale commit must not clear newer dirty bit");
        assert!(t.is_dirty(64));

        // Follow-up plan sees the newer generation and clears cleanly on matching commit.
        let plan_next = t.build_partition_plan(16);
        let &(id, new_gen) = plan_next.full_builds.iter().find(|&&(id, _)| id == 64).unwrap();
        assert_eq!(id, 64);
        assert!(new_gen > gen_64);
        assert!(t.commit_partition(64, new_gen));
        assert!(!t.is_dirty(64));

        t.mark_all_dirty(false);
        assert_eq!(t.dirty_partitions().len(), 130);
        t.reset();
        assert!(t.dirty_partitions().is_empty());
    }

    #[test]
    fn instance_partition_table_tracks_static_dynamic_migration_and_removal() {
        let mut table = InstancePartitionTable::new(16);
        let static_pid = table.upsert_instance(1, false, false, 42, 0x100);
        let actor_pid = table.upsert_instance(2, true, false, 42, 0x200);
        let foliage_pid = table.upsert_instance(3, false, true, 42, 0x300);
        assert!(static_pid >= DYNAMIC_PARTITION_COUNT);
        assert_eq!(actor_pid, PARTITION_DYNAMIC_ACTORS);
        assert_eq!(foliage_pid, PARTITION_DYNAMIC_FOLIAGE);
        assert_eq!(table.len(), 3);
        assert_eq!(table.partition_instance_count(static_pid), 1);
        assert_eq!(table.partition_instance_count(actor_pid), 1);
        assert_eq!(table.partition_instance_count(foliage_pid), 1);
        assert!(table.entry(1).unwrap().is_static());
        assert!(!table.entry(2).unwrap().is_static());

        // Commit initial full builds so dirty bits clear.
        let plan = table.tracker_mut().build_partition_plan(16);
        assert_eq!(plan.full_builds.len(), 3);
        for (id, built_gen) in plan.full_builds {
            assert!(table.tracker_mut().commit_partition(id, built_gen));
        }
        assert!(table.tracker().dirty_partitions().is_empty());

        // Identical static instance upsert leaves all partitions clean.
        assert_eq!(table.upsert_instance(1, false, false, 42, 0x100), static_pid);
        assert!(table.tracker().dirty_partitions().is_empty());

        // Transform-only update on dynamic actor schedules UpdateTransforms (not full rebuild).
        assert_eq!(table.upsert_instance(2, true, false, 42, 0x201), actor_pid);
        let xform_plan = table.tracker_mut().build_partition_plan(16);
        assert!(xform_plan.full_builds.is_empty());
        assert_eq!(xform_plan.transform_updates.len(), 1);
        assert_eq!(xform_plan.transform_updates[0].0, actor_pid);
        assert!(table.tracker_mut().commit_partition(actor_pid, xform_plan.transform_updates[0].1));

        // Migrating instance 1 from static cell -> dynamic actor dirties BOTH partitions for rebuild.
        assert_eq!(table.upsert_instance(1, true, false, 42, 0x101), actor_pid);
        assert_eq!(table.partition_instance_count(static_pid), 0);
        assert_eq!(table.partition_instance_count(actor_pid), 2);
        assert!(table.tracker().is_dirty(static_pid));
        assert!(table.tracker().is_dirty(actor_pid));
        let mig_plan = table.tracker_mut().build_partition_plan(16);
        assert_eq!(mig_plan.full_builds.len(), 2);
        for (id, built_gen) in mig_plan.full_builds {
            assert!(table.tracker_mut().commit_partition(id, built_gen));
        }

        // Removing foliage dirties only the foliage partition.
        assert!(table.remove_instance(3).is_some());
        assert_eq!(table.partition_instance_count(foliage_pid), 0);
        assert_eq!(table.tracker().dirty_partitions(), vec![foliage_pid]);
        table.reset();
        assert!(table.is_empty());
        assert!(table.tracker().dirty_partitions().is_empty());
    }
}
