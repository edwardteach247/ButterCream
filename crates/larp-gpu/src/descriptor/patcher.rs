//! `V6-E3`: GPU-Driven Write-Time Descriptor / Indirection Table Patcher &
//! Persistent ReBAR Constant/Table Staging Ring (`RebarRing`).
//!
//! Pairs with [`super::MirrorDirtyRing`] and `patcher.hlsl` to turn drained
//! write-time dirty slots into a single per-submit compute dispatch updating
//! GPU-resident descriptor/indirection tables and optional `SLOT_META` entries
//! without per-draw CPU `bind_inner` / `stage_lists` rebuilds or `safecopy`.
//!
//! Activation is gated by `LARP_GPU_DESC_PATCHER=0|1` (default OFF until the
//! Batch 2 `host.rs` / `descriptor/host.rs` submit hook is wired and proven
//! in A/B testing).

use std::collections::{HashMap, HashSet, VecDeque};
use std::mem::{ManuallyDrop, align_of, size_of};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::{DirtyDrain, MirrorDirtyRing};

/// Embedded HLSL compute shader source (`cs_6_x` and `cs_5_1` dual-compatible).
#[allow(dead_code)]
pub(crate) const PATCHER_HLSL: &str = include_str!("patcher.hlsl");

/// Threadgroup X dimension matching `[numthreads(64, 1, 1)]` in `patcher.hlsl`.
pub(crate) const PATCH_GROUP_SIZE: u32 = 64;

/// Low 24 bits of [`PatchRecord::src_and_flags`] carry the physical descriptor
/// index or source virtual slot (matching `MirrorDirtyRing::SLOT_BITS = 24`).
pub(crate) const SRC_INDEX_BITS: u32 = 24;
pub(crate) const SRC_INDEX_MASK: u32 = (1u32 << SRC_INDEX_BITS) - 1;
pub(crate) const PATCH_FLAGS_SHIFT: u32 = SRC_INDEX_BITS;

/// Write `src_or_phys` directly into `dst_table[dst_slot]`.
pub(crate) const PATCH_FLAG_NONE: u8 = 0;
/// Write `PatchConstants::null_phys_slot` into `dst_table[dst_slot]`.
pub(crate) const PATCH_FLAG_SET_NULL: u8 = 1 << 0;
/// Copy `src_table[src_or_phys]` (clamped to `null_phys_slot`) into `dst_table[dst_slot]`.
pub(crate) const PATCH_FLAG_COPY_FROM_SRC: u8 = 1 << 1;
/// Write `PatchRecord::meta` into `dst_meta[dst_slot]` (when `dst_slot < dst_meta_count`).
pub(crate) const PATCH_FLAG_WRITE_META: u8 = 1 << 2;
/// Skip writing `dst_table[dst_slot]`; apply metadata update only.
pub(crate) const PATCH_FLAG_META_ONLY: u8 = 1 << 3;
/// Write `0` into `dst_meta[dst_slot]` (takes precedence over [`PATCH_FLAG_WRITE_META`]).
pub(crate) const PATCH_FLAG_CLEAR_META: u8 = 1 << 4;
/// Index `dst_meta` (`SLOT_META` / `strides`) by the resolved physical slot
/// (`value` for table writes, `src_or_phys` for `PATCH_FLAG_META_ONLY`) instead
/// of `dst_slot`, and never overwrite `dst_meta[null_phys_slot]`.
pub(crate) const PATCH_FLAG_META_AT_PHYS: u8 = 1 << 5;
/// Decode a 32-byte raw ReBAR descriptor (`RawDesc32`) from `t1` into a 16-byte
/// `SlotTableBypassEntry` written to `u0` when `PATCH_DISPATCH_RAW32_REBAR` is set.
#[allow(dead_code)]
pub(crate) const PATCH_FLAG_DECODE_RAW32: u8 = 1 << 6;

/// Global `PatchConstants::dispatch_flags` bit enabling raw 32 B ReBAR decode.
#[allow(dead_code)]
pub(crate) const PATCH_DISPATCH_RAW32_REBAR: u32 = 1 << 0;

/// Default dirty-slot coalesce threshold for `PatchCoalescePolicy::default()`.
pub(crate) const DEFAULT_PATCHER_V2_COALESCE_THRESHOLD: usize = 16;
/// Maximum consecutive submits that may defer a tiny dirty burst before flushing.
pub(crate) const DEFAULT_PATCHER_V2_MAX_DEFERRED_SUBMITS: u32 = 4;

/// Coalescing policy gating async `COMPUTE` descriptor-patch dispatches so tiny
/// dirty bursts do not inject per-submit cross-queue fence bubbles on `1440p`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PatchCoalescePolicy {
    pub min_dirty_slots: usize,
    pub max_deferred_submits: u32,
}

impl Default for PatchCoalescePolicy {
    fn default() -> Self {
        Self {
            min_dirty_slots: DEFAULT_PATCHER_V2_COALESCE_THRESHOLD,
            max_deferred_submits: DEFAULT_PATCHER_V2_MAX_DEFERRED_SUBMITS,
        }
    }
}

/// Returns `true` when the current submit should dispatch `patcher.hlsl`.
/// Always flushes on full-sync requests, frame boundaries, when threshold `<= 1`,
/// when accumulated dirty slots meet `min_dirty_slots`, or once
/// `deferred_submits >= max_deferred_submits`.
#[inline]
pub(crate) fn should_dispatch_for_submit(
    dirty_slots: usize,
    has_full_sync: bool,
    is_frame_boundary: bool,
    deferred_submits: u32,
    policy: PatchCoalescePolicy,
) -> bool {
    if dirty_slots == 0 && !has_full_sync {
        return false;
    }
    if has_full_sync || is_frame_boundary || policy.min_dirty_slots <= 1 {
        return true;
    }
    if dirty_slots >= policy.min_dirty_slots {
        return true;
    }
    policy.max_deferred_submits > 0 && deferred_submits >= policy.max_deferred_submits
}

/// `FN2-GFX.3` coexistence check: returns `true` when `patcher_v2` should process
/// a dirty descriptor batch (all legacy/unhooked command paths), and `false` when
/// the command already bypassed descriptor tables via direct native `grcContext::Flush`
/// persistent 1:1 SM 6.6 bindless slots (avoiding double-patching).
#[inline(always)]
pub(crate) fn should_route_legacy_patch(
    from_native_grc_flush: bool,
    dirty_slots: usize,
    has_full_sync: bool,
) -> bool {
    if from_native_grc_flush && !has_full_sync {
        return false;
    }
    dirty_slots > 0 || has_full_sync
}

/// Returns whether the legacy/unhooked `patcher_v2` async `COMPUTE` path is armed.
#[inline(always)]
pub(crate) fn patcher_v2_legacy_path_ready() -> bool {
    super::gpu_desc_patcher_enabled() && super::gpu_desc_patcher_v2_enabled()
}

/// Reads `LARP_GPU_DESC_PATCHER_V2_COALESCE` (defaults to `1` for zero-staleness
/// same-submit safety when `skip_cpu_mirror` is active without a frame-boundary
/// glue hook; set e.g. `=16`/`=32` when paired with `dispatch_async_compute_frame_boundary`).
#[inline(always)]
pub(crate) fn patcher_v2_coalesce_threshold() -> usize {
    static VAL: AtomicUsize = AtomicUsize::new(0);
    let cached = VAL.load(Ordering::Relaxed);
    if cached != 0 {
        return cached;
    }
    #[cold]
    fn init() -> usize {
        static PARSED: OnceLock<usize> = OnceLock::new();
        *PARSED.get_or_init(|| {
            let parsed = std::env::var("LARP_GPU_DESC_PATCHER_V2_COALESCE")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .unwrap_or(1)
                .max(1);
            if parsed > 1 {
                tracing::info!(
                    min_dirty_slots = parsed,
                    "descriptor: patcher_v2 submit coalescing threshold enabled (LARP_GPU_DESC_PATCHER_V2_COALESCE)"
                );
            }
            parsed
        })
    }
    let v = init();
    VAL.store(v, Ordering::Relaxed);
    v
}

/// Mask of flags controlling `dst_table[dst_slot]`.
const TABLE_FLAGS_MASK: u8 = PATCH_FLAG_SET_NULL | PATCH_FLAG_COPY_FROM_SRC | PATCH_FLAG_META_ONLY;
/// Mask of flags controlling `dst_meta[...]`.
const META_FLAGS_MASK: u8 =
    PATCH_FLAG_WRITE_META | PATCH_FLAG_CLEAR_META | PATCH_FLAG_META_AT_PHYS;

/// Default persistent ReBAR staging ring size for patch batches (`1 MiB` = 65,536 records).
#[allow(dead_code)]
pub(crate) const DEFAULT_PATCH_RING_BYTES: u64 = 1 << 20;

/// 16-byte GPU patch record matching `patcher.hlsl` (`ByteAddressBuffer::Load4` /
/// `StructuredBuffer<PatchRecord>`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PatchRecord {
    /// Destination virtual descriptor slot index (`< dst_table_count`).
    pub dst_slot: u32,
    /// Packed `(flags << 24) | (src_or_phys & 0x00FF_FFFF)`.
    pub src_and_flags: u32,
    /// Optional metadata dword (`SLOT_META` / packed stride+shift) written to `u1`.
    pub meta: u32,
    /// Optional monotonic epoch tag (low 32 bits) for diagnostics/tracing.
    pub epoch_lo: u32,
}

impl PatchRecord {
    #[inline]
    pub(crate) const fn pack_src_and_flags(src_or_phys: u32, flags: u8) -> u32 {
        debug_assert!(src_or_phys <= SRC_INDEX_MASK);
        ((flags as u32) << PATCH_FLAGS_SHIFT) | (src_or_phys & SRC_INDEX_MASK)
    }

    #[inline]
    pub(crate) const fn new_direct(dst_slot: u32, phys_slot: u32, epoch_lo: u32) -> Self {
        Self {
            dst_slot,
            src_and_flags: Self::pack_src_and_flags(phys_slot, PATCH_FLAG_NONE),
            meta: 0,
            epoch_lo,
        }
    }

    #[inline]
    pub(crate) const fn new_null(dst_slot: u32, epoch_lo: u32) -> Self {
        Self {
            dst_slot,
            src_and_flags: Self::pack_src_and_flags(0, PATCH_FLAG_SET_NULL),
            meta: 0,
            epoch_lo,
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(crate) const fn new_copy(dst_slot: u32, src_virt_slot: u32, epoch_lo: u32) -> Self {
        Self {
            dst_slot,
            src_and_flags: Self::pack_src_and_flags(src_virt_slot, PATCH_FLAG_COPY_FROM_SRC),
            meta: 0,
            epoch_lo,
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(crate) const fn new_meta_only(dst_slot: u32, meta: u32, epoch_lo: u32) -> Self {
        Self {
            dst_slot,
            src_and_flags: Self::pack_src_and_flags(0, PATCH_FLAG_META_ONLY | PATCH_FLAG_WRITE_META),
            meta,
            epoch_lo,
        }
    }

    /// Creates a metadata-only record addressing `dst_meta[phys_slot]` directly
    /// (works for dynamic/physical slots even when `phys_slot >= dst_table_count`).
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(crate) const fn new_meta_only_at_phys(phys_slot: u32, meta: u32, epoch_lo: u32) -> Self {
        Self {
            dst_slot: phys_slot,
            src_and_flags: Self::pack_src_and_flags(
                phys_slot,
                PATCH_FLAG_META_ONLY | PATCH_FLAG_WRITE_META | PATCH_FLAG_META_AT_PHYS,
            ),
            meta,
            epoch_lo,
        }
    }

    /// Creates a raw 32 B ReBAR descriptor decode record (`PATCH_DISPATCH_RAW32_REBAR`).
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(crate) const fn new_decode_raw32(dst_slot: u32, raw_src_idx: u32, epoch_lo: u32) -> Self {
        Self {
            dst_slot,
            src_and_flags: Self::pack_src_and_flags(raw_src_idx, PATCH_FLAG_DECODE_RAW32),
            meta: 0,
            epoch_lo,
        }
    }

    /// Creates a raw 32 B ReBAR descriptor decode record with an explicit `SLOT_META` override.
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(crate) const fn new_decode_raw32_with_meta(
        dst_slot: u32,
        raw_src_idx: u32,
        meta: u32,
        epoch_lo: u32,
    ) -> Self {
        Self {
            dst_slot,
            src_and_flags: Self::pack_src_and_flags(
                raw_src_idx,
                PATCH_FLAG_DECODE_RAW32 | PATCH_FLAG_WRITE_META,
            ),
            meta,
            epoch_lo,
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(crate) const fn new_clear_meta(dst_slot: u32, epoch_lo: u32) -> Self {
        Self {
            dst_slot,
            src_and_flags: Self::pack_src_and_flags(0, PATCH_FLAG_META_ONLY | PATCH_FLAG_CLEAR_META),
            meta: 0,
            epoch_lo,
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(crate) const fn with_meta(mut self, meta: u32) -> Self {
        let flags = (self.flags() & !(PATCH_FLAG_CLEAR_META | PATCH_FLAG_META_AT_PHYS))
            | PATCH_FLAG_WRITE_META;
        self.src_and_flags = Self::pack_src_and_flags(self.src_or_phys(), flags);
        self.meta = meta;
        self
    }

    /// Attaches a `SLOT_META` (`strides`) update indexed by the resolved physical
    /// slot value written into `dst_table[dst_slot]` in the same compute thread.
    #[inline]
    pub(crate) const fn with_meta_at_phys(mut self, meta: u32) -> Self {
        let flags = (self.flags() & !PATCH_FLAG_CLEAR_META)
            | PATCH_FLAG_WRITE_META
            | PATCH_FLAG_META_AT_PHYS;
        self.src_and_flags = Self::pack_src_and_flags(self.src_or_phys(), flags);
        self.meta = meta;
        self
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(crate) const fn with_clear_meta(mut self) -> Self {
        let flags = (self.flags() & !PATCH_FLAG_WRITE_META) | PATCH_FLAG_CLEAR_META;
        self.src_and_flags = Self::pack_src_and_flags(self.src_or_phys(), flags);
        self.meta = 0;
        self
    }

    #[inline(always)]
    pub(crate) const fn flags(self) -> u8 {
        (self.src_and_flags >> PATCH_FLAGS_SHIFT) as u8
    }

    #[inline(always)]
    pub(crate) const fn src_or_phys(self) -> u32 {
        self.src_and_flags & SRC_INDEX_MASK
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline(always)]
    pub(crate) const fn has_flag(self, flag: u8) -> bool {
        (self.flags() & flag) != 0
    }
}

/// 32-byte root-constant header matching `cbuffer PatchParams : register(b0)`
/// in `patcher.hlsl`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PatchConstants {
    pub patch_count: u32,
    pub dst_table_count: u32,
    pub null_phys_slot: u32,
    pub src_byte_offset: u32,
    pub src_table_count: u32,
    pub dst_meta_count: u32,
    pub dispatch_flags: u32,
    pub batch_epoch_lo: u32,
}

impl PatchConstants {
    #[inline(always)]
    pub(crate) const fn as_dwords(&self) -> [u32; 8] {
        [
            self.patch_count,
            self.dst_table_count,
            self.null_phys_slot,
            self.src_byte_offset,
            self.src_table_count,
            self.dst_meta_count,
            self.dispatch_flags,
            self.batch_epoch_lo,
        ]
    }
}

// Compile-time ABI lock against `patcher.hlsl`.
const _: () = {
    assert!(size_of::<PatchRecord>() == 16);
    assert!(align_of::<PatchRecord>() == 16);
    assert!(std::mem::offset_of!(PatchRecord, dst_slot) == 0);
    assert!(std::mem::offset_of!(PatchRecord, src_and_flags) == 4);
    assert!(std::mem::offset_of!(PatchRecord, meta) == 8);
    assert!(std::mem::offset_of!(PatchRecord, epoch_lo) == 12);

    assert!(size_of::<PatchConstants>() == 32);
    assert!(align_of::<PatchConstants>() == 16);
    assert!(std::mem::offset_of!(PatchConstants, patch_count) == 0);
    assert!(std::mem::offset_of!(PatchConstants, dst_table_count) == 4);
    assert!(std::mem::offset_of!(PatchConstants, null_phys_slot) == 8);
    assert!(std::mem::offset_of!(PatchConstants, src_byte_offset) == 12);
    assert!(std::mem::offset_of!(PatchConstants, src_table_count) == 16);
    assert!(std::mem::offset_of!(PatchConstants, dst_meta_count) == 20);
    assert!(std::mem::offset_of!(PatchConstants, dispatch_flags) == 24);
    assert!(std::mem::offset_of!(PatchConstants, batch_epoch_lo) == 28);
};

/// Merges `new` over `old` for the same `dst_slot` with last-write-wins
/// semantics independently for the indirection dword and the metadata dword.
#[inline]
pub(crate) fn coalesce_record(old: PatchRecord, new: PatchRecord) -> PatchRecord {
    debug_assert_eq!(old.dst_slot, new.dst_slot);
    let new_flags = new.flags();
    let old_flags = old.flags();
    let meta_action_mask = PATCH_FLAG_WRITE_META | PATCH_FLAG_CLEAR_META;
    let new_meta_only = (new_flags & PATCH_FLAG_META_ONLY) != 0;
    let new_has_meta = (new_flags & meta_action_mask) != 0;
    let old_has_table = (old_flags & PATCH_FLAG_META_ONLY) == 0;
    let old_has_meta = (old_flags & meta_action_mask) != 0;

    if new_meta_only {
        if !old_has_table {
            return new;
        }
        // Keep `old`'s table action; overlay `new`'s metadata action.
        let mut merged_flags = (old_flags & TABLE_FLAGS_MASK) & !PATCH_FLAG_META_ONLY;
        let meta = if new_has_meta {
            merged_flags |= new_flags & META_FLAGS_MASK;
            if (new_flags & PATCH_FLAG_CLEAR_META) != 0 { 0 } else { new.meta }
        } else {
            merged_flags |= old_flags & META_FLAGS_MASK;
            old.meta
        };
        PatchRecord {
            dst_slot: new.dst_slot,
            src_and_flags: PatchRecord::pack_src_and_flags(old.src_or_phys(), merged_flags),
            meta,
            epoch_lo: new.epoch_lo,
        }
    } else if !new_has_meta
        && old_has_meta
        && !((new_flags & PATCH_FLAG_SET_NULL) != 0
            && (old_flags & PATCH_FLAG_META_AT_PHYS) != 0)
    {
        // Keep `old`'s pending metadata action; replace table action with `new`.
        // When `new` sets the virtual slot to null under `PATCH_FLAG_META_AT_PHYS`,
        // drop `old`'s physical metadata action so `title_null` is never overwritten.
        let merged_flags = (new_flags & TABLE_FLAGS_MASK) | (old_flags & META_FLAGS_MASK);
        PatchRecord {
            dst_slot: new.dst_slot,
            src_and_flags: PatchRecord::pack_src_and_flags(new.src_or_phys(), merged_flags),
            meta: old.meta,
            epoch_lo: new.epoch_lo,
        }
    } else {
        new
    }
}

/// Bounds and flags describing the destination tables for a patch batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PatchDispatchParams {
    /// Exclusive upper bound of writable slots in `u0` (strictly `<= virtual_count`).
    pub dst_table_count: u32,
    /// Physical descriptor slot for `title_null` (`IndirectionTable::title_null`).
    pub null_phys_slot: u32,
    /// Exclusive upper bound of readable slots in `t1` (`0` if unbound).
    pub src_table_count: u32,
    /// Exclusive upper bound of writable slots in `u1` (`0` if unbound).
    pub dst_meta_count: u32,
    /// Optional global dispatch flags (reserved; `0` today).
    pub dispatch_flags: u32,
}

/// Encoded GPU patch dispatch ready to bind on a D3D12 command list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EncodedPatchDispatch {
    pub constants: PatchConstants,
    pub records_gpu_va: u64,
    pub groups_x: u32,
    pub record_count: usize,
    /// `true` if [`MirrorDirtyRing::drain_since`] overflowed during this batch;
    /// caller must trigger a full range resync or rebuild.
    pub overflow: bool,
}

/// Reusable CPU-side coalescing encoder bridging [`MirrorDirtyRing`] drains and
/// persistent [`RebarRing`] patch-record uploads.
pub(crate) struct PatchBatchEncoder {
    records: Vec<PatchRecord>,
    slot_index: HashMap<u32, usize>,
    meta_seen: HashSet<u32>,
    drained_slots: Vec<u32>,
    last_epoch: u64,
    overflow: bool,
}

impl Default for PatchBatchEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl PatchBatchEncoder {
    pub(crate) fn new() -> Self {
        Self {
            records: Vec::new(),
            slot_index: HashMap::new(),
            meta_seen: HashSet::new(),
            drained_slots: Vec::new(),
            last_epoch: 0,
            overflow: false,
        }
    }

    /// Starts a fresh submission batch, reusing backing allocations.
    #[inline]
    pub(crate) fn begin(&mut self) {
        self.records.clear();
        self.slot_index.clear();
        self.meta_seen.clear();
        self.drained_slots.clear();
        self.overflow = false;
    }

    #[inline(always)]
    pub(crate) fn last_epoch(&self) -> u64 {
        self.last_epoch
    }

    #[inline(always)]
    pub(crate) fn set_last_epoch(&mut self, epoch: u64) {
        self.last_epoch = epoch;
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline(always)]
    pub(crate) fn records(&self) -> &[PatchRecord] {
        &self.records
    }

    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline(always)]
    pub(crate) fn overflowed(&self) -> bool {
        self.overflow
    }

    /// Appends `record` with O(1) last-write-wins coalescing per `dst_slot`.
    #[inline]
    pub(crate) fn push(&mut self, record: PatchRecord) {
        if let Some(&idx) = self.slot_index.get(&record.dst_slot) {
            self.records[idx] = coalesce_record(self.records[idx], record);
        } else {
            let idx = self.records.len();
            self.slot_index.insert(record.dst_slot, idx);
            self.records.push(record);
        }
    }

    /// Drains `ring` since `self.last_epoch`, deduplicating repeated slot
    /// mutations (last-write-wins) before calling `resolve(slot)`.
    ///
    /// On [`DirtyDrain::Overflow`], sets `self.overflow = true` and advances
    /// `self.last_epoch` so the caller knows to schedule a full range resync.
    pub(crate) fn drain_ring(
        &mut self,
        ring: &MirrorDirtyRing,
        mut resolve: impl FnMut(u32, u64) -> Option<PatchRecord>,
    ) -> DirtyDrain {
        self.drained_slots.clear();
        let res = ring.drain_coalesced_since(self.last_epoch, &mut self.drained_slots);
        match res {
            DirtyDrain::Unchanged => DirtyDrain::Unchanged,
            DirtyDrain::Overflow { current_epoch } => {
                self.overflow = true;
                self.last_epoch = current_epoch;
                DirtyDrain::Overflow { current_epoch }
            }
            DirtyDrain::Exact { current_epoch, count } => {
                self.last_epoch = current_epoch;
                for i in 0..self.drained_slots.len() {
                    let slot = self.drained_slots[i];
                    if let Some(rec) = resolve(slot, current_epoch) {
                        self.push(rec);
                    }
                }
                DirtyDrain::Exact { current_epoch, count }
            }
        }
    }

    /// Returns `true` if any two records in this batch would write the same
    /// destination `dst_meta` slot (used to verify conflict-free UAV updates).
    /// Reuses `self.meta_seen` to avoid per-call `HashSet` allocations.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn has_meta_slot_conflict(&mut self) -> bool {
        self.meta_seen.clear();
        for rec in &self.records {
            let flags = rec.flags();
            if (flags & (PATCH_FLAG_WRITE_META | PATCH_FLAG_CLEAR_META)) == 0 {
                continue;
            }
            let meta_slot = if (flags & PATCH_FLAG_META_AT_PHYS) != 0 {
                if (flags & PATCH_FLAG_SET_NULL) != 0 && (flags & PATCH_FLAG_META_ONLY) == 0 {
                    continue;
                }
                rec.src_or_phys()
            } else {
                rec.dst_slot
            };
            if !self.meta_seen.insert(meta_slot) {
                return true;
            }
        }
        false
    }

    /// Returns `true` if any `PATCH_FLAG_COPY_FROM_SRC` record reads a slot
    /// that is also written as `dst_slot` in this same batch (unsafe when
    /// `t1` aliases `u0` in a single parallel compute dispatch).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn has_src_dst_overlap(&self) -> bool {
        self.records.iter().any(|rec| {
            rec.has_flag(PATCH_FLAG_COPY_FROM_SRC)
                && !rec.has_flag(PATCH_FLAG_META_ONLY)
                && self.slot_index.contains_key(&rec.src_or_phys())
        })
    }

    /// Uploads coalesced records into `ring` (16-byte aligned, zero `safecopy`)
    /// and returns the dispatch constants and GPU VA.
    ///
    /// Returns `Ok(None)` when the batch has zero records.
    /// Returns `Err(RebarAllocError::Full { .. })` when the ReBAR ring is full
    /// so the caller can reclaim completed fences or fall back cleanly.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn encode_into_ring(
        &self,
        ring: &RebarRing,
        params: &PatchDispatchParams,
    ) -> Result<Option<EncodedPatchDispatch>, RebarAllocError> {
        if self.records.is_empty() {
            return Ok(None);
        }
        let bytes_len = self.records.len() * size_of::<PatchRecord>();
        let needed = bytes_len as u64;
        let capacity = ring.capacity();
        if needed > capacity {
            return Err(RebarAllocError::Oversized {
                size: needed,
                capacity,
            });
        }
        let free = ring.free_bytes();
        if free < needed {
            return Err(RebarAllocError::Full {
                needed,
                available: free,
            });
        }
        // SAFETY: `PatchRecord` is `#[repr(C, align(16))]` of 4 initialized `u32` fields
        // with zero padding bytes.
        let raw = unsafe {
            std::slice::from_raw_parts(self.records.as_ptr().cast::<u8>(), bytes_len)
        };
        let slice = ring.alloc_and_write(raw, align_of::<PatchRecord>() as u64)?;
        Ok(Some(self.build_encoded_dispatch(slice.gpu_va, params, capacity)?))
    }

    fn build_encoded_dispatch(
        &self,
        records_gpu_va: u64,
        params: &PatchDispatchParams,
        capacity: u64,
    ) -> Result<EncodedPatchDispatch, RebarAllocError> {
        let bytes_len = (self.records.len() * size_of::<PatchRecord>()) as u64;
        let count_u32 = u32::try_from(self.records.len()).map_err(|_| RebarAllocError::Oversized {
            size: bytes_len,
            capacity,
        })?;
        let groups_x = count_u32.div_ceil(PATCH_GROUP_SIZE);
        let constants = PatchConstants {
            patch_count: count_u32,
            dst_table_count: params.dst_table_count,
            null_phys_slot: params.null_phys_slot,
            // `records_gpu_va` already points directly at record 0.
            src_byte_offset: 0,
            src_table_count: params.src_table_count,
            dst_meta_count: params.dst_meta_count,
            dispatch_flags: params.dispatch_flags,
            batch_epoch_lo: self.last_epoch as u32,
        };
        Ok(EncodedPatchDispatch {
            constants,
            records_gpu_va,
            groups_x,
            record_count: self.records.len(),
            overflow: self.overflow,
        })
    }
}

// ============================================================================
// Persistent ReBAR Constant/Table Staging Ring (`RebarRing`)
// ============================================================================

/// Error returned by [`RebarRing`] when an allocation must fall back to the
/// legacy staging path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RebarAllocError {
    /// Ring has insufficient contiguous space ahead of the oldest unretired fence.
    Full { needed: u64, available: u64 },
    /// Allocation size is zero or exceeds ring capacity.
    Oversized { size: u64, capacity: u64 },
    /// Alignment is zero, not a power of two, or exceeds ring capacity.
    InvalidAlign { align: u64, capacity: u64 },
}

/// Allocated slice inside a persistent-mapped [`RebarRing`].
/// `cpu_ptr` points into write-combined memory when backed by ReBAR: write
/// sequentially and never read back from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RebarSlice {
    pub offset: u64,
    pub size: u64,
    pub gpu_va: u64,
    pub cpu_ptr: *mut u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FenceSpan {
    fence_value: u64,
    end_offset: u64,
}

/// Sanitizes a raw D3D12 `ID3D12Fence::GetCompletedValue()` return value so the
/// `u64::MAX` device-removal/TDR sentinel is never treated as fence completion.
#[inline(always)]
pub(crate) const fn sanitize_fence_completed(completed: u64) -> u64 {
    if completed == u64::MAX { 0 } else { completed }
}

/// Pure fence-tracked ring allocator core (power-of-two capacity, exact wrap
/// alignment, monotonic head/tail and monotonic completed/committed fences).
/// Directly unit-testable without D3D12.
pub(crate) struct RebarRingCore {
    capacity: u64,
    mask: u64,
    head: u64,
    tail: u64,
    last_committed: u64,
    last_completed_fence: u64,
    last_committed_fence: u64,
    in_flight: VecDeque<FenceSpan>,
}

impl RebarRingCore {
    /// Creates a new ring core for a non-zero power-of-two `capacity <= 2^62`.
    pub(crate) fn new(capacity: u64) -> Option<Self> {
        if capacity == 0 || !capacity.is_power_of_two() || capacity > (1u64 << 62) {
            return None;
        }
        Some(Self {
            capacity,
            mask: capacity - 1,
            head: 0,
            tail: 0,
            last_committed: 0,
            last_completed_fence: 0,
            last_committed_fence: 0,
            in_flight: VecDeque::new(),
        })
    }

    #[inline(always)]
    pub(crate) fn capacity(&self) -> u64 {
        self.capacity
    }

    #[inline(always)]
    pub(crate) fn used_bytes(&self) -> u64 {
        self.head.saturating_sub(self.tail)
    }

    #[inline(always)]
    pub(crate) fn free_bytes(&self) -> u64 {
        self.capacity().saturating_sub(self.used_bytes())
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline(always)]
    pub(crate) fn pending_spans(&self) -> usize {
        self.in_flight.len()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline(always)]
    pub(crate) fn last_completed_fence(&self) -> u64 {
        self.last_completed_fence
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline(always)]
    pub(crate) fn last_committed_fence(&self) -> u64 {
        self.last_committed_fence
    }

    /// Reclaims every span whose `fence_value <= completed`.
    /// Ignores the `u64::MAX` TDR/device-removal sentinel and enforces monotonic
    /// completion so slots never overwrite in-flight GPU reads.
    /// Returns `(reclaimed_bytes, reclaimed_spans)`.
    pub(crate) fn reclaim_completed_spans(&mut self, completed: u64) -> (u64, u64) {
        if completed == u64::MAX {
            return (0, 0);
        }
        let effective = self.last_completed_fence.max(completed);
        self.last_completed_fence = effective;
        let old_tail = self.tail;
        let mut spans = 0u64;
        while let Some(&front) = self.in_flight.front() {
            if front.fence_value <= effective {
                self.tail = self.tail.max(front.end_offset);
                self.in_flight.pop_front();
                spans += 1;
            } else {
                break;
            }
        }
        let reclaimed = self.tail.saturating_sub(old_tail);
        if self.in_flight.is_empty() && self.tail == self.head {
            // Reset to byte 0 when completely idle to eliminate tail-wrap waste.
            self.head = 0;
            self.tail = 0;
            self.last_committed = 0;
        }
        (reclaimed, spans)
    }

    /// Reclaims every span whose `fence_value <= completed` (TDR-safe).
    #[inline]
    pub(crate) fn reclaim_completed(&mut self, completed: u64) -> u64 {
        self.reclaim_completed_spans(completed).0
    }

    /// Reclaims every span whose `fence_value <= completed_fence` (TDR-safe).
    #[cfg(test)]
    #[inline]
    pub(crate) fn reclaim(&mut self, completed_fence: u64) -> u64 {
        self.reclaim_completed(completed_fence)
    }

    /// Tags all uncommitted allocations made since the previous commit with a
    /// real monotonic queue `fence_value`. Clamps strictly above
    /// `last_completed_fence` and coalesces repeated commits under the same or
    /// earlier fence value so newly written slices are never reclaimed early.
    pub(crate) fn commit_fence(&mut self, fence_value: u64) {
        if self.head <= self.last_committed {
            return;
        }
        let min_fence = self
            .last_completed_fence
            .saturating_add(1)
            .max(self.last_committed_fence);
        let fence_value = fence_value.max(min_fence);
        if let Some(back) = self.in_flight.back_mut() {
            if fence_value <= back.fence_value {
                // Conservative: hold newer writes until at least `back.fence_value`.
                back.end_offset = self.head;
                self.last_committed = self.head;
                return;
            }
        }
        self.in_flight.push_back(FenceSpan {
            fence_value,
            end_offset: self.head,
        });
        self.last_committed_fence = fence_value;
        self.last_committed = self.head;
    }

    /// Exact wrap-aware headroom query without advancing `head`.
    #[inline]
    pub(crate) fn can_fit(&self, size: u64, align: u64) -> bool {
        self.compute_alloc(size, align).is_ok()
    }

    fn compute_alloc(&self, size: u64, align: u64) -> Result<(u64, u64), RebarAllocError> {
        let capacity = self.capacity();
        if size == 0 || size > capacity {
            return Err(RebarAllocError::Oversized { size, capacity });
        }
        if align == 0 || !align.is_power_of_two() || align > capacity {
            return Err(RebarAllocError::InvalidAlign { align, capacity });
        }
        let head_off = self.head & self.mask;
        let align_mask = align - 1;
        let aligned_off = (head_off + align_mask) & !align_mask;

        let (start_monotonic, phys_off) = if aligned_off
            .checked_add(size)
            .is_some_and(|end| end <= capacity)
        {
            let pad = aligned_off - head_off;
            (self.head.checked_add(pad), aligned_off)
        } else {
            let wrap_pad = capacity - head_off;
            (self.head.checked_add(wrap_pad), 0)
        };
        let Some(start_monotonic) = start_monotonic else {
            return Err(RebarAllocError::Full {
                needed: size,
                available: 0,
            });
        };
        let Some(end_monotonic) = start_monotonic.checked_add(size) else {
            return Err(RebarAllocError::Full {
                needed: size,
                available: 0,
            });
        };
        let used_after = end_monotonic.saturating_sub(self.tail);
        if used_after > capacity {
            return Err(RebarAllocError::Full {
                needed: end_monotonic.saturating_sub(self.head),
                available: self.free_bytes(),
            });
        }
        Ok((end_monotonic, phys_off))
    }

    /// Sub-allocates a contiguous `[offset .. offset + size)` slice aligned to
    /// `align` without splitting across the physical ring wrap boundary.
    pub(crate) fn alloc(&mut self, size: u64, align: u64) -> Result<u64, RebarAllocError> {
        let (end_monotonic, phys_off) = self.compute_alloc(size, align)?;
        self.head = end_monotonic;
        Ok(phys_off)
    }
}

/// Thread-safe persistent-mapped ReBAR ring for small guest constant/table
/// updates and descriptor patch batches (zero `safecopy` on ReBAR GPUs).
///
/// [`Self::new`] returns `None` on non-ReBAR GPUs (when
/// `Host::card_mapped_buffer` is unavailable) so callers fall back cleanly.
pub(crate) struct RebarRing {
    buffer: Option<ID3D12Resource>,
    gpu_base: u64,
    cpu_base: *mut u8,
    capacity: u64,
    core: Mutex<RebarRingCore>,
    #[cfg(test)]
    _mock_store: Option<Box<[u8]>>,
}

// SAFETY: `ID3D12Resource` is free-threaded; `cpu_base` spans `capacity` bytes
// of persistently mapped memory where `Mutex<RebarRingCore>` hands out strictly
// disjoint fence-guarded slices until `reclaim` confirms GPU completion.
unsafe impl Send for RebarRing {}
unsafe impl Sync for RebarRing {}

impl RebarRing {
    /// Creates a GPU-backed persistent ReBAR ring in `GPU_UPLOAD` / NVAPI CVV.
    /// Returns `None` on non-ReBAR GPUs or invalid capacity.
    #[allow(dead_code)]
    pub(crate) fn new(host: &crate::host::Host, capacity: u64) -> Option<Self> {
        let core = RebarRingCore::new(capacity)?;
        let (buffer, cpu_base) =
            host.card_mapped_buffer(crate::hostmem::Pool::Bind, capacity)?;
        // SAFETY: live resource created with `capacity` bytes.
        let gpu_base = unsafe { buffer.GetGPUVirtualAddress() };
        crate::host::name(&buffer, || {
            format!("V6-E3 RebarRing ({} KiB)", capacity >> 10)
        });
        Some(Self {
            buffer: Some(buffer),
            gpu_base,
            cpu_base,
            capacity,
            core: Mutex::new(core),
            #[cfg(test)]
            _mock_store: None,
        })
    }

    #[cfg(test)]
    pub(crate) fn new_mock(capacity: u64, gpu_base: u64) -> Option<Self> {
        let core = RebarRingCore::new(capacity)?;
        let mut store = vec![0u8; capacity as usize].into_boxed_slice();
        let cpu_base = store.as_mut_ptr();
        Some(Self {
            buffer: None,
            gpu_base,
            cpu_base,
            capacity,
            core: Mutex::new(core),
            _mock_store: Some(store),
        })
    }

    #[inline(always)]
    #[allow(dead_code)]
    pub(crate) fn buffer(&self) -> Option<&ID3D12Resource> {
        self.buffer.as_ref()
    }

    #[inline(always)]
    pub(crate) fn capacity(&self) -> u64 {
        self.capacity
    }

    #[inline]
    pub(crate) fn free_bytes(&self) -> u64 {
        self.core.lock().unwrap_or_else(|e| e.into_inner()).free_bytes()
    }

    /// Returns `true` iff `size` bytes aligned to `align` fit contiguously in
    /// the ring without wrapping across an unretired fence.
    #[inline]
    pub(crate) fn has_headroom(&self, size: u64, align: u64) -> bool {
        if size == 0 || size > self.capacity() {
            return false;
        }
        let core = self.core.lock().unwrap_or_else(|e| e.into_inner());
        core.free_bytes() >= size && core.can_fit(size, align)
    }

    /// Reclaims spans completed at `completed` (ignoring `u64::MAX` TDR sentinel
    /// and enforcing monotonic queue-fence completion).
    #[inline]
    pub(crate) fn reclaim_completed(&self, completed: u64) -> u64 {
        self.core
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reclaim_completed(completed)
    }

    /// Reclaims spans completed at `completed`, returning `(bytes, spans)`.
    #[inline]
    pub(crate) fn reclaim_completed_spans(&self, completed: u64) -> (u64, u64) {
        self.core
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reclaim_completed_spans(completed)
    }

    /// Reclaims spans completed at `completed_fence` (TDR-safe alias).
    #[cfg(test)]
    #[inline]
    pub(crate) fn reclaim(&self, completed_fence: u64) -> u64 {
        self.reclaim_completed(completed_fence)
    }

    /// Commits all uncommitted allocations to monotonic queue `fence_value`.
    #[inline]
    pub(crate) fn commit_fence(&self, fence_value: u64) {
        self.core
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .commit_fence(fence_value);
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(crate) fn last_completed_fence(&self) -> u64 {
        self.core
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .last_completed_fence()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(crate) fn last_committed_fence(&self) -> u64 {
        self.core
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .last_committed_fence()
    }

    /// Allocates an aligned slice inside the persistent ring.
    pub(crate) fn alloc(&self, size: u64, align: u64) -> Result<RebarSlice, RebarAllocError> {
        let offset = self
            .core
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .alloc(size, align)?;
        // SAFETY: `offset + size <= self.capacity` within the live mapped buffer.
        let cpu_ptr = unsafe { self.cpu_base.add(offset as usize) };
        Ok(RebarSlice {
            offset,
            size,
            gpu_va: self.gpu_base.wrapping_add(offset),
            cpu_ptr,
        })
    }

    /// Reclaims up to `completed_fence` (TDR-safe) before attempting `alloc`.
    #[allow(dead_code)]
    pub(crate) fn alloc_reclaiming(
        &self,
        size: u64,
        align: u64,
        completed_fence: u64,
    ) -> Result<RebarSlice, RebarAllocError> {
        let offset = {
            let mut core = self.core.lock().unwrap_or_else(|e| e.into_inner());
            core.reclaim_completed(completed_fence);
            core.alloc(size, align)?
        };
        // SAFETY: `offset + size <= self.capacity` within the live mapped buffer.
        let cpu_ptr = unsafe { self.cpu_base.add(offset as usize) };
        Ok(RebarSlice {
            offset,
            size,
            gpu_va: self.gpu_base.wrapping_add(offset),
            cpu_ptr,
        })
    }

    /// Allocates an aligned slice and sequentially copies `bytes` straight into
    /// persistent ReBAR memory (write-only; zero `safecopy` overhead).
    pub(crate) fn alloc_and_write(
        &self,
        bytes: &[u8],
        align: u64,
    ) -> Result<RebarSlice, RebarAllocError> {
        let slice = self.alloc(bytes.len() as u64, align)?;
        // SAFETY: `slice.cpu_ptr` is uniquely owned for `bytes.len()` bytes until
        // committed and reclaimed past its GPU fence.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), slice.cpu_ptr, bytes.len());
        }
        Ok(slice)
    }
}

// ============================================================================
// GPU Compute Descriptor Patcher Pipeline (`GpuDescriptorPatcher`)
// ============================================================================

/// Destination tables and resource states for one GPU descriptor-patch dispatch.
#[allow(dead_code)]
pub(crate) struct PatchDispatchTargets<'a> {
    /// Destination mirrored descriptor / indirection table (`u0`, UAV-capable).
    pub dst_table: &'a ID3D12Resource,
    pub dst_state_before: D3D12_RESOURCE_STATES,
    pub dst_state_after: D3D12_RESOURCE_STATES,
    /// Optional source descriptor / indirection table (`t1`).
    /// Must not alias slots written to `dst_table` during this dispatch.
    pub src_table: Option<&'a ID3D12Resource>,
    /// Optional destination metadata / `SLOT_META` buffer (`u1`, UAV-capable).
    pub dst_meta: Option<&'a ID3D12Resource>,
    pub meta_state_before: D3D12_RESOURCE_STATES,
    pub meta_state_after: D3D12_RESOURCE_STATES,
}

/// Lock-free telemetry counters for persistent `RebarRing` staging & fallback.
#[derive(Default)]
pub(crate) struct RebarRingStats {
    staged_allocs: AtomicU64,
    staged_bytes: AtomicU64,
    fallback_low_headroom: AtomicU64,
    fallback_unavailable: AtomicU64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RebarRingTelemetry {
    pub staged_allocs: u64,
    pub staged_bytes: u64,
    pub fallback_low_headroom: u64,
    pub fallback_unavailable: u64,
    pub ring_capacity: u64,
    pub ring_free_bytes: u64,
}

impl RebarRingStats {
    #[inline]
    fn record_staged(&self, bytes: u64) {
        self.staged_allocs.fetch_add(1, Ordering::Relaxed);
        self.staged_bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    #[inline]
    fn record_low_headroom(&self) {
        self.fallback_low_headroom.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn record_unavailable(&self) {
        self.fallback_unavailable.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn snapshot(&self, ring: Option<&RebarRing>) -> RebarRingTelemetry {
        let (ring_capacity, ring_free_bytes) = match ring {
            Some(r) => (r.capacity(), r.free_bytes()),
            None => (0, 0),
        };
        RebarRingTelemetry {
            staged_allocs: self.staged_allocs.load(Ordering::Relaxed),
            staged_bytes: self.staged_bytes.load(Ordering::Relaxed),
            fallback_low_headroom: self.fallback_low_headroom.load(Ordering::Relaxed),
            fallback_unavailable: self.fallback_unavailable.load(Ordering::Relaxed),
            ring_capacity,
            ring_free_bytes,
        }
    }
}

static REBAR_RING_STATS: RebarRingStats = RebarRingStats {
    staged_allocs: AtomicU64::new(0),
    staged_bytes: AtomicU64::new(0),
    fallback_low_headroom: AtomicU64::new(0),
    fallback_unavailable: AtomicU64::new(0),
};

/// Live 5-second telemetry counters for `V7-E3` GPU descriptor patching.
#[derive(Default)]
pub(crate) struct PatcherStats {
    dispatches: AtomicU64,
    slots: AtomicU64,
    rebar_ring_hits: AtomicU64,
    full_syncs: AtomicU64,
    cpu_writes_skipped: AtomicU64,
    last_log_ms: AtomicU64,
    last_log_frame: AtomicU64,
    last_dispatches: AtomicU64,
    last_slots: AtomicU64,
    last_rebar_hits: AtomicU64,
    last_full_syncs: AtomicU64,
    last_cpu_skipped: AtomicU64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PatcherTelemetry {
    pub dispatches: u64,
    pub slots: u64,
    pub rebar_ring_hits: u64,
    pub full_syncs: u64,
    pub cpu_writes_skipped: u64,
}

impl PatcherStats {
    #[inline]
    pub(crate) fn snapshot(&self) -> PatcherTelemetry {
        PatcherTelemetry {
            dispatches: self.dispatches.load(Ordering::Relaxed),
            slots: self.slots.load(Ordering::Relaxed),
            rebar_ring_hits: self.rebar_ring_hits.load(Ordering::Relaxed),
            full_syncs: self.full_syncs.load(Ordering::Relaxed),
            cpu_writes_skipped: self.cpu_writes_skipped.load(Ordering::Relaxed),
        }
    }

    fn maybe_log_5s(&self, now_ms: u64, cur_frame: u64, ring: Option<&RebarRing>) {
        let prev_ms = self.last_log_ms.load(Ordering::Relaxed);
        if prev_ms == 0 {
            if self
                .last_log_ms
                .compare_exchange(0, now_ms.max(1), Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                self.last_log_frame.store(cur_frame, Ordering::Relaxed);
            }
            return;
        }
        if now_ms.saturating_sub(prev_ms) < 5_000 {
            return;
        }
        if self
            .last_log_ms
            .compare_exchange(prev_ms, now_ms, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        let prev_frame = self.last_log_frame.swap(cur_frame, Ordering::Relaxed);
        let frames = cur_frame.saturating_sub(prev_frame).max(1) as f64;
        let snap = self.snapshot();
        let d_disp = snap.dispatches.saturating_sub(self.last_dispatches.swap(snap.dispatches, Ordering::Relaxed));
        let d_slots = snap.slots.saturating_sub(self.last_slots.swap(snap.slots, Ordering::Relaxed));
        let d_rebar = snap.rebar_ring_hits.saturating_sub(self.last_rebar_hits.swap(snap.rebar_ring_hits, Ordering::Relaxed));
        let d_full = snap.full_syncs.saturating_sub(self.last_full_syncs.swap(snap.full_syncs, Ordering::Relaxed));
        let d_skip = snap.cpu_writes_skipped.saturating_sub(self.last_cpu_skipped.swap(snap.cpu_writes_skipped, Ordering::Relaxed));
        let rs = REBAR_RING_STATS.snapshot(ring);
        tracing::info!(
            patcher_dispatches_per_f = d_disp as f64 / frames,
            patcher_slots_per_f = d_slots as f64 / frames,
            rebar_ring_hits_per_f = d_rebar as f64 / frames,
            full_syncs_per_f = d_full as f64 / frames,
            cpu_writes_skipped_per_f = d_skip as f64 / frames,
            rebar_fallback_low_headroom = rs.fallback_low_headroom,
            rebar_fallback_unavailable = rs.fallback_unavailable,
            ring_free_bytes = rs.ring_free_bytes,
            "V7-E3 gpu desc patcher 5s telemetry"
        );
    }
}

static PATCHER_STATS: PatcherStats = PatcherStats {
    dispatches: AtomicU64::new(0),
    slots: AtomicU64::new(0),
    rebar_ring_hits: AtomicU64::new(0),
    full_syncs: AtomicU64::new(0),
    cpu_writes_skipped: AtomicU64::new(0),
    last_log_ms: AtomicU64::new(0),
    last_log_frame: AtomicU64::new(0),
    last_dispatches: AtomicU64::new(0),
    last_slots: AtomicU64::new(0),
    last_rebar_hits: AtomicU64::new(0),
    last_full_syncs: AtomicU64::new(0),
    last_cpu_skipped: AtomicU64::new(0),
};

/// Records one skipped CPU `write_volatile` mirror store into `IndirectionTable`
/// or title-slot `SLOT_META`/`strides`.
#[inline(always)]
pub(crate) fn note_cpu_write_skipped() {
    PATCHER_STATS.cpu_writes_skipped.fetch_add(1, Ordering::Relaxed);
}

/// Stage 0 counters for `V7-E3` async `COMPUTE` descriptor patcher v2.
#[derive(Default)]
pub(crate) struct PatcherV2Stats {
    dispatches: AtomicU64,
    slots_patched: AtomicU64,
    waits_elided: AtomicU64,
    coalesced_skips: AtomicU64,
    frame_boundary_dispatches: AtomicU64,
    rebar_reclaims: AtomicU64,
    fallbacks: AtomicU64,
    last_log_ms: AtomicU64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PatcherV2Telemetry {
    pub patcher_v2_dispatches: u64,
    pub patcher_v2_slots_patched: u64,
    pub patcher_v2_waits_elided: u64,
    pub patcher_v2_coalesced_skips: u64,
    pub patcher_v2_frame_boundary_dispatches: u64,
    pub patcher_v2_rebar_reclaims: u64,
    pub patcher_v2_fallbacks: u64,
}

impl PatcherV2Stats {
    #[inline]
    pub(crate) fn snapshot(&self) -> PatcherV2Telemetry {
        PatcherV2Telemetry {
            patcher_v2_dispatches: self.dispatches.load(Ordering::Relaxed),
            patcher_v2_slots_patched: self.slots_patched.load(Ordering::Relaxed),
            patcher_v2_waits_elided: self.waits_elided.load(Ordering::Relaxed),
            patcher_v2_coalesced_skips: self.coalesced_skips.load(Ordering::Relaxed),
            patcher_v2_frame_boundary_dispatches: self
                .frame_boundary_dispatches
                .load(Ordering::Relaxed),
            patcher_v2_rebar_reclaims: self.rebar_reclaims.load(Ordering::Relaxed),
            patcher_v2_fallbacks: self.fallbacks.load(Ordering::Relaxed),
        }
    }

    fn maybe_log_5s(&self, now_ms: u64) {
        let prev_ms = self.last_log_ms.load(Ordering::Relaxed);
        if prev_ms == 0 {
            let _ = self.last_log_ms.compare_exchange(
                0,
                now_ms.max(1),
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
            return;
        }
        if now_ms.saturating_sub(prev_ms) < 5_000 {
            return;
        }
        if self
            .last_log_ms
            .compare_exchange(prev_ms, now_ms, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        let s = self.snapshot();
        tracing::info!(
            patcher_v2_dispatches = s.patcher_v2_dispatches,
            patcher_v2_slots_patched = s.patcher_v2_slots_patched,
            patcher_v2_waits_elided = s.patcher_v2_waits_elided,
            patcher_v2_coalesced_skips = s.patcher_v2_coalesced_skips,
            patcher_v2_frame_boundary_dispatches = s.patcher_v2_frame_boundary_dispatches,
            patcher_v2_rebar_reclaims = s.patcher_v2_rebar_reclaims,
            patcher_v2_fallbacks = s.patcher_v2_fallbacks,
            "V7-E3 async compute patcher_v2 5s telemetry"
        );
    }
}

static PATCHER_V2_STATS: PatcherV2Stats = PatcherV2Stats {
    dispatches: AtomicU64::new(0),
    slots_patched: AtomicU64::new(0),
    waits_elided: AtomicU64::new(0),
    coalesced_skips: AtomicU64::new(0),
    frame_boundary_dispatches: AtomicU64::new(0),
    rebar_reclaims: AtomicU64::new(0),
    fallbacks: AtomicU64::new(0),
    last_log_ms: AtomicU64::new(0),
};

/// Records one `patcher_v2` fallback (ReBAR UAV unavailable, ring/allocator
/// pressure, conflict escalation, or async queue init failure).
#[inline(always)]
pub(crate) fn note_v2_fallback() {
    PATCHER_V2_STATS.fallbacks.fetch_add(1, Ordering::Relaxed);
}

/// Snapshot of Stage 0 `patcher_v2` counters.
#[allow(dead_code)]
#[inline]
pub(crate) fn patcher_v2_telemetry() -> PatcherV2Telemetry {
    PATCHER_V2_STATS.snapshot()
}

/// Tracks the latest async `COMPUTE` patch epoch and fence value so consumer
/// queues elide redundant `Wait` calls whenever `dirty_ring.epoch()` has not
/// advanced or the GPU fence has already completed (with `u64::MAX` TDR safety).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AsyncWaitTracker {
    last_submitted_epoch: u64,
    last_submitted_fence: u64,
    last_waited_fence: u64,
}

impl AsyncWaitTracker {
    #[inline]
    pub(crate) fn record_submit(&mut self, epoch: u64, fence_value: u64) {
        self.last_submitted_epoch = self.last_submitted_epoch.max(epoch);
        self.last_submitted_fence = self.last_submitted_fence.max(fence_value);
    }

    /// Returns `Some(fence_value)` only when a consumer `Wait` is strictly
    /// required; returns `None` (wait elided) when no fence was submitted, the
    /// GPU already completed `last_submitted_fence`, or the consumer already
    /// waited at the same epoch. Sanitizes `u64::MAX` device loss to `0`.
    #[inline]
    pub(crate) fn required_wait(&mut self, current_epoch: u64, raw_completed: u64) -> Option<u64> {
        let target = self.last_submitted_fence;
        if target == 0 {
            return None;
        }
        let completed = sanitize_fence_completed(raw_completed);
        if completed >= target {
            self.last_waited_fence = self.last_waited_fence.max(target);
            return None;
        }
        if self.last_waited_fence >= target && current_epoch <= self.last_submitted_epoch {
            return None;
        }
        self.last_waited_fence = target;
        Some(target)
    }
    /// Checks whether a previously submitted async dispatch still requires a
    /// consumer `Wait`, without treating future unsubmitted epochs as needing a
    /// duplicate wait on an already-waited fence.
    #[inline]
    pub(crate) fn required_wait_for_submitted(&mut self, raw_completed: u64) -> Option<u64> {
        self.required_wait(self.last_submitted_epoch, raw_completed)
    }
}

const MAX_ASYNC_ALLOCATORS: usize = 16;

struct AsyncComputeState {
    next_fence: u64,
    deferred_submits: u32,
    free_allocs: Vec<ID3D12CommandAllocator>,
    in_flight_allocs: VecDeque<(u64, ID3D12CommandAllocator)>,
    cmd_list: Option<ID3D12GraphicsCommandList7>,
    in_flight_uploads: VecDeque<(u64, ID3D12Resource)>,
    wait_tracker: AsyncWaitTracker,
}

// SAFETY: D3D12 queue/fence/allocator/command-list objects are free-threaded;
// `state` serializes reset/record/execute/signal on the async patch queue.
unsafe impl Send for AsyncComputePatchQueue {}
unsafe impl Sync for AsyncComputePatchQueue {}

/// Self-contained `D3D12_COMMAND_LIST_TYPE_COMPUTE` submission queue, monotonic
/// `ID3D12Fence`, and dedicated `RebarRing` for `V7-E3` `patcher_v2`.
struct AsyncComputePatchQueue {
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    staging: Option<RebarRing>,
    state: Mutex<AsyncComputeState>,
    collect_scratch: Mutex<CollectedPatchWork>,
}

impl AsyncComputePatchQueue {
    fn new(
        host: &crate::host::Host,
        device: &ID3D12Device,
        compute_queue: Option<&ID3D12CommandQueue>,
    ) -> Option<Self> {
        let queue = match compute_queue {
            Some(q) => q.clone(),
            None => {
                // SAFETY: plain creation of a dedicated COMPUTE command queue.
                let desc = D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                    Priority: D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0,
                    Flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
                    NodeMask: 0,
                };
                match unsafe { device.CreateCommandQueue(&desc) } {
                    Ok(q) => q,
                    Err(err) => {
                        tracing::warn!(?err, "V7-E3 patcher_v2: failed to create async COMPUTE queue");
                        return None;
                    }
                }
            }
        };
        // SAFETY: live D3D12 device.
        let fence: ID3D12Fence = match unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) } {
            Ok(f) => f,
            Err(err) => {
                tracing::warn!(?err, "V7-E3 patcher_v2: failed to create async patch fence");
                return None;
            }
        };
        let staging = match RebarRing::new(host, DEFAULT_PATCH_RING_BYTES) {
            Some(ring) => Some(ring),
            None if super::rebar_desc_ring_enabled() => {
                note_v2_fallback();
                None
            }
            None => {
                note_v2_fallback();
                return None;
            }
        };
        Some(Self {
            queue,
            fence,
            staging,
            state: Mutex::new(AsyncComputeState {
                next_fence: 1,
                deferred_submits: 0,
                free_allocs: Vec::new(),
                in_flight_allocs: VecDeque::new(),
                cmd_list: None,
                in_flight_uploads: VecDeque::new(),
                wait_tracker: AsyncWaitTracker::default(),
            }),
            collect_scratch: Mutex::new(CollectedPatchWork::default()),
        })
    }

    fn completed_fence(&self) -> u64 {
        crate::host::fence_completed_value(&self.fence)
    }
}

/// Stages `bytes` into `ring` after verifying exact headroom; returns `None`
/// (updating `stats`) when ReBAR is unavailable or headroom `< needed`.
#[inline]
fn stage_bytes_into_ring_or_fallback(
    ring: Option<&RebarRing>,
    bytes: &[u8],
    align: u64,
    stats: &RebarRingStats,
) -> Option<RebarSlice> {
    let needed = bytes.len() as u64;
    let Some(ring) = ring else {
        stats.record_unavailable();
        return None;
    };
    if !ring.has_headroom(needed, align) {
        stats.record_low_headroom();
        tracing::debug!(
            needed,
            free = ring.free_bytes(),
            capacity = ring.capacity(),
            "V6-E3 RebarRing low headroom; falling back to upload heap"
        );
        return None;
    }
    match ring.alloc_and_write(bytes, align) {
        Ok(slice) => {
            stats.record_staged(needed);
            Some(slice)
        }
        Err(_) => {
            stats.record_low_headroom();
            None
        }
    }
}

/// Complete D3D12 compute pipeline + persistent ReBAR staging ring for patching
/// GPU-resident descriptor / indirection tables in one per-submit dispatch.
pub(crate) struct GpuDescriptorPatcher {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// `None` only when `LARP_REBAR_DESC_RING=1` runs on a non-ReBAR GPU,
    /// where small patch batches fall back cleanly to `host.upload_buffer`.
    staging: Option<RebarRing>,
    dummy_uav: ID3D12Resource,
    /// Fence-tracked transient upload buffers (overflow full-sync recovery &
    /// `LARP_REBAR_DESC_RING=1` low-headroom upload fallback).
    in_flight_uploads: Mutex<VecDeque<(u64, ID3D12Resource)>>,
}

impl GpuDescriptorPatcher {
    /// Initializes the patcher only when `LARP_GPU_DESC_PATCHER=1` and ReBAR
    /// (`GPU_UPLOAD` / NVAPI CVV) is available.
    #[allow(dead_code)]
    pub(crate) fn new_if_enabled(host: &crate::host::Host) -> Option<Self> {
        if !super::gpu_desc_patcher_enabled() {
            return None;
        }
        Self::new(host)
    }

    /// Compiles `patcher.hlsl` (`cs_5_1` runtime fallback) and creates the
    /// persistent ReBAR staging ring. When `LARP_REBAR_DESC_RING=0`, returns
    /// `None` on non-ReBAR GPUs; when `=1`, falls back cleanly to upload heap.
    pub(crate) fn new(host: &crate::host::Host) -> Option<Self> {
        let staging = match RebarRing::new(host, DEFAULT_PATCH_RING_BYTES) {
            Some(ring) => Some(ring),
            None if super::rebar_desc_ring_enabled() => {
                REBAR_RING_STATS.record_unavailable();
                tracing::info!(
                    "V6-E3 desc patcher: ReBAR unavailable with LARP_REBAR_DESC_RING=1; using upload-heap fallback"
                );
                None
            }
            None => return None,
        };
        let dummy_uav = host.uav_buffer(crate::hostmem::Pool::Bind, 256)?;
        crate::host::name(&dummy_uav, || "V6-E3 patcher dummy UAV".to_owned());
        let bytecode = match crate::host::compile(
            PATCHER_HLSL,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        ) {
            Ok(bytes) => bytes,
            Err(err) => {
                tracing::warn!(?err, "V6-E3 desc patcher: failed to compile patcher.hlsl");
                return None;
            }
        };
        match Self::from_bytecode(&host.device, &bytecode, staging, dummy_uav) {
            Ok(patcher) => Some(patcher),
            Err(err) => {
                tracing::warn!(?err, "V6-E3 desc patcher: pipeline creation failed");
                None
            }
        }
    }

    /// Creates a patcher from precompiled SM 6.x DXIL (or FXC DXBC) bytecode.
    pub(crate) fn from_bytecode(
        device: &ID3D12Device,
        bytecode: &[u8],
        staging: Option<RebarRing>,
        dummy_uav: ID3D12Resource,
    ) -> windows::core::Result<Self> {
        let root = crate::host::root_signature_from_params(
            device,
            &[
                crate::host::root_param_constants(0, 8),
                crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
                crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
                crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
                crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
            ],
        )?;
        // SAFETY: `root` and `bytecode` remain alive through `CreateComputePipelineState`.
        let pso = unsafe {
            device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytecode.as_ptr().cast(),
                    BytecodeLength: bytecode.len(),
                },
                ..Default::default()
            })?
        };
        Ok(Self {
            root,
            pso,
            staging,
            dummy_uav,
            in_flight_uploads: Mutex::new(VecDeque::new()),
        })
    }

    /// Reclaims transient upload buffers whose monotonic queue fence has landed
    /// (never reclaims on `u64::MAX` TDR/device-removal sentinel).
    fn reclaim_uploads(&self, completed_fence: u64) {
        if completed_fence == u64::MAX {
            return;
        }
        let mut q = self
            .in_flight_uploads
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        while let Some((fence, _)) = q.front() {
            if *fence <= completed_fence {
                let _ = q.pop_front();
            } else {
                break;
            }
        }
    }

    /// Retains a transient upload buffer until `fence_value` lands on the GPU.
    fn retain_upload(&self, fence_value: u64, buf: ID3D12Resource) {
        self.in_flight_uploads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back((fence_value, buf));
    }

    #[inline(always)]
    pub(crate) fn staging(&self) -> Option<&RebarRing> {
        self.staging.as_ref()
    }

    /// Encodes `batch` into an explicit staging ring (shared by `v1` and `v2`).
    #[inline]
    fn encode_into(
        staging: Option<&RebarRing>,
        batch: &PatchBatchEncoder,
        params: &PatchDispatchParams,
    ) -> Result<Option<EncodedPatchDispatch>, RebarAllocError> {
        if batch.records.is_empty() {
            return Ok(None);
        }
        let bytes_len = batch.records.len() * size_of::<PatchRecord>();
        let needed = bytes_len as u64;
        // SAFETY: `PatchRecord` is `#[repr(C, align(16))]` of 4 initialized `u32` fields
        // with zero padding bytes.
        let raw = unsafe {
            std::slice::from_raw_parts(batch.records.as_ptr().cast::<u8>(), bytes_len)
        };
        let Some(slice) = stage_bytes_into_ring_or_fallback(
            staging,
            raw,
            align_of::<PatchRecord>() as u64,
            &REBAR_RING_STATS,
        ) else {
            return match staging {
                Some(ring) if needed > ring.capacity() => Err(RebarAllocError::Oversized {
                    size: needed,
                    capacity: ring.capacity(),
                }),
                Some(ring) => Err(RebarAllocError::Full {
                    needed,
                    available: ring.free_bytes(),
                }),
                None => Err(RebarAllocError::Full {
                    needed,
                    available: 0,
                }),
            };
        };
        let capacity = staging.map_or(needed, RebarRing::capacity);
        Ok(Some(batch.build_encoded_dispatch(
            slice.gpu_va,
            params,
            capacity,
        )?))
    }

    /// Encodes a batch of raw 32 B ReBAR descriptor decode requests matching
    /// `patcher.hlsl` (`PATCH_DISPATCH_RAW32_REBAR` / `PATCH_FLAG_DECODE_RAW32`).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn encode_raw32_bypass_into_ring(
        ring: &RebarRing,
        raw_descs: &[super::super::indirection::RawDesc32],
        requests: &[(u32, u32, Option<u32>)],
        dst_table_count: u32,
        null_phys_slot: u32,
        dst_meta_count: u32,
        epoch: u64,
    ) -> Result<Option<(EncodedPatchDispatch, u64)>, RebarAllocError> {
        if requests.is_empty() {
            return Ok(None);
        }
        let raw_bytes_len = raw_descs.len() * size_of::<super::super::indirection::RawDesc32>();
        let raw_slice = if raw_bytes_len > 0 {
            // SAFETY: `RawDesc32` is `#[repr(C, align(16))]` of 8 initialized `u32`s with no padding.
            let raw_bytes = unsafe {
                std::slice::from_raw_parts(raw_descs.as_ptr().cast::<u8>(), raw_bytes_len)
            };
            ring.alloc_and_write(raw_bytes, align_of::<super::super::indirection::RawDesc32>() as u64)?
        } else {
            return Ok(None);
        };
        let mut enc = PatchBatchEncoder::new();
        enc.begin();
        enc.set_last_epoch(epoch);
        for &(dst_slot, raw_idx, override_meta) in requests {
            let rec = match override_meta {
                Some(m) => PatchRecord::new_decode_raw32_with_meta(dst_slot, raw_idx, m, epoch as u32),
                None => PatchRecord::new_decode_raw32(dst_slot, raw_idx, epoch as u32),
            };
            enc.push(rec);
        }
        let params = PatchDispatchParams {
            dst_table_count,
            null_phys_slot,
            src_table_count: raw_descs.len() as u32,
            dst_meta_count,
            dispatch_flags: PATCH_DISPATCH_RAW32_REBAR,
        };
        let Some(encoded) = enc.encode_into_ring(ring, &params)? else {
            return Ok(None);
        };
        Ok(Some((encoded, raw_slice.gpu_va)))
    }

    /// Upload-heap fallback for small patch batches when `LARP_REBAR_DESC_RING=1`
    /// and persistent ReBAR staging is unavailable or low on headroom.
    fn encode_upload_fallback(
        &self,
        host: &crate::host::Host,
        batch: &PatchBatchEncoder,
        params: &PatchDispatchParams,
    ) -> Option<(EncodedPatchDispatch, ID3D12Resource)> {
        if batch.records.is_empty() {
            return None;
        }
        let bytes_len = batch.records.len() * size_of::<PatchRecord>();
        let (buf, raw_ptr) = host.upload_buffer(crate::hostmem::Pool::Bind, bytes_len as u64)?;
        // SAFETY: `PatchRecord` is `#[repr(C, align(16))]` with no padding bytes;
        // `raw_ptr` spans `bytes_len` bytes of freshly allocated upload memory.
        let gpu_va = unsafe {
            std::ptr::copy_nonoverlapping(
                batch.records.as_ptr().cast::<u8>(),
                raw_ptr,
                bytes_len,
            );
            buf.GetGPUVirtualAddress()
        };
        let encoded = batch
            .build_encoded_dispatch(gpu_va, params, bytes_len as u64)
            .ok()?;
        Some((encoded, buf))
    }

    /// Records the single per-submit compute dispatch patching `u0` (and
    /// optional `u1`) with balanced pre/post resource barriers.
    #[allow(dead_code)]
    pub(crate) fn record_dispatch(
        &self,
        cmd: &ID3D12GraphicsCommandList,
        encoded: &EncodedPatchDispatch,
        targets: &PatchDispatchTargets<'_>,
    ) {
        if encoded.groups_x == 0 || encoded.constants.patch_count == 0 {
            return;
        }
        // Pre-dispatch transitions into `UNORDERED_ACCESS`.
        if targets.dst_state_before != D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
            emit_transition(
                cmd,
                targets.dst_table,
                targets.dst_state_before,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
        }
        if let Some(meta) = targets.dst_meta
            && targets.meta_state_before != D3D12_RESOURCE_STATE_UNORDERED_ACCESS
        {
            emit_transition(
                cmd,
                meta,
                targets.meta_state_before,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
        }

        // SAFETY: live resources and root signature match `patcher.hlsl`.
        unsafe {
            let dst_va = targets.dst_table.GetGPUVirtualAddress();
            let src_va = match targets.src_table {
                Some(src) => src.GetGPUVirtualAddress(),
                // Root descriptors must never be null; `src_table_count == 0`
                // prevents reads from `t1` when unbound.
                None => encoded.records_gpu_va,
            };
            let meta_va = match targets.dst_meta {
                Some(meta) => meta.GetGPUVirtualAddress(),
                // Bound to a real zeroed UAV buffer; `dst_meta_count == 0`
                // suppresses all writes when unbound.
                None => self.dummy_uav.GetGPUVirtualAddress(),
            };
            let dwords = encoded.constants.as_dwords();
            cmd.SetComputeRootSignature(&self.root);
            cmd.SetPipelineState(&self.pso);
            cmd.SetComputeRoot32BitConstants(0, dwords.len() as u32, dwords.as_ptr().cast(), 0);
            cmd.SetComputeRootShaderResourceView(1, encoded.records_gpu_va);
            cmd.SetComputeRootShaderResourceView(2, src_va);
            cmd.SetComputeRootUnorderedAccessView(3, dst_va);
            cmd.SetComputeRootUnorderedAccessView(4, meta_va);
            cmd.Dispatch(encoded.groups_x, 1, 1);
        }

        // Post-dispatch barriers so subsequent draws/compute observe patched slots.
        if targets.dst_state_after != D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
            emit_transition(
                cmd,
                targets.dst_table,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                targets.dst_state_after,
            );
        } else {
            emit_uav_barrier(cmd, targets.dst_table);
        }
        if let Some(meta) = targets.dst_meta {
            if targets.meta_state_after != D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
                emit_transition(
                    cmd,
                    meta,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    targets.meta_state_after,
                );
            } else {
                emit_uav_barrier(cmd, meta);
            }
        }
    }

    /// Records one per-submit compute dispatch on `ID3D12GraphicsCommandList7`
    /// using D3D12 Enhanced Barriers (`SYNC_COPY | SYNC_ALL_SHADING` <->
    /// `SYNC_COMPUTE_SHADING` / `ACCESS_UNORDERED_ACCESS`).
    pub(crate) fn record_dispatch7(
        &self,
        cmd: &ID3D12GraphicsCommandList7,
        encoded: &EncodedPatchDispatch,
        dst_table: &ID3D12Resource,
        src_table: Option<&ID3D12Resource>,
        dst_meta: Option<&ID3D12Resource>,
    ) {
        self.record_dispatch7_with_barriers(
            cmd,
            encoded,
            dst_table,
            src_table,
            dst_meta,
            patch_pre_barrier_flags(),
            patch_post_barrier_flags(),
        );
    }

    /// Records one async compute dispatch on a `D3D12_COMMAND_LIST_TYPE_COMPUTE`
    /// `ID3D12GraphicsCommandList7` using `COMPUTE`-legal Enhanced Barriers
    /// (omits `SYNC_ALL_SHADING`).
    pub(crate) fn record_dispatch7_compute(
        &self,
        cmd: &ID3D12GraphicsCommandList7,
        encoded: &EncodedPatchDispatch,
        dst_table: &ID3D12Resource,
        src_table: Option<&ID3D12Resource>,
        dst_meta: Option<&ID3D12Resource>,
    ) {
        self.record_dispatch7_with_barriers(
            cmd,
            encoded,
            dst_table,
            src_table,
            dst_meta,
            patch_pre_barrier_flags_compute(),
            patch_post_barrier_flags_compute(),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn record_dispatch7_with_barriers(
        &self,
        cmd: &ID3D12GraphicsCommandList7,
        encoded: &EncodedPatchDispatch,
        dst_table: &ID3D12Resource,
        src_table: Option<&ID3D12Resource>,
        dst_meta: Option<&ID3D12Resource>,
        pre: (
            D3D12_BARRIER_SYNC,
            D3D12_BARRIER_ACCESS,
            D3D12_BARRIER_SYNC,
            D3D12_BARRIER_ACCESS,
        ),
        post: (
            D3D12_BARRIER_SYNC,
            D3D12_BARRIER_ACCESS,
            D3D12_BARRIER_SYNC,
            D3D12_BARRIER_ACCESS,
        ),
    ) {
        if encoded.groups_x == 0 || encoded.constants.patch_count == 0 {
            return;
        }
        emit_buffer_barriers7(cmd, dst_table, dst_meta, pre.0, pre.2, pre.1, pre.3);

        // SAFETY: live resources and root signature match `patcher.hlsl`.
        // `patch_records` (`t0`) lives in persistent `GPU_UPLOAD` memory written
        // by CPU before `ExecuteCommandLists` (implicit CPU->GPU visibility).
        unsafe {
            let dst_va = dst_table.GetGPUVirtualAddress();
            let src_va = match src_table {
                Some(src) => src.GetGPUVirtualAddress(),
                None => encoded.records_gpu_va,
            };
            let meta_va = match dst_meta {
                Some(meta) => meta.GetGPUVirtualAddress(),
                None => self.dummy_uav.GetGPUVirtualAddress(),
            };
            let dwords = encoded.constants.as_dwords();
            cmd.SetComputeRootSignature(&self.root);
            cmd.SetPipelineState(&self.pso);
            cmd.SetComputeRoot32BitConstants(0, dwords.len() as u32, dwords.as_ptr().cast(), 0);
            cmd.SetComputeRootShaderResourceView(1, encoded.records_gpu_va);
            cmd.SetComputeRootShaderResourceView(2, src_va);
            cmd.SetComputeRootUnorderedAccessView(3, dst_va);
            cmd.SetComputeRootUnorderedAccessView(4, meta_va);
            cmd.Dispatch(encoded.groups_x, 1, 1);
        }

        emit_buffer_barriers7(cmd, dst_table, dst_meta, post.0, post.2, post.1, post.3);
    }
}

#[inline(always)]
const fn patch_pre_barrier_flags() -> (
    D3D12_BARRIER_SYNC,
    D3D12_BARRIER_ACCESS,
    D3D12_BARRIER_SYNC,
    D3D12_BARRIER_ACCESS,
) {
    (
        D3D12_BARRIER_SYNC(D3D12_BARRIER_SYNC_COPY.0 | D3D12_BARRIER_SYNC_ALL_SHADING.0),
        D3D12_BARRIER_ACCESS(
            D3D12_BARRIER_ACCESS_COPY_DEST.0
                | D3D12_BARRIER_ACCESS_COPY_SOURCE.0
                | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
                | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
        ),
        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
    )
}

#[inline(always)]
const fn patch_post_barrier_flags() -> (
    D3D12_BARRIER_SYNC,
    D3D12_BARRIER_ACCESS,
    D3D12_BARRIER_SYNC,
    D3D12_BARRIER_ACCESS,
) {
    (
        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        D3D12_BARRIER_SYNC(D3D12_BARRIER_SYNC_ALL_SHADING.0 | D3D12_BARRIER_SYNC_COPY.0),
        D3D12_BARRIER_ACCESS(
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 | D3D12_BARRIER_ACCESS_COPY_SOURCE.0,
        ),
    )
}

/// `D3D12_COMMAND_LIST_TYPE_COMPUTE`-legal pre-dispatch Enhanced Barrier flags
/// (strictly omits `SYNC_ALL_SHADING`).
#[inline(always)]
const fn patch_pre_barrier_flags_compute() -> (
    D3D12_BARRIER_SYNC,
    D3D12_BARRIER_ACCESS,
    D3D12_BARRIER_SYNC,
    D3D12_BARRIER_ACCESS,
) {
    (
        D3D12_BARRIER_SYNC(D3D12_BARRIER_SYNC_COPY.0 | D3D12_BARRIER_SYNC_COMPUTE_SHADING.0),
        D3D12_BARRIER_ACCESS(
            D3D12_BARRIER_ACCESS_COPY_DEST.0
                | D3D12_BARRIER_ACCESS_COPY_SOURCE.0
                | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
                | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0,
        ),
        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
    )
}

/// `D3D12_COMMAND_LIST_TYPE_COMPUTE`-legal post-dispatch Enhanced Barrier flags
/// (strictly omits `SYNC_ALL_SHADING`).
#[inline(always)]
const fn patch_post_barrier_flags_compute() -> (
    D3D12_BARRIER_SYNC,
    D3D12_BARRIER_ACCESS,
    D3D12_BARRIER_SYNC,
    D3D12_BARRIER_ACCESS,
) {
    (
        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        D3D12_BARRIER_SYNC(D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 | D3D12_BARRIER_SYNC_COPY.0),
        D3D12_BARRIER_ACCESS(
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 | D3D12_BARRIER_ACCESS_COPY_SOURCE.0,
        ),
    )
}

fn make_buffer_barrier(
    res: &ID3D12Resource,
    sync_before: D3D12_BARRIER_SYNC,
    sync_after: D3D12_BARRIER_SYNC,
    access_before: D3D12_BARRIER_ACCESS,
    access_after: D3D12_BARRIER_ACCESS,
) -> D3D12_BUFFER_BARRIER {
    D3D12_BUFFER_BARRIER {
        SyncBefore: sync_before,
        SyncAfter: sync_after,
        AccessBefore: access_before,
        AccessAfter: access_after,
        pResource: ManuallyDrop::new(Some(res.clone())),
        Offset: 0,
        Size: u64::MAX,
    }
}

fn emit_buffer_barriers7(
    cmd: &ID3D12GraphicsCommandList7,
    dst_table: &ID3D12Resource,
    dst_meta: Option<&ID3D12Resource>,
    sync_before: D3D12_BARRIER_SYNC,
    sync_after: D3D12_BARRIER_SYNC,
    access_before: D3D12_BARRIER_ACCESS,
    access_after: D3D12_BARRIER_ACCESS,
) {
    let mut barriers = [
        make_buffer_barrier(dst_table, sync_before, sync_after, access_before, access_after),
        D3D12_BUFFER_BARRIER::default(),
    ];
    let count = if let Some(meta) = dst_meta {
        barriers[1] = make_buffer_barrier(meta, sync_before, sync_after, access_before, access_after);
        2u32
    } else {
        1u32
    };
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_BUFFER,
        NumBarriers: count,
        Anonymous: D3D12_BARRIER_GROUP_0 {
            pBufferBarriers: barriers.as_ptr(),
        },
    };
    // SAFETY: each populated barrier owns one cloned COM reference dropped right after.
    unsafe {
        cmd.Barrier(&[group]);
        for b in &mut barriers[..count as usize] {
            ManuallyDrop::drop(&mut b.pResource);
        }
    }
}

#[cfg_attr(not(test), allow(dead_code))]
#[inline]
fn resolve_indirection_record(
    slot: u32,
    virtual_count: u32,
    mapped_phys: Option<u32>,
    epoch: u64,
) -> Option<PatchRecord> {
    resolve_indirection_record_with_meta(slot, virtual_count, mapped_phys, None, 0, epoch)
}

/// Resolves a dirty virtual indirection slot into a coalesced `PatchRecord`,
/// optionally attaching the packed `SLOT_META` (`strides`) dword written to
/// `dst_meta[phys]` in the same compute thread when `mapped_phys` is live.
#[inline]
fn resolve_indirection_record_with_meta(
    slot: u32,
    virtual_count: u32,
    mapped_phys: Option<u32>,
    meta_val: Option<u32>,
    dst_meta_count: u32,
    epoch: u64,
) -> Option<PatchRecord> {
    if slot >= virtual_count {
        return None;
    }
    match mapped_phys {
        Some(phys) if phys <= SRC_INDEX_MASK => {
            let rec = PatchRecord::new_direct(slot, phys, epoch as u32);
            match meta_val {
                Some(meta) if phys < dst_meta_count => Some(rec.with_meta_at_phys(meta)),
                _ => Some(rec),
            }
        }
        _ => Some(PatchRecord::new_null(slot, epoch as u32)),
    }
}

static PATCHER_HEALTHY: AtomicBool = AtomicBool::new(false);

/// Returns `true` when `LARP_GPU_DESC_PATCHER` is enabled, the GPU patcher
/// pipeline initialized cleanly, and the D3D12 device has not been lost.
#[inline(always)]
pub(crate) fn patcher_active_and_healthy() -> bool {
    super::gpu_desc_patcher_enabled()
        && PATCHER_HEALTHY.load(Ordering::Acquire)
        && !crate::host::lost()
}

/// Ensures the global GPU descriptor patcher is initialized on `host` and
/// returns whether it is active and healthy.
pub(crate) fn ensure_patcher_healthy(host: &crate::host::Host) -> bool {
    if !super::gpu_desc_patcher_enabled() || crate::host::lost() {
        PATCHER_HEALTHY.store(false, Ordering::Release);
        return false;
    }
    let _ = global_patcher(host);
    patcher_active_and_healthy()
}

fn global_patcher(host: &crate::host::Host) -> Option<&'static GpuDescriptorPatcher> {
    static PATCHER: OnceLock<Option<(usize, GpuDescriptorPatcher)>> = OnceLock::new();
    let dev_raw = host.device.as_raw() as usize;
    let stored = PATCHER
        .get_or_init(|| GpuDescriptorPatcher::new(host).map(|p| (dev_raw, p)))
        .as_ref();
    let healthy = stored.is_some_and(|(stored_dev, _)| *stored_dev == dev_raw)
        && !crate::host::lost();
    PATCHER_HEALTHY.store(healthy, Ordering::Release);
    let (stored_dev, patcher) = stored?;
    (*stored_dev == dev_raw).then_some(patcher)
}

/// Pending `CopyBufferRegion` full-sync recovery job for one heap whose
/// `MirrorDirtyRing` overflowed (or whose encoder requested a full resync).
struct FullSyncJob {
    dst_ind: ID3D12Resource,
    ind_bytes: u64,
    dst_meta: Option<(ID3D12Resource, u64, u64)>, // (buf, src_offset, bytes)
    src_upload: ID3D12Resource,
}

fn record_copy_sync7(cmd: &ID3D12GraphicsCommandList7, job: &FullSyncJob) {
    record_copy_sync7_with_barriers(
        cmd,
        job,
        D3D12_BARRIER_SYNC(D3D12_BARRIER_SYNC_ALL_SHADING.0 | D3D12_BARRIER_SYNC_COMPUTE_SHADING.0),
        D3D12_BARRIER_SYNC(D3D12_BARRIER_SYNC_ALL_SHADING.0 | D3D12_BARRIER_SYNC_COPY.0),
    );
}

fn record_copy_sync7_compute(cmd: &ID3D12GraphicsCommandList7, job: &FullSyncJob) {
    record_copy_sync7_with_barriers(
        cmd,
        job,
        D3D12_BARRIER_SYNC(D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 | D3D12_BARRIER_SYNC_COPY.0),
        D3D12_BARRIER_SYNC(D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 | D3D12_BARRIER_SYNC_COPY.0),
    );
}

fn record_copy_sync7_with_barriers(
    cmd: &ID3D12GraphicsCommandList7,
    job: &FullSyncJob,
    pre_sync_before: D3D12_BARRIER_SYNC,
    post_sync_after: D3D12_BARRIER_SYNC,
) {
    let pre_access_before = D3D12_BARRIER_ACCESS(
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
            | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
            | D3D12_BARRIER_ACCESS_COPY_SOURCE.0,
    );
    let meta_ref = job.dst_meta.as_ref().map(|(b, _, _)| b);
    emit_buffer_barriers7(
        cmd,
        &job.dst_ind,
        meta_ref,
        pre_sync_before,
        D3D12_BARRIER_SYNC_COPY,
        pre_access_before,
        D3D12_BARRIER_ACCESS_COPY_DEST,
    );
    // SAFETY: `src_upload` stays retained in `in_flight_uploads` until GPU completion;
    // offsets and byte lengths are strictly within both source and destination buffers.
    unsafe {
        if job.ind_bytes > 0 {
            cmd.CopyBufferRegion(&job.dst_ind, 0, &job.src_upload, 0, job.ind_bytes);
        }
        if let Some((meta_buf, src_off, meta_bytes)) = job.dst_meta.as_ref()
            && *meta_bytes > 0
        {
            cmd.CopyBufferRegion(meta_buf, 0, &job.src_upload, *src_off, *meta_bytes);
        }
    }
    let post_access_after = D3D12_BARRIER_ACCESS(
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 | D3D12_BARRIER_ACCESS_COPY_SOURCE.0,
    );
    emit_buffer_barriers7(
        cmd,
        &job.dst_ind,
        meta_ref,
        D3D12_BARRIER_SYNC_COPY,
        post_sync_after,
        D3D12_BARRIER_ACCESS_COPY_DEST,
        post_access_after,
    );
}

fn build_full_sync_job(
    host: &crate::host::Host,
    heap: &super::super::host::HostHeap,
    ind: &super::super::indirection::IndirectionTable,
    dst_ind: &ID3D12Resource,
    include_sentinel: bool,
    sync_meta: bool,
) -> Option<FullSyncJob> {
    let ind_slots = if include_sentinel {
        ind.virtual_count() + 1
    } else {
        ind.active_sync_count()
    };
    let ind_bytes = u64::from(ind_slots) * 4;
    let meta_info = if sync_meta {
        heap.strides_buffer().map(|b| {
            let count = heap.phys_cap().min(heap.strides_meta_count());
            (b, count, u64::from(count) * 4)
        })
    } else {
        None
    };
    let meta_src_off = (ind_bytes + 255) & !255;
    let total_bytes = match meta_info.as_ref() {
        Some((_, _, mb)) if *mb > 0 => meta_src_off + mb,
        _ => ind_bytes,
    };
    if total_bytes == 0 {
        return None;
    }
    let (src_upload, raw_ptr) = host.upload_buffer(crate::hostmem::Pool::Bind, total_bytes)?;
    if ind_slots > 0 {
        // SAFETY: `raw_ptr` spans at least `ind_slots` `u32` entries inside freshly allocated upload memory.
        let dst = unsafe { std::slice::from_raw_parts_mut(raw_ptr.cast::<u32>(), ind_slots as usize) };
        ind.fill_full_sync_slice(dst, ind_slots.min(ind.virtual_count()));
    }
    let dst_meta = if let Some((meta_buf, meta_count, meta_bytes)) = meta_info
        && meta_bytes > 0
    {
        // SAFETY: `raw_ptr + meta_src_off` spans `meta_count` `u32` entries inside `src_upload`.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(
                raw_ptr.add(meta_src_off as usize).cast::<u32>(),
                meta_count as usize,
            )
        };
        heap.fill_strides_sync_slice(dst, meta_count);
        Some((meta_buf.clone(), meta_src_off, meta_bytes))
    } else {
        None
    };
    Some(FullSyncJob {
        dst_ind: dst_ind.clone(),
        ind_bytes,
        dst_meta,
        src_upload,
    })
}

fn recover_full_sync(
    host: &crate::host::Host,
    heap: &super::super::host::HostHeap,
    ind: &super::super::indirection::IndirectionTable,
    dst_ind: &ID3D12Resource,
    include_sentinel: bool,
    sync_meta: bool,
    full_syncs: &mut Vec<FullSyncJob>,
) {
    if let Some(job) = build_full_sync_job(host, heap, ind, dst_ind, include_sentinel, sync_meta) {
        full_syncs.push(job);
    } else {
        let synced_ind = ind.full_sync_to_mapped();
        let synced_meta = if sync_meta {
            heap.full_sync_strides_to_mapped()
        } else {
            0
        };
        tracing::warn!(
            synced_ind,
            synced_meta,
            "V6-E3 desc patcher: upload_buffer unavailable for overflow full-sync; synced mapped buffers directly"
        );
    }
}

/// Single-writer guard (`V6-E3`): only dispatch GPU `patcher.hlsl` (or GPU
/// full-sync recovery copies) for a heap when the CPU `write_volatile` mirror
/// is skipped on at least one UAV-backed table. When both `skip_cpu` and
/// `sync_meta` are `false`, CPU `write_volatile` is the sole writer and a
/// delayed GPU patch/null-overwrite would race and smash freshly published slots.
#[inline(always)]
pub(super) fn should_gpu_patch_heap(skip_cpu: bool, sync_meta: bool) -> bool {
    skip_cpu || sync_meta
}

fn global_async_queue(
    host: &crate::host::Host,
    device: &ID3D12Device,
    compute_queue: Option<&ID3D12CommandQueue>,
) -> Option<&'static AsyncComputePatchQueue> {
    static ASYNC_Q: OnceLock<Option<(usize, AsyncComputePatchQueue)>> = OnceLock::new();
    let dev_raw = device.as_raw() as usize;
    let stored = ASYNC_Q
        .get_or_init(|| AsyncComputePatchQueue::new(host, device, compute_queue).map(|q| (dev_raw, q)))
        .as_ref();
    let (stored_dev, q) = stored?;
    (*stored_dev == dev_raw).then_some(q)
}

#[cold]
fn disable_skip_cpu_mirrors_and_sync() {
    super::super::host::for_each_view_heap(|heap| {
        if let Some(ind) = heap.indirection()
            && ind.skip_cpu_mirror()
        {
            ind.set_skip_cpu_mirror(false);
            let _ = ind.full_sync_to_mapped();
        }
        if heap.skip_cpu_strides_mirror() {
            heap.disable_skip_cpu_strides_mirror();
            let _ = heap.full_sync_strides_to_mapped();
        }
    });
}

#[cold]
fn request_full_sync_all_uav_heaps() {
    super::super::host::for_each_view_heap(|heap| {
        if let Some(ind) = heap.indirection()
            && ind.is_uav_capable()
        {
            ind.request_full_sync();
        }
    });
}

struct PendingDispatch {
    encoded: EncodedPatchDispatch,
    dst_buf: ID3D12Resource,
    dst_meta: Option<ID3D12Resource>,
    used_rebar: bool,
}

#[derive(Default)]
struct CollectedPatchWork {
    pending_one: Option<PendingDispatch>,
    pending_more: Vec<PendingDispatch>,
    full_syncs: Vec<FullSyncJob>,
    fallback_uploads: Vec<ID3D12Resource>,
    max_epoch: u64,
    escalations: u64,
}

impl CollectedPatchWork {
    /// Drops all COM refs while retaining backing `Vec` allocations across calls.
    #[inline]
    fn clear(&mut self) {
        self.pending_one = None;
        self.pending_more.clear();
        self.full_syncs.clear();
        self.fallback_uploads.clear();
        self.max_epoch = 0;
        self.escalations = 0;
    }
}

/// Peeks total estimated dirty slots and whether any heap requires a full-sync
/// without consuming `dirty_ring` entries or `needs_full_sync`.
fn peek_pending_dirty_state() -> (usize, bool) {
    let mut dirty_est = 0usize;
    let mut has_full_sync = false;
    super::super::host::for_each_view_heap(|heap| {
        let Some(ind) = heap.indirection() else {
            return;
        };
        if !ind.is_uav_capable() || ind.buffer().is_none() {
            return;
        }
        let sync_meta = heap.strides_uav_capable()
            && heap.strides_buffer().is_some()
            && heap.skip_cpu_strides_mirror();
        if !should_gpu_patch_heap(ind.skip_cpu_mirror(), sync_meta) {
            return;
        }
        let cur_epoch = heap.dirty_ring().epoch();
        let prev_epoch = heap.patch_encoder().last_epoch();
        let delta = if heap.dirty_ring().is_heap_unchanged(prev_epoch) {
            0usize
        } else {
            cur_epoch.wrapping_sub(prev_epoch) as usize
        };
        let needs_sync = ind.needs_full_sync();
        if !should_route_legacy_patch(
            crate::grc_flush::native_bypass_active(),
            delta,
            needs_sync,
        ) {
            return;
        }
        if needs_sync {
            has_full_sync = true;
            return;
        }
        dirty_est = dirty_est.saturating_add(delta);
    });
    (dirty_est, has_full_sync)
}

/// Drains coalesced dirty entries across all active view heaps while holding
/// `SHADER_HEAPS.read()` + `patch_encoder` locks, and returns only owned
/// dispatch records so callers drop BOTH locks before opening command lists.
/// Reuses `work`'s pre-allocated `Vec` buffers (`pending_more`, `full_syncs`,
/// `fallback_uploads`) and per-heap `PatchBatchEncoder` scratch maps.
fn collect_pending_heaps(
    host: &crate::host::Host,
    patcher: &GpuDescriptorPatcher,
    staging: Option<&RebarRing>,
    work: &mut CollectedPatchWork,
) {
    work.clear();
    let rebar_fallback_on = super::rebar_desc_ring_enabled();
    let fallback_uploads = &mut work.fallback_uploads;
    let pending_one = &mut work.pending_one;
    let pending_more = &mut work.pending_more;
    let full_syncs = &mut work.full_syncs;
    let max_epoch = &mut work.max_epoch;
    let escalations = &mut work.escalations;

    super::super::host::for_each_view_heap(|heap| {
        let Some(ind) = heap.indirection() else {
            return;
        };
        if !ind.is_uav_capable() {
            return;
        }
        let Some(dst_buf) = ind.buffer() else {
            return;
        };
        let sync_meta = heap.strides_uav_capable()
            && heap.strides_buffer().is_some()
            && heap.skip_cpu_strides_mirror();
        let meta_count = if sync_meta {
            heap.phys_cap().min(heap.strides_meta_count())
        } else {
            0
        };
        let skip_cpu = ind.skip_cpu_mirror();
        if !should_gpu_patch_heap(skip_cpu, sync_meta) {
            return;
        }
        let dirty = heap.dirty_ring();
        let prev_epoch = heap.patch_encoder().last_epoch();
        let delta = if dirty.is_heap_unchanged(prev_epoch) {
            0usize
        } else {
            dirty.epoch().wrapping_sub(prev_epoch) as usize
        };
        let needs_sync = ind.needs_full_sync();
        if !should_route_legacy_patch(
            crate::grc_flush::native_bypass_active(),
            delta,
            needs_sync,
        ) {
            return;
        }
        let force_full_sync = ind.take_full_sync();
        let mut enc = heap.patch_encoder();
        if force_full_sync {
            let cur_epoch = dirty.epoch();
            enc.set_last_epoch(cur_epoch);
            *max_epoch = (*max_epoch).max(cur_epoch);
            tracing::debug!(
                epoch = enc.last_epoch(),
                sync_meta,
                "V6-E3 desc patcher: executing requested full-sync recovery"
            );
            recover_full_sync(host, heap, ind, dst_buf, true, sync_meta, full_syncs);
            return;
        }
        let prev_epoch = enc.last_epoch();
        if dirty.is_heap_unchanged(prev_epoch) {
            return;
        }
        enc.begin();
        let virtual_count = ind.virtual_count();
        let drain = enc.drain_ring(dirty, |slot, epoch| {
            let mapped = ind.lookup(slot);
            let meta = if sync_meta {
                mapped.and_then(|phys| heap.strides_held_value(phys))
            } else {
                None
            };
            resolve_indirection_record_with_meta(
                slot,
                virtual_count,
                mapped,
                meta,
                meta_count,
                epoch,
            )
        });
        match drain {
            DirtyDrain::Unchanged => return,
            DirtyDrain::Overflow { current_epoch } => {
                *max_epoch = (*max_epoch).max(current_epoch);
                if skip_cpu || sync_meta {
                    *escalations += 1;
                    tracing::debug!(
                        current_epoch,
                        sync_meta,
                        "V6-E3 desc patcher: dirty ring overflow with CPU mirror skipped; scheduling atomic full-sync upload"
                    );
                    recover_full_sync(host, heap, ind, dst_buf, false, sync_meta, full_syncs);
                } else {
                    tracing::debug!(
                        current_epoch,
                        "V6-E3 desc patcher: dirty ring overflow; relying on CPU IndirectionTable mirror"
                    );
                }
                return;
            }
            DirtyDrain::Exact { current_epoch, .. } => {
                *max_epoch = (*max_epoch).max(current_epoch);
            }
        }
        if enc.is_empty() {
            return;
        }
        if sync_meta && enc.has_meta_slot_conflict() {
            *escalations += 1;
            tracing::debug!(
                "V6-E3 desc patcher: concurrent physical SLOT_META conflict detected; escalating to full-sync"
            );
            recover_full_sync(host, heap, ind, dst_buf, false, sync_meta, full_syncs);
            return;
        }
        let params = PatchDispatchParams {
            dst_table_count: virtual_count,
            null_phys_slot: ind.title_null(),
            src_table_count: 0,
            dst_meta_count: meta_count,
            dispatch_flags: 0,
        };
        match GpuDescriptorPatcher::encode_into(staging, &enc, &params) {
            Ok(Some(encoded)) => {
                let item = PendingDispatch {
                    encoded,
                    dst_buf: dst_buf.clone(),
                    dst_meta: if sync_meta {
                        heap.strides_buffer().cloned()
                    } else {
                        None
                    },
                    used_rebar: true,
                };
                if pending_one.is_none() {
                    *pending_one = Some(item);
                } else {
                    pending_more.push(item);
                }
            }
            Ok(None) => {}
            Err(err) => {
                if rebar_fallback_on
                    && let Some((encoded, upload_buf)) =
                        patcher.encode_upload_fallback(host, &enc, &params)
                {
                    *escalations += 1;
                    let stats = REBAR_RING_STATS.snapshot(staging);
                    tracing::debug!(
                        ?err,
                        ring_capacity = stats.ring_capacity,
                        ring_free = stats.ring_free_bytes,
                        fallback_low_headroom = stats.fallback_low_headroom,
                        fallback_unavailable = stats.fallback_unavailable,
                        "V6-E3 desc patcher: staged batch via upload-heap fallback"
                    );
                    fallback_uploads.push(upload_buf);
                    let item = PendingDispatch {
                        encoded,
                        dst_buf: dst_buf.clone(),
                        dst_meta: if sync_meta {
                            heap.strides_buffer().cloned()
                        } else {
                            None
                        },
                        used_rebar: false,
                    };
                    if pending_one.is_none() {
                        *pending_one = Some(item);
                    } else {
                        pending_more.push(item);
                    }
                } else if skip_cpu || sync_meta {
                    *escalations += 1;
                    tracing::debug!(
                        ?err,
                        "V6-E3 desc patcher: ReBAR staging full with CPU mirror skipped; escalating to full-sync"
                    );
                    recover_full_sync(host, heap, ind, dst_buf, false, sync_meta, full_syncs);
                } else {
                    enc.set_last_epoch(prev_epoch);
                    tracing::debug!(
                        ?err,
                        "V6-E3 desc patcher: ReBAR staging unavailable; deferring batch"
                    );
                }
            }
        }
    });
}

#[inline]
fn return_collect_scratch(slot: &Mutex<CollectedPatchWork>, mut work: CollectedPatchWork) {
    work.clear();
    *slot.lock().unwrap_or_else(|e| e.into_inner()) = work;
}

/// `V7-E3` per-submit async `COMPUTE`-queue descriptor patcher v2 (`LARP_GPU_DESC_PATCHER_V2=1`).
/// Delegates to [`dispatch_async_compute_pending_if_needed`] with `is_frame_boundary = false`.
#[allow(dead_code)]
pub(crate) fn dispatch_async_compute_pending(
    host: &crate::host::Host,
    device: &ID3D12Device,
    compute_queue: Option<&ID3D12CommandQueue>,
) -> Option<(ID3D12Fence, u64)> {
    dispatch_async_compute_pending_if_needed(host, device, compute_queue, false)
}

/// `V7-E3` frame-boundary async `COMPUTE` flush (`LARP_GPU_DESC_PATCHER_V2=1`).
/// Forces any coalesced dirty slots to dispatch on the `COMPUTE` queue WITHOUT
/// blocking the end of the current frame (leaves `last_waited_fence` untouched
/// so the next graphics submit calls `wait_tracker.required_wait_for_submitted`
/// and elides the wait completely if the GPU already finished over the boundary).
#[allow(dead_code)]
pub(crate) fn dispatch_async_compute_frame_boundary(
    host: &crate::host::Host,
    device: &ID3D12Device,
    compute_queue: Option<&ID3D12CommandQueue>,
) -> Option<(ID3D12Fence, u64)> {
    dispatch_async_compute_pending_if_needed(host, device, compute_queue, true)
}

/// `V7-E3` coalescing async `COMPUTE`-queue descriptor patcher v2 (`LARP_GPU_DESC_PATCHER_V2=1`).
///
/// Uses a dedicated `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue (or optional caller
/// `compute_queue`), monotonic `ID3D12Fence` reclamation (sanitizing `u64::MAX`
/// TDR sentinels), and `COMPUTE`-legal Enhanced `emit_buffer_barriers7`.
/// Actually consults `AsyncWaitTracker::required_wait` (no longer discarded!)
/// and returns `Some((fence, fence_val))` ONLY when the consumer queue strictly
/// must wait on an unfinished async patch fence.
#[allow(dead_code)]
pub(crate) fn dispatch_async_compute_pending_if_needed(
    host: &crate::host::Host,
    device: &ID3D12Device,
    compute_queue: Option<&ID3D12CommandQueue>,
    is_frame_boundary: bool,
) -> Option<(ID3D12Fence, u64)> {
    if !patcher_v2_legacy_path_ready() || crate::host::lost() {
        return None;
    }
    let _zone = larp_tracy::zone!("desc_patcher_v2: dispatch_async_compute_pending");
    let Some(patcher) = global_patcher(host) else {
        note_v2_fallback();
        disable_skip_cpu_mirrors_and_sync();
        return None;
    };
    let Some(async_q) = global_async_queue(host, device, compute_queue) else {
        note_v2_fallback();
        disable_skip_cpu_mirrors_and_sync();
        return None;
    };

    // Reclaim completed async patch-queue ring spans, allocators, and upload
    // buffers using real monotonic fence values (sanitized for `u64::MAX` TDR).
    let completed = async_q.completed_fence();
    if let Some(ring) = async_q.staging.as_ref() {
        let (_, spans) = ring.reclaim_completed_spans(completed);
        if spans > 0 {
            PATCHER_V2_STATS
                .rebar_reclaims
                .fetch_add(spans, Ordering::Relaxed);
        }
    }
    let deferred_submits = {
        let mut st = async_q.state.lock().unwrap_or_else(|e| e.into_inner());
        while let Some((f, _)) = st.in_flight_allocs.front() {
            if *f <= completed {
                if let Some((_, alloc)) = st.in_flight_allocs.pop_front() {
                    st.free_allocs.push(alloc);
                }
            } else {
                break;
            }
        }
        while let Some((f, _)) = st.in_flight_uploads.front() {
            if *f <= completed {
                let _ = st.in_flight_uploads.pop_front();
            } else {
                break;
            }
        }
        st.deferred_submits
    };

    // Coalesce gate: avoid draining tiny dirty bursts below threshold on non-boundary submits.
    let policy = PatchCoalescePolicy {
        min_dirty_slots: patcher_v2_coalesce_threshold(),
        max_deferred_submits: DEFAULT_PATCHER_V2_MAX_DEFERRED_SUBMITS,
    };
    if !is_frame_boundary && policy.min_dirty_slots > 1 {
        let (dirty_est, has_full_sync) = peek_pending_dirty_state();
        if !should_dispatch_for_submit(
            dirty_est,
            has_full_sync,
            false,
            deferred_submits,
            policy,
        ) {
            let mut st = async_q.state.lock().unwrap_or_else(|e| e.into_inner());
            if dirty_est > 0 {
                st.deferred_submits = st.deferred_submits.saturating_add(1);
                PATCHER_V2_STATS
                    .coalesced_skips
                    .fetch_add(1, Ordering::Relaxed);
            }
            let wait_target = st.wait_tracker.required_wait_for_submitted(completed);
            drop(st);
            if wait_target.is_none() {
                PATCHER_V2_STATS.waits_elided.fetch_add(1, Ordering::Relaxed);
            }
            PATCHER_V2_STATS.maybe_log_5s(crate::host::now_ms());
            return wait_target.map(|f| (async_q.fence.clone(), f));
        }
    }

    // Take reusable scratch buffers without holding `async_q.state` or `SHADER_HEAPS`.
    let mut work = std::mem::take(
        &mut *async_q
            .collect_scratch
            .lock()
            .unwrap_or_else(|e| e.into_inner()),
    );
    // `SHADER_HEAPS.read()` and `patch_encoder` are acquired and released
    // strictly inside `collect_pending_heaps` before touching D3D12 command lists.
    collect_pending_heaps(host, patcher, async_q.staging.as_ref(), &mut work);
    if work.escalations > 0 {
        PATCHER_V2_STATS
            .fallbacks
            .fetch_add(work.escalations, Ordering::Relaxed);
    }
    if work.pending_one.is_none() && work.full_syncs.is_empty() {
        return_collect_scratch(&async_q.collect_scratch, work);
        let wait_target = if is_frame_boundary {
            None
        } else {
            let mut st = async_q.state.lock().unwrap_or_else(|e| e.into_inner());
            st.deferred_submits = 0;
            st.wait_tracker.required_wait_for_submitted(completed)
        };
        if wait_target.is_none() {
            PATCHER_V2_STATS.waits_elided.fetch_add(1, Ordering::Relaxed);
        }
        PATCHER_V2_STATS.maybe_log_5s(crate::host::now_ms());
        return wait_target.map(|f| (async_q.fence.clone(), f));
    }

    let mut st = async_q.state.lock().unwrap_or_else(|e| e.into_inner());
    st.deferred_submits = 0;
    let fence_val = st.next_fence;
    if crate::host::lost() {
        if let Some(ring) = async_q.staging.as_ref() {
            ring.commit_fence(fence_val);
        }
        for buf in work.fallback_uploads.drain(..) {
            st.in_flight_uploads.push_back((fence_val, buf));
        }
        for job in work.full_syncs.drain(..) {
            st.in_flight_uploads.push_back((fence_val, job.src_upload));
        }
        st.next_fence = st.next_fence.saturating_add(1);
        drop(st);
        return_collect_scratch(&async_q.collect_scratch, work);
        note_v2_fallback();
        return None;
    }

    // Re-check completion right before choosing a command allocator.
    let completed_now = async_q.completed_fence();
    while let Some((f, _)) = st.in_flight_allocs.front() {
        if *f <= completed_now {
            if let Some((_, alloc)) = st.in_flight_allocs.pop_front() {
                st.free_allocs.push(alloc);
            }
        } else {
            break;
        }
    }
    let alloc = match st.free_allocs.pop() {
        Some(a) => a,
        None if st.in_flight_allocs.len() < MAX_ASYNC_ALLOCATORS => {
            // SAFETY: live device; allocator matches `D3D12_COMMAND_LIST_TYPE_COMPUTE`.
            match unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE) } {
                Ok(a) => a,
                Err(err) => {
                    tracing::warn!(?err, "V7-E3 patcher_v2: CreateCommandAllocator failed");
                    if let Some(ring) = async_q.staging.as_ref() {
                        ring.commit_fence(fence_val);
                    }
                    for buf in work.fallback_uploads.drain(..) {
                        st.in_flight_uploads.push_back((fence_val, buf));
                    }
                    for job in work.full_syncs.drain(..) {
                        st.in_flight_uploads.push_back((fence_val, job.src_upload));
                    }
                    st.next_fence = st.next_fence.saturating_add(1);
                    drop(st);
                    return_collect_scratch(&async_q.collect_scratch, work);
                    note_v2_fallback();
                    request_full_sync_all_uav_heaps();
                    return None;
                }
            }
        }
        None => {
            if let Some(ring) = async_q.staging.as_ref() {
                ring.commit_fence(fence_val);
            }
            for buf in work.fallback_uploads.drain(..) {
                st.in_flight_uploads.push_back((fence_val, buf));
            }
            for job in work.full_syncs.drain(..) {
                st.in_flight_uploads.push_back((fence_val, job.src_upload));
            }
            st.next_fence = st.next_fence.saturating_add(1);
            drop(st);
            return_collect_scratch(&async_q.collect_scratch, work);
            note_v2_fallback();
            request_full_sync_all_uav_heaps();
            return None;
        }
    };

    // SAFETY: `alloc` is not in flight on the GPU (`pop` from `free_allocs` or newly created).
    if let Err(err) = unsafe { alloc.Reset() } {
        tracing::warn!(?err, "V7-E3 patcher_v2: allocator Reset failed");
        st.free_allocs.push(alloc);
        if let Some(ring) = async_q.staging.as_ref() {
            ring.commit_fence(fence_val);
        }
        st.next_fence = st.next_fence.saturating_add(1);
        drop(st);
        return_collect_scratch(&async_q.collect_scratch, work);
        note_v2_fallback();
        request_full_sync_all_uav_heaps();
        return None;
    }

    let list7 = match st.cmd_list.as_ref() {
        Some(existing) => {
            // SAFETY: previous execute already completed before we reuse `cmd_list`
            // (it is closed after every submit).
            if let Err(err) = unsafe { existing.Reset(&alloc, None) } {
                tracing::warn!(?err, "V7-E3 patcher_v2: cmd_list Reset failed");
                st.free_allocs.push(alloc);
                if let Some(ring) = async_q.staging.as_ref() {
                    ring.commit_fence(fence_val);
                }
                st.next_fence = st.next_fence.saturating_add(1);
                drop(st);
                return_collect_scratch(&async_q.collect_scratch, work);
                note_v2_fallback();
                request_full_sync_all_uav_heaps();
                return None;
            }
            existing.clone()
        }
        None => {
            // SAFETY: live device, freshly reset `COMPUTE` allocator.
            let created: windows::core::Result<ID3D12GraphicsCommandList7> = unsafe {
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &alloc, None)
            };
            match created {
                Ok(l) => {
                    st.cmd_list = Some(l.clone());
                    l
                }
                Err(err) => {
                    tracing::warn!(?err, "V7-E3 patcher_v2: CreateCommandList failed");
                    st.free_allocs.push(alloc);
                    if let Some(ring) = async_q.staging.as_ref() {
                        ring.commit_fence(fence_val);
                    }
                    st.next_fence = st.next_fence.saturating_add(1);
                    drop(st);
                    return_collect_scratch(&async_q.collect_scratch, work);
                    note_v2_fallback();
                    request_full_sync_all_uav_heaps();
                    return None;
                }
            }
        }
    };

    let mut dispatches_sent = 0u64;
    let mut slots_sent = 0u64;
    for job in &work.full_syncs {
        record_copy_sync7_compute(&list7, job);
    }
    if let Some(item) = work.pending_one.as_ref() {
        patcher.record_dispatch7_compute(
            &list7,
            &item.encoded,
            &item.dst_buf,
            None,
            item.dst_meta.as_ref(),
        );
        dispatches_sent += 1;
        slots_sent += item.encoded.record_count as u64;
    }
    for item in &work.pending_more {
        patcher.record_dispatch7_compute(
            &list7,
            &item.encoded,
            &item.dst_buf,
            None,
            item.dst_meta.as_ref(),
        );
        dispatches_sent += 1;
        slots_sent += item.encoded.record_count as u64;
    }

    if let Err(err) = unsafe { list7.Close() } {
        tracing::warn!(?err, "V7-E3 patcher_v2: cmd_list Close failed");
        st.cmd_list = None;
        st.free_allocs.push(alloc);
        if let Some(ring) = async_q.staging.as_ref() {
            ring.commit_fence(fence_val);
        }
        st.next_fence = st.next_fence.saturating_add(1);
        drop(st);
        return_collect_scratch(&async_q.collect_scratch, work);
        note_v2_fallback();
        request_full_sync_all_uav_heaps();
        return None;
    }

    // SAFETY: closed `COMPUTE` command list submitted exclusively under `async_q.state`.
    unsafe {
        let base: ID3D12CommandList = list7.cast().expect("ID3D12GraphicsCommandList7 -> ID3D12CommandList");
        async_q.queue.ExecuteCommandLists(&[Some(base)]);
    }
    let signal_res = unsafe { async_q.queue.Signal(&async_q.fence, fence_val) };
    st.next_fence = st.next_fence.saturating_add(1);
    if let Some(ring) = async_q.staging.as_ref() {
        ring.commit_fence(fence_val);
    }
    for buf in work.fallback_uploads.drain(..) {
        st.in_flight_uploads.push_back((fence_val, buf));
    }
    for job in work.full_syncs.drain(..) {
        st.in_flight_uploads.push_back((fence_val, job.src_upload));
    }
    st.in_flight_allocs.push_back((fence_val, alloc));

    if let Err(err) = signal_res {
        tracing::warn!(?err, fence_val, "V7-E3 patcher_v2: queue Signal failed");
        drop(st);
        return_collect_scratch(&async_q.collect_scratch, work);
        note_v2_fallback();
        request_full_sync_all_uav_heaps();
        return None;
    }
    st.wait_tracker.record_submit(work.max_epoch, fence_val);
    // Frame-boundary dispatches are fire-and-forget overlap: do NOT call
    // `required_wait` here so `last_waited_fence` stays behind `fence_val` and
    // the next graphics submit verifies completion (often already done -> 0 wait).
    let wait_target = if is_frame_boundary {
        None
    } else {
        st.wait_tracker
            .required_wait(work.max_epoch, async_q.completed_fence())
    };
    drop(st);
    return_collect_scratch(&async_q.collect_scratch, work);

    if dispatches_sent > 0 {
        PATCHER_V2_STATS
            .dispatches
            .fetch_add(dispatches_sent, Ordering::Relaxed);
        PATCHER_V2_STATS
            .slots_patched
            .fetch_add(slots_sent, Ordering::Relaxed);
        if is_frame_boundary {
            PATCHER_V2_STATS
                .frame_boundary_dispatches
                .fetch_add(1, Ordering::Relaxed);
        }
    }
    if wait_target.is_none() {
        PATCHER_V2_STATS.waits_elided.fetch_add(1, Ordering::Relaxed);
    }
    PATCHER_V2_STATS.maybe_log_5s(crate::host::now_ms());
    wait_target.map(|f| (async_q.fence.clone(), f))
}

/// Drains coalesced dirty `IndirectionTable` (and, when
/// `LARP_DESC_PATCHER_SKIP_CPU_MIRROR=1` with UAV-capable `strides`, paired
/// `SLOT_META`) slot updates across all active view heaps, uploads them through
/// the persistent `RebarRing`, and dispatches `patcher.hlsl` on the command list
/// passed to `open_list7`.
///
/// Strictly gated behind `LARP_GPU_DESC_PATCHER=1` AND
/// (`LARP_DESC_PATCHER_SKIP_CPU_MIRROR=1` OR `LARP_GPU_DESC_PATCHER_V2=1`, plus
/// per-heap single-writer check): when CPU `write_volatile` owns the buffers,
/// this returns `0` immediately with zero GPU patcher init or dispatch, and
/// `open_list7` is never called when zero dirty dispatches or full-sync
/// recovery copies are queued.
pub(crate) fn flush_active_heaps(
    host: &crate::host::Host,
    open_list7: impl FnOnce(&mut dyn FnMut(&ID3D12GraphicsCommandList7)),
) -> u32 {
    if !super::gpu_desc_patcher_enabled()
        || (!super::desc_patcher_skip_cpu_mirror_enabled()
            && !super::gpu_desc_patcher_v2_enabled())
        || crate::host::lost()
    {
        return 0;
    }
    let _zone = larp_tracy::zone!("desc_patcher: flush_active_heaps");
    let Some(patcher) = global_patcher(host) else {
        disable_skip_cpu_mirrors_and_sync();
        return 0;
    };
    let (gfx_done, gfx_sent) = crate::host::graphics_fence_look()
        .map(|(done, sent)| (sanitize_fence_completed(done), sent))
        .unwrap_or((0, 0));
    if let Some(ring) = patcher.staging() {
        ring.reclaim_completed(gfx_done);
    }
    patcher.reclaim_uploads(gfx_done);
    static V1_COLLECT_SCRATCH: OnceLock<Mutex<CollectedPatchWork>> = OnceLock::new();
    let scratch_slot = V1_COLLECT_SCRATCH.get_or_init(|| Mutex::new(CollectedPatchWork::default()));
    let mut work = std::mem::take(&mut *scratch_slot.lock().unwrap_or_else(|e| e.into_inner()));
    collect_pending_heaps(host, patcher, patcher.staging(), &mut work);

    if work.pending_one.is_none() && work.full_syncs.is_empty() {
        return_collect_scratch(scratch_slot, work);
        PATCHER_STATS.maybe_log_5s(crate::host::now_ms(), crate::frame::current(), patcher.staging());
        return 0;
    }
    let mut dispatched = 0u32;
    let mut dispatches_sent = 0u64;
    let mut slots_sent = 0u64;
    let mut rebar_hits = 0u64;
    let full_syncs_sent = work.full_syncs.len() as u64;
    if !crate::host::lost() {
        open_list7(&mut |list7| {
            for job in &work.full_syncs {
                record_copy_sync7(list7, job);
                dispatched += 1;
            }
            if let Some(item) = work.pending_one.as_ref() {
                patcher.record_dispatch7(
                    list7,
                    &item.encoded,
                    &item.dst_buf,
                    None,
                    item.dst_meta.as_ref(),
                );
                dispatched += 1;
                dispatches_sent += 1;
                slots_sent += item.encoded.record_count as u64;
                rebar_hits += u64::from(item.used_rebar);
            }
            for item in &work.pending_more {
                patcher.record_dispatch7(
                    list7,
                    &item.encoded,
                    &item.dst_buf,
                    None,
                    item.dst_meta.as_ref(),
                );
                dispatched += 1;
                dispatches_sent += 1;
                slots_sent += item.encoded.record_count as u64;
                rebar_hits += u64::from(item.used_rebar);
            }
        });
    }
    if dispatches_sent > 0 {
        PATCHER_STATS.dispatches.fetch_add(dispatches_sent, Ordering::Relaxed);
        PATCHER_STATS.slots.fetch_add(slots_sent, Ordering::Relaxed);
    }
    if rebar_hits > 0 {
        PATCHER_STATS.rebar_ring_hits.fetch_add(rebar_hits, Ordering::Relaxed);
    }
    if full_syncs_sent > 0 {
        PATCHER_STATS.full_syncs.fetch_add(full_syncs_sent, Ordering::Relaxed);
    }
    PATCHER_STATS.maybe_log_5s(crate::host::now_ms(), crate::frame::current(), patcher.staging());
    // Commit real monotonic GRAPHICS queue fence even if device loss raced
    // mid-flush so ring accounting never reclaims in-flight GPU reads.
    let commit_fence = gfx_sent.saturating_add(1);
    if let Some(ring) = patcher.staging() {
        ring.commit_fence(commit_fence);
    }
    for buf in work.fallback_uploads.drain(..) {
        patcher.retain_upload(commit_fence, buf);
    }
    for job in work.full_syncs.drain(..) {
        patcher.retain_upload(commit_fence, job.src_upload);
    }
    return_collect_scratch(scratch_slot, work);
    dispatched
}

fn legacy_state_to_enhanced(state: D3D12_RESOURCE_STATES) -> (D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS) {
    if state == D3D12_RESOURCE_STATE_COMMON {
        // `SYNC_NONE` is only legal paired with `ACCESS_NO_ACCESS` in D3D12 Enhanced
        // Barriers; `COMMON` may follow prior work in the same ExecuteCommandLists scope.
        return (D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COMMON);
    }
    let mut sync = 0i32;
    let mut access = 0i32;
    if state.0 & D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 != 0 {
        sync |= D3D12_BARRIER_SYNC_COMPUTE_SHADING.0;
        access |= D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0;
    }
    if state.0
        & (D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0
            | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0
            | D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE.0)
        != 0
    {
        sync |= D3D12_BARRIER_SYNC_ALL_SHADING.0;
        access |= D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0;
    }
    if state.0 & D3D12_RESOURCE_STATE_COPY_DEST.0 != 0 {
        sync |= D3D12_BARRIER_SYNC_COPY.0;
        access |= D3D12_BARRIER_ACCESS_COPY_DEST.0;
    }
    if state.0 & D3D12_RESOURCE_STATE_COPY_SOURCE.0 != 0 {
        sync |= D3D12_BARRIER_SYNC_COPY.0;
        access |= D3D12_BARRIER_ACCESS_COPY_SOURCE.0;
    }
    if sync == 0 {
        sync = D3D12_BARRIER_SYNC_ALL.0;
        access = D3D12_BARRIER_ACCESS_COMMON.0;
    }
    (D3D12_BARRIER_SYNC(sync), D3D12_BARRIER_ACCESS(access))
}

fn emit_transition(
    cmd: &ID3D12GraphicsCommandList,
    res: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) {
    let list7: ID3D12GraphicsCommandList7 = cmd
        .cast()
        .expect("V7-E3 descriptor patcher requires ID3D12GraphicsCommandList7 Enhanced Barriers");
    let (sync_before, access_before) = legacy_state_to_enhanced(before);
    let (sync_after, access_after) = legacy_state_to_enhanced(after);
    emit_buffer_barriers7(
        &list7,
        res,
        None,
        sync_before,
        sync_after,
        access_before,
        access_after,
    );
}

fn emit_uav_barrier(cmd: &ID3D12GraphicsCommandList, res: &ID3D12Resource) {
    let list7: ID3D12GraphicsCommandList7 = cmd
        .cast()
        .expect("V7-E3 descriptor patcher requires ID3D12GraphicsCommandList7 Enhanced Barriers");
    emit_buffer_barriers7(
        &list7,
        res,
        None,
        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        D3D12_BARRIER_ACCESS(
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0,
        ),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn common_state_enhanced_barrier_avoids_sync_none_with_access_common() {
        let (sync, access) = legacy_state_to_enhanced(D3D12_RESOURCE_STATE_COMMON);
        assert_eq!(sync, D3D12_BARRIER_SYNC_ALL);
        assert_eq!(access, D3D12_BARRIER_ACCESS_COMMON);
    }

    #[test]
    fn patch_abi_layout_matches_hlsl() {
        assert_eq!(size_of::<PatchRecord>(), 16);
        assert_eq!(align_of::<PatchRecord>(), 16);
        assert_eq!(size_of::<PatchConstants>(), 32);
        assert_eq!(align_of::<PatchConstants>(), 16);

        let rec = PatchRecord::new_copy(42, 0x12_3456, 77).with_meta(0xDEAD_BEEF);
        assert_eq!(rec.dst_slot, 42);
        assert_eq!(rec.src_or_phys(), 0x12_3456);
        assert_eq!(rec.flags(), PATCH_FLAG_COPY_FROM_SRC | PATCH_FLAG_WRITE_META);
        assert_eq!(rec.meta, 0xDEAD_BEEF);
        assert_eq!(rec.epoch_lo, 77);

        let c = PatchConstants {
            patch_count: 1,
            dst_table_count: 2,
            null_phys_slot: 3,
            src_byte_offset: 16,
            src_table_count: 5,
            dst_meta_count: 6,
            dispatch_flags: 7,
            batch_epoch_lo: 8,
        };
        assert_eq!(c.as_dwords(), [1, 2, 3, 16, 5, 6, 7, 8]);
    }

    #[test]
    fn encoder_coalesces_last_write_wins_and_preserves_meta() {
        let mut enc = PatchBatchEncoder::new();
        enc.begin();

        // Direct writes: last write wins.
        enc.push(PatchRecord::new_direct(10, 100, 1));
        enc.push(PatchRecord::new_direct(20, 200, 2));
        enc.push(PatchRecord::new_direct(10, 101, 3));
        assert_eq!(enc.records().len(), 2);
        assert_eq!(enc.records()[0], PatchRecord::new_direct(10, 101, 3));
        assert_eq!(enc.records()[1], PatchRecord::new_direct(20, 200, 2));

        // Meta-only update overlays pending table write without dropping phys slot.
        enc.push(PatchRecord::new_meta_only(10, 0x55, 4));
        assert_eq!(enc.records().len(), 2);
        let r10 = enc.records()[0];
        assert_eq!(r10.src_or_phys(), 101);
        assert_eq!(r10.flags(), PATCH_FLAG_WRITE_META);
        assert_eq!(r10.meta, 0x55);
        assert_eq!(r10.epoch_lo, 4);

        // Table-only update preserves pending metadata update.
        enc.push(PatchRecord::new_direct(10, 102, 5));
        let r10 = enc.records()[0];
        assert_eq!(r10.src_or_phys(), 102);
        assert_eq!(r10.flags(), PATCH_FLAG_WRITE_META);
        assert_eq!(r10.meta, 0x55);
        assert_eq!(r10.epoch_lo, 5);

        // Explicit null + clear_meta replaces both fields completely.
        enc.push(PatchRecord::new_null(10, 6).with_clear_meta());
        let r10 = enc.records()[0];
        assert_eq!(r10.flags(), PATCH_FLAG_SET_NULL | PATCH_FLAG_CLEAR_META);
        assert_eq!(r10.meta, 0);
        assert_eq!(r10.epoch_lo, 6);

        // Clear-meta-only after write_meta on slot 20 keeps phys=200 and switches to CLEAR_META.
        enc.push(PatchRecord::new_meta_only(20, 99, 7));
        enc.push(PatchRecord::new_clear_meta(20, 8));
        let r20 = enc.records()[1];
        assert_eq!(r20.src_or_phys(), 200);
        assert_eq!(r20.flags(), PATCH_FLAG_CLEAR_META);
        assert_eq!(r20.meta, 0);
    }

    #[test]
    fn encoder_drains_dirty_ring_with_dedup_and_overflow_signal() {
        let ring = MirrorDirtyRing::new();
        let mut enc = PatchBatchEncoder::new();

        // Repeated mutations to slot 5 coalesce before `resolve` runs.
        ring.record_dirty(5);
        ring.record_dirty(9);
        ring.record_dirty(5);
        ring.record_dirty(5);

        let mut resolved = Vec::new();
        enc.begin();
        let res = enc.drain_ring(&ring, |slot, epoch| {
            resolved.push(slot);
            Some(PatchRecord::new_direct(slot, slot + 1000, epoch as u32))
        });
        assert_eq!(
            res,
            DirtyDrain::Exact {
                current_epoch: 4,
                count: 2,
            }
        );
        assert_eq!(resolved, vec![9, 5]);
        assert!(!enc.overflowed());
        assert_eq!(enc.records().len(), 2);

        // Detect src/dst overlap when copying from a slot also written in the batch.
        assert!(!enc.has_src_dst_overlap());
        enc.push(PatchRecord::new_copy(30, 5, 5));
        assert!(enc.has_src_dst_overlap());

        // Overflow sets `overflowed()` and advances `last_epoch`.
        for i in 0..(super::super::RING_LEN as u32 + 16) {
            ring.record_dirty(i & 0xFF);
        }
        enc.begin();
        let overflow = enc.drain_ring(&ring, |s, _| Some(PatchRecord::new_direct(s, 0, 0)));
        assert!(matches!(overflow, DirtyDrain::Overflow { .. }));
        assert!(enc.overflowed());
        assert_eq!(enc.last_epoch(), ring.epoch());
    }

    #[test]
    fn rebar_ring_alignment_wrap_and_fence_reclamation() {
        assert!(RebarRingCore::new(0).is_none());
        assert!(RebarRingCore::new(300).is_none());
        let mut core = RebarRingCore::new(256).unwrap();

        // Reject invalid alignment and oversized requests.
        assert!(matches!(
            core.alloc(0, 16),
            Err(RebarAllocError::Oversized { .. })
        ));
        assert!(matches!(
            core.alloc(257, 16),
            Err(RebarAllocError::Oversized { .. })
        ));
        assert!(matches!(
            core.alloc(16, 12),
            Err(RebarAllocError::InvalidAlign { .. })
        ));

        // Fill near the end with unaligned sizes so next 64B-aligned alloc wraps cleanly.
        assert_eq!(core.alloc(100, 16), Ok(0));
        core.commit_fence(1);
        assert_eq!(core.alloc(120, 16), Ok(112)); // padded from 100 -> 112, ends at 232
        core.commit_fence(2);

        // Only 24 bytes remain at the physical end (232..256), and tail is still 0.
        assert!(matches!(
            core.alloc(64, 64),
            Err(RebarAllocError::Full { .. })
        ));

        // Reclaiming fence 1 frees [0..100) (tail = 100), so wrapping to 0 fits 64B!
        assert_eq!(core.reclaim(1), 100);
        assert_eq!(core.alloc(64, 64), Ok(0));
        core.commit_fence(3);

        // Now [0..64) and [112..232) are live; a 48B alloc must not overwrite tail at 100!
        assert!(matches!(
            core.alloc(48, 16),
            Err(RebarAllocError::Full { .. })
        ));
        // A 32B alloc fits in [64..96) cleanly without touching [112..232).
        assert_eq!(core.alloc(32, 16), Ok(64));
        core.commit_fence(4);

        // Reclaiming fence 4 drains everything and resets head/tail back to 0.
        core.reclaim(4);
        assert_eq!(core.used_bytes(), 0);
        assert_eq!(core.free_bytes(), 256);
        assert_eq!(core.pending_spans(), 0);
        assert_eq!(core.alloc(256, 16), Ok(0));
    }

    #[test]
    fn encode_into_mock_rebar_ring_writes_exact_bytes() {
        let ring = RebarRing::new_mock(1024, 0x10_0000).unwrap();
        let mut enc = PatchBatchEncoder::new();
        enc.begin();
        enc.push(PatchRecord::new_direct(7, 42, 11));
        enc.push(PatchRecord::new_direct(7, 99, 12)); // coalesced
        enc.push(PatchRecord::new_null(15, 13));

        let params = PatchDispatchParams {
            dst_table_count: 1024,
            null_phys_slot: 770_622,
            src_table_count: 0,
            dst_meta_count: 0,
            dispatch_flags: 0,
        };
        let encoded = enc.encode_into_ring(&ring, &params).unwrap().unwrap();
        assert_eq!(encoded.record_count, 2);
        assert_eq!(encoded.groups_x, 1);
        assert_eq!(encoded.records_gpu_va, 0x10_0000);
        assert_eq!(encoded.constants.patch_count, 2);
        assert_eq!(encoded.constants.src_byte_offset, 0);
        assert_eq!(encoded.constants.null_phys_slot, 770_622);

        // Read back from mock backing store to confirm exact ABI bytes.
        let store = ring._mock_store.as_ref().unwrap();
        let r0 = u32::from_le_bytes(store[0..4].try_into().unwrap());
        let r1 = u32::from_le_bytes(store[4..8].try_into().unwrap());
        let r2 = u32::from_le_bytes(store[8..12].try_into().unwrap());
        let r3 = u32::from_le_bytes(store[12..16].try_into().unwrap());
        assert_eq!((r0, r1, r2, r3), (7, 99, 0, 12));

        let n0 = u32::from_le_bytes(store[16..20].try_into().unwrap());
        let n1 = u32::from_le_bytes(store[20..24].try_into().unwrap());
        assert_eq!((n0, n1), (15, (PATCH_FLAG_SET_NULL as u32) << PATCH_FLAGS_SHIFT));
    }

    #[test]
    fn patcher_hlsl_compiles_under_fxc_cs_5_1() {
        let blob = crate::host::compile(
            PATCHER_HLSL,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        )
        .expect("patcher.hlsl must compile cleanly under cs_5_1");
        assert!(!blob.is_empty());
    }

    #[test]
    fn resolve_and_enhanced_barrier_flags_guard_indirection_bounds() {
        assert_eq!(resolve_indirection_record(100, 100, Some(5), 9), None);
        assert_eq!(
            resolve_indirection_record(7, 100, Some(42), 9),
            Some(PatchRecord::new_direct(7, 42, 9))
        );
        assert_eq!(
            resolve_indirection_record(7, 100, None, 9),
            Some(PatchRecord::new_null(7, 9))
        );
        assert_eq!(
            resolve_indirection_record(7, 100, Some(SRC_INDEX_MASK + 1), 9),
            Some(PatchRecord::new_null(7, 9))
        );

        let (pre_sb, pre_ab, pre_sa, pre_aa) = patch_pre_barrier_flags();
        assert_ne!(pre_sb.0 & D3D12_BARRIER_SYNC_COPY.0, 0);
        assert_ne!(pre_sb.0 & D3D12_BARRIER_SYNC_ALL_SHADING.0, 0);
        assert_ne!(pre_ab.0 & D3D12_BARRIER_ACCESS_COPY_DEST.0, 0);
        assert_ne!(pre_ab.0 & D3D12_BARRIER_ACCESS_COPY_SOURCE.0, 0);
        assert_eq!(pre_sa, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert_eq!(pre_aa, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);

        let (post_sb, post_ab, post_sa, post_aa) = patch_post_barrier_flags();
        assert_eq!(post_sb, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert_eq!(post_ab, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
        assert_ne!(post_sa.0 & D3D12_BARRIER_SYNC_ALL_SHADING.0, 0);
        assert_ne!(post_sa.0 & D3D12_BARRIER_SYNC_COPY.0, 0);
        assert_ne!(post_aa.0 & D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0, 0);
    }

    #[test]
    fn slot_meta_uav_entry_packing_and_coalescing() {
        // Pack realistic SLOT_META bits: stride=16 | shift=1 (4 B) | integer bit.
        let meta = 16u32 | (1u32 << 27) | (1u32 << 31);
        let rec = resolve_indirection_record_with_meta(
            1200,
            2048,
            Some(42),
            Some(meta),
            512,
            7,
        )
        .unwrap();
        assert_eq!(rec.dst_slot, 1200);
        assert_eq!(rec.src_or_phys(), 42);
        assert_eq!(rec.flags(), PATCH_FLAG_WRITE_META | PATCH_FLAG_META_AT_PHYS);
        assert_eq!(rec.meta, meta);
        assert_eq!(rec.epoch_lo, 7);

        // Out-of-bounds phys meta_count omits the meta flag but still writes indirection.
        let oob_meta = resolve_indirection_record_with_meta(
            1201,
            2048,
            Some(600),
            Some(meta),
            512,
            8,
        )
        .unwrap();
        assert_eq!(oob_meta.flags(), PATCH_FLAG_NONE);
        assert_eq!(oob_meta.src_or_phys(), 600);

        // Unmapped virtual slot emits SET_NULL without META flags so title_null meta stays 0.
        let nulled = resolve_indirection_record_with_meta(
            1202,
            2048,
            None,
            Some(meta),
            512,
            9,
        )
        .unwrap();
        assert_eq!(nulled.flags(), PATCH_FLAG_SET_NULL);

        // Coalescing SET_NULL over a pending META_AT_PHYS write must drop the meta write.
        let mut enc = PatchBatchEncoder::new();
        enc.begin();
        enc.push(rec);
        enc.push(PatchRecord::new_null(1200, 10));
        assert_eq!(enc.records().len(), 1);
        assert_eq!(enc.records()[0].flags(), PATCH_FLAG_SET_NULL);
        assert!(!enc.has_meta_slot_conflict());

        // Direct meta-only update at physical slot >= dst_table_count encodes cleanly.
        let dyn_meta = PatchRecord::new_meta_only_at_phys(770_700, meta, 11);
        assert_eq!(dyn_meta.dst_slot, 770_700);
        assert_eq!(dyn_meta.src_or_phys(), 770_700);
        assert_eq!(
            dyn_meta.flags(),
            PATCH_FLAG_META_ONLY | PATCH_FLAG_WRITE_META | PATCH_FLAG_META_AT_PHYS
        );
        assert_eq!(dyn_meta.meta, meta);

        // Conflict detector flags duplicate writes to the same physical meta slot.
        enc.begin();
        enc.push(PatchRecord::new_direct(10, 42, 12).with_meta_at_phys(1));
        enc.push(PatchRecord::new_direct(11, 43, 12).with_meta_at_phys(2));
        assert!(!enc.has_meta_slot_conflict());
        enc.push(PatchRecord::new_direct(12, 42, 13).with_meta_at_phys(3));
        assert!(enc.has_meta_slot_conflict());
    }

    #[test]
    fn rebar_ring_headroom_wrap_around_and_upload_fallback() {
        let stats = RebarRingStats::default();
        let bytes64 = [0xABu8; 64];
        let bytes96 = [0xCDu8; 96];

        // Unavailable ring cleanly reports fallback telemetry.
        assert!(stage_bytes_into_ring_or_fallback(None, &bytes64, 16, &stats).is_none());
        let snap0 = stats.snapshot(None);
        assert_eq!(snap0.fallback_unavailable, 1);
        assert_eq!(snap0.ring_capacity, 0);
        assert_eq!(snap0.ring_free_bytes, 0);

        // Happy path stages into persistent mock ring and updates free_bytes/capacity.
        let ring = RebarRing::new_mock(256, 0x20_0000).unwrap();
        assert_eq!(ring.capacity(), 256);
        assert_eq!(ring.free_bytes(), 256);
        assert!(ring.has_headroom(96, 16));
        let s0 = stage_bytes_into_ring_or_fallback(Some(&ring), &bytes96, 16, &stats).unwrap();
        assert_eq!(s0.offset, 0);
        ring.commit_fence(1);
        let s1 = stage_bytes_into_ring_or_fallback(Some(&ring), &bytes96, 16, &stats).unwrap();
        assert_eq!(s1.offset, 96);
        ring.commit_fence(2);

        // 64B tail space remains (192..256), so 96B wraps; tail is 0 so wrap must fail!
        assert_eq!(ring.free_bytes(), 64);
        assert!(!ring.has_headroom(96, 16));
        assert!(stage_bytes_into_ring_or_fallback(Some(&ring), &bytes96, 16, &stats).is_none());

        // Reclaim fence 1 frees [0..96), enabling contiguous wrap to offset 0!
        assert_eq!(ring.reclaim(1), 96);
        assert_eq!(ring.free_bytes(), 160);
        assert!(ring.has_headroom(96, 16));
        let s2 = stage_bytes_into_ring_or_fallback(Some(&ring), &bytes96, 16, &stats).unwrap();
        assert_eq!(s2.offset, 0);
        ring.commit_fence(3);

        // Now free_bytes() == 64 (gap [96..192) is blocked by tail=96!), wait: 256 - (256+96 - 96) = 0!
        assert!(!ring.has_headroom(64, 16));
        assert!(stage_bytes_into_ring_or_fallback(Some(&ring), &bytes64, 16, &stats).is_none());

        let snap = stats.snapshot(Some(&ring));
        assert_eq!(snap.staged_allocs, 3);
        assert_eq!(snap.staged_bytes, 288);
        assert_eq!(snap.fallback_low_headroom, 2);
        assert_eq!(snap.fallback_unavailable, 1);
        assert_eq!(snap.ring_capacity, 256);
        assert_eq!(snap.ring_free_bytes, 0);

        // Oversized batch returns RebarAllocError::Oversized with exact capacity.
        let mut enc = PatchBatchEncoder::new();
        enc.begin();
        for i in 0..20u32 {
            enc.push(PatchRecord::new_direct(i, i, 1));
        }
        let params = PatchDispatchParams {
            dst_table_count: 1024,
            null_phys_slot: 770_622,
            src_table_count: 0,
            dst_meta_count: 0,
            dispatch_flags: 0,
        };
        assert!(matches!(
            enc.encode_into_ring(&ring, &params),
            Err(RebarAllocError::Oversized {
                size: 320,
                capacity: 256
            })
        ));
    }

    #[test]
    fn dirty_ring_overflow_triggers_full_sync_recovery() {
        let ind = crate::descriptor::indirection::IndirectionTable::new_mock(256, 32, 770_622);
        ind.set_skip_cpu_mirror_for_test(true);
        let ring = MirrorDirtyRing::new();
        let mut enc = PatchBatchEncoder::new();

        let (p0, _) = ind.alloc_phys(3).unwrap();
        let (p1, _) = ind.alloc_phys(17).unwrap();
        ind.publish(3, p0);
        ring.record_dirty(3);
        ind.publish(17, p1);
        ring.record_dirty(17);
        // Simulate overflow past RING_LEN while CPU mirror writes were skipped.
        for i in 0..(super::super::RING_LEN as u32 + 32) {
            ring.record_dirty(i & 0x7F);
        }
        enc.begin();
        let drain = enc.drain_ring(&ring, |slot, epoch| {
            resolve_indirection_record(slot, ind.virtual_count(), ind.lookup(slot), epoch)
        });
        assert!(matches!(drain, DirtyDrain::Overflow { .. }));
        assert!(enc.overflowed());
        ind.request_full_sync();
        assert!(ind.take_full_sync());
        assert_eq!(ind.full_sync_to_mapped(), 18);

        let mut synced = vec![0u32; 257];
        ind.fill_full_sync_slice(&mut synced, ind.active_sync_count());
        assert_eq!(synced[3], p0);
        assert_eq!(synced[17], p1);
        assert_eq!(synced[0], 770_622);
        assert_eq!(synced[256], 770_622);
    }

    #[test]
    fn single_writer_guard_blocks_dual_writer_gpu_overwrite() {
        assert!(!should_gpu_patch_heap(false, false));
        assert!(should_gpu_patch_heap(true, false));
        assert!(should_gpu_patch_heap(false, true));
        assert!(should_gpu_patch_heap(true, true));

        // Simulate CPU-owned `IndirectionTable` (`skip_cpu=false, sync_meta=false`):
        // slot 7 is retired (queuing a null transition in the dirty ring) and then
        // immediately republished by CPU `write_volatile`. Because the single-writer
        // guard rejects `(false, false)`, no competing GPU null-overwrite is drained
        // or dispatched against the CPU-mirrored buffer.
        let ind = crate::descriptor::indirection::IndirectionTable::new_mock(64, 16, 770_622);
        let ring = MirrorDirtyRing::new();
        let mut enc = PatchBatchEncoder::new();

        let (p0, _) = ind.alloc_phys(7).unwrap();
        ind.publish(7, p0);
        ring.record_dirty(7);
        assert_eq!(ind.retire(7, 1), Some(p0));
        ring.record_dirty(7);
        let (p1, _) = ind.alloc_phys(7).unwrap();
        ind.publish(7, p1);
        ring.record_dirty(7);

        let sync_meta = false;
        if should_gpu_patch_heap(ind.skip_cpu_mirror(), sync_meta) {
            enc.begin();
            let _ = enc.drain_ring(&ring, |slot, epoch| {
                resolve_indirection_record(slot, ind.virtual_count(), ind.lookup(slot), epoch)
            });
        }
        assert!(enc.is_empty());
        assert_eq!(ind.lookup(7), Some(p1));
        assert_eq!(ind.read_gpu_entry(7), p1);
    }

    #[test]
    fn reclaimed_slot_with_zero_meta_emits_explicit_zero_reset_record() {
        let rec = resolve_indirection_record_with_meta(
            21,
            128,
            Some(4),
            Some(0),
            64,
            15,
        )
        .unwrap();
        assert_eq!(rec.dst_slot, 21);
        assert_eq!(rec.src_or_phys(), 4);
        assert_eq!(rec.flags(), PATCH_FLAG_WRITE_META | PATCH_FLAG_META_AT_PHYS);
        assert_eq!(rec.meta, 0);

        let stats = PatcherStats::default();
        stats.dispatches.store(3, Ordering::Relaxed);
        stats.slots.store(42, Ordering::Relaxed);
        stats.rebar_ring_hits.store(3, Ordering::Relaxed);
        stats.full_syncs.store(1, Ordering::Relaxed);
        stats.cpu_writes_skipped.store(100, Ordering::Relaxed);
        let snap = stats.snapshot();
        assert_eq!(snap.dispatches, 3);
        assert_eq!(snap.slots, 42);
        assert_eq!(snap.rebar_ring_hits, 3);
        assert_eq!(snap.full_syncs, 1);
        assert_eq!(snap.cpu_writes_skipped, 100);
    }

    #[test]
    fn rebar_ring_reclaim_completed_tdr_and_monotonic_fence() {
        assert_eq!(sanitize_fence_completed(0), 0);
        assert_eq!(sanitize_fence_completed(42), 42);
        assert_eq!(sanitize_fence_completed(u64::MAX), 0);

        let ring = RebarRing::new_mock(256, 0x30_0000).unwrap();
        let _ = ring.alloc(64, 16).unwrap();
        ring.commit_fence(10);
        let _ = ring.alloc(64, 16).unwrap();
        ring.commit_fence(12);
        assert_eq!(ring.last_committed_fence(), 12);
        assert_eq!(ring.free_bytes(), 128);

        // `u64::MAX` TDR sentinel MUST reclaim 0 bytes and 0 spans!
        assert_eq!(ring.reclaim_completed_spans(u64::MAX), (0, 0));
        assert_eq!(ring.reclaim_completed(u64::MAX), 0);
        assert_eq!(ring.free_bytes(), 128);
        assert_eq!(ring.last_completed_fence(), 0);

        // Reclaim fence 10 frees exactly span 1 (64 B, 1 span).
        assert_eq!(ring.reclaim_completed_spans(10), (64, 1));
        assert_eq!(ring.last_completed_fence(), 10);
        assert_eq!(ring.free_bytes(), 192);

        // Stale non-monotonic completed value (5 < 10) never regresses completion.
        assert_eq!(ring.reclaim_completed_spans(5), (0, 0));
        assert_eq!(ring.last_completed_fence(), 10);

        // Completing fence 12 drains the ring and resets head/tail to 0.
        assert_eq!(ring.reclaim_completed_spans(12), (64, 1));
        assert_eq!(ring.last_completed_fence(), 12);
        assert_eq!(ring.free_bytes(), 256);

        // Stale commit_fence(8) after completed=12 MUST clamp strictly above 12
        // so the newly allocated slot can never be reclaimed immediately.
        let _ = ring.alloc(32, 16).unwrap();
        ring.commit_fence(8);
        assert!(ring.last_committed_fence() > 12);
        assert_eq!(ring.reclaim_completed(12), 0);
        assert_eq!(ring.free_bytes(), 224);
        assert_eq!(ring.reclaim_completed(ring.last_committed_fence()), 32);
        assert_eq!(ring.free_bytes(), 256);
    }

    #[test]
    fn async_wait_tracker_elides_unchanged_epoch_and_handles_tdr() {
        let mut tracker = AsyncWaitTracker::default();
        assert_eq!(tracker.required_wait(0, 0), None);
        assert_eq!(tracker.required_wait(5, u64::MAX), None);

        // New async patch submission at epoch 5, fence 1 requires consumer Wait.
        tracker.record_submit(5, 1);
        assert_eq!(tracker.required_wait(5, 0), Some(1));
        // Repeated check at same epoch 5 after Wait already issued -> elided!
        assert_eq!(tracker.required_wait(5, 0), None);

        // New submission at epoch 6, fence 2 with `u64::MAX` TDR MUST NOT elide!
        tracker.record_submit(6, 2);
        assert_eq!(tracker.required_wait(6, u64::MAX), Some(2));
        // Already waited for fence 2 at epoch 6 -> elided!
        assert_eq!(tracker.required_wait(6, 0), None);

        // New submission at epoch 7, fence 3 already completed on GPU -> elided!
        tracker.record_submit(7, 3);
        assert_eq!(tracker.required_wait(7, 3), None);
        assert_eq!(tracker.required_wait(7, 2), None);
    }

    #[test]
    fn compute_queue_barriers_omit_all_shading_and_stats_track_v2() {
        let (pre_sb, pre_ab, pre_sa, pre_aa) = patch_pre_barrier_flags_compute();
        assert_eq!(pre_sb.0 & D3D12_BARRIER_SYNC_ALL_SHADING.0, 0);
        assert_ne!(pre_sb.0 & D3D12_BARRIER_SYNC_COMPUTE_SHADING.0, 0);
        assert_ne!(pre_sb.0 & D3D12_BARRIER_SYNC_COPY.0, 0);
        assert_ne!(pre_ab.0 & D3D12_BARRIER_ACCESS_COPY_DEST.0, 0);
        assert_eq!(pre_sa, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert_eq!(pre_aa, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);

        let (post_sb, post_ab, post_sa, post_aa) = patch_post_barrier_flags_compute();
        assert_eq!(post_sa.0 & D3D12_BARRIER_SYNC_ALL_SHADING.0, 0);
        assert_eq!(post_sb, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert_eq!(post_ab, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
        assert_ne!(post_sa.0 & D3D12_BARRIER_SYNC_COMPUTE_SHADING.0, 0);
        assert_ne!(post_sa.0 & D3D12_BARRIER_SYNC_COPY.0, 0);
        assert_ne!(post_aa.0 & D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0, 0);

        let s = PatcherV2Stats::default();
        s.dispatches.store(4, Ordering::Relaxed);
        s.slots_patched.store(128, Ordering::Relaxed);
        s.waits_elided.store(9, Ordering::Relaxed);
        s.coalesced_skips.store(6, Ordering::Relaxed);
        s.frame_boundary_dispatches.store(2, Ordering::Relaxed);
        s.rebar_reclaims.store(3, Ordering::Relaxed);
        s.fallbacks.store(1, Ordering::Relaxed);
        assert_eq!(
            s.snapshot(),
            PatcherV2Telemetry {
                patcher_v2_dispatches: 4,
                patcher_v2_slots_patched: 128,
                patcher_v2_waits_elided: 9,
                patcher_v2_coalesced_skips: 6,
                patcher_v2_frame_boundary_dispatches: 2,
                patcher_v2_rebar_reclaims: 3,
                patcher_v2_fallbacks: 1,
            }
        );
    }

    #[test]
    fn coalesce_policy_and_frame_boundary_wait_tracker_prevent_bubbles() {
        let policy = PatchCoalescePolicy {
            min_dirty_slots: 16,
            max_deferred_submits: 4,
        };
        // Zero dirty slots without full-sync never dispatches.
        assert!(!should_dispatch_for_submit(0, false, false, 0, policy));
        assert!(!should_dispatch_for_submit(0, false, true, 10, policy));
        // Tiny burst deferred until threshold, max_deferred, full-sync, or frame boundary.
        assert!(!should_dispatch_for_submit(5, false, false, 0, policy));
        assert!(!should_dispatch_for_submit(15, false, false, 3, policy));
        assert!(should_dispatch_for_submit(16, false, false, 0, policy));
        assert!(should_dispatch_for_submit(1, false, false, 4, policy));
        assert!(should_dispatch_for_submit(1, false, true, 0, policy));
        assert!(should_dispatch_for_submit(0, true, false, 0, policy));
        // Threshold <= 1 flushes any non-empty burst immediately.
        let strict = PatchCoalescePolicy {
            min_dirty_slots: 1,
            max_deferred_submits: 0,
        };
        assert!(should_dispatch_for_submit(1, false, false, 0, strict));

        // Frame-boundary fire-and-forget submit records fence without advancing last_waited_fence.
        let mut tracker = AsyncWaitTracker::default();
        tracker.record_submit(10, 5);
        // Next submit sees fence 5 already finished -> wait elided!
        assert_eq!(tracker.required_wait_for_submitted(5), None);
        // New frame-boundary submit at fence 6 not yet done -> consumer waits once.
        tracker.record_submit(20, 6);
        assert_eq!(tracker.required_wait_for_submitted(5), Some(6));
        // Later deferred epoch (25 > 20) does NOT spuriously re-wait already-waited fence 6!
        assert_eq!(tracker.required_wait_for_submitted(5), None);
    }

    #[test]
    fn raw32_bypass_dispatch_encodes_exact_hlsl_abi() {
        let ring = RebarRing::new_mock(2048, 0x40_0000).unwrap();
        let raw = [
            crate::descriptor::indirection::RawDesc32::new_entry(
                0x1234_5678_9ABC,
                4096,
                77,
                crate::descriptor::indirection::BYPASS_KIND_BUFFER,
                0x0A,
                16,
            ),
            crate::descriptor::indirection::RawDesc32::null(),
        ];
        let reqs = [(5u32, 0u32, Some(32u32)), (6u32, 1u32, None)];
        let (encoded, raw_va) = GpuDescriptorPatcher::encode_raw32_bypass_into_ring(
            &ring,
            &raw,
            &reqs,
            128,
            770_622,
            64,
            99,
        )
        .unwrap()
        .unwrap();
        assert_eq!(raw_va, 0x40_0000);
        assert_eq!(encoded.constants.dispatch_flags, PATCH_DISPATCH_RAW32_REBAR);
        assert_eq!(encoded.constants.src_table_count, 2);
        assert_eq!(encoded.constants.dst_table_count, 128);
        assert_eq!(encoded.constants.dst_meta_count, 64);
        assert_eq!(encoded.record_count, 2);
        assert_eq!(encoded.groups_x, 1);

        let store = ring._mock_store.as_ref().unwrap();
        // Record 0 starts immediately after 2 x 32 B raw descriptors (offset 64).
        let r0_dst = u32::from_le_bytes(store[64..68].try_into().unwrap());
        let r0_sf = u32::from_le_bytes(store[68..72].try_into().unwrap());
        let r0_meta = u32::from_le_bytes(store[72..76].try_into().unwrap());
        assert_eq!(r0_dst, 5);
        assert_eq!(
            r0_sf,
            ((PATCH_FLAG_DECODE_RAW32 | PATCH_FLAG_WRITE_META) as u32) << PATCH_FLAGS_SHIFT
        );
        assert_eq!(r0_meta, 32);

        // Verify meta_seen reuse across repeated calls keeps capacity and catches conflicts.
        let mut enc = PatchBatchEncoder::new();
        enc.begin();
        enc.push(PatchRecord::new_direct(1, 10, 1).with_meta_at_phys(5));
        enc.push(PatchRecord::new_direct(2, 10, 2).with_meta_at_phys(6));
        assert!(enc.has_meta_slot_conflict());
        let cap = enc.meta_seen.capacity();
        assert!(cap > 0);
        enc.begin();
        enc.push(PatchRecord::new_direct(1, 10, 3).with_meta_at_phys(5));
        enc.push(PatchRecord::new_direct(2, 11, 4).with_meta_at_phys(6));
        assert!(!enc.has_meta_slot_conflict());
        assert_eq!(enc.meta_seen.capacity(), cap);
    }

    #[test]
    fn collected_patch_work_clear_retains_vec_capacity() {
        let mut work = CollectedPatchWork::default();
        work.pending_more.reserve(4);
        work.full_syncs.reserve(2);
        work.fallback_uploads.reserve(3);
        work.max_epoch = 42;
        work.escalations = 7;
        let (pm_cap, fs_cap, fu_cap) = (
            work.pending_more.capacity(),
            work.full_syncs.capacity(),
            work.fallback_uploads.capacity(),
        );
        work.clear();
        assert_eq!(work.max_epoch, 0);
        assert_eq!(work.escalations, 0);
        assert_eq!(work.pending_more.capacity(), pm_cap);
        assert_eq!(work.full_syncs.capacity(), fs_cap);
        assert_eq!(work.fallback_uploads.capacity(), fu_cap);
    }

    #[test]
    fn legacy_patch_routing_skips_native_grc_flush_unless_full_sync() {
        assert!(!should_route_legacy_patch(true, 12, false));
        assert!(should_route_legacy_patch(true, 0, true));
        assert!(should_route_legacy_patch(false, 1, false));
        assert!(!should_route_legacy_patch(false, 0, false));
        let _ = patcher_v2_legacy_path_ready();
    }
}
