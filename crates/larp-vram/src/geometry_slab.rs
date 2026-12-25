//! Interval deduplication index for immutable read-only streamed geometry
//! master pieces scoped by `pager` block generation (`FN2-MEM.2`).

use std::collections::HashMap;

/// Alignment unit (256 bytes) required for constant-buffer view aliases.
pub const GEOMETRY_UNIT: u64 = 256;

/// Immutable interval-dedup master entry scoped to a single `pager` block generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MasterEntry {
    pub address: u64,
    pub id: u64,
    pub system_start: usize,
    pub system_end: usize,
}

/// Reason a same-generation interval-dedup lookup missed an overlapping master.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DedupMiss {
    Partial,
    Reverse,
}

/// Pure probe result returned by [`GeometrySlabIndex::probe`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlabProbe {
    Ready { master: MasterEntry, view_address: u64 },
    Pending { master: MasterEntry },
    Miss(Option<DedupMiss>),
}

/// Returns `true` for GPU-writable buffer bind flags: UAV (`0x80`) or
/// copy-destination (`0x100`, covering `0x104`/`0x108`).
#[inline]
pub const fn is_gpu_writable_bind(bind: u16) -> bool {
    (bind & (0x80 | 0x100)) != 0
}

/// Returns `true` when an immutable placed/`Other` buffer with `bind` and `len`
/// is eligible to act as or alias onto a deduplicated master piece.
#[inline]
pub const fn is_interval_dedup_eligible_flags(immutable_kind: bool, bind: u16, len: usize) -> bool {
    immutable_kind && len > 0 && !is_gpu_writable_bind(bind)
}

/// Only pure-GPU placed vertex/index buffers (`bind == 1` VB without SRV bit-8,
/// `bind == 2` IB, or `bind == 3` VB|IB) may enter default-ON pure-GPU physical
/// RAM decommit.
#[inline]
pub const fn is_gpu_only_decommit_bind(bind: u16) -> bool {
    matches!(bind, 1 | 2 | 3)
}

/// Per-`pager`-block interval index of immutable read-only master geometry pieces.
#[derive(Clone, Debug, Default)]
pub struct GeometrySlabIndex {
    masters_by_gen: HashMap<u64, Vec<MasterEntry>>,
}

impl GeometrySlabIndex {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.masters_by_gen.is_empty()
    }

    #[inline]
    pub fn generation_count(&self) -> usize {
        self.masters_by_gen.len()
    }

    /// Registers an immutable master range `[system, system + len)` under `pager_block_gen`.
    pub fn register(
        &mut self,
        address: u64,
        id: u64,
        pager_block_gen: u64,
        system: usize,
        len: usize,
    ) {
        if pager_block_gen == 0 || len == 0 {
            return;
        }
        let Some(system_end) = system.checked_add(len) else {
            return;
        };
        let list = self.masters_by_gen.entry(pager_block_gen).or_default();
        if !list.iter().any(|e| e.address == address && e.id == id) {
            list.push(MasterEntry {
                address,
                id,
                system_start: system,
                system_end,
            });
        }
    }

    /// Unregisters a specific `(pager_block_gen, address, id)` master entry.
    pub fn unregister(&mut self, pager_block_gen: u64, address: u64, id: u64) {
        if pager_block_gen == 0 {
            return;
        }
        if let Some(list) = self.masters_by_gen.get_mut(&pager_block_gen) {
            list.retain(|e| !(e.address == address && e.id == id));
            if list.is_empty() {
                self.masters_by_gen.remove(&pager_block_gen);
            }
        }
    }

    /// Removes every master overlapping `[start, end)` (e.g. after mutable `filled()`).
    pub fn invalidate_overlapping(&mut self, start: usize, end: usize) {
        if start >= end || self.masters_by_gen.is_empty() {
            return;
        }
        self.masters_by_gen.retain(|_, list| {
            list.retain(|e| !(e.system_start < end && start < e.system_end));
            !list.is_empty()
        });
    }

    /// Probes `pager_block_gen` for a live immutable master covering `[system, system + len)`.
    ///
    /// `classify(entry)` returns:
    /// - `None` if `entry` is stale/ineligible/written/at-refcount-cap,
    /// - `Some(true)` if `entry` is uploaded and ready to alias immediately,
    /// - `Some(false)` if `entry` is pre-registered and still uploading.
    pub fn probe(
        &self,
        bind: u16,
        pager_block_gen: u64,
        system: usize,
        len: usize,
        mut classify: impl FnMut(MasterEntry) -> Option<bool>,
    ) -> SlabProbe {
        if pager_block_gen == 0 || len == 0 {
            return SlabProbe::Miss(None);
        }
        let Some(end) = system.checked_add(len) else {
            return SlabProbe::Miss(None);
        };
        let mut pending: Option<MasterEntry> = None;
        let mut saw_reverse = false;
        let mut saw_partial = false;
        if let Some(list) = self.masters_by_gen.get(&pager_block_gen) {
            for &e in list {
                if !(e.system_start < end && system < e.system_end) {
                    continue;
                }
                let Some(is_ready) = classify(e) else {
                    continue;
                };
                if e.system_start <= system && end <= e.system_end {
                    let delta = (system - e.system_start) as u64;
                    // CBV descriptor views (`bind & 0x04`) require 256-byte (`GEOMETRY_UNIT`) alignment.
                    if (bind & 0x04) != 0 && (delta & (GEOMETRY_UNIT - 1)) != 0 {
                        saw_partial = true;
                        continue;
                    }
                    if is_ready {
                        if let Some(view_address) = e.address.checked_add(delta) {
                            return SlabProbe::Ready { master: e, view_address };
                        }
                        return SlabProbe::Miss(None);
                    }
                    pending.get_or_insert(e);
                } else if system <= e.system_start && e.system_end <= end {
                    saw_reverse = true;
                } else {
                    saw_partial = true;
                }
            }
        }
        if let Some(master) = pending {
            return SlabProbe::Pending { master };
        }
        if saw_reverse {
            return SlabProbe::Miss(Some(DedupMiss::Reverse));
        }
        if saw_partial {
            return SlabProbe::Miss(Some(DedupMiss::Partial));
        }
        SlabProbe::Miss(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slab_index_dedups_subranges_guards_cbv_align_and_invalidates() {
        let mut idx = GeometrySlabIndex::new();
        idx.register(0x1000, 1, 7, 0x10_0000, 0x4000);
        // Exact match
        assert!(matches!(
            idx.probe(0x1, 7, 0x10_0000, 0x4000, |_| Some(true)),
            SlabProbe::Ready { view_address: 0x1000, .. }
        ));
        // Aligned CBV subrange
        assert!(matches!(
            idx.probe(0x4, 7, 0x10_0100, 0x200, |_| Some(true)),
            SlabProbe::Ready { view_address: 0x1100, .. }
        ));
        // Misaligned CBV subrange rejected as Partial
        assert_eq!(
            idx.probe(0x4, 7, 0x10_0080, 0x100, |_| Some(true)),
            SlabProbe::Miss(Some(DedupMiss::Partial))
        );
        // Super-range classified as Reverse
        assert_eq!(
            idx.probe(0x1, 7, 0x0F_FE00, 0x5000, |_| Some(true)),
            SlabProbe::Miss(Some(DedupMiss::Reverse))
        );
        // Pending upload
        assert!(matches!(
            idx.probe(0x2, 7, 0x10_0200, 0x400, |_| Some(false)),
            SlabProbe::Pending { .. }
        ));
        // Different epoch misses cleanly
        assert_eq!(
            idx.probe(0x1, 8, 0x10_0000, 0x1000, |_| Some(true)),
            SlabProbe::Miss(None)
        );
        // Overlapping invalidation removes master
        idx.invalidate_overlapping(0x10_2000, 0x10_2100);
        assert!(idx.is_empty());
        assert!(is_gpu_only_decommit_bind(1));
        assert!(!is_gpu_only_decommit_bind(9));
        assert!(is_interval_dedup_eligible_flags(true, 0x4, 256));
        assert!(!is_interval_dedup_eligible_flags(true, 0x104, 256));
    }
}
