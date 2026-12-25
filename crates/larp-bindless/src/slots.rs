//! Persistent 1:1 SM 6.6 `ResourceDescriptorHeap` / `SamplerDescriptorHeap`
//! slot table isolating streamed mip-swap epochs from `BUFFER_SEQ` (`W18C-1`).

use std::collections::HashMap;

/// Selects which shader-visible SM 6.6 descriptor heap owns a persistent 1:1 slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BindlessHeapKind {
    Resource,
    Sampler,
}

/// Persistent 1:1 binding record pairing a guest view/sampler identity directly
/// with one fixed SM 6.6 descriptor heap index.
///
/// Streamed mip-handle swaps bump `mip_epoch` in place while keeping both
/// `slot_index` and `buffer_seq` strictly unchanged (`W18C-1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PersistentBindlessSlot {
    pub view_key: u64,
    pub slot_index: u32,
    pub heap_kind: BindlessHeapKind,
    pub mip_epoch: u64,
    pub buffer_seq: u64,
}

/// Registry mapping guest view/sampler records 1:1 onto persistent SM 6.6 heap slots.
#[derive(Debug, Default)]
pub struct PersistentBindlessTable {
    by_view: HashMap<u64, PersistentBindlessSlot>,
    by_slot: HashMap<(BindlessHeapKind, u32), u64>,
}

impl PersistentBindlessTable {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.by_view.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.by_view.is_empty()
    }

    #[inline]
    pub fn lookup(&self, view_key: u64) -> Option<PersistentBindlessSlot> {
        self.by_view.get(&view_key).copied()
    }

    /// Assigns `preferred_slot` to `view_key` (or returns its existing 1:1 slot).
    /// Returns `None` if `view_key == 0` or `preferred_slot` is already owned by a
    /// different active `view_key` in the same heap.
    pub fn get_or_assign(
        &mut self,
        view_key: u64,
        heap_kind: BindlessHeapKind,
        preferred_slot: u32,
        mip_epoch: u64,
        buffer_seq: u64,
    ) -> Option<PersistentBindlessSlot> {
        if view_key == 0 {
            return None;
        }
        if let Some(existing) = self.by_view.get(&view_key).copied() {
            return Some(existing);
        }
        if self.by_slot.contains_key(&(heap_kind, preferred_slot)) {
            return None;
        }
        let slot = PersistentBindlessSlot {
            view_key,
            slot_index: preferred_slot,
            heap_kind,
            mip_epoch,
            buffer_seq,
        };
        self.by_view.insert(view_key, slot);
        self.by_slot.insert((heap_kind, preferred_slot), view_key);
        Some(slot)
    }

    /// Advances `mip_epoch` in place for `view_key`, leaving `slot_index` and
    /// `buffer_seq` untouched (`W18C-1`).
    pub fn update_mip_epoch(&mut self, view_key: u64, new_mip_epoch: u64) -> Option<u32> {
        let entry = self.by_view.get_mut(&view_key)?;
        if new_mip_epoch > entry.mip_epoch {
            entry.mip_epoch = new_mip_epoch;
        }
        Some(entry.slot_index)
    }

    /// Releases a persistent 1:1 binding when the title destroys the view/sampler.
    pub fn release(&mut self, view_key: u64) -> Option<PersistentBindlessSlot> {
        let removed = self.by_view.remove(&view_key)?;
        self.by_slot.remove(&(removed.heap_kind, removed.slot_index));
        Some(removed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn persistent_bindless_slots_stay_1to1_and_isolate_mip_epoch() {
        let mut tbl = PersistentBindlessTable::new();
        assert!(tbl.is_empty());
        let r0 = tbl
            .get_or_assign(0x1000, BindlessHeapKind::Resource, 12, 5, 100)
            .expect("assign resource slot 12");
        assert_eq!(r0.slot_index, 12);
        // Same numeric slot in Sampler heap is independent.
        let s0 = tbl
            .get_or_assign(0x2000, BindlessHeapKind::Sampler, 12, 5, 100)
            .expect("assign sampler slot 12");
        assert_eq!(s0.heap_kind, BindlessHeapKind::Sampler);
        // Distinct resource view cannot steal occupied slot 12.
        assert!(tbl.get_or_assign(0x3000, BindlessHeapKind::Resource, 12, 6, 100).is_none());
        // Zero key rejected.
        assert!(tbl.get_or_assign(0, BindlessHeapKind::Resource, 13, 6, 100).is_none());
        // Re-request returns existing persistent slot unchanged.
        assert_eq!(
            tbl.get_or_assign(0x1000, BindlessHeapKind::Resource, 99, 7, 101),
            Some(r0)
        );
        // Mip epoch updates in place without touching slot_index or buffer_seq (`W18C-1`).
        assert_eq!(tbl.update_mip_epoch(0x1000, 9), Some(12));
        let updated = tbl.lookup(0x1000).unwrap();
        assert_eq!(updated.slot_index, 12);
        assert_eq!(updated.mip_epoch, 9);
        assert_eq!(updated.buffer_seq, 100);
        // Release frees the slot for reuse.
        assert_eq!(tbl.release(0x1000).unwrap().slot_index, 12);
        assert!(tbl.get_or_assign(0x3000, BindlessHeapKind::Resource, 12, 10, 100).is_some());
        assert_eq!(tbl.len(), 2);
    }
}
