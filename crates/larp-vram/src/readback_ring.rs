//! Explicit fence-tagged `READBACK` ring slot tracker (`FN2-MEM.6`).

/// Sentinel slot index returned when every ring slot is still in flight and an
/// overflow scratch readback buffer was allocated without clobbering live slots.
pub const OVERFLOW_SLOT: usize = usize::MAX;

/// A single fence-tagged slot inside a [`ReadbackRing`].
#[derive(Clone)]
pub struct RingSlot<R> {
    pub resource: R,
    /// Submission/fence tag that last scheduled a GPU write into this slot.
    pub fence: u64,
    /// Byte offset inside the slot's backing allocation (`0` for dedicated buffers).
    pub offset: u64,
    /// Capacity in bytes.
    pub capacity: u64,
    /// True while a GPU copy targeting this slot has not yet retired.
    pub in_flight: bool,
}

/// Summary snapshot of a single [`ReadbackRing`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RingStats {
    pub slots: usize,
    pub in_flight: usize,
    pub wraps: u64,
    pub retired: u64,
    pub allocated: u64,
    pub overflows: u64,
}

/// Aggregate always-on `FN2-MEM.6` ring statistics across all readback rings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RingTotals {
    pub reused: u64,
    pub wraps: u64,
    pub retired: u64,
    pub overflows: u64,
    pub promoted_buffers: u64,
    pub promoted_bytes: u64,
    pub demoted_conflicts: u64,
}

/// Explicit fence-tagged `READBACK` ring managing up to `max_slots` reusable
/// readback slots with deterministic wrap, retire, and overflow tracking.
pub struct ReadbackRing<R> {
    slots: Vec<RingSlot<R>>,
    cursor: usize,
    max_slots: usize,
    wraps: u64,
    retired: u64,
    allocated: u64,
    overflows: u64,
}

impl<R: Clone> ReadbackRing<R> {
    pub fn new(max_slots: usize) -> Self {
        Self {
            slots: Vec::new(),
            cursor: 0,
            max_slots: max_slots.max(1),
            wraps: 0,
            retired: 0,
            allocated: 0,
            overflows: 0,
        }
    }

    /// Marks every in-flight slot whose `fence <= completed_fence` as retired/reusable.
    pub fn retire(&mut self, completed_fence: u64) -> usize {
        let mut newly_retired = 0usize;
        for slot in &mut self.slots {
            if slot.in_flight && slot.fence <= completed_fence {
                slot.in_flight = false;
                newly_retired += 1;
            }
        }
        self.retired += newly_retired as u64;
        newly_retired
    }

    /// Acquires a free ring slot tagged with `tag` after retiring slots whose
    /// `fence <= completed_fence`. Returns `(slot_idx, resource, freshly_allocated, wrapped)`.
    /// When every slot up to `max_slots` is still in flight, allocates an overflow
    /// scratch resource tagged with [`OVERFLOW_SLOT`] instead of overwriting live data.
    pub fn acquire(
        &mut self,
        tag: u64,
        completed_fence: u64,
        capacity: u64,
        alloc: impl FnOnce() -> Option<R>,
    ) -> Option<(usize, R, bool, bool)> {
        self.retire(completed_fence);
        let len = self.slots.len();
        if len > 0 {
            let prev_cursor = self.cursor % len;
            for step in 0..len {
                let idx = (prev_cursor + step) % len;
                if !self.slots[idx].in_flight && self.slots[idx].capacity >= capacity {
                    let wrapped = idx < prev_cursor
                        || (prev_cursor == 0 && step == 0 && self.allocated > 0);
                    let slot = &mut self.slots[idx];
                    slot.fence = tag;
                    slot.in_flight = true;
                    let resource = slot.resource.clone();
                    self.cursor = (idx + 1) % len;
                    if wrapped {
                        self.wraps += 1;
                    }
                    return Some((idx, resource, false, wrapped));
                }
            }
        }
        if len < self.max_slots {
            let resource = alloc()?;
            let idx = len;
            self.slots.push(RingSlot {
                resource: resource.clone(),
                fence: tag,
                offset: 0,
                capacity,
                in_flight: true,
            });
            self.cursor = (idx + 1) % self.max_slots;
            self.allocated += 1;
            return Some((idx, resource, true, false));
        }
        let resource = alloc()?;
        self.overflows += 1;
        Some((OVERFLOW_SLOT, resource, true, false))
    }

    /// Immediately retires `slot_idx` once `land()` unmaps or `not_recorded()` cancels `tag`.
    pub fn mark_landed(&mut self, slot_idx: usize, tag: u64) -> bool {
        if slot_idx < self.slots.len() {
            let slot = &mut self.slots[slot_idx];
            if slot.in_flight && slot.fence == tag {
                slot.in_flight = false;
                self.retired += 1;
                return true;
            }
        }
        false
    }

    pub fn stats(&self) -> RingStats {
        RingStats {
            slots: self.slots.len(),
            in_flight: self.slots.iter().filter(|s| s.in_flight).count(),
            wraps: self.wraps,
            retired: self.retired,
            allocated: self.allocated,
            overflows: self.overflows,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_acquires_wraps_retires_and_overflows_without_clobbering() {
        let mut ring = ReadbackRing::new(2);
        let mut next_id = 1u32;
        let mut make = || {
            let id = next_id;
            next_id += 1;
            Some(id)
        };

        let (s0, r0, fresh0, w0) = ring.acquire(10, 0, 256, &mut make).unwrap();
        assert_eq!((s0, r0, fresh0, w0), (0, 1, true, false));
        let (s1, r1, fresh1, w1) = ring.acquire(11, 0, 256, &mut make).unwrap();
        assert_eq!((s1, r1, fresh1, w1), (1, 2, true, false));

        // Both slots in flight -> overflow scratch, live slots untouched.
        let (so, ro, fresho, wo) = ring.acquire(12, 0, 256, &mut make).unwrap();
        assert_eq!((so, ro, fresho, wo), (OVERFLOW_SLOT, 3, true, false));
        assert_eq!(ring.stats().overflows, 1);
        assert_eq!(ring.stats().in_flight, 2);

        // Retiring fence 10 frees slot 0 cleanly and wraps on reuse.
        let (s2, r2, fresh2, w2) = ring.acquire(13, 10, 256, &mut make).unwrap();
        assert_eq!((s2, r2, fresh2, w2), (0, 1, false, true));
        assert_eq!(ring.stats().wraps, 1);
        assert_eq!(ring.stats().retired, 1);

        // Cancelling wrong tag is a no-op; matching tag retires immediately.
        assert!(!ring.mark_landed(0, 10));
        assert!(ring.mark_landed(0, 13));
        assert_eq!(ring.stats().in_flight, 1);
        assert_eq!(ring.stats().retired, 2);
    }
}
