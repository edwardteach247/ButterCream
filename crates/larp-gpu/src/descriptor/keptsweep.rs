//! Stale-generation helper for `<= 12 GiB` VRAM `frame_reset` `KeptSlots` sweeps:
//! stale constant and buffer slots let go of the host resource they pin once
//! every live recording list has ended (`40-delusion 7a6a4b4` / `larpcity/larp#905`,
//! GPL-3.0-or-later).
//!
//! Fitted to ButterCream's 8 typed buffer null kinds (`RAW/FLOAT/UINT/SINT`
//! SRV/UAV), `slotfree` `buffer_slot_held` guard, `IndirectionTable` virtual-to-
//! physical mapping, `KeptSlots`, and `made_ready` bitmap. Texture and
//! acceleration-structure slots are never swept.

/// Whether a slot's `made` record key (`generation << 32 | index`) names a
/// `VIEWS` table entry whose generation in `generations` has since advanced.
pub(super) fn stale(made: u64, generations: &[u32]) -> bool {
    if made == 0 || made == u64::from(u32::MAX) || made == u64::MAX {
        return false;
    }
    let (i, generation) = (made as u32, (made >> 32) as u32);
    generation >> super::KIND_SHIFT == 0
        && generations
            .get(i as usize)
            .is_some_and(|&now| now != generation)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(i: u32, generation: u32) -> u64 {
        u64::from(generation) << 32 | u64::from(i)
    }

    #[test]
    fn only_entries_released_since_are_stale() {
        let generations = [1, 3, 5];
        assert!(!stale(0, &generations));
        assert!(!stale(u64::from(u32::MAX), &generations));
        assert!(!stale(u64::MAX, &generations));
        assert!(!stale(key(0, 1), &generations));
        assert!(!stale(key(1, 3), &generations));
        assert!(stale(key(1, 2), &generations));
        assert!(stale(key(2, 4), &generations));
        assert!(!stale(key(3, 1), &generations));
        for kind in 1..4 {
            assert!(!stale(
                key(1, kind << super::super::KIND_SHIFT | 2),
                &generations
            ));
        }
    }
}
