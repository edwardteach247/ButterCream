//! `LARP_KEPT_SWEEP=1` (off by default): stale constant and buffer slots let
//! go of the host resource they pin once every live recording list has ended,
//! so the card reclaims VRAM of released buffers (`40-delusion 7a6a4b4` /
//! `larpcity/larp#905`, GPL-3.0-or-later).
//!
//! Fitted to ButterCreme's 8 typed buffer null kinds (`RAW/FLOAT/UINT/SINT`
//! SRV/UAV), `slotfree` `buffer_slot_held` guard, `IndirectionTable` virtual-to-
//! physical mapping, `KeptSlots`, and `made_ready` bitmap. Texture and
//! acceleration-structure slots are never swept.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// Whether `LARP_KEPT_SWEEP` is on (read once; default OFF).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_KEPT_SWEEP").is_ok_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "on" | "true" | "yes"
            )
        });
        if on {
            tracing::info!(
                "LARP_KEPT_SWEEP=1: slots of released buffers let go of them (larpcity/larp #905)"
            );
        }
        on
    })
}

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

/// Once a second, before a submission starts (`crate::host::sweep`).
pub(crate) fn sweep() {
    if !on() {
        return;
    }
    static LAST_ENDED: AtomicU64 = AtomicU64::new(0);
    static PENDING: Mutex<Option<(u64, Vec<u32>)>> = Mutex::new(None);
    static SWEPT: AtomicU64 = AtomicU64::new(0);
    static TOLD: AtomicU64 = AtomicU64::new(0);
    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    if pending.is_none() {
        let ended = super::ended_count();
        if ended == LAST_ENDED.swap(ended, Ordering::Relaxed) {
            return;
        }
        let generations: Vec<u32> = super::VIEWS
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .list
            .iter()
            .map(|&(_, g)| g)
            .collect();
        *pending = Some((super::stage::order_serial(), generations));
    }
    if !pending
        .as_ref()
        .is_some_and(|&(stamp, _)| super::stage::order_passed(stamp))
    {
        return;
    }
    let Some((_, generations)) = pending.take() else {
        return;
    };
    drop(pending);
    let heaps = super::SHADER_HEAPS
        .read()
        .unwrap_or_else(|e| e.into_inner());
    let mut swept = 0usize;
    for &(start, _, at, _) in heaps.iter() {
        // SAFETY: a heap listed in `SHADER_HEAPS` stays alive while the read lock is held.
        let heap = unsafe { &*(at as *const super::Heap) };
        if let (false, Some(Some(host)), Some(step)) = (
            heap.samplers(),
            heap.host.get(),
            super::increment(heap.desc.kind),
        ) {
            swept += host.sweep_stale_kept(start, u64::from(step), &generations);
        }
    }
    drop(heaps);
    let total = SWEPT.fetch_add(swept as u64, Ordering::Relaxed) + swept as u64;
    let now = crate::host::now_ms();
    if total > 0 && now >= TOLD.load(Ordering::Relaxed) + 60_000 {
        TOLD.store(now, Ordering::Relaxed);
        tracing::info!(
            total,
            "LARP_KEPT_SWEEP: slots of released buffers let go of so far"
        );
    }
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
