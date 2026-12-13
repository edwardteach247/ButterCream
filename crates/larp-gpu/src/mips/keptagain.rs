//! SLRU/2Q kept-mip thrash protection (`LARP_KEPT_AGAIN=1`, default ON; `=0` disables).
//!
//! Adapted from `larp-dilih` `2409bb1a` (ParkerMcI + Claude Opus 5.5, GPL-3.0-or-later):
//! a kept texture asked for again within [`AGAIN_MS`] of being dropped is promoted to a
//! bounded protected set (at most 3/4 of currently kept textures) for [`PROTECT_MS`] while
//! it stays in use. When it comes up for eviction, it is passed over (re-stamped as freshly
//! kept) up to once per eviction pass so hot working sets stop thrashing disk/detile/GPU
//! texture creation while budget trims still complete cleanly.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::host::FastMap;

/// A kept texture's identity: mip file path hash, texinfo index, first title level.
pub(super) type Key = (u32, u32, u32);

/// Re-asks within this window after drop earn protection.
const AGAIN_MS: u64 = 60_000;
/// Unused protected entries expire after this window.
const PROTECT_MS: u64 = 300_000;
/// Maximum fraction of kept textures that may be protected simultaneously.
pub(super) const PROTECTED_SHARE: (usize, usize) = (3, 4);
/// Hard cap on tracked names in each table; older half is pruned when hit.
const MOST_NAMES: usize = 65_536;

/// `LARP_KEPT_AGAIN` (default ON; `0`/`off`/`false`/`no` disables).
#[inline]
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !matches!(
            std::env::var("LARP_KEPT_AGAIN").map(|v| v.trim().to_ascii_lowercase()).as_deref(),
            Ok("0" | "off" | "false" | "no")
        );
        if on {
            tracing::info!(
                "LARP_KEPT_AGAIN=1: SLRU kept-mip thrash protection active (window {}s, ttl {}s, max {}/{})",
                AGAIN_MS / 1000,
                PROTECT_MS / 1000,
                PROTECTED_SHARE.0,
                PROTECTED_SHARE.1,
            );
        }
        on
    })
}

/// Monotonic milliseconds since first call.
#[inline]
pub(super) fn now_ms() -> u64 {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// Tracks recently dropped names and the protected SLRU set (guarded by `MIPS.lock()`).
pub(super) struct Guard {
    dropped: FastMap<Key, u64>,
    protected: FastMap<Key, u64>,
    /// Lower bound on the minimum timestamp present in `protected` (`u64::MAX` when empty).
    /// When `now.saturating_sub(oldest_protected) <= PROTECT_MS`, no entry can be expired,
    /// avoiding O(N) `protected.retain()` scans under `MIPS.lock()`.
    oldest_protected: u64,
}

impl Default for Guard {
    fn default() -> Self {
        Self {
            dropped: FastMap::default(),
            protected: FastMap::default(),
            oldest_protected: u64::MAX,
        }
    }
}

impl Guard {
    pub(super) fn dropped(&mut self, name: Key, now: u64) {
        add(DROPS, 1);
        self.protected.remove(&name);
        if self.protected.is_empty() {
            self.oldest_protected = u64::MAX;
        }
        if self.dropped.len() >= MOST_NAMES {
            prune(&mut self.dropped);
        }
        self.dropped.insert(name, now);
    }

    pub(super) fn asked(&mut self, name: Key, now: u64, limit: usize) {
        let Some(at) = self.dropped.remove(&name) else { return };
        add(AGAIN, 1);
        if now.saturating_sub(at) > AGAIN_MS {
            return;
        }
        add(AGAIN_SOON, 1);
        if self.protected.len() >= limit && now.saturating_sub(self.oldest_protected) > PROTECT_MS {
            let mut oldest = u64::MAX;
            self.protected.retain(|_, &mut last| {
                if now.saturating_sub(last) <= PROTECT_MS {
                    oldest = oldest.min(last);
                    true
                } else {
                    false
                }
            });
            self.oldest_protected = oldest;
        }
        if self.protected.len() < limit.min(MOST_NAMES) {
            self.protected.insert(name, now);
            self.oldest_protected = self.oldest_protected.min(now);
        }
    }

    pub(super) fn found(&mut self, name: Key, now: u64) {
        if let Some(last) = self.protected.get_mut(&name) {
            *last = now;
            self.oldest_protected = self.oldest_protected.min(now);
        }
    }

    #[inline]
    pub(super) fn is_protected_live(&mut self, name: Key, now_fn: impl FnOnce() -> u64) -> bool {
        let Some(&last) = self.protected.get(&name) else { return false };
        let now = now_fn();
        if now.saturating_sub(last) > PROTECT_MS {
            self.protected.remove(&name);
            if self.protected.is_empty() {
                self.oldest_protected = u64::MAX;
            }
            return false;
        }
        true
    }

    #[inline]
    pub(super) fn has_expired(&self, now: u64) -> bool {
        now.saturating_sub(self.oldest_protected) > PROTECT_MS
    }

    #[allow(dead_code)]
    pub(super) fn pass_over(&mut self, name: Key, bytes: u64, now: u64) -> bool {
        let Some(&last) = self.protected.get(&name) else { return false };
        if now.saturating_sub(last) > PROTECT_MS {
            self.protected.remove(&name);
            if self.protected.is_empty() {
                self.oldest_protected = u64::MAX;
            }
            return false;
        }
        add(CHANCES, 1);
        add(CHANCE_BYTES, bytes);
        true
    }

    #[cfg(test)]
    fn holding(&self) -> usize {
        self.protected.len()
    }
}

#[inline]
pub(super) fn limit(kept: usize) -> usize {
    kept * PROTECTED_SHARE.0 / PROTECTED_SHARE.1
}

fn prune(map: &mut FastMap<Key, u64>) {
    let mut times: Vec<u64> = map.values().copied().collect();
    let mid = times.len() / 2;
    let (_, &mut cut, _) = times.select_nth_unstable(mid);
    let before = map.len();
    map.retain(|_, &mut at| at >= cut);
    if map.len() == before {
        map.clear();
    }
}

const DROPS: usize = 0;
const AGAIN: usize = 1;
const AGAIN_SOON: usize = 2;
const CHANCES: usize = 3;
const CHANCE_BYTES: usize = 4;
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

fn add(at: usize, n: u64) {
    COUNTS[at].fetch_add(n, Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: Key = (1, 2, 0);
    const B: Key = (3, 4, 1);

    #[test]
    fn re_asked_within_window_is_protected_until_ttl_expires() {
        let mut g = Guard::default();
        g.dropped(A, 1_000);
        g.asked(A, 5_000, 10);
        assert_eq!(g.holding(), 1);
        assert!(g.pass_over(A, 1 << 20, 6_000));
        g.found(A, 100_000);
        assert!(g.pass_over(A, 0, 100_000 + PROTECT_MS));
        assert!(!g.pass_over(A, 0, 100_001 + PROTECT_MS));
        assert_eq!(g.holding(), 0);
    }

    #[test]
    fn late_or_first_ask_not_protected_and_bound_enforced() {
        let mut g = Guard::default();
        g.dropped(A, 0);
        g.asked(A, AGAIN_MS + 1, 10);
        assert!(!g.pass_over(A, 0, AGAIN_MS + 2));
        g.asked(B, 10, 10);
        assert!(!g.pass_over(B, 0, 11));
        for i in 0..5u32 {
            g.dropped((i, 0, 0), 0);
            g.asked((i, 0, 0), 10, 3);
        }
        assert_eq!(g.holding(), 3);
        assert!(!g.pass_over((4, 0, 0), 0, 20));
    }
}
