//! Opt-in pre-lock view resource preparation switches (both off by default):
//! - `LARP_TEX_BEFORE_LOCK=1`: materializes an unmade registry texture before
//!   acquiring the descriptor heap stripe lock, so `CreatePlacedResource` never
//!   stalls other threads sharing that stripe.
//! - `LARP_VIEW_OUTSIDE_LOCK=1`: fetches/creates non-registry view resources
//!   (shadow buffers, placed textures) before acquiring the stripe lock, keeping
//!   a thread-local tiny recency cache to skip repeated hints for hot keys.
//!
//! When unset/0, every check is a single cached `OnceLock` read with zero overhead.

use std::cell::RefCell;
use std::sync::OnceLock;

#[inline]
pub(crate) fn before_lock() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let v = std::env::var("LARP_TEX_BEFORE_LOCK").unwrap_or_default();
        let on = match v.trim().to_ascii_lowercase().as_str() {
            "" | "0" | "off" => false,
            "1" | "on" => true,
            other => {
                tracing::warn!(value = other, "LARP_TEX_BEFORE_LOCK: 0 or 1; anything else is off");
                false
            }
        };
        if on {
            tracing::info!("LARP_TEX_BEFORE_LOCK=1: materializing registry textures outside view stripe locks");
        }
        on
    })
}

#[inline]
pub(crate) fn outside_ahead() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let v = std::env::var("LARP_VIEW_OUTSIDE_LOCK").unwrap_or_default();
        let on = match v.trim().to_ascii_lowercase().as_str() {
            "" | "0" | "off" => false,
            "1" | "on" => true,
            other => {
                tracing::warn!(value = other, "LARP_VIEW_OUTSIDE_LOCK: 0 or 1; anything else is off");
                false
            }
        };
        if on {
            tracing::info!("LARP_VIEW_OUTSIDE_LOCK=1: pre-fetching view resources outside view stripe locks");
        }
        on
    })
}

// Tiny per-thread ring of recently pre-fetched record keys so hot repeated draw
// lookups don't redundantly fetch before taking the stripe lock.
const SEEN_LEN: usize = 64;

struct Seen {
    keys: [u64; SEEN_LEN],
    next: usize,
}

impl Seen {
    const fn new() -> Self {
        Self { keys: [0; SEEN_LEN], next: 0 }
    }

    fn contains(&self, key: u64) -> bool {
        key != 0 && self.keys.contains(&key)
    }

    fn record(&mut self, key: u64) {
        if key == 0 {
            return;
        }
        self.keys[self.next] = key;
        self.next = (self.next + 1) & (SEEN_LEN - 1);
    }
}

thread_local! {
    static SEEN: RefCell<Seen> = const { RefCell::new(Seen::new()) };
}

pub(crate) fn ahead_seen(key: u64) -> bool {
    SEEN.with(|s| s.borrow().contains(key))
}

pub(crate) fn ahead_remember(key: u64) {
    SEEN.with(|s| s.borrow_mut().record(key));
}
