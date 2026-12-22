//! Clean-room ray-tracing CPU & lock fast paths (`W14C-10`, clean-room from
//! `83-vividia 8289d27`, gated by `LARP_RT_OPT_TRIO`, default ON unless
//! `0|off|false|no`).
//!
//! ButterCream already ships `prebuild_cache_get` / `prebuild_cache_put` in
//! `rt.rs`, so this module provides the remaining three orthogonal fast paths:
//!
//! 1. **KEPT_PLACE** — reuses a standing acceleration structure's validated
//!    `BlockRange` + sparse `Span` when rebuilding at the same destination
//!    address and size `<= range`, skipping the title BVH arena lock and
//!    duplicate span lookup.
//! 2. **ONE_READ** — thread-local contiguous read window (`24 B` RT header /
//!    `56 B` geometry descriptor) backed by a single VEH-protected
//!    `read_title_known` copy so repeated field reads inside a scope never
//!    issue redundant per-field memory probes.
//! 3. **SAID_LOCAL** — fixed 16-entry per-thread FNV-1a hash ring per channel
//!    ([`SAID_BOUND`], [`SAID_UNBUILT`]) ahead of the shared `SAID` mutex so
//!    alternating shaders never thrash the global lock.

use std::cell::RefCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

pub(super) const SAID_BOUND: usize = 0;
pub(super) const SAID_UNBUILT: usize = 1;
const SAID_RING_LEN: usize = 16;

const MAX_WINDOW_LEN: usize = 64;

static KEPT_HITS: AtomicU64 = AtomicU64::new(0);
static ONE_READ_HITS: AtomicU64 = AtomicU64::new(0);
static SAID_LOCAL_HITS: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(super) fn parse_enabled(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Returns whether the clean-room RT opt trio is enabled (`LARP_RT_OPT_TRIO`, default ON).
#[inline]
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_enabled(std::env::var("LARP_RT_OPT_TRIO").ok().as_deref());
        if !on {
            tracing::info!("host ray tracing: LARP_RT_OPT_TRIO=0 (kept_place / one_read / said_local off)");
        }
        on
    })
}

/// Notes a `KEPT_PLACE` hit where a standing placement satisfied `(dest, need)` without
/// locking the title BVH arena.
#[inline]
pub(super) fn note_kept_hit() {
    KEPT_HITS.fetch_add(1, Ordering::Relaxed);
}

#[derive(Clone, Copy)]
struct Window {
    base: u64,
    len: usize,
    bytes: [u8; MAX_WINDOW_LEN],
}

impl Window {
    const EMPTY: Self = Self {
        base: 0,
        len: 0,
        bytes: [0u8; MAX_WINDOW_LEN],
    };

    #[inline]
    fn get<T: Copy>(&self, at: u64) -> Option<T> {
        let size = size_of::<T>();
        if self.len == 0 || at < self.base {
            return None;
        }
        let off = (at - self.base) as usize;
        let end = off.checked_add(size)?;
        if end > self.len {
            return None;
        }
        // SAFETY: `off..end` is verified in-bounds of `self.bytes` and `read_unaligned` handles alignment.
        Some(unsafe { self.bytes.as_ptr().add(off).cast::<T>().read_unaligned() })
    }
}

thread_local! {
    static WINDOW: RefCell<Window> = const { RefCell::new(Window::EMPTY) };
    static SAID_RINGS: RefCell<[[u64; SAID_RING_LEN]; 2]> = const { RefCell::new([[0u64; SAID_RING_LEN]; 2]) };
}

/// RAII guard restoring the previous thread-local read window on drop.
pub(super) struct WindowGuard {
    prev: Window,
    active: bool,
}

impl Drop for WindowGuard {
    fn drop(&mut self) {
        if self.active {
            WINDOW.with(|w| *w.borrow_mut() = self.prev);
        }
    }
}

/// Opens a contiguous VEH-safe read window over `[at, at + len)` (`len <= 64`).
/// Falls back cleanly to a no-op guard when disabled or unreadable.
pub(super) fn open_window(at: u64, len: usize) -> WindowGuard {
    if !enabled() || at == 0 || len == 0 || len > MAX_WINDOW_LEN {
        return WindowGuard { prev: Window::EMPTY, active: false };
    }
    let mut next = Window::EMPTY;
    if crate::host::read_title_known(at as *const u8, &mut next.bytes[..len]) {
        next.base = at;
        next.len = len;
        let prev = WINDOW.with(|w| {
            let mut slot = w.borrow_mut();
            let old = *slot;
            *slot = next;
            old
        });
        WindowGuard { prev, active: true }
    } else {
        WindowGuard { prev: Window::EMPTY, active: false }
    }
}

/// Attempts to satisfy a typed read at `at` from the active thread-local contiguous window.
#[inline]
pub(super) fn read_windowed<T: Copy>(at: u64) -> Option<T> {
    if !enabled() || at == 0 {
        return None;
    }
    let got = WINDOW.with(|w| w.borrow().get::<T>(at));
    if got.is_some() {
        ONE_READ_HITS.fetch_add(1, Ordering::Relaxed);
    }
    got
}

/// 64-bit non-zero FNV-1a digest for `SAID_LOCAL` deduplication.
#[inline]
pub(super) fn hash_name(name: &str) -> u64 {
    let mut v = 0xcbf2_9ce4_8422_2325u64;
    for b in name.as_bytes() {
        v ^= u64::from(*b);
        v = v.wrapping_mul(0x1000_0000_01b3);
    }
    v | 1
}

/// Checks whether `hash` was already logged on this thread for `channel`
/// (`SAID_BOUND` or `SAID_UNBUILT`). Returns `true` on a local hit.
#[inline]
pub(super) fn said_local_hit(channel: usize, digest: u64) -> bool {
    if !enabled() || channel >= 2 || digest == 0 {
        return false;
    }
    let hit = SAID_RINGS.with(|r| r.borrow()[channel].contains(&digest));
    if hit {
        SAID_LOCAL_HITS.fetch_add(1, Ordering::Relaxed);
    }
    hit
}

/// Records `digest` into the thread-local 16-entry ring for `channel`.
#[inline]
pub(super) fn record_said_local(channel: usize, digest: u64) {
    if !enabled() || channel >= 2 || digest == 0 {
        return;
    }
    let slot = (digest as usize) & (SAID_RING_LEN - 1);
    SAID_RINGS.with(|r| {
        r.borrow_mut()[channel][slot] = digest;
    });
}

/// Diagnostic snapshot of `(kept_place_hits, one_read_hits, said_local_hits)`.
#[allow(dead_code)]
pub(super) fn counters() -> (u64, u64, u64) {
    (
        KEPT_HITS.load(Ordering::Relaxed),
        ONE_READ_HITS.load(Ordering::Relaxed),
        SAID_LOCAL_HITS.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_flag_defaults_on_and_honors_off_values() {
        assert!(parse_enabled(None));
        assert!(parse_enabled(Some("")));
        assert!(parse_enabled(Some("1")));
        assert!(!parse_enabled(Some("0")));
        assert!(!parse_enabled(Some("off")));
        assert!(!parse_enabled(Some("FALSE")));
        assert!(!parse_enabled(Some("no")));
    }

    #[test]
    fn window_reads_subfields_and_rejects_out_of_bounds() {
        let mut w = Window::EMPTY;
        let words: [u32; 6] = [1, 2, 3, 4, 5, 6];
        let src = words.as_ptr().cast::<u8>();
        // SAFETY: `words` is 24 valid bytes on the stack.
        unsafe { std::ptr::copy_nonoverlapping(src, w.bytes.as_mut_ptr(), 24) };
        w.base = 0x1000;
        w.len = 24;
        assert_eq!(w.get::<[u32; 6]>(0x1000), Some(words));
        assert_eq!(w.get::<u32>(0x1008), Some(3));
        assert_eq!(w.get::<u64>(0x1014), None);
        assert_eq!(w.get::<u32>(0x0FFC), None);
    }

    #[test]
    fn said_local_ring_keeps_multiple_alternating_hashes() {
        let a = hash_name("shader_a_1111");
        let b = hash_name("shader_b_2222");
        record_said_local(SAID_BOUND, a);
        record_said_local(SAID_BOUND, b);
        assert!(said_local_hit(SAID_BOUND, a));
        assert!(said_local_hit(SAID_BOUND, b));
        assert!(!said_local_hit(SAID_UNBUILT, a));
    }
}
