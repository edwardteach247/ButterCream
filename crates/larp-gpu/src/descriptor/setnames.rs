//! `LARP_VIEW_SHAPES` (default ON, `=0` disables): views of per-frame memory
//! named by an epoch-guarded ring instead of allocating permanent entries in
//! the 4.19M `SHAPES` table.
//!
//! A placed buffer view's record normally names it by its 40-bit address and a
//! 22-bit shape number (`super::Views::shape`), which is kept for the entire
//! session. Per-frame transient buffer views (fed graphics heap, frame heaps)
//! vary in width/count every frame and would otherwise fill `SHAPES` after
//! ~16,000 frames (~500 MiB RAM + long-session FPS decay).
//!
//! Here, a placed buffer view of per-frame memory whose shape is not yet
//! numbered and has not appeared in `LARP_VIEW_SHAPES_FRAMES` (default 8)
//! distinct frames is named by a slot of a ring of [`RING`] views and that
//! slot's epoch: its record uses reserved shape [`FRAMED_SHAPE`] (`SHAPES - 1`)
//! and stores `epoch << RING_BITS | slot_idx` in the 40-bit address field. A
//! slot is only reused once untouched for [`AGE`] frames (300), advancing its
//! epoch so stale records never alias a newer view.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::AcqRel, Ordering::Acquire, Ordering::Relaxed, Ordering::Release};

use super::View;

static ON_CACHE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cold]
#[inline(never)]
fn on_init() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let enabled = *ON.get_or_init(|| {
        let enabled = match std::env::var("LARP_VIEW_SHAPES").map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Ok("0" | "off" | "false" | "no") => false,
            _ => true,
        };
        if enabled {
            tracing::info!(
                "LARP_VIEW_SHAPES=1: per-frame placed buffer views use an epoch-guarded ring (up to {RING} slots, \
                 reuse after {AGE} idle frames; promotes to permanent shape after {} distinct frames)",
                frames_to_number()
            );
        }
        enabled
    });
    ON_CACHE.store(if enabled { 2 } else { 1 }, Release);
    enabled
}

/// Whether `LARP_VIEW_SHAPES` is active (default ON; `0`/`off`/`false` disables).
#[inline(always)]
pub(super) fn on() -> bool {
    match ON_CACHE.load(Relaxed) {
        2 => true,
        1 => false,
        _ => on_init(),
    }
}

/// Reserved shape number for ring-named records (never assigned by `Views::shape` when on).
pub(super) const FRAMED_SHAPE: u32 = (super::SHAPES - 1) as u32;
const RING_BITS: u32 = 20;
const RING: usize = 1 << RING_BITS;
static LIMIT: AtomicUsize = AtomicUsize::new(1 << 15);
const EPOCH_BITS: u32 = super::PLACED_ADDRESS_BITS - RING_BITS;
/// Frames a slot must remain unused before reuse.
pub(super) const AGE: u64 = 300;
const PAGE: usize = 1 << 10;
const WORDS: usize = 31;

struct Slot {
    /// `epoch << 1`, plus 1 while being written.
    seq: AtomicU64,
    /// Frame of last use plus 1.
    used: AtomicU64,
    words: [AtomicU32; WORDS],
}

static PAGES: [OnceLock<Box<[Slot]>>; RING / PAGE] = [const { OnceLock::new() }; RING / PAGE];
static CURSOR: AtomicU64 = AtomicU64::new(0);
static GIVEN: AtomicU64 = AtomicU64::new(0);
static EXPIRED: AtomicU64 = AtomicU64::new(0);
static EXPIRED_WARNED: AtomicU64 = AtomicU64::new(0);

fn page(n: usize) -> &'static [Slot] {
    PAGES[n].get_or_init(|| {
        (0..PAGE)
            .map(|_| Slot {
                seq: AtomicU64::new(0),
                used: AtomicU64::new(0),
                words: [const { AtomicU32::new(0) }; WORDS],
            })
            .collect()
    })
}

fn decode(w: &[u32; WORDS]) -> View {
    let mut resource = [0u32; 14];
    let mut desc = [0u32; 16];
    resource.copy_from_slice(&w[1..15]);
    desc.copy_from_slice(&w[15..]);
    View::Placed(w[0] != 0, resource, desc)
}

fn now() -> u64 {
    crate::frame::current() + 1
}

thread_local! {
    static CURSOR_BATCH: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
    static GIVEN_LOCAL: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[inline]
fn next_cursor() -> u64 {
    CURSOR_BATCH.with(|b| {
        let (cur, end) = b.get();
        if cur < end {
            b.set((cur + 1, end));
            cur
        } else {
            const CHUNK: u64 = 64;
            let base = CURSOR.fetch_add(CHUNK, Relaxed);
            b.set((base + 1, base + CHUNK));
            base
        }
    })
}

/// Allocates a 40-bit ring name (`epoch << RING_BITS | idx`) for `view`, or
/// `None` if no slot near the cursor is idle long enough (caller falls back to
/// permanent shape numbering).
pub(super) fn name(view: &View) -> Option<u64> {
    let View::Placed(unordered, resource, desc) = view else { return None };
    let now = now();
    let mut limit = LIMIT.load(Relaxed);
    for tries in 0..192 {
        if tries > 0 && tries % 64 == 0 {
            limit = LIMIT.load(Relaxed);
            if limit >= RING {
                break;
            }
            let _ = LIMIT.compare_exchange(limit, limit * 2, Relaxed, Relaxed);
            limit = LIMIT.load(Relaxed);
        }
        // `limit` is always a power of two (starts at `1 << 18`, doubles up to `RING`).
        let idx = next_cursor() as usize & (limit - 1);
        let s = &page(idx / PAGE)[idx % PAGE];
        let seq = s.seq.load(Acquire);
        if seq & 1 != 0 {
            continue;
        }
        let used = s.used.load(Relaxed);
        if used != 0 && used + AGE > now {
            continue;
        }
        let epoch = match ((seq >> 1) + 1) & ((1 << EPOCH_BITS) - 1) {
            0 => 1,
            e => e,
        };
        if s.seq.compare_exchange(seq, epoch << 1 | 1, AcqRel, Relaxed).is_err() {
            continue;
        }
        s.words[0].store(u32::from(*unordered), Relaxed);
        for (a, &w) in s.words[1..15].iter().zip(resource.iter()) {
            a.store(w, Relaxed);
        }
        for (a, &w) in s.words[15..].iter().zip(desc.iter()) {
            a.store(w, Relaxed);
        }
        s.used.store(now, Relaxed);
        s.seq.store(epoch << 1, Release);
        GIVEN_LOCAL.with(|g| {
            let n = g.get() + 1;
            if n >= 64 {
                g.set(0);
                GIVEN.fetch_add(n, Relaxed);
            } else {
                g.set(n);
            }
        });
        return Some(epoch << RING_BITS | idx as u64);
    }
    None
}

/// Resolves a 40-bit ring name back to its `View`; `None` if the slot has since
/// been reused (epoch mismatch or concurrent write).
pub(super) fn view(name: u64) -> Option<View> {
    let idx = (name & (RING as u64 - 1)) as usize;
    let epoch = name >> RING_BITS;
    let s = PAGES[idx / PAGE].get()?.get(idx % PAGE)?;
    let seq = s.seq.load(Acquire);
    if seq != epoch << 1 {
        return None;
    }
    let w: [u32; WORDS] = std::array::from_fn(|k| s.words[k].load(Relaxed));
    std::sync::atomic::fence(Acquire);
    if s.seq.load(Relaxed) != seq {
        return None;
    }
    let now = now();
    if s.used.load(Relaxed) != now {
        s.used.store(now, Relaxed);
    }
    Some(decode(&w))
}

/// Notes that a bind encountered a ring-named record whose slot had already
/// been recycled (should stay 0 in normal runs).
pub(super) fn note_expired() {
    let total = EXPIRED.fetch_add(1, Relaxed) + 1;
    if total.is_power_of_two() && EXPIRED_WARNED.fetch_add(1, Relaxed) < 8 {
        tracing::warn!(
            expired = total,
            given = GIVEN.load(Relaxed),
            limit = LIMIT.load(Relaxed),
            "LARP_VIEW_SHAPES: bound a ring-named view after its slot expired"
        );
    }
}

#[cfg(test)]
pub(super) fn expired() -> u64 {
    EXPIRED.load(Relaxed)
}

/// Lock-free filter tracking `(top32(hash) | distinct_frames(8b) | last_frame(24b))`
/// so shapes that recur across multiple frames get promoted to permanent numbers.
const SEEN_BITS: u32 = 20;
static SEEN: [AtomicU64; 1 << SEEN_BITS] = [const { AtomicU64::new(0) }; 1 << SEEN_BITS];

fn frames_to_number() -> u64 {
    static K: OnceLock<u64> = OnceLock::new();
    *K.get_or_init(|| {
        std::env::var("LARP_VIEW_SHAPES_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&k| k >= 2)
            .map_or(8, |k| k.min(255))
    })
}

/// Returns true once `h` has been observed in `frames_to_number()` distinct
/// frames (inclusive of the current frame).
pub(super) fn recurring(h: u64) -> bool {
    let place = &SEEN[(h >> 8) as usize & ((1 << SEEN_BITS) - 1)];
    let frame = crate::frame::current() & 0xFF_FFFF;
    let mine = h >> 32 << 32;
    let target = frames_to_number();
    let mut was = place.load(Relaxed);
    loop {
        if was >> 32 << 32 == mine && was & 0xFF_FFFF == frame {
            return ((was >> 24) & 0xFF) >= target;
        }
        let count = if was >> 32 << 32 != mine {
            1
        } else {
            (((was >> 24) & 0xFF) + 1).min(255)
        };
        match place.compare_exchange_weak(was, mine | count << 24 | frame, Relaxed, Relaxed) {
            Ok(_) => return count >= target,
            Err(now) => was = now,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_round_trip_and_epoch_mismatch() {
        let mut res = [0u32; 14];
        res[0] = 1;
        res[4] = 4096;
        let mut desc = [0u32; 16];
        desc[1] = 1;
        desc[10] = 0x1234_5000;
        let v = View::Placed(false, res, desc);
        let n = name(&v).expect("ring slot");
        assert!(n < (1u64 << super::super::PLACED_ADDRESS_BITS));
        assert_eq!(view(n), Some(v));
        // Wrong epoch returns None.
        let bad_epoch = n ^ (1u64 << RING_BITS);
        assert_eq!(view(bad_epoch), None);
        assert_eq!(expired(), 0);
    }
}
