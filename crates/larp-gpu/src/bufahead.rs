//! `LARP_BUFFER_AHEAD` (default ON, `=0` disables): background pre-creation of
//! host copies for deferred buffer views (`descriptor::host`, `By::Write`).
//!
//! When the title writes a buffer view record (`By::Write`), host-copy creation
//! is normally deferred until the first draw that binds it (`later = true`),
//! which can stall a recording thread for tens of milliseconds on a cold buffer.
//! Here, deferred ranges are deduplicated via a lock-free `SEEN` table and
//! handed to a single below-normal background worker (`larp-bufahead`, pinned
//! to E-cores after warmup via `host::bulk_thread`) that calls
//! `crate::shadow::find(address, len)` ahead of the draw.
//!
//! Zero overhead on the draw-time fetch hot path (no global `AHEAD` mutex, no
//! per-fetch timing, no 5 s report thread): idle-memory accounting is kept
//! purely thread-local on the worker thread.

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::time::Duration;

use crate::shadow::Shadow;

/// Whether `LARP_BUFFER_AHEAD` is enabled (default ON; `0`/`off`/`false` disables).
#[inline]
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let enabled = match std::env::var("LARP_BUFFER_AHEAD").map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Ok("0" | "off" | "false" | "no") => false,
            _ => true,
        };
        if enabled {
            tracing::info!(
                "LARP_BUFFER_AHEAD=1: background worker pre-creates deferred buffer copies \
                 (per-frame cap {} MB / {} copies; idle cap {} MB)",
                frame_mb(),
                frame_n(),
                idle_mb()
            );
        }
        enabled
    })
}

fn env_u64(var: &str, default: u64) -> u64 {
    std::env::var(var).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

fn frame_mb() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| env_u64("LARP_BUFFER_AHEAD_FRAME_MB", 32))
}

fn frame_n() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| env_u64("LARP_BUFFER_AHEAD_FRAME_N", 32))
}

fn idle_mb() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| env_u64("LARP_BUFFER_AHEAD_IDLE_MB", 128))
}

/// Frames before the same `(address, len)` range may be queued again (~2 s at 60 FPS).
const REHAND_FRAMES: u64 = 120;
/// Queued ranges kept at most; overflow is silently dropped (the draw will make it).
const MOST_QUEUED: usize = 4_096;
/// Frames after which a pre-created copy ages out of the worker's idle budget.
const AGE_FRAMES: u64 = 300;

/// Lock-free dedup table: `(tag48 << 16) | (frame16)` per slot.
const SEEN_BITS: u32 = 14;
const SEEN_LEN: usize = 1 << SEEN_BITS;
static SEEN: [AtomicU64; SEEN_LEN] = [const { AtomicU64::new(0) }; SEEN_LEN];

static QUEUE: Mutex<VecDeque<(u64, u64)>> = Mutex::new(VecDeque::new());
static WAKE: Condvar = Condvar::new();

thread_local! {
    /// Set by `shadow.rs` whenever the current thread creates and stores a new copy.
    static CREATED_BY_THREAD: Cell<u32> = const { Cell::new(0) };
}

/// Called from `shadow.rs` after creating a new buffer or window copy.
#[inline]
pub(crate) fn note_created() {
    CREATED_BY_THREAD.with(|c| c.set(c.get().wrapping_add(1)));
}

#[inline]
fn range_hash(address: u64, len: u64) -> u64 {
    let mut h = address.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= len.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    h ^ (h >> 29)
}

/// Returns true if `(address, len)` was NOT recently queued within `REHAND_FRAMES`.
fn mark_seen(address: u64, len: u64, frame: u64) -> bool {
    let h = range_hash(address, len);
    let idx = (h as usize) & (SEEN_LEN - 1);
    let tag = (h >> 16).max(1) << 16; // 48-bit non-zero tag
    let f16 = frame & 0xFFFF;
    let prev = SEEN[idx].load(Relaxed);
    if (prev & !0xFFFF) == tag {
        let age = f16.wrapping_sub(prev & 0xFFFF) & 0xFFFF;
        if age < REHAND_FRAMES {
            return false;
        }
    }
    SEEN[idx].store(tag | f16, Relaxed);
    true
}

/// Pure filter predicate for `bufahead` hand-overs and worker execution (`119-tempo d8d4182`).
#[inline]
const fn should_skip_buffer(in_arena: bool, already_held: bool) -> bool {
    in_arena || already_held
}

static PAUSED_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
/// True while `larp-bufahead` is sleeping for `IDLE_WAIT` (500 ms) on an empty queue.
/// Guarded by `QUEUE` lock on both sides so `written()` wakes it on the first push
/// after idle without waking on every single push during streaming bursts.
static WORKER_PARKED_LONG: AtomicBool = AtomicBool::new(false);

const COALESCE_BATCH: usize = 32;
const COALESCE_WAIT: Duration = Duration::from_millis(2);
const IDLE_WAIT: Duration = Duration::from_millis(500);
const EMPTY_COALESCE_POLLS: u32 = 4;

#[inline]
const fn should_notify_worker(len_after: usize, parked_long: bool) -> bool {
    parked_long || len_after == COALESCE_BATCH
}

/// Notes a deferred buffer view write `[address, address + len)` so the worker
/// can pre-create its host copy ahead of the draw.
pub(crate) fn written(address: u64, len: u64) {
    if address == 0 || len == 0 || !on() {
        return;
    }
    if PAUSED_FRAME.load(Relaxed) == crate::frame::current() {
        return;
    }
    // Streaming-allocator arena slices and fed graphics-heap buffers already
    // have host backing (`119-tempo d8d4182`, GPL-3.0-or-later); avoid churning
    // the background queue with work that never creates a shadow copy.
    let in_arena = crate::pager::in_arena(address as usize, len as usize);
    let in_fed_heap = !in_arena && crate::heapfeed::copy_holding(address, len).is_some();
    if should_skip_buffer(in_arena, in_fed_heap) {
        return;
    }
    let frame = crate::frame::current().wrapping_add(1);
    if !mark_seen(address, len, frame) {
        return;
    }
    start_worker();
    let Ok(mut q) = QUEUE.try_lock() else {
        return;
    };
    if q.len() >= MOST_QUEUED {
        return;
    }
    q.push_back((address, len));
    let len_after = q.len();
    let was_parked_long = WORKER_PARKED_LONG.load(Relaxed);
    let notify = should_notify_worker(len_after, was_parked_long);
    if notify && was_parked_long {
        WORKER_PARKED_LONG.store(false, Relaxed);
    }
    drop(q);
    if notify {
        WAKE.notify_one();
    }
}

fn start_worker() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        let spawned = std::thread::Builder::new().name("larp-bufahead".into()).spawn(worker);
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "LARP_BUFFER_AHEAD: worker thread could not start");
        }
    });
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn SetThreadPriority(thread: *mut std::ffi::c_void, priority: i32) -> i32;
    fn GetCurrentThread() -> *mut std::ffi::c_void;
}

fn worker() {
    #[cfg(windows)]
    // SAFETY: pseudo-handle for calling thread; THREAD_PRIORITY_BELOW_NORMAL (-1).
    unsafe {
        SetThreadPriority(GetCurrentThread(), -1);
    }
    crate::host::bulk_thread("bufahead");

    let max_frame_bytes = frame_mb() << 20;
    let max_frame_n = frame_n();
    let max_idle_bytes = idle_mb() << 20;

    let mut frame = 0u64;
    let mut last_prune_frame = 0u64;
    let (mut frame_bytes, mut frame_count) = (0u64, 0u64);
    let mut idle: VecDeque<(Weak<Shadow>, u64, u64)> = VecDeque::new();
    let mut idle_bytes = 0u64;
    let mut local: VecDeque<(u64, u64)> = VecDeque::new();
    let mut empty_polls = 0u32;

    loop {
        let (address, len) = if let Some(item) = local.pop_front() {
            item
        } else {
            let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if !q.is_empty() {
                    WORKER_PARKED_LONG.store(false, Relaxed);
                    empty_polls = 0;
                    if q.len() < COALESCE_BATCH {
                        let deadline = std::time::Instant::now() + COALESCE_WAIT;
                        while q.len() < COALESCE_BATCH {
                            let rem = deadline.saturating_duration_since(std::time::Instant::now());
                            if rem.is_zero() {
                                break;
                            }
                            let (nq, res) = WAKE
                                .wait_timeout(q, rem)
                                .unwrap_or_else(|e| e.into_inner());
                            q = nq;
                            if res.timed_out() {
                                break;
                            }
                        }
                    }
                    std::mem::swap(&mut local, &mut *q);
                    break;
                }
                let wait = if empty_polls >= EMPTY_COALESCE_POLLS {
                    WORKER_PARKED_LONG.store(true, Relaxed);
                    IDLE_WAIT
                } else {
                    WORKER_PARKED_LONG.store(false, Relaxed);
                    empty_polls = empty_polls.saturating_add(1);
                    COALESCE_WAIT
                };
                q = WAKE
                    .wait_timeout(q, wait)
                    .map(|r| r.0)
                    .unwrap_or_else(|e| e.into_inner().0);
                WORKER_PARKED_LONG.store(false, Relaxed);
            }
            drop(q);
            let Some(item) = local.pop_front() else {
                continue;
            };
            item
        };

        let now_frame = crate::frame::current();
        if now_frame != frame {
            frame = now_frame;
            frame_bytes = 0;
            frame_count = 0;
            PAUSED_FRAME.store(u64::MAX, Relaxed);
            // `idle` is pushed in non-decreasing `now_frame` order: expire old entries from front in O(expired).
            while let Some(&(_, bytes, made_frame)) = idle.front() {
                if now_frame.saturating_sub(made_frame) > AGE_FRAMES {
                    idle_bytes = idle_bytes.saturating_sub(bytes);
                    idle.pop_front();
                } else {
                    break;
                }
            }
        }

        if frame_count >= max_frame_n || frame_bytes >= max_frame_bytes {
            PAUSED_FRAME.store(now_frame, Relaxed);
            local.clear();
            continue;
        }
        if frame_bytes.saturating_add(len) > max_frame_bytes {
            continue;
        }
        if idle_bytes > max_idle_bytes
            || (idle.len() > 256 && now_frame.saturating_sub(last_prune_frame) >= 64)
        {
            if last_prune_frame != now_frame {
                last_prune_frame = now_frame;
                idle.retain(|(weak, bytes, made_frame)| {
                    let dead = weak.strong_count() == 0
                        || now_frame.saturating_sub(*made_frame) > AGE_FRAMES;
                    if dead {
                        idle_bytes = idle_bytes.saturating_sub(*bytes);
                        false
                    } else {
                        true
                    }
                });
            }
            if idle_bytes > max_idle_bytes {
                continue;
            }
        }

        // Skip buffers the title freed while queued so `shadow::find` never
        // synthesizes a 4 MiB outside-buffer window for stale addresses (`119-tempo d8d4182`).
        if crate::pager::in_arena(address as usize, len as usize)
            || !crate::shadow::keep_mirror(address, len)
        {
            continue;
        }
        let before = CREATED_BY_THREAD.with(Cell::get);
        let copy = crate::shadow::find(address, len);
        let created = CREATED_BY_THREAD.with(Cell::get) != before;
        if let Some(copy) = copy
            && created
        {
            frame_bytes = frame_bytes.saturating_add(len);
            frame_count += 1;
            idle_bytes = idle_bytes.saturating_add(len);
            idle.push_back((Arc::downgrade(&copy), len, now_frame));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seen_dedups_within_window_and_rehands_after() {
        assert!(mark_seen(0x1000_0000, 4096, 10));
        assert!(!mark_seen(0x1000_0000, 4096, 50));
        assert!(mark_seen(0x1000_0000, 4096, 10 + REHAND_FRAMES));
    }

    #[test]
    fn skips_arena_and_already_held_buffers() {
        assert!(!should_skip_buffer(false, false));
        assert!(should_skip_buffer(true, false));
        assert!(should_skip_buffer(false, true));
        assert!(should_skip_buffer(true, true));
    }

    #[test]
    fn notifies_only_when_parked_long_or_batch_full() {
        assert!(should_notify_worker(1, true));
        assert!(should_notify_worker(COALESCE_BATCH, false));
        assert!(!should_notify_worker(1, false));
        assert!(!should_notify_worker(COALESCE_BATCH - 1, false));
        assert!(!should_notify_worker(COALESCE_BATCH + 1, false));
    }
}
