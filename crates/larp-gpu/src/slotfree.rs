//! The title's view slots go back to its pool only when no list in flight
//! can name them, and their host slots keep what they showed until then.
//!
//! The title gives a view slot back with `desc_view_pool_free`, a lock-free
//! push onto a list that is last in, first out, with no frame count and no
//! fence: the slot freed last is the next one handed out.
//! Two of its paths free a slot
//! while frames in flight still pick it by the index in their data (a
//! material's parameter change, the mip record's release): lists recorded
//! before the free, and for the mip record's release lists of the frame
//! being recorded at the free, recorded after it, carry the index (the same
//! section). On the console that shows nothing: at most one frame is in
//! flight, and a slot handed out again names nothing until its texture's
//! reads are complete, then complete memory. Here the slot's next view is of
//! a host texture whose bytes are copied in at the next submission, and a
//! list sent before reads the texture's piece of the heap as it was left.
//!
//! So the push waits: [`defer`] (from the detour of `desc_view_pool_free`,
//! on the title's thread) queues the slot, and it is pushed ([`send`], and
//! at each later free) when [`FRAMES`] frames have begun since and every
//! submission started by then has finished. The frames counted are the
//! title's submit thread's (`crate::frame::current`: the frame-begin items it
//! has processed), not its render thread's, and a frame's lists are all
//! submitted once the submit thread begins the next frame. While the render
//! thread records frame M, the last frame whose lists can name the slot is
//! M, and the count is M-2 at least: the render thread waits for the present
//! before the last, no more.
//! Once it has recorded M, that last frame is M+1, which the update thread
//! builds then and whose draw data may name the slot, and the count is M-1
//! at least. Either way the count rises by three before every such list is
//! submitted. Until the
//! push no view can be written in the slot: the pool does not have it. The
//! layer's own state is as before: the detour tells it at the title's call
//! that the slot is freed (`crate::descriptor` `view_slot_freeing`,
//! `view_slot_freed`), and its record reads as no view from then
//! ([`defer`] clears the word the push will overwrite with the list's link;
//! no title code reads a freed slot's record).
//!
//! The same wait keeps the host slot: a slot freed while it showed a texture
//! of `crate::texevents`' registry keeps showing it while the slot waits here
//! (`crate::texevents::freed_held`), for the lists above, which may run up to
//! the push. Just before the push [`send`] ends that hold, and the host slot
//! is made from its record, null (`crate::texevents::slots_returning_batch`
//! + `crate::descriptor::view_slots_returning`): after
//! the push the pool may give the slot to a view on any thread at once, and
//! that view's making must find the hold over. So no record is ever written
//! in a slot whose hold stands, and one clock, this module's, ends both.
//!
//! The pool has no count of its own and `desc_view_pool_alloc` returns 0
//! from an empty list, untested by its callers. More than [`LIMIT`] slots
//! waiting is taken as a fault of this module's: the oldest are pushed
//! early, their holds ended first all the same, counted and said once.
//!
//! What the push calls is the title's function as it was, which is a
//! compare-and-exchange loop on the pool's globals and may run on any
//! thread.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

/// Minimum frames the submit thread must have begun since a free before its
/// stamp is taken; [`wait_frames`] scales with `max(swap_buffers, FRAMES) + 1`
/// (`20-tequila` `e0120c4`, GPL-3.0-or-later).
const FRAMES: u64 = 3;

/// Current swap-chain back-buffer count (shared with `crate::texevents` linger).
pub(crate) fn swap_buffers() -> u64 {
    u64::from(crate::host::swap_chain_buffer_count())
}

/// Frames a freed slot waits before its stamp: `max(buffers, 3) + 1` (4 under
/// double/triple buffering, 5 under 4 buffers).
const fn frames_for(buffers: u64) -> u64 {
    (if buffers > FRAMES { buffers } else { FRAMES }) + 1
}

/// Frames a freed slot (or evicted placed texture) waits before its fence stamp.
pub(crate) fn wait_frames() -> u64 {
    frames_for(swap_buffers())
}

/// Worker thread name spawned by `crate::queue` for the FIFO async submit lane.
const SUBMIT_THREAD: &str = "larp-submit";

fn on_submit_worker() -> bool {
    thread_local! {
        static IS_SUBMIT: bool = std::thread::current().name() == Some(SUBMIT_THREAD);
    }
    IS_SUBMIT
        .try_with(|&b| b)
        .unwrap_or_else(|_| std::thread::current().name() == Some(SUBMIT_THREAD))
}

fn stamp_allowed(busy: bool, on_worker: impl FnOnce() -> bool) -> bool {
    !busy || on_worker()
}

/// Whether a fence stamp taken now (`started + 1`) covers every queued
/// submit-ahead submission (`20-tequila` `e0120c4`, GPL-3.0-or-later). On
/// `larp-submit` itself the lane is strict FIFO so every earlier job has already
/// run; off-worker callers must wait until no async submit runs/jobs are pending.
/// Also shared with `crate::texevents` linger and `crate::resource` eviction.
pub(crate) fn may_stamp() -> bool {
    stamp_allowed(
        crate::queue::pending_submit_runs() != 0 || crate::queue::submit_lane_busy(),
        on_submit_worker,
    )
}

/// Slots waiting at most. The pool holds 327,680; a driven run frees up to
/// some 2,800 a frame.
const LIMIT: usize = 65_536;

struct Waiting {
    slot: u64,
    /// The frame of the free.
    frame: u64,
    /// The last submission started when [`FRAMES`] frames had begun since
    /// the free; 0 until then.
    stamp: u64,
}

struct QueueState {
    items: VecDeque<Waiting>,
    /// Index of the first item in `items` with `stamp == 0` (all items before
    /// this index are already stamped, avoiding O(N^2) re-scans on every free).
    unstamped: usize,
}

static QUEUE: Mutex<QueueState> = Mutex::new(QueueState {
    items: VecDeque::new(),
    unstamped: 0,
});
static QUEUE_LEN: AtomicUsize = AtomicUsize::new(0);
/// Earliest frame at which the oldest unstamped item becomes stampable (`u64::MAX` if none).
static NEXT_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
/// Earliest submission stamp at which the front item becomes pushable (`u64::MAX` if none).
static NEXT_STAMP: AtomicU64 = AtomicU64::new(u64::MAX);

/// `desc_view_pool_free` as it was (`apps/larp` `hooks`), as an address;
/// 0 until the detour is placed.
static PUSH: AtomicUsize = AtomicUsize::new(0);

const DEFERRED: usize = 0;
const PUSHED: usize = 1;
const EARLY: usize = 2;
const WAITED_FRAMES: usize = 3;
/// Host slots made null while their slot waits here: of texture and other
/// views (must be 0: `crate::texevents::freed_held` keeps a registry
/// texture's), of buffer views (the draws' pass over the buffer views picked
/// by index, `crate::draw`, looks at a freed one again and makes it null).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
const NULLED_WAITING: usize = 4;
const COUNTS: usize = 6;
static FRAME: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
static MOST: AtomicU64 = AtomicU64::new(0);
static EARLY_SAID: AtomicU64 = AtomicU64::new(0);
/// Diagnostics: the slots in [`QUEUE`], by their record's address, for
/// [`nulled`].
#[cfg(feature = "diagnostics")]
static WAITING: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);

/// Diagnostics: whether the slot at `slot` (its record's address) waits
/// here for its push.
#[cfg(feature = "diagnostics")]
pub(crate) fn waits(slot: u64) -> bool {
    WAITING.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|w| w.contains(&slot))
}

/// The detour is placed: `push` is `desc_view_pool_free` as it was.
pub fn placed(push: usize) {
    PUSH.store(push, Relaxed);
}

#[inline]
fn publish_hints(q: &QueueState, wait: u64) {
    QUEUE_LEN.store(q.items.len(), std::sync::atomic::Ordering::Release);
    let next_frame = q
        .items
        .get(q.unstamped)
        .map_or(u64::MAX, |w| w.frame.saturating_add(wait));
    NEXT_FRAME.store(next_frame, std::sync::atomic::Ordering::Release);
    let next_stamp = q
        .items
        .front()
        .filter(|w| w.stamp != 0)
        .map_or(u64::MAX, |w| w.stamp);
    NEXT_STAMP.store(next_stamp, std::sync::atomic::Ordering::Release);
}

fn drain_state(
    q: &mut QueueState,
    frame: u64,
    started: u64,
    finished: u64,
    can_stamp: bool,
    wait: u64,
    ready: &mut Vec<u64>,
) -> (u64, u64) {
    let mut early = 0u64;
    let mut waited_frames = 0u64;
    // Two-phase stamp (`20-tequila` `e0120c4`): only stamp when `can_stamp` is
    // true, and use `started + 1` so an in-flight / currently-recording
    // submission is never stamped and freed in the same call.
    if can_stamp {
        let stamp_value = started.saturating_add(1);
        // Stamp only from `unstamped` onward (items before it are already stamped).
        while let Some(w) = q.items.get_mut(q.unstamped) {
            if w.stamp != 0 {
                q.unstamped += 1;
                continue;
            }
            if frame < w.frame.saturating_add(wait) {
                break;
            }
            w.stamp = stamp_value;
            q.unstamped += 1;
        }
    }
    /// Cap non-emergency returns per submission so a post-`CardWait` burst drains
    /// across 2-3 submissions instead of spiking a single `Place::Begin`.
    const MAX_PER_DRAIN: usize = 512;
    while let Some(w) = q.items.front() {
        let over = q.items.len() > LIMIT;
        if !over && (ready.len() >= MAX_PER_DRAIN || w.stamp == 0 || finished < w.stamp) {
            break;
        }
        early += u64::from(over && (w.stamp == 0 || finished < w.stamp));
        waited_frames = waited_frames.saturating_add(frame.saturating_sub(w.frame));
        ready.push(w.slot);
        q.items.pop_front();
        q.unstamped = q.unstamped.saturating_sub(1);
    }
    (early, waited_frames)
}

fn drain_locked(
    q: &mut QueueState,
    frame: u64,
    started: u64,
    finished: u64,
    can_stamp: bool,
    wait: u64,
    ready: &mut Vec<u64>,
) -> u64 {
    let (early, waited_frames) = drain_state(q, frame, started, finished, can_stamp, wait, ready);
    if waited_frames != 0 {
        FRAME[WAITED_FRAMES].fetch_add(waited_frames, Relaxed);
    }
    publish_hints(q, wait);
    early
}

fn finish_push(push: usize, ready: Vec<u64>, early: u64) {
    if early > 0 {
        FRAME[EARLY].fetch_add(early, Relaxed);
        if EARLY_SAID.swap(1, Relaxed) == 0 {
            tracing::warn!(
                "freed view slots: more than {LIMIT} wait to go back to the title's pool; the oldest go back before \
                 their lists have finished (said once; counted in the periodic line)"
            );
        }
    }
    if ready.is_empty() {
        return;
    }
    FRAME[PUSHED].fetch_add(ready.len() as u64, Relaxed);
    // SAFETY: `desc_view_pool_free(slot)` as it was, for a slot the title
    // freed and nothing has taken since; a compare-and-exchange loop on the
    // pool's list, on any thread.
    let push: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(push) };
    // Before the push: once the pool has the slot, a view written there
    // on another thread is made at once and must find no hold.
    #[cfg(feature = "diagnostics")]
    if let Some(w) = WAITING.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        for &slot in &ready {
            w.remove(&slot);
        }
    }
    let freed_holds = crate::texevents::slots_returning_batch(&ready);
    // V3-1.1.9: Clear all returning slots (including freed registry slots whose
    // `FREED` holds were just ended above) via 1x `CopyDescriptors` from the
    // static 512-slot CPU null-SRV block instead of up to 512x `CreateSRV(NULL)`.
    crate::descriptor::view_slots_returning(&ready);
    drop(freed_holds);
    for slot in ready {
        push(slot);
    }
}

/// The title freed the view slot at `slot` (its record's address), and the
/// layer has been told: the record reads as no view from here on, and the
/// slot goes back to the title's pool when no list in flight can name it
/// Whether frees are held back from the title's pool: the detour is placed.
pub(crate) fn active() -> bool {
    PUSH.load(Relaxed) != 0
}

/// The title freed the view slot at `slot` (its record's address), and the
/// layer has been told: the record reads as no view from here on, and the
/// slot goes back to the title's pool when no list in flight can name it
/// (module comment). The slots that can go back now do.
pub fn defer(slot: u64) {
    // A write of the record, counted as the layer's writes are
    // (`crate::descriptor::writing`).
    {
        let _writing = crate::descriptor::writing(slot);
        // SAFETY: the slot's record, which the title gave up with this call
        // and which no thread writes until the pool hands the slot out
        // again; the push writes this word.
        unsafe { (slot as *mut u32).write_unaligned(0) };
    }
    FRAME[DEFERRED].fetch_add(1, Relaxed);
    #[cfg(feature = "diagnostics")]
    WAITING.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(slot);
    let frame = crate::frame::current();
    let push = PUSH.load(Relaxed);
    let finished = if push != 0 { crate::host::finished() } else { 0 };
    let wait = wait_frames();
    let mut ready = Vec::new();
    let early = {
        let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        q.items.push_back(Waiting { slot, frame, stamp: 0 });
        MOST.fetch_max(q.items.len() as u64, Relaxed);
        if push != 0 {
            // Never stamp on `defer()`: title threads can run while submissions
            // are still queued on `larp-submit` ahead of `host::started()`. Only
            // return slots already stamped by `send()` whose submission finished.
            drain_locked(&mut q, frame, 0, finished, false, wait, &mut ready)
        } else {
            publish_hints(&q, wait);
            0
        }
    };
    if push != 0 {
        finish_push(push, ready, early);
    }
}

/// Pushes the slots whose wait is over (module comment), each after the
/// layer's hold on its host slot is ended; from [`defer`] and once a
/// submission (`Host::submit`). The holds are ended outside the queue's
/// lock: ending one takes the registry's lock and makes the host slot.
pub(crate) fn send() {
    crate::resource::drain_placed_evicted_if_any();
    let push = PUSH.load(Relaxed);
    if push == 0 {
        return;
    }
    let len = QUEUE_LEN.load(std::sync::atomic::Ordering::Acquire);
    if len == 0 {
        return;
    }
    let frame = crate::frame::current();
    let finished = crate::host::finished();
    let can_stamp = may_stamp();
    if len <= LIMIT
        && (!can_stamp || frame < NEXT_FRAME.load(std::sync::atomic::Ordering::Acquire))
        && finished < NEXT_STAMP.load(std::sync::atomic::Ordering::Acquire)
    {
        return;
    }
    let started = if can_stamp { crate::host::started() } else { 0 };
    let wait = wait_frames();
    let mut ready = Vec::new();
    let early = {
        let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        if q.items.is_empty() {
            publish_hints(&q, wait);
            return;
        }
        drain_locked(&mut q, frame, started, finished, can_stamp, wait, &mut ready)
    };
    finish_push(push, ready, early);
}

/// Diagnostics: the host slot of the title slot at `handle` was made null;
/// `buffer`: it held a buffer view. Counted if the slot waits here; of
/// texture and other views, counted by `what` it showed (the texture's
/// description) for the periodic line, and the first [`SAID`] since the
/// start or the title's last frame reset ([`frame_reset`]) said with `how`
/// (who made it null). What it showed, if it was so counted.
#[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
pub(crate) fn nulled(handle: u64, buffer: bool, what: impl FnOnce() -> String, how: impl FnOnce() -> String) -> Option<String> {
    #[cfg(feature = "diagnostics")]
    if PUSH.load(Relaxed) != 0
        && WAITING.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|w| w.contains(&handle))
    {
        FRAME[NULLED_WAITING + usize::from(buffer)].fetch_add(1, Relaxed);
        if !buffer {
            let what = what();
            if NULLED_SAID.fetch_add(1, Relaxed) < SAID {
                tracing::trace!(
                    "freed view slots: the host slot of {handle:#x} made null while the slot is held back: it showed \
                     {what}; {} (frame {})",
                    how(),
                    crate::frame::current()
                );
            }
            *NULLED_BY.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).entry(what.clone()).or_insert(0) += 1;
            return Some(what);
        }
    }
    None
}

/// The title's frame reset begins (`crate::dlss::resetting`): diagnostics
/// builds say the next [`SAID`] nulls of [`nulled`] again, those of what the
/// reset releases.
pub(crate) fn frame_reset() {
    #[cfg(feature = "diagnostics")]
    {
        NULLED_SAID.store(0, Relaxed);
        tracing::debug!("freed view slots: the title's frame reset begins (frame {})", crate::frame::current());
    }
}

/// The nulls [`nulled`] says at most, from the start and from each frame
/// reset.
#[cfg(feature = "diagnostics")]
const SAID: u64 = 200;
#[cfg(feature = "diagnostics")]
static NULLED_SAID: AtomicU64 = AtomicU64::new(0);
/// Since the last line: the nulls [`nulled`] counted of texture and other
/// views, by what the slot showed.
#[cfg(feature = "diagnostics")]
static NULLED_BY: Mutex<Option<std::collections::HashMap<String, u64>>> = Mutex::new(None);

/// The periodic line (diagnostics builds): per frame, the frees held back
/// and the slots pushed, how long they waited, those pushed early for the
/// limit (must be 0), and the host slots made null while they waited
/// ([`nulled`]), then those of texture and other views by what they showed.
pub(crate) fn line(frames: f64) {
    #[cfg(feature = "diagnostics")]
    {
        let c: [f64; COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed) as f64);
        let waiting = QUEUE_LEN.load(Relaxed);
        if c[DEFERRED] > 0.0 || waiting > 0 {
            tracing::debug!(
                "freed view slots per frame: {:.1} held back from the title's pool, {:.1} given back (after {:.1} frames \
                 on average), {:.2} given back early for the limit of {LIMIT} waiting (expected 0); host slots made \
                 null while their slot was held back: of texture and other views {:.2} (expected 0), of buffer views \
                 {:.2}; now {waiting} wait, the most since the start {}",
                c[DEFERRED] / frames,
                c[PUSHED] / frames,
                if c[PUSHED] > 0.0 { c[WAITED_FRAMES] / c[PUSHED] } else { 0.0 },
                c[EARLY] / frames,
                c[NULLED_WAITING] / frames,
                c[NULLED_WAITING + 1] / frames,
                MOST.load(Relaxed),
            );
        }
        let by = NULLED_BY.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        if !by.is_empty() {
            let mut by: Vec<(String, u64)> = by.into_iter().collect();
            by.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let kinds = by.len();
            let most: Vec<String> = by.iter().take(16).map(|(what, n)| format!("{n} of {what}")).collect();
            tracing::debug!(
                "freed view slots: host slots of texture and other views made null while held back since the last \
                 line, by what they showed ({kinds} kinds, the 16 most): {}",
                most.join("; ")
            );
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = frames;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wait_frames_follow_swap_buffers_and_floor_at_four() {
        assert_eq!(frames_for(2), 4);
        assert_eq!(frames_for(3), 4);
        assert_eq!(frames_for(4), 5);
        assert_eq!(frames_for(6), 7);
    }

    #[test]
    fn stamp_allowed_guards_queued_submit_ahead_work() {
        assert!(stamp_allowed(false, || panic!("not queried when idle")));
        assert!(!stamp_allowed(true, || false));
        assert!(stamp_allowed(true, || true));
        assert!(!on_submit_worker());
        let ok = std::thread::Builder::new()
            .name(SUBMIT_THREAD.into())
            .spawn(on_submit_worker)
            .unwrap()
            .join()
            .unwrap();
        assert!(ok);
    }

    #[test]
    fn defer_never_stamps_and_send_stamps_started_plus_one() {
        let wait = frames_for(3);
        let mut q = QueueState { items: VecDeque::new(), unstamped: 0 };
        q.items.push_back(Waiting { slot: 0x40, frame: 10, stamp: 0 });
        let mut ready = Vec::new();

        // Not enough frames yet, even with `can_stamp = true` and `finished == started`.
        for frame in 10..10 + wait {
            let (early, _) = drain_state(&mut q, frame, 7, 7, true, wait, &mut ready);
            assert_eq!(early, 0);
            assert!(ready.is_empty());
            assert_eq!(q.items[0].stamp, 0);
        }

        // `defer()` side (`can_stamp = false`): never stamps even well past `wait`.
        let (early, _) = drain_state(&mut q, 100, 7, 7, false, wait, &mut ready);
        assert_eq!(early, 0);
        assert!(ready.is_empty());
        assert_eq!(q.items[0].stamp, 0);
        assert_eq!(q.unstamped, 0);

        // `send()` stamps `started + 1 = 8`, so it is NOT returned in the stamping call.
        let (early, _) = drain_state(&mut q, 10 + wait, 7, 7, true, wait, &mut ready);
        assert_eq!(early, 0);
        assert!(ready.is_empty());
        assert_eq!(q.items[0].stamp, 8);
        assert_eq!(q.unstamped, 1);

        // Still in flight (`finished == 7`): held back.
        let _ = drain_state(&mut q, 10 + wait, 8, 7, false, wait, &mut ready);
        assert!(ready.is_empty());

        // Finished (`finished == 8`): released even from `defer()` (`can_stamp = false`).
        let (early, waited) = drain_state(&mut q, 10 + wait, 8, 8, false, wait, &mut ready);
        assert_eq!((early, waited), (0, wait));
        assert_eq!(ready, [0x40]);
        assert!(q.items.is_empty());
        assert_eq!(q.unstamped, 0);
    }
}
