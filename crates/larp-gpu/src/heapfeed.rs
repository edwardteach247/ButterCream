//! The title's graphics heap as one buffer in the card's memory, fed from
//! title memory at the moments the title states a range of it written.
//!
//! Title memory stays what the title reads and writes. The heap's title
//! buffer (the title's resource over its transient pool, frame heaps and
//! pools) gets one buffer in the card's memory, which shaders bind and
//! which is the layer's only copy of it (`crate::shadow`, the fed heap).
//! Its whole range goes up once when it is made ([`fill`]). After that the
//! title-side hooks call [`written`] with each range the title announces:
//! the bytes are taken from title memory into upload memory at once, on the
//! caller's thread, and a copy of them into the card buffer is queued.
//! Ahead of every host submission the copies queued so far go to the copy
//! queue (`crate::host`, `Host::copy_send`), and the submission's queue
//! waits for them (`Host::behind_copies`). Nothing comes back from the card
//! and nothing is compared: the card's own writes live in the card buffer
//! alone, and the ranges the card alone writes (the title's frame heaps 4
//! and 5, [`cards_own`]) are never a copy's destination.
//!
//! The feed knows nothing of the title's structures: the hooks turn the
//! title's calls into byte ranges.
//!
//! The feed's lock protects what the feed holds; upload memory is made with
//! no lock held, since every submission takes the lock, and the range it
//! was made for is worked out again under the lock before it is cut
//! (`Feed`).
//!
//! Diagnostics builds, `LARP_HEAP_CHECK=1`: the feed keeps a model in
//! the PC's memory of every byte it queued, the first fill's included, and
//! at each flip ([`flipped`]) compares title memory with it over the heap's
//! range but the transient pool ([`transient_pool`]), whose pages of
//! contexts still recording differ rightly. A difference is a CPU write no
//! announcement carried; one in the card's own ranges is a CPU write where
//! the design has the CPU write nothing. And at each list's submission
//! ([`Reads`]) it compares title memory with the model over the ranges of
//! the heap the list's binds read, the transient pool's included: a
//! difference there is bytes a list is sent to read that had not gone up
//! as they are, announced after the list or written after their
//! announcement.
//!
//! Such a difference is one of three things, which the submission alone
//! cannot tell apart: bytes the title wrote for the list's frame and
//! announced only after the submission (the card is stale for the list);
//! bytes inside a wide view that no shader of the list reads; bytes the
//! title already wrote for a later frame, or a list submitted late (a part
//! a queue held behind a wait). So each differing range is said with the
//! list's host queue, whether it is a released part, how many frame-heap
//! flips lie between the recording of its binds and its submission, the
//! program whose bind asked and the runs of differing bytes in it (where in
//! a view they lie); and it is followed ([`Follow`]) to the announcements
//! that cover its runs afterwards: which announcement, before the list's
//! flight landed or by which flip, and whether it carried the bytes the
//! list was sent beside, or never within [`FOLLOW_FLIPS`] flips.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{CopyClass, CopyRef};
use crate::shadow::Shadow;
use crate::staging::{Made, Staging, Want};

mod keep;
pub(crate) mod space;
pub(crate) mod turns;
#[allow(unused_imports)]
pub(crate) use keep::keep as keep_upload;
pub use space::contiguous_gfx_heap_enabled;

/// What the title's announcement was (for the counts only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// A cache write-back of cached heap memory.
    WriteBack,
    /// The frame heaps' flip: what was allocated after the write-back job.
    Flip,
    /// A transient page released.
    TransientRelease,
    /// A kept transient page at a kick, up to its cursor.
    TransientKick,
    /// A transient page its context retired and still holds, at the enqueue
    /// of lists that read it.
    TransientRetired,
    /// The material constants pool.
    Material,
    /// The record pool.
    RecordPool,
    /// The instance lists a view's finish job fills (frame heap 5).
    InstanceLists,
    /// A write of the layer's own into title memory ([`layer_wrote`]).
    Layer,
}

#[cfg(feature = "diagnostics")]
impl Event {
    /// The announcement in words, for the check's lines.
    fn words(self) -> &'static str {
        match self {
            Event::WriteBack => "a cache write-back",
            Event::Flip => "the frame heaps' flip",
            Event::TransientRelease => "a transient release",
            Event::TransientKick => "a transient kick",
            Event::TransientRetired => "a retired transient page at an enqueue",
            Event::Material => "the material constants",
            Event::RecordPool => "the record pool",
            Event::InstanceLists => "a view's instance lists",
            Event::Layer => "a write of ours",
        }
    }
}

/// How many [`Event`]s there are.
const EVENTS: usize = 9;

/// Read-mostly configuration, fed-heap bounds, and `cards_own` envelope packed
/// onto one 64-byte cache line (`size_of == 64`) so `written()` checks range,
/// direct pointer, feature gates, and `outside_cards_own_envelope` in a single
/// L1D cache line while mutable `QUEUED` and copy-fence counters stay isolated.
#[repr(C, align(64))]
struct ReadMostlyMeta {
    /// Whether the title-side hooks are all in ([`hooked`]).
    hooked: AtomicBool,
    /// Cached `tracing::enabled!(DEBUG)` gate refreshed in `hooked()` and `line()`
    /// so Release `count()` exits in one relaxed load instead of 223M `tracing_core`
    /// dispatcher calls per PGO run.
    debug_counts: AtomicBool,
    /// Whether the heap is not fed: said once, at the first ask for its title
    /// buffer that finds it cannot be ([`feeding`], [`refused`]).
    not_fed: AtomicBool,
    /// Fast `AtomicU8`-cached gate for `LARP_AHEAD_SELECTIVE_REBAR` (`0=uninit, 1=off, 2=on`).
    selective_rebar_cache: AtomicU8,
    /// Fast `AtomicU8`-cached gate for `LARP_HEAPFEED_LOCKLESS` (`0=uninit, 1=off, 2=on`).
    lockless_direct_cache: AtomicU8,
    /// Latches `true` if `layer_wrote` ever targets the fed heap, conservatively
    /// re-enabling `DIRECT_LOCKS` for Frame Heap 1–3 bulk `WriteBack` ranges.
    layer_in_fed_heap: AtomicBool,
    _pad: [u8; 2],
    /// The heap's title range `[start, end)` once its card buffer is made (`0, 0`
    /// before): asked with no lock. Set once, under the feed's lock.
    range: [AtomicU64; 2],
    /// Persistent write-combined CPU mapping of the fed graphics heap when backed
    /// by `D3D12_HEAP_TYPE_GPU_UPLOAD` (`0` = standard DEFAULT VRAM + copy-queue path).
    direct_ptr: AtomicUsize,
    /// Seqlock-protected mirror of `CARDS_OWN_META.{seq, min, max}` (updated once
    /// per frame flip while render thread is idle) so `outside_cards_own_envelope`
    /// never touches a second cache line on the hot `written()` path.
    cards_own_seq: AtomicU64,
    cards_own_min: AtomicUsize,
    cards_own_max: AtomicUsize,
}

static META: ReadMostlyMeta = ReadMostlyMeta {
    hooked: AtomicBool::new(false),
    debug_counts: AtomicBool::new(false),
    not_fed: AtomicBool::new(false),
    selective_rebar_cache: AtomicU8::new(0),
    lockless_direct_cache: AtomicU8::new(0),
    layer_in_fed_heap: AtomicBool::new(false),
    _pad: [0; 2],
    range: [const { AtomicU64::new(0) }; 2],
    direct_ptr: AtomicUsize::new(0),
    cards_own_seq: AtomicU64::new(0),
    cards_own_min: AtomicUsize::new(usize::MAX),
    cards_own_max: AtomicUsize::new(0),
};

/// The title-side hooks are all in: announcements will come. Without this
/// the heap is not fed.
pub fn hooked() {
    META.debug_counts
        .store(tracing::enabled!(tracing::Level::DEBUG), Ordering::Relaxed);
    META.hooked.store(true, Ordering::Relaxed);
}

/// Whether the heap is fed here (or is to be, once its title buffer is
/// asked for): otherwise a hook has nothing to tell.
#[inline]
pub fn on() -> bool {
    META.hooked.load(Ordering::Relaxed) && !META.not_fed.load(Ordering::Acquire)
}

/// A title buffer `[start, start + len)` of the graphics heap is asked for
/// a copy (`crate::shadow`): whether the heap is fed. Says once why not.
pub(crate) fn feeding(start: u64, len: u64) -> bool {
    if META.not_fed.load(Ordering::Acquire) {
        return false;
    }
    if made() {
        return true;
    }
    if !META.hooked.load(Ordering::Relaxed) {
        refused(
            start,
            len,
            "the heap events' hooks, the title's statements that a range of the heap is written, are not all in \
             for this build (`apps/larp` `heap_events`)",
        );
        return false;
    }
    if !crate::titleviews::shown(start as usize, len as usize) {
        refused(start, len, "the runtime's views do not show all of its memory");
        return false;
    }
    true
}

/// The heap is not fed from now on, for `why`: each title buffer in it has
/// a host copy of its own, as other title memory (said once).
pub(crate) fn refused(start: u64, len: u64, why: &str) {
    if !META.not_fed.swap(true, Ordering::AcqRel) {
        tracing::warn!("the title's graphics heap {start:#x}+{len:#x} is not fed, its buffers have host copies of their own: {why}");
    }
}

/// Whether the card buffer is made ([`fill`]).
pub(crate) fn made() -> bool {
    META.range[1].load(Ordering::Acquire) != 0
}

/// A title buffer `[start, start + len)` of the graphics heap that the fed
/// heap does not hold has a host copy of its own beside it (said once: the
/// heap has one title buffer over all of it, and that is what is fed).
pub(crate) fn beside(start: u64, len: u64) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(
            "the title's graphics heap: a title buffer {start:#x}+{len:#x} outside the fed heap's range has a host copy of its own (said once)"
        )
    });
}

/// A named part of the heap's title memory, `[from, to)`, for the check's
/// report ([`regions`]).
#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub name: &'static str,
    pub from: usize,
    pub to: usize,
}

/// A copy queued: `len` bytes from `offset` of arena `arena` (cloned once per
/// arena in [`take_for_send`] to avoid per-copy COM `AddRef`/`Release`), or
/// `own_buffer` when `arena` is `None` (`> ARENA_PIECE_MOST`), to offset `at`
/// of the card buffer.
pub(crate) struct Queued {
    pub(crate) own_buffer: Option<ID3D12Resource>,
    pub(crate) offset: u64,
    pub(crate) arena: Option<usize>,
    pub(crate) at: u64,
    pub(crate) len: u64,
}

impl Queued {
    #[inline]
    pub(crate) fn copy_to<'a>(
        &'a self,
        buffer: &'a ID3D12Resource,
        arenas: &'a [Option<ID3D12Resource>],
    ) -> CopyRef<'a> {
        let from = match self.arena {
            Some(i) => arenas[i].as_ref().expect("queued arena buffer cloned in take_for_send"),
            None => self.own_buffer.as_ref().expect("queued own buffer"),
        };
        CopyRef {
            class: CopyClass::Heap,
            to: buffer,
            from,
            offset: self.offset,
            at: self.at,
            len: self.len,
        }
    }
}

/// The card buffer and what it is of.
struct Heap {
    /// Title memory `[start, end)`: the heap's title buffer.
    start: usize,
    end: usize,
    /// Its copy, the fed heap (`Shadow::fed`), which holds the card buffer.
    shadow: Arc<Shadow>,
}

/// What the feed holds, under one lock: an announcement takes its bytes and
/// queues its copy under it, so the copies are queued in the order the
/// bytes were taken, whatever threads announce.
///
/// The lock protects what the feed holds; the host's calls that make memory
/// (upload memory, `crate::staging`) are made with no lock held, since every
/// submission takes this lock ([`send`]). Where a range needs upload memory
/// not yet made, the announcement lets the lock go, has it made, takes the
/// lock again and goes on from that range ([`written`], [`fill`]).
struct Feed {
    heap: Option<Heap>,
    queued: Vec<Queued>,
    /// Monotonic sequence numbers matching `queued` for merging TLS feed lanes
    /// (`LARP_TLS_FEED_LANES`, `46-ravana 8166e520`) in exact last-writer-wins order.
    queued_seqs: Vec<u64>,
    /// Bitmask of copy-fence domains (`COPY_MASK_FH`, `COPY_MASK_OTHER`)
    /// touched by entries currently sitting in `self.queued`.
    queued_mask: u8,
    /// Bitmask of copy-fence domains currently between `take_for_send` and
    /// `copy_signaled` (holding `u64::MAX` awaiting a copy-queue fence value).
    in_send_mask: u8,
    /// Last signaled copy-queue fence value per domain (`[0]` = Frame Heaps 1-3,
    /// `[1]` = Other), updated under `FEED` in `copy_signaled`.
    last_signaled: [u64; 2],
    staging: Staging,
    /// The ranges the card alone writes, `[from, to)`, sorted and apart
    /// ([`cards_own`]).
    cards_own: Vec<(usize, usize)>,
    /// The heap's named parts ([`regions`]), for the check's report.
    #[cfg(feature = "diagnostics")]
    regions: Vec<Region>,
    /// With the check ([`check_on`]): the heap's bytes as the feed queued
    /// them, from the heap's start.
    #[cfg(feature = "diagnostics")]
    model: Option<Vec<u8>>,
    /// With the check: the differing ranges of lists' reads being followed
    /// to the announcements that cover them.
    #[cfg(feature = "diagnostics")]
    follow: Follow,
}

static FEED: Mutex<Feed> = Mutex::new(Feed {
    heap: None,
    queued: Vec::new(),
    queued_seqs: Vec::new(),
    queued_mask: 0,
    in_send_mask: 0,
    last_signaled: [0, 0],
    staging: Staging::new("upload memory of the fed graphics heap", uploads_made),
    cards_own: Vec::new(),
    #[cfg(feature = "diagnostics")]
    regions: Vec::new(),
    #[cfg(feature = "diagnostics")]
    model: None,
    #[cfg(feature = "diagnostics")]
    follow: Follow::new(),
});

/// Read-mostly transient pool range and `layer_wrote` bounding envelope,
/// isolated on their own 64-byte cache line away from `FEED: Mutex<Feed>`.
#[repr(C, align(64))]
struct WriteBackRegions {
    /// The transient pool's title range `[from, to)` ([`transient_pool`]).
    transient: [AtomicU64; 2],
    /// Bounding envelope `[min, max)` of all `layer_wrote` writes inside the fed heap
    /// so a single `WriteBufferImmediate` outside Frame Heaps 1–3 / Transient Pool
    /// never permanently forces all bulk `WriteBack > 16 KiB` writes onto `DIRECT_LOCKS`.
    layer_env: [AtomicUsize; 2],
}

static WRITEBACK_REGIONS: WriteBackRegions = WriteBackRegions {
    transient: [const { AtomicU64::new(0) }; 2],
    layer_env: [AtomicUsize::new(usize::MAX), AtomicUsize::new(0)],
};

/// The title's transient pool is `[range.0, range.1)` of title memory: the
/// check leaves it out ([`flipped`]).
pub fn transient_pool(range: (usize, usize)) {
    WRITEBACK_REGIONS.transient[0].store(range.0 as u64, Ordering::Relaxed);
    WRITEBACK_REGIONS.transient[1].store(range.1 as u64, Ordering::Relaxed);
}

/// `LARP_HEAP_CHECK=1` (diagnostics builds): the check of what went up
/// against title memory, at each flip and at each list's submission.
#[cfg(feature = "diagnostics")]
pub(crate) fn check_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_HEAP_CHECK").is_some_and(|v| v == "1"))
}

#[cfg(not(feature = "diagnostics"))]
pub(crate) const fn check_on() -> bool {
    false
}

fn feed() -> std::sync::MutexGuard<'static, Feed> {
    FEED.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn trim_uploads(finished: u64, now: u64) {
    keep::sweep();
    let released = match FEED.try_lock() {
        Ok(mut feed) => feed.staging.trim(finished, now),
        Err(_) => return,
    };
    if !released.is_empty() {
        tracing::debug!(arenas = released.len(), "fed graphics heap: released idle upload arenas");
    }
}

#[repr(align(64))]
struct AlignedQueued(AtomicBool);

/// Whether copies are queued (asked at every submission); isolated on its own
/// 64-byte cache line away from read-mostly [`META`] and [`COPY_FENCES`].
static QUEUED: AlignedQueued = AlignedQueued(AtomicBool::new(false));

/// Whether the fed graphics heap is backed by direct CPU-visible `GPU_UPLOAD` memory.
#[inline]
pub(crate) fn is_direct() -> bool {
    META.direct_ptr.load(Ordering::Relaxed) != 0
}

/// `LARP_DIRECT_GRAPHICS_HEAP` (`FN2-MEM.3`, default ON; `0`/`off`/`false`/`no` disables):
/// enables split ReBAR `GPU_UPLOAD` direct write-through, `cards_own` host RAM reclaim,
/// and `ID3D12Device13::OpenExistingHeapFromAddress1` (`L0`) constant sub-ranges.
#[inline(always)]
pub(crate) const fn direct_graphics_heap_enabled() -> bool {
    true
}

static HEAPFEED_DIRECT_BYTES: AtomicU64 = AtomicU64::new(0);
static CARDS_OWN_RECLAIMED_BYTES: AtomicU64 = AtomicU64::new(0);
static CARDS_OWN_DISCARDED_BYTES: AtomicU64 = AtomicU64::new(0);
static LAST_SPLIT_HEAP_LOG_STEP: AtomicU64 = AtomicU64::new(0);

/// `FN2-MEM.3` (`121-cointosser` contiguous 4 GiB reserved-resource split + `09-darner` `on256`).
static CONTIGUOUS_ACTIVE: AtomicBool = AtomicBool::new(false);
static CONTIGUOUS_REBAR_END: AtomicUsize = AtomicUsize::new(0);
static CONTIGUOUS_WINDOW: OnceLock<Arc<space::ContiguousWindow>> = OnceLock::new();
static CONTIGUOUS_TURNS: OnceLock<turns::Turns> = OnceLock::new();
static CONTIGUOUS_FRAME_COUNTER: AtomicU64 = AtomicU64::new(0);
static ON256_SITES_PATCHED: AtomicU64 = AtomicU64::new(0);

/// Registers the active contiguous 4 GiB `CreateReservedResource` split window
/// created by `Shadow::fed_copy` when `LARP_CONTIGUOUS_GFX_HEAP=1`.
pub(crate) fn register_contiguous_window(win: Arc<space::ContiguousWindow>) {
    let rebar_end = (win.title_start + win.rebar_bytes) as usize;
    let _ = CONTIGUOUS_WINDOW.set(win);
    CONTIGUOUS_REBAR_END.store(rebar_end, Ordering::Release);
    CONTIGUOUS_ACTIVE.store(true, Ordering::Release);
}

/// Records the total patched `on256` CBV alignment sites (`6` base or `18` extended).
pub fn record_on256_sites_patched(count: u64) {
    ON256_SITES_PATCHED.store(count, Ordering::Relaxed);
    tracing::info!(
        on256_sites_patched = count,
        "fn2_mem3_cointosser: on256 CBV alignment sites active"
    );
}

thread_local! {
    /// Last upper-split `[from, to)` handled by `written()` on this thread so
    /// the immediate `record_draw92_copy()` call in `drawpacket_built` avoids
    /// double-copying the exact same 92-byte draw record.
    static LAST_CONTIG_CLWB_SPAN: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
    /// Spans just copied by `Turns::job_with_spans()` on this thread while
    /// `hook_frame_done()` runs RAGE's original `+0x267_8250`, allowing
    /// `written(..., Event::WriteBack)` to skip redundant re-copies.
    static FRAME_DONE_COPIED: std::cell::Cell<Option<turns::CopiedSpans>> = const { std::cell::Cell::new(None) };
}

/// Restores the previous thread-local `FRAME_DONE_COPIED` spans when
/// `hook_frame_done()` finishes calling RAGE's original `+0x267_8250`.
#[must_use]
pub struct FrameDoneGuard(Option<turns::CopiedSpans>);

impl Drop for FrameDoneGuard {
    #[inline]
    fn drop(&mut self) {
        flush_wc();
        FRAME_DONE_COPIED.set(self.0);
    }
}

/// Subtracts up to 4 covered `(start, end)` spans from `[from, to)`, writing
/// uncovered remaining intervals into `out` and returning the count (`<= 5`).
#[inline]
fn subtract_covered_spans(
    from: usize,
    to: usize,
    covered: &[(usize, usize)],
    out: &mut [(usize, usize); 5],
) -> usize {
    if from >= to {
        return 0;
    }
    out[0] = (from, to);
    let mut count = 1usize;
    let mut tmp = [(0usize, 0usize); 5];
    for &(sa, sb) in covered {
        if sa >= sb {
            continue;
        }
        let mut next = 0usize;
        for &(a, b) in &out[..count] {
            if sb <= a || sa >= b {
                tmp[next] = (a, b);
                next += 1;
            } else {
                if a < sa {
                    tmp[next] = (a, sa);
                    next += 1;
                }
                if sb < b {
                    tmp[next] = (sb, b);
                    next += 1;
                }
            }
        }
        out[..next].copy_from_slice(&tmp[..next]);
        count = next;
        if count == 0 {
            break;
        }
    }
    count
}

#[inline]
fn take_draw92_deduped(at: usize, end: usize, rebar_end: usize) -> bool {
    let (last_from, last_to) = LAST_CONTIG_CLWB_SPAN.replace((0, 0));
    let upper_from = at.max(rebar_end);
    upper_from >= last_from && end <= last_to && last_from < last_to
}

/// Routes an upper-split `[from, to)` announcement through either Turns-owned
/// skip (`Event::Flip` on an un-taken FH1–FH3 snapshot), `FRAME_DONE_COPIED`
/// subtraction (`Event::WriteBack` inside `hook_frame_done()` `orig()`), or
/// `copy_span(a, b - a)`.
#[inline]
fn route_contiguous_upper(
    from: usize,
    to: usize,
    event: Event,
    turns: Option<&turns::Turns>,
    mut copy_span: impl FnMut(usize, usize) -> bool,
) {
    if from >= to {
        return;
    }
    if event == Event::Flip
        && let Some(t) = turns
    {
        // SAFETY: caller provides a `Turns` wired to live title globals.
        if unsafe { t.claim_flip_range(from, to) } {
            space::record_flip_skipped_for_turns((to - from) as u64);
            return;
        }
    }
    if event == Event::WriteBack
        && let Some(spans) = FRAME_DONE_COPIED.get()
    {
        let mut remain = [(0usize, 0usize); 5];
        let count = subtract_covered_spans(from, to, &spans, &mut remain);
        let kept: usize = remain[..count].iter().map(|&(a, b)| b - a).sum();
        let skipped = (to - from).saturating_sub(kept);
        if skipped != 0 {
            space::record_wb_skipped_for_turns(skipped as u64);
        }
        for &(a, b) in &remain[..count] {
            if copy_span(a, b - a) {
                space::record_clwb_event_tls(true, (b - a) as u64);
            }
        }
        LAST_CONTIG_CLWB_SPAN.set((from, to));
        return;
    }
    if copy_span(from, to - from) {
        space::record_clwb_event_tls(event == Event::WriteBack, (to - from) as u64);
        LAST_CONTIG_CLWB_SPAN.set((from, to));
    }
}

/// Explicit unbatched `92 B` draw-record copy (`+0x35A_3B80` `drawpacket_built`).
/// Increments `contiguous_draw92_copies` and copies into `DEFAULT` VRAM tiles
/// when the record lies in the upper cached-RAM split and wasn't just copied by
/// the preceding `heapfeed::written()` call on this thread.
pub fn record_draw92_copy(at: usize, bytes: usize) {
    if at == 0 || bytes == 0 {
        return;
    }
    if !CONTIGUOUS_ACTIVE.load(Ordering::Acquire) {
        space::record_draw92_op_tls(false, 0);
        return;
    }
    let rebar_end = CONTIGUOUS_REBAR_END.load(Ordering::Relaxed);
    let end = at.saturating_add(bytes);
    if end <= rebar_end {
        LAST_CONTIG_CLWB_SPAN.set((0, 0));
        space::record_draw92_op_tls(false, 0);
        return;
    }
    if take_draw92_deduped(at, end, rebar_end) {
        space::record_draw92_op_tls(true, 0);
        return;
    }
    let copied = CONTIGUOUS_WINDOW
        .get()
        .is_some_and(|win| {
            lasting_diff::invalidate_overlap(at, end);
            win.clwb_copy(at, bytes)
        });
    space::record_draw92_op_tls(false, if copied { bytes as u64 } else { 0 });
}

/// Advances the 6-frame granule tracker (`121-cointosser` `space.rs:1044` double-leave guard)
/// and emits the periodic 10s `fn2_mem3_contig_stats` Stage-0 breakdown.
pub fn contiguous_advance_frame() {
    if !CONTIGUOUS_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let now = CONTIGUOUS_FRAME_COUNTER.fetch_add(1, Ordering::Relaxed) + 1;
    if let Some(win) = CONTIGUOUS_WINDOW.get() {
        win.advance_frame(now);
        let turns_snaps = CONTIGUOUS_TURNS
            .get()
            .map_or(0, |t| t.snapshots.load(Ordering::Relaxed));
        space::maybe_log_contig_stage0(win, turns_snaps);
    }
}

/// Initializes the `turns::Turns` snapshot queue for `+0x30_2810` / `+0x267_8250`
/// / `+0x267_84B0` (`121-cointosser` `turns.rs`).
pub fn turns_init(
    base: usize,
    count_rva: usize,
    fh_cur_rva: usize,
    fh_at_rva: usize,
    lasting_rva: usize,
) {
    let _ = CONTIGUOUS_TURNS.set(turns::Turns::new(turns::TurnsLayout {
        base,
        count_rva,
        frame_heaps_cur_rva: fh_cur_rva,
        frame_heaps_at_rva: fh_at_rva,
        lasting_rva,
    }));
}

struct ContiguousCardSink<'a>(&'a space::ContiguousWindow);

/// Pure env parser for `LARP_DIRECT_LASTING_DIFF` (default ON; `0`/`off`/`false`/`no` disables).
#[inline]
fn parse_direct_lasting_diff(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Burn-in kill-switch (`LARP_DIRECT_LASTING_DIFF=0`) restoring blind full
/// `GPU_UPLOAD` ReBAR copies for `>= 8 MiB` `LASTING` `WriteBack`s on flat
/// `LARP_FED_HEAP_DIRECT=1` (default ON).
fn direct_lasting_diff_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("LARP_DIRECT_LASTING_DIFF").ok();
        let on = parse_direct_lasting_diff(raw.as_deref());
        tracing::info!(
            on,
            "heapfeed: lasting_diff wired into flat direct GPU_UPLOAD WriteBack (LARP_DIRECT_LASTING_DIFF=0 restores full BAR1 copy)"
        );
        on
    })
}

/// Burn-in kill-switch (`LARP_CONTIGUOUS_LASTING_DIFF=0`) restoring full
/// `whole_copy()` of `LASTING` inside `ContiguousCardSink::copy_whole_lasting`
/// (`NS3-2.1`, default ON).
fn contiguous_lasting_diff_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("LARP_CONTIGUOUS_LASTING_DIFF").ok();
        let on = !matches!(
            raw.as_deref().map(str::trim).map(str::to_ascii_lowercase).as_deref(),
            Some("0" | "off" | "false" | "no")
        );
        tracing::info!(
            on,
            "heapfeed: lasting_diff wired into contiguous whole_lasting_copy (LARP_CONTIGUOUS_LASTING_DIFF=0 restores full copy)"
        );
        on
    })
}

impl turns::CardSink for ContiguousCardSink<'_> {
    fn copy_whole(&self, at: usize, bytes: usize) {
        let _ = self.0.whole_copy(at, bytes);
    }

    fn copy_whole_fh(&self, at: usize, bytes: usize) {
        if let Some(end) = at.checked_add(bytes) {
            lasting_diff::invalidate_overlap(at, end);
        }
        let copied = self.0.whole_copy(at, bytes);
        if copied != 0 {
            space::record_whole_fh_bytes(copied as u64);
        }
    }

    fn copy_whole_lasting(&self, at: usize, bytes: usize) {
        if !self.0.in_cached_split(at, bytes) {
            return;
        }
        if contiguous_lasting_diff_enabled()
            && let Some(end) = at.checked_add(bytes)
            && let Some((_guard, plan)) = lasting_diff::acquire_and_diff(at, end)
        {
            let forced_pages = plan
                .forced_snap
                .iter()
                .map(|w| w.count_ones() as usize)
                .sum();
            let stats = if plan.collapsed && plan.full_seed.is_none() {
                // Fallback to full `whole_copy` if `>75%` dirty and seed snapshot failed.
                let mut st = self.0.whole_lasting_copy(at, bytes);
                st.diff_bytes_copied = st.whole_bytes;
                st.diff_forced_pages = forced_pages as u64;
                st
            } else {
                self.0.whole_lasting_copy_diff_payload(
                    at,
                    bytes,
                    plan.full_seed.as_deref(),
                    &plan.spans,
                    &plan.line_updates,
                    plan.tail_update.as_ref(),
                    forced_pages,
                )
            };
            // Commit shadow strictly after GPU WC copy + single turn-close `_mm_sfence()`.
            lasting_diff::commit_plan(plan);
            space::record_lasting_stats(stats);
            return;
        }
        let stats = self.0.whole_lasting_copy(at, bytes);
        space::record_lasting_stats(stats);
    }

    fn count_completed(&self, _count: u64) {
        // Count advancement already ordered strictly inside `Turns::drain_specific`.
    }
}

/// Called at `+0x30_2810` (`counts`) to snapshot FH1–FH3 *before* `frameheap_flip`.
pub fn turns_on_count() -> u64 {
    if !CONTIGUOUS_ACTIVE.load(Ordering::Acquire) {
        return 0;
    }
    flush_wc();
    let Some(t) = CONTIGUOUS_TURNS.get() else {
        return 0;
    };
    // SAFETY: `turns_init` received verified retail `1.0.2.1` RVAs for the mapped image.
    unsafe { t.counts_observed() }
}

/// Called in `+0x267_8250` (`FRAME_DONE`) to drain the oldest snapshot plus `LASTING`
/// and guard the immediately following `orig()` call so redundant `Event::WriteBack`
/// announcements on the exact same thread are skipped without double-copying.
pub fn turns_on_frame_done_guard() -> FrameDoneGuard {
    let prev = FRAME_DONE_COPIED.get();
    if !CONTIGUOUS_ACTIVE.load(Ordering::Acquire) {
        return FrameDoneGuard(prev);
    }
    flush_wc();
    let (Some(t), Some(win)) = (CONTIGUOUS_TURNS.get(), CONTIGUOUS_WINDOW.get()) else {
        return FrameDoneGuard(prev);
    };
    let sink = ContiguousCardSink(win);
    // SAFETY: `turns_init` received verified retail `1.0.2.1` RVAs for the mapped image.
    let copied = unsafe { t.job_with_spans(&sink) };
    if copied.is_some() {
        FRAME_DONE_COPIED.set(copied);
    }
    FrameDoneGuard(prev)
}

/// Called right before `+0x267_84B0` (`frameheap_flip`) rotates bases.
pub fn turns_on_flip_begin() {
    if !CONTIGUOUS_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    if let Some(t) = CONTIGUOUS_TURNS.get() {
        // SAFETY: `turns_init` received verified retail `1.0.2.1` RVAs.
        unsafe { t.turning() };
    }
}

/// Called right after `+0x267_84B0` (`frameheap_flip`) rotates bases to ensure no
/// reused heap base overwrites an uncopied snapshot.
pub fn turns_on_flip_end() {
    if !CONTIGUOUS_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    flush_wc();
    if let (Some(t), Some(win)) = (CONTIGUOUS_TURNS.get(), CONTIGUOUS_WINDOW.get()) {
        let sink = ContiguousCardSink(win);
        // SAFETY: `turns_init` received verified retail `1.0.2.1` RVAs.
        unsafe {
            t.turned(&sink);
        }
    }
}

/// Snapshot of all six `FN2-MEM.3` Stage-0 counters.
pub fn contiguous_stage0_stats() -> (u64, u64, u64, u64, u64, u64) {
    space::flush_contig_tls_stats();
    let turns_snaps = CONTIGUOUS_TURNS
        .get()
        .map_or(0, |t| t.snapshots.load(Ordering::Relaxed));
    (
        space::CONTIGUOUS_REBAR_TILES.load(Ordering::Relaxed),
        space::CONTIGUOUS_CLWB_BYTES.load(Ordering::Relaxed),
        space::CONTIGUOUS_DRAW92_COPIES.load(Ordering::Relaxed),
        turns_snaps,
        space::GRANULE_DOUBLE_LEAVE_SAVED.load(Ordering::Relaxed),
        ON256_SITES_PATCHED.load(Ordering::Relaxed),
    )
}

/// Crisp Stage-0 snapshot for `NS3-2.1` verification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ContiguousStage0Snapshot {
    pub whole_fh_bytes: u64,
    pub whole_retries: u64,
    pub dirty_range_bytes: u64,
    pub clwb_sfences: u64,
    pub lastings_skipped: u64,
}

/// Returns the live `NS3-2.1` Stage-0 counter snapshot (`whole_fh_bytes`,
/// `whole_retries`, `dirty_range_bytes`, `clwb_sfences`, `lastings_skipped`).
pub fn contiguous_stage0_snapshot() -> ContiguousStage0Snapshot {
    space::flush_contig_tls_stats();
    let whole_retries = CONTIGUOUS_WINDOW.get().map_or(0, |win| {
        win.cached.as_ref().map_or(0, space::CachedSplit::retries)
    });
    ContiguousStage0Snapshot {
        whole_fh_bytes: space::CONTIG_WHOLE_FH_BYTES.load(Ordering::Relaxed),
        whole_retries,
        dirty_range_bytes: space::CONTIG_DIRTY_RANGE_BYTES.load(Ordering::Relaxed),
        clwb_sfences: space::CONTIG_WC_SFENCES_EMITTED.load(Ordering::Relaxed),
        lastings_skipped: space::CONTIG_LASTING_CLEAN_FAST_SKIPS.load(Ordering::Relaxed),
    }
}

/// Snapshot of `NS3-2.1` Stage-0 counters:
/// `(tls_epoch_clean_skips, wc_sfences_elided, wc_sfences_emitted, rebar_direct_bytes, ipi_calls)`.
pub fn contiguous_ns3_2_1_stats() -> (u64, u64, u64, u64, u64) {
    space::flush_contig_tls_stats();
    (
        space::CONTIG_TLS_EPOCH_CLEAN_SKIPS.load(Ordering::Relaxed),
        space::CONTIG_WC_SFENCES_ELIDED.load(Ordering::Relaxed),
        space::CONTIG_WC_SFENCES_EMITTED.load(Ordering::Relaxed),
        space::CONTIG_REBAR_DIRECT_BYTES.load(Ordering::Relaxed),
        space::CONTIG_IPI_CALLS.load(Ordering::Relaxed),
    )
}

thread_local! {
    static LOCAL_DIRECT_BYTES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[inline(always)]
fn record_direct_bytes(bytes: u64) {
    if bytes == 0 {
        return;
    }
    LOCAL_DIRECT_BYTES.with(|c| {
        let sum = c.get().saturating_add(bytes);
        if sum >= (1 << 20) {
            c.set(0);
            HEAPFEED_DIRECT_BYTES.fetch_add(sum, Ordering::Relaxed);
            maybe_log_split_heap_stage0();
        } else {
            c.set(sum);
        }
    });
}

/// Stage 0 `(heapfeed_direct_bytes, heapfeed_cards_own_reclaimed_mib)` (`FN2-MEM.3`).
pub(crate) fn split_heap_stage0_stats() -> (u64, u64) {
    let reclaimed = CARDS_OWN_RECLAIMED_BYTES
        .load(Ordering::Relaxed)
        .saturating_add(CARDS_OWN_DISCARDED_BYTES.load(Ordering::Relaxed));
    (
        HEAPFEED_DIRECT_BYTES.load(Ordering::Relaxed),
        reclaimed >> 20,
    )
}

fn maybe_log_split_heap_stage0() {
    let (rebar_bytes, reclaimed_mib) = split_heap_stage0_stats();
    let step = (rebar_bytes >> 34)
        .saturating_add(reclaimed_mib >> 4)
        .max(u64::from(rebar_bytes >= (1 << 20) || reclaimed_mib > 0));
    let prev = LAST_SPLIT_HEAP_LOG_STEP.load(Ordering::Relaxed);
    if step > prev && LAST_SPLIT_HEAP_LOG_STEP.compare_exchange(prev, step, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
        tracing::info!(
            "mem_singletruth_heap: heapfeed_rebar_copy_bytes={rebar_bytes} \
             heapfeed_cards_own_reclaimed_mib={reclaimed_mib}"
        );
    }
}

/// Coalesces overlapping or adjacent `[from, to)` spans into minimal contiguous WC bursts.
fn coalesce_adjacent_spans(mut spans: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    spans.retain(|&(a, b)| a < b);
    if spans.len() < 2 {
        return spans;
    }
    spans.sort_unstable();
    let mut write = 0usize;
    for read in 1..spans.len() {
        let (a, b) = spans[read];
        if a <= spans[write].1 {
            spans[write].1 = spans[write].1.max(b);
        } else {
            write += 1;
            spans[write] = (a, b);
        }
    }
    spans.truncate(write + 1);
    spans
}

/// Coalesces adjacent contiguous same-arena `Queued` DMA copies in place (non-ReBAR fallback).
fn coalesce_adjacent_queued(queued: &mut Vec<Queued>) {
    if queued.len() < 2 {
        return;
    }
    let mut write = 0usize;
    for read in 1..queued.len() {
        let can_merge = queued[write].arena.is_some()
            && queued[write].arena == queued[read].arena
            && queued[write].offset.checked_add(queued[write].len) == Some(queued[read].offset)
            && queued[write].at.checked_add(queued[write].len) == Some(queued[read].at);
        if can_merge {
            queued[write].len += queued[read].len;
        } else {
            write += 1;
            if write != read {
                queued.swap(write, read);
            }
        }
    }
    queued.truncate(write + 1);
}

/// Lock-free `cards_own` host-RAM reclaim slots (`MEM_DECOMMIT` with auto-recommit VEH).
const CARDS_OWN_RECLAIM_SLOTS: usize = 32;
const CARDS_OWN_PAGE: usize = 64 << 10;
const CARDS_OWN_MAX_PAGES_PER_SLOT: usize = 4096; // 256 MiB per slot
const CARDS_OWN_MAX_SLOT_BYTES: usize = CARDS_OWN_MAX_PAGES_PER_SLOT * CARDS_OWN_PAGE;
const CARDS_OWN_PIN_WORDS: usize = CARDS_OWN_MAX_PAGES_PER_SLOT / 64;

struct ReclaimedCardSlot {
    start: AtomicUsize,
    end: AtomicUsize,
    pinned: [AtomicU64; CARDS_OWN_PIN_WORDS],
}

impl ReclaimedCardSlot {
    const fn new() -> Self {
        Self {
            start: AtomicUsize::new(0),
            end: AtomicUsize::new(0),
            pinned: [const { AtomicU64::new(0) }; CARDS_OWN_PIN_WORDS],
        }
    }
}

static RECLAIMED_CARDS_OWN: [ReclaimedCardSlot; CARDS_OWN_RECLAIM_SLOTS] =
    [const { ReclaimedCardSlot::new() }; CARDS_OWN_RECLAIM_SLOTS];
static RECLAIMED_CARDS_OWN_COUNT: AtomicUsize = AtomicUsize::new(0);
static RECLAIMED_CARDS_OWN_LIST: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

fn install_cards_own_recommit_veh() {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
        use windows_sys::Win32::System::Diagnostics::Debug::{
            AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
            EXCEPTION_POINTERS,
        };
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};

        unsafe extern "system" fn on_cards_own_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
            // SAFETY: kernel-provided exception pointers.
            let r = unsafe { &*(*info).ExceptionRecord };
            if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            let at = r.ExceptionInformation[1];
            let count = RECLAIMED_CARDS_OWN_COUNT
                .load(Ordering::Acquire)
                .min(CARDS_OWN_RECLAIM_SLOTS);
            for slot in RECLAIMED_CARDS_OWN.iter().take(count) {
                let s = slot.start.load(Ordering::Acquire);
                let e = slot.end.load(Ordering::Relaxed);
                if s == 0 || at < s || at >= e {
                    continue;
                }
                let page_idx = (at - s) / CARDS_OWN_PAGE;
                if page_idx >= CARDS_OWN_MAX_PAGES_PER_SLOT {
                    return EXCEPTION_CONTINUE_SEARCH;
                }
                let page_addr = s + page_idx * CARDS_OWN_PAGE;
                // SAFETY: `page_addr` is inside a live `MEM_DECOMMIT`ed `cards_own` reservation.
                if unsafe { VirtualAlloc(page_addr as *const _, CARDS_OWN_PAGE, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
                    return EXCEPTION_CONTINUE_SEARCH;
                }
                let bit = 1u64 << (page_idx & 63);
                if (slot.pinned[page_idx >> 6].fetch_or(bit, Ordering::Release) & bit) == 0 {
                    CARDS_OWN_RECLAIMED_BYTES.fetch_sub(CARDS_OWN_PAGE as u64, Ordering::Relaxed);
                }
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            EXCEPTION_CONTINUE_SEARCH
        }

        static ONCE: std::sync::Once = std::sync::Once::new();
        // SAFETY: lock-free, allocation-free VEH scoped strictly to `RECLAIMED_CARDS_OWN`.
        ONCE.call_once(|| unsafe {
            AddVectoredExceptionHandler(1, Some(on_cards_own_fault));
        });
    }
}

/// Strictly interior 64 KiB-aligned sub-range of `[from, to)` clamped inside `[heap_start, heap_end)`.
fn interior_cards_own_64k(from: usize, to: usize, heap_start: usize, heap_end: usize) -> Option<(usize, usize)> {
    let lo = from.max(heap_start);
    let hi = to.min(heap_end);
    if lo >= hi {
        return None;
    }
    let s64 = lo.checked_next_multiple_of(CARDS_OWN_PAGE)?;
    let e64 = hi & !(CARDS_OWN_PAGE - 1);
    (s64 < e64).then_some((s64, e64))
}

/// Reclaims host RAM backing strictly interior 64 KiB pages of GPU-only `cards_own`
/// (Frame Heaps 4 & 5) once registered. Uses `VirtualFree(MEM_DECOMMIT)` guarded
/// by `on_cards_own_fault` on `MEM_PRIVATE` regions, and falls back to
/// `DiscardVirtualMemory` on `MEM_MAPPED` views. Runs at most once per range.
fn reclaim_cards_own_host_ram(joined: &[(usize, usize)]) {
    if !direct_graphics_heap_enabled() || check_on() || joined.is_empty() {
        return;
    }
    let Some((heap_start, heap_end)) = range() else {
        return;
    };
    let (hs, he) = (heap_start as usize, heap_end as usize);
    // Fast lock-free skip when every eligible chunk is already registered.
    let count = RECLAIMED_CARDS_OWN_COUNT
        .load(Ordering::Acquire)
        .min(CARDS_OWN_RECLAIM_SLOTS);
    let mut any_new = false;
    'outer: for &(a, b) in joined {
        let Some((s64, e64)) = interior_cards_own_64k(a, b, hs, he) else {
            continue;
        };
        let mut cur = s64;
        while cur < e64 {
            let chunk_end = cur.saturating_add(CARDS_OWN_MAX_SLOT_BYTES).min(e64);
            let seen = RECLAIMED_CARDS_OWN.iter().take(count).any(|slot| {
                let ss = slot.start.load(Ordering::Relaxed);
                let se = slot.end.load(Ordering::Relaxed);
                ss <= cur && chunk_end <= se
            });
            if !seen {
                any_new = true;
                break 'outer;
            }
            cur = chunk_end;
        }
    }
    if !any_new {
        return;
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{
            DiscardVirtualMemory, MEM_COMMIT, MEM_DECOMMIT, MEM_MAPPED, MEM_PRIVATE,
            MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualFree, VirtualQuery,
        };
        let mut list = RECLAIMED_CARDS_OWN_LIST.lock().unwrap_or_else(|e| e.into_inner());
        let mut reclaimed_any = false;
        for &(a, b) in joined {
            let Some((s64, e64)) = interior_cards_own_64k(a, b, hs, he) else {
                continue;
            };
            let mut cur = s64;
            while cur < e64 {
                let target_end = cur.saturating_add(CARDS_OWN_MAX_SLOT_BYTES).min(e64);
                let mut mbi = MEMORY_BASIC_INFORMATION::default();
                // SAFETY: queries our own live graphics heap reservation.
                let got = unsafe { VirtualQuery(cur as *const _, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()) };
                if got == 0 {
                    break;
                }
                let region_end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize);
                if region_end <= cur {
                    break;
                }
                let next_cur = target_end.min(region_end);
                if mbi.State != MEM_COMMIT || (mbi.Protect & 0xFF) != PAGE_READWRITE {
                    cur = next_cur.next_multiple_of(CARDS_OWN_PAGE);
                    continue;
                }
                let ce = next_cur & !(CARDS_OWN_PAGE - 1);
                if ce <= cur {
                    cur = next_cur.next_multiple_of(CARDS_OWN_PAGE);
                    continue;
                }
                if list.iter().any(|&(ls, le)| ls <= cur && ce <= le) {
                    cur = ce;
                    continue;
                }
                let len = ce - cur;
                if mbi.Type == MEM_PRIVATE {
                    let idx = RECLAIMED_CARDS_OWN_COUNT.load(Ordering::Relaxed);
                    if idx >= CARDS_OWN_RECLAIM_SLOTS {
                        break;
                    }
                    install_cards_own_recommit_veh();
                    // Arm slot BEFORE `VirtualFree` so any concurrent fault auto-recommits.
                    RECLAIMED_CARDS_OWN[idx].end.store(ce, Ordering::Relaxed);
                    RECLAIMED_CARDS_OWN[idx].start.store(cur, Ordering::Release);
                    RECLAIMED_CARDS_OWN_COUNT.store(idx + 1, Ordering::Release);
                    // SAFETY: interior 64 KiB pages of `MEM_PRIVATE` `cards_own`; VEH armed above.
                    if unsafe { VirtualFree(cur as *mut _, len, MEM_DECOMMIT) } != 0 {
                        CARDS_OWN_RECLAIMED_BYTES.fetch_add(len as u64, Ordering::Relaxed);
                        list.push((cur, ce));
                        reclaimed_any = true;
                    } else {
                        RECLAIMED_CARDS_OWN[idx].start.store(0, Ordering::Release);
                        RECLAIMED_CARDS_OWN[idx].end.store(0, Ordering::Relaxed);
                    }
                } else if mbi.Type == MEM_MAPPED {
                    // SAFETY: section-backed view; `DiscardVirtualMemory` drops working-set pages cleanly.
                    if unsafe { DiscardVirtualMemory(cur as *mut _, len) } == 0 {
                        CARDS_OWN_DISCARDED_BYTES.fetch_add(len as u64, Ordering::Relaxed);
                        list.push((cur, ce));
                        reclaimed_any = true;
                    }
                }
                cur = ce;
            }
        }
        drop(list);
        if reclaimed_any {
            maybe_log_split_heap_stage0();
        }
    }
}

/// Copy-fence domain bitmask (`17E-1` split copy fences):
/// - `COPY_MASK_FH`: verified 3-buffered Frame Heaps 1–3 (`WriteBack` / `Flip`).
/// - `COPY_MASK_OTHER`: `TransientPool`, `Material`, `RecordPool`, `InstanceLists`,
///   `gpupool`, `<3`-buffered heaps, and `Layer`.
const COPY_MASK_FH: u8 = 1 << 0;
const COPY_MASK_OTHER: u8 = 1 << 1;

/// Copy-queue fence sentinel values for asymmetric Dekker synchronization:
/// - `< FENCE_BLOCKED_UNFLUSHED`: idle (`0`) or signaled copy-queue fence value.
/// - `FENCE_BLOCKED_UNFLUSHED` (`u64::MAX - 1`): fallback active, `FlushProcessWriteBuffers()` in progress.
/// - `FENCE_BLOCKED_FLUSHED` (`u64::MAX`): fallback active and all core store buffers already drained.
const FENCE_BLOCKED_UNFLUSHED: u64 = u64::MAX - 1;
const FENCE_BLOCKED_FLUSHED: u64 = u64::MAX;

/// Split copy-queue fences and fallback generations grouped on a dedicated
/// 64-byte cache line away from read-mostly [`META`] and [`QUEUED`].
#[repr(align(64))]
struct CopyFences {
    /// Copy-queue fence value signaled behind the latest fed-heap copy-queue DMA
    /// touching verified Frame Heaps 1–3 (`0` = idle, `>= FENCE_BLOCKED_UNFLUSHED` =
    /// queued or unsignaled).
    frame_heap_fence: AtomicU64,
    /// Copy-queue fence value signaled behind the latest fed-heap copy-queue DMA
    /// touching non-Frame-Heap ranges (`TransientPool`, `Material`, `RecordPool`,
    /// `InstanceLists`, `gpupool`, `<3`-buffered heaps).
    other_fence: AtomicU64,
    /// Monotonic generations bumped on copy-queue fallback per domain while
    /// `META.direct_ptr != 0`, preventing an older [`copy_signaled`] from
    /// overwriting a newer `u64::MAX` barrier in the same domain.
    frame_heap_gen: AtomicU64,
    other_gen: AtomicU64,
}

static COPY_FENCES: CopyFences = CopyFences {
    frame_heap_fence: AtomicU64::new(0),
    other_fence: AtomicU64::new(0),
    frame_heap_gen: AtomicU64::new(0),
    other_gen: AtomicU64::new(0),
};

const GEN_MASK: u64 = (1u64 << 31) - 1;
const GEN_OTHER_SHIFT: u32 = 31;
const GEN_HAS_FH: u64 = 1u64 << 62;
const GEN_HAS_OTHER: u64 = 1u64 << 63;

#[inline]
fn pack_copy_gen(mask: u8, fh_gen: u64, other_gen: u64) -> u64 {
    let mut packed = (fh_gen & GEN_MASK) | ((other_gen & GEN_MASK) << GEN_OTHER_SHIFT);
    if mask & COPY_MASK_FH != 0 {
        packed |= GEN_HAS_FH;
    }
    if mask & COPY_MASK_OTHER != 0 {
        packed |= GEN_HAS_OTHER;
    }
    packed
}

#[inline]
fn unpack_copy_gen(packed: u64) -> (u8, u64, u64) {
    let mut mask = 0u8;
    if packed & GEN_HAS_FH != 0 {
        mask |= COPY_MASK_FH;
    }
    if packed & GEN_HAS_OTHER != 0 {
        mask |= COPY_MASK_OTHER;
    }
    (mask, packed & GEN_MASK, (packed >> GEN_OTHER_SHIFT) & GEN_MASK)
}

/// Returns `true` when a `take_for_send` fed-heap copy batch (`copy_gen`) may
/// overwrite non-disjoint ring regions (`TransientPool`, `Material`, `RecordPool`,
/// `<3`-buffered heaps, or non-ReBAR fallback `copy_gen == 0`) and therefore
/// requires `ahead::copy_barrier` while frame-ahead is outstanding.
///
/// Batches touching ONLY verified 3-buffered Frame Heaps 1–3 (`COPY_MASK_FH`
/// with `COPY_MASK_OTHER == 0`) are strictly disjoint from in-flight Frames
/// N-1/N-2 and return `false` (Wave D.1 per-ring-buffer generation fences).
#[inline]
pub(crate) fn copy_gen_needs_ahead_barrier(copy_gen: u64) -> bool {
    if copy_gen == 0 {
        return true;
    }
    let (mask, _, _) = unpack_copy_gen(copy_gen);
    mask == 0 || (mask & COPY_MASK_OTHER) != 0
}

/// Fast `AtomicU8`-cached gate for `LARP_AHEAD_SELECTIVE_REBAR`
/// (`0=uninit, 1=off, 2=on`; default ON, `0`/`false`/`off`/`no` disables).
/// When enabled (`17E-1`), verified `count >= 3` Frame Heaps 1–3 (`WriteBack` /
/// `Flip`, strictly disjoint from the previous 2 frames' active bases) stay on
/// direct ReBAR while `ahead::is_outstanding()`, keeping `TransientPool`,
/// `Material`, `RecordPool`, `InstanceLists`, and `<3`-buffered regions strictly
/// on `copy_queue` + `ahead::copy_barrier`.
/// Cached in `META.selective_rebar_cache` (`0=uninit, 1=off, 2=on`).
#[cfg(feature = "diagnostics")]
static DIAG_FH_AHEAD_WRITES: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static DIAG_FH_AHEAD_BYTES: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
fn parse_selective_rebar(val: Option<&str>) -> bool {
    !val.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no")
    })
}

#[cold]
#[inline(never)]
fn init_selective_rebar_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| {
        let on = true;
        tracing::info!(
            on,
            "fed graphics heap: selective ReBAR for verified 3-buffered Frame Heaps 1-3 during frame-ahead (LARP_AHEAD_SELECTIVE_REBAR)"
        );
        on
    });
    META.selective_rebar_cache
        .store(if on { 2 } else { 1 }, Ordering::Release);
    on
}

#[inline(always)]
fn selective_rebar_enabled() -> bool {
    match META.selective_rebar_cache.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_selective_rebar_enabled(),
    }
}

const FRAME_HEAP_SLOTS: usize = 3;

/// Lock-free seqlock-protected window of verified `count >= 3` Frame Heaps 1–3
/// (`17E-1`): holds the current frame's active `(from, to)` slices plus a
/// 2-frame history (`prev_rings[0]` = Frame `N`, `prev_rings[1]` = Frame `N-1`)
/// so direct ReBAR during `ahead::is_outstanding()` only accepts ranges strictly
/// inside `current[h]` and strictly disjoint from both GPU in-flight frames.
///
/// CL0 (`0..64 B`) packs every field touched on steady-state disjoint
/// `is_safe_ahead_range_seq` queries (`seq`, `ready`, `disjoint_mask`, `current`).
#[repr(C, align(64))]
struct FrameHeapWindow {
    /// Even = stable, odd = writer updating in `publish`.
    seq: AtomicU64,
    /// `true` once `flips >= 2` (both `prev_rings[0]` and `prev_rings[1]` are populated).
    ready: AtomicBool,
    /// Bit `h` is set when `current[h]` is strictly disjoint from every non-zero
    /// slot in `prev_rings`, skipping the 6-slot `prev_rings` scan on CL1+.
    disjoint_mask: AtomicU8,
    _pad_cl0: [u8; 6],
    /// Verified `count >= 3` active `(from, to)` slices for Frame Heaps 1–3.
    current: [[AtomicUsize; 2]; FRAME_HEAP_SLOTS],
    /// Previous 2 frames' active `(from, to)` slices (`[0]` = N, `[1]` = N-1).
    prev_rings: [[[AtomicUsize; 2]; FRAME_HEAP_SLOTS]; 2],
    /// Number of valid frame transitions shifted into `prev_rings`.
    flips: AtomicU64,
    /// Whether `current` holds at least one verified `count >= 3` slice.
    has_current: AtomicBool,
    /// Whether `all_current` includes any `1 <= count < 3` Frame Heap 1–3 slice
    /// (not eligible for 2-frame-ahead selective ReBAR, but strictly disjoint
    /// from `gpupool` for lockless `Event::WriteBack`).
    has_sub3: AtomicBool,
    /// Active `(from, to)` slices for ALL Frame Heaps 1–3 (`count >= 1`).
    all_current: [[AtomicUsize; 2]; FRAME_HEAP_SLOTS],
    /// Serializes per-frame-flip publishers.
    write_lock: Mutex<()>,
}

impl FrameHeapWindow {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            ready: AtomicBool::new(false),
            disjoint_mask: AtomicU8::new(0),
            _pad_cl0: [0; 6],
            current: [const { [AtomicUsize::new(0), AtomicUsize::new(0)] }; FRAME_HEAP_SLOTS],
            prev_rings: [const { [const { [AtomicUsize::new(0), AtomicUsize::new(0)] }; FRAME_HEAP_SLOTS] }; 2],
            flips: AtomicU64::new(0),
            has_current: AtomicBool::new(false),
            has_sub3: AtomicBool::new(false),
            all_current: [const { [AtomicUsize::new(0), AtomicUsize::new(0)] }; FRAME_HEAP_SLOTS],
            write_lock: Mutex::new(()),
        }
    }

    fn publish(&self, slots: &[(usize, usize, usize)]) {
        let mut next = [(0usize, 0usize); FRAME_HEAP_SLOTS];
        let mut next_all = [(0usize, 0usize); FRAME_HEAP_SLOTS];
        let mut any_valid = false;
        let mut any_sub3 = false;
        for ((dst, dst_all), &(base, size, count)) in
            next.iter_mut().zip(next_all.iter_mut()).zip(slots.iter())
        {
            if count >= 1
                && base != 0
                && size > 0
                && let Some(end) = base.checked_add(size)
            {
                *dst_all = (base, end);
                if count >= 3 {
                    *dst = (base, end);
                    any_valid = true;
                } else {
                    any_sub3 = true;
                }
            }
        }
        let _guard = self.write_lock.lock().unwrap_or_else(|e| e.into_inner());
        let old_current: [(usize, usize); FRAME_HEAP_SLOTS] = std::array::from_fn(|h| {
            (
                self.current[h][0].load(Ordering::Relaxed),
                self.current[h][1].load(Ordering::Relaxed),
            )
        });
        let old_prev0: [(usize, usize); FRAME_HEAP_SLOTS] = std::array::from_fn(|h| {
            (
                self.prev_rings[0][h][0].load(Ordering::Relaxed),
                self.prev_rings[0][h][1].load(Ordering::Relaxed),
            )
        });
        let had_current = self.has_current.load(Ordering::Relaxed);
        let next_flips = if !any_valid {
            0
        } else if had_current {
            self.flips.load(Ordering::Relaxed).saturating_add(1)
        } else {
            0
        };
        let mut disjoint_mask = 0u8;
        for (h, &(cf, ct)) in next.iter().enumerate() {
            if cf != 0
                && !old_current
                    .iter()
                    .chain(old_prev0.iter())
                    .any(|&(pf, pt)| pf != 0 && cf < pt && ct > pf)
            {
                disjoint_mask |= 1u8 << h;
            }
        }

        let s = self.seq.fetch_add(1, Ordering::AcqRel);
        for h in 0..FRAME_HEAP_SLOTS {
            self.prev_rings[1][h][0].store(old_prev0[h].0, Ordering::Relaxed);
            self.prev_rings[1][h][1].store(old_prev0[h].1, Ordering::Relaxed);
            self.prev_rings[0][h][0].store(old_current[h].0, Ordering::Relaxed);
            self.prev_rings[0][h][1].store(old_current[h].1, Ordering::Relaxed);
            self.current[h][0].store(next[h].0, Ordering::Relaxed);
            self.current[h][1].store(next[h].1, Ordering::Relaxed);
            self.all_current[h][0].store(next_all[h].0, Ordering::Relaxed);
            self.all_current[h][1].store(next_all[h].1, Ordering::Relaxed);
        }
        self.disjoint_mask.store(disjoint_mask, Ordering::Relaxed);
        self.ready.store(next_flips >= 2, Ordering::Relaxed);
        self.flips.store(next_flips, Ordering::Relaxed);
        self.has_current.store(any_valid, Ordering::Relaxed);
        self.has_sub3.store(any_sub3, Ordering::Relaxed);
        self.seq.store(s.wrapping_add(2), Ordering::Release);
    }

    #[inline(always)]
    fn is_safe_ahead_range_seq(&self, from: usize, to: usize, event: Event) -> Option<u64> {
        if !matches!(event, Event::WriteBack | Event::Flip) || from >= to {
            return None;
        }
        for _ in 0..2 {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            if !self.ready.load(Ordering::Relaxed) {
                std::sync::atomic::fence(Ordering::Acquire);
                if self.seq.load(Ordering::Acquire) == s1 {
                    return None;
                }
                continue;
            }
            let disjoint_mask = self.disjoint_mask.load(Ordering::Relaxed);
            let mut matched = None;
            for (h, slot) in self.current.iter().enumerate() {
                let cf = slot[0].load(Ordering::Relaxed);
                let ct = slot[1].load(Ordering::Relaxed);
                if cf != 0 && from >= cf && to <= ct {
                    matched = Some(h);
                    break;
                }
            }
            let safe = match matched {
                Some(h) if (disjoint_mask & (1u8 << h)) != 0 => true,
                Some(_) => {
                    let mut overlaps_prev = false;
                    'prev: for ring in &self.prev_rings {
                        for slot in ring {
                            let pf = slot[0].load(Ordering::Relaxed);
                            let pt = slot[1].load(Ordering::Relaxed);
                            if pf != 0 && from < pt && to > pf {
                                overlaps_prev = true;
                                break 'prev;
                            }
                        }
                    }
                    !overlaps_prev
                }
                None => false,
            };
            std::sync::atomic::fence(Ordering::Acquire);
            if self.seq.load(Ordering::Acquire) == s1 {
                return safe.then_some(s1);
            }
        }
        None
    }

    #[inline]
    fn is_safe_ahead_range(&self, from: usize, to: usize, event: Event) -> bool {
        self.is_safe_ahead_range_seq(from, to, event).is_some()
    }

    /// Lock-free check on CL0 (plus `all_current` when any Frame Heap 1–3 has
    /// `count < 3`): returns `true` iff `[from, to)` lies strictly inside an
    /// active Frame Heap 1–3 slice, proving it is disjoint from `gpupool`
    /// (`RecordPool` / `Material`).
    #[inline]
    fn contains_current(&self, from: usize, to: usize) -> bool {
        if from >= to {
            return false;
        }
        for _ in 0..2 {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let mut inside = false;
            for slot in &self.current {
                let cf = slot[0].load(Ordering::Relaxed);
                let ct = slot[1].load(Ordering::Relaxed);
                if cf != 0 && from >= cf && to <= ct {
                    inside = true;
                    break;
                }
            }
            if !inside && self.has_sub3.load(Ordering::Relaxed) {
                for slot in &self.all_current {
                    let cf = slot[0].load(Ordering::Relaxed);
                    let ct = slot[1].load(Ordering::Relaxed);
                    if cf != 0 && from >= cf && to <= ct {
                        inside = true;
                        break;
                    }
                }
            }
            std::sync::atomic::fence(Ordering::Acquire);
            if self.seq.load(Ordering::Acquire) == s1 {
                return inside;
            }
        }
        false
    }

    /// Classifies which copy-fence domain(s) (`COPY_MASK_FH` and/or
    /// `COPY_MASK_OTHER`) a copy-queue fallback write `[from, to)` touches.
    /// Once `flips >= 2`, `{current, prev_rings[0], prev_rings[1]}` covers all
    /// 3 buffers of every verified `count >= 3` Frame Heap 1–3, so non-Frame-Heap
    /// traffic (`TransientPool`, `Material`, `RecordPool`, `InstanceLists`,
    /// `gpupool`) maps exclusively to `COPY_MASK_OTHER` and never stalls
    /// Frame Heap 1–3 direct ReBAR writes.
    #[inline]
    fn classify_fallback_domains(&self, from: usize, to: usize, event: Event) -> u8 {
        if from >= to {
            return 0;
        }
        for _ in 0..2 {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let flips = self.flips.load(Ordering::Relaxed);
            let mut strictly_inside = false;
            let mut overlaps_any = false;
            for slot in &self.current {
                let sf = slot[0].load(Ordering::Relaxed);
                let st = slot[1].load(Ordering::Relaxed);
                if sf != 0 && from < st && to > sf {
                    overlaps_any = true;
                    if from >= sf && to <= st {
                        strictly_inside = true;
                    }
                }
            }
            if !strictly_inside {
                for ring in &self.prev_rings {
                    for slot in ring {
                        let sf = slot[0].load(Ordering::Relaxed);
                        let st = slot[1].load(Ordering::Relaxed);
                        if sf != 0 && from < st && to > sf {
                            overlaps_any = true;
                            if from >= sf && to <= st {
                                strictly_inside = true;
                            }
                        }
                    }
                }
            }
            std::sync::atomic::fence(Ordering::Acquire);
            if self.seq.load(Ordering::Acquire) == s1 {
                if flips < 2 {
                    return if matches!(event, Event::WriteBack | Event::Flip) || overlaps_any {
                        COPY_MASK_FH | COPY_MASK_OTHER
                    } else {
                        COPY_MASK_OTHER
                    };
                }
                return if strictly_inside {
                    COPY_MASK_FH
                } else if overlaps_any {
                    COPY_MASK_FH | COPY_MASK_OTHER
                } else {
                    COPY_MASK_OTHER
                };
            }
        }
        COPY_MASK_FH | COPY_MASK_OTHER
    }
}

static FRAME_HEAPS: FrameHeapWindow = FrameHeapWindow::new();

/// Publishes the newly-active `(active_base, size, count)` slices for Frame
/// Heaps 1, 2, and 3 right after RAGE rotates `g_frameheap_base[h]` on a frame
/// flip (`apps/larp/src/heap_events.rs`). Only entries with
/// `count >= 3 && active_base != 0 && size > 0` are accepted; previous active
/// slices shift into the 2-frame GPU-in-flight ring (`prev_rings`).
pub fn publish_frame_heap_slots(slots: &[(usize, usize, usize)]) {
    FRAME_HEAPS.publish(slots);
}

#[inline]
fn is_safe_frame_heap_ahead_range(from: usize, to: usize, event: Event) -> bool {
    FRAME_HEAPS.is_safe_ahead_range(from, to, event)
}

/// Active direct ReBAR writes in progress; Dekker-paired (`SeqCst`) with
/// `FRAME_HEAP_COPY_FENCE = u64::MAX` / `OTHER_COPY_FENCE = u64::MAX` so no
/// direct write can overlap or finish after a conflicting queued copy-queue
/// upload starts.
/// 64 cache-line-padded per-stripe in-flight direct-write counters so concurrent
/// title threads writing to disjoint stripes never ping-pong a single global
/// `SeqCst` cache line. Split into general (`DIRECT_IN_FLIGHT`) vs selective
/// Frame-Heap-only (`DIRECT_FH_IN_FLIGHT`) so `TransientPool` fallbacks never
/// spin on concurrent Frame Heap 1–3 direct writes.
const DIRECT_IN_FLIGHT_STRIPES: usize = 64;

#[repr(align(64))]
struct PaddedAtomicU32(AtomicU32);

static DIRECT_IN_FLIGHT: [PaddedAtomicU32; DIRECT_IN_FLIGHT_STRIPES] =
    [const { PaddedAtomicU32(AtomicU32::new(0)) }; DIRECT_IN_FLIGHT_STRIPES];
static DIRECT_FH_IN_FLIGHT: [PaddedAtomicU32; DIRECT_IN_FLIGHT_STRIPES] =
    [const { PaddedAtomicU32(AtomicU32::new(0)) }; DIRECT_IN_FLIGHT_STRIPES];

#[inline]
fn any_direct_in_flight() -> bool {
    DIRECT_IN_FLIGHT.iter().any(|c| c.0.load(Ordering::SeqCst) != 0)
}

#[inline]
fn any_direct_fh_in_flight() -> bool {
    DIRECT_FH_IN_FLIGHT.iter().any(|c| c.0.load(Ordering::SeqCst) != 0)
}

/// Fast `AtomicU8`-cached gate for `LARP_HEAPFEED_LOCKLESS` stored in
/// `META.lockless_direct_cache` (`0=uninit, 1=off, 2=on`). Default ON.
fn parse_lockless_direct(val: Option<&str>) -> bool {
    !val.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no")
    })
}

#[cold]
#[inline(never)]
fn init_lockless_direct_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| {
        let on = parse_lockless_direct(std::env::var("LARP_HEAPFEED_LOCKLESS").ok().as_deref());
        tracing::info!(
            on,
            "fed graphics heap: asymmetric Dekker barrier + lockless disjoint direct writes (LARP_HEAPFEED_LOCKLESS)"
        );
        on
    });
    META.lockless_direct_cache
        .store(if on { 2 } else { 1 }, Ordering::Release);
    on
}

#[inline(always)]
fn lockless_direct_enabled() -> bool {
    match META.lockless_direct_cache.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_lockless_direct_enabled(),
    }
}

/// Small per-allocation `Event::WriteBack` threshold (`<= 16 KiB` bypasses
/// `DIRECT_LOCKS`; bulk `gpupool` / whole-frame-heap `WriteBack > 16 KiB`
/// still serializes via `DIRECT_LOCKS` against `RecordPool` / `Layer`).
const LOCKLESS_WRITEBACK_MAX: usize = 16_384;

#[inline(always)]
const fn needs_stripe_lock_with(event: Event, len: usize, lockless: bool) -> bool {
    if !lockless {
        return true;
    }
    match event {
        Event::Flip
        | Event::InstanceLists
        | Event::TransientRelease
        | Event::TransientKick
        | Event::TransientRetired => false,
        Event::WriteBack => len > LOCKLESS_WRITEBACK_MAX,
        Event::Material | Event::RecordPool | Event::Layer => true,
    }
}

/// Range-aware stripe-lock predicate (`C19-2` + `C21-4`): bulk `Event::WriteBack > 16 KiB`
/// strictly inside bump-allocated Frame Heaps 1–3 (`FRAME_HEAPS`, including `count < 3`)
/// or the Transient Pool (`transient`) is disjoint from `gpupool` (`RecordPool` /
/// `Material`) and skips `DIRECT_LOCKS` + `copy_chunked` WCB-drain stalls whenever
/// `layer_wrote` has not overlapped `[from, to)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn needs_stripe_lock_for_range_ex(
    event: Event,
    from: usize,
    to: usize,
    lockless: bool,
    known_in_fh: bool,
    layer_overlaps: bool,
    transient: (usize, usize),
    fh_window: &FrameHeapWindow,
) -> bool {
    if !needs_stripe_lock_with(event, to - from, lockless) {
        return false;
    }
    if lockless
        && event == Event::WriteBack
        && !layer_overlaps
        && (known_in_fh
            || fh_window.contains_current(from, to)
            || (transient.0 < transient.1 && from >= transient.0 && to <= transient.1))
    {
        return false;
    }
    true
}

#[cfg(test)]
#[inline(always)]
fn needs_stripe_lock_for_range_with(
    event: Event,
    from: usize,
    to: usize,
    lockless: bool,
    known_in_fh: bool,
    layer_seen: bool,
    fh_window: &FrameHeapWindow,
) -> bool {
    needs_stripe_lock_for_range_ex(event, from, to, lockless, known_in_fh, layer_seen, (0, 0), fh_window)
}

/// Whether a direct `GPU_UPLOAD` write of `len` bytes for `event` requires
/// per-8-KiB `DIRECT_LOCKS` serialization.
#[cfg(test)]
#[inline(always)]
fn needs_stripe_lock(event: Event, len: usize) -> bool {
    needs_stripe_lock_with(event, len, lockless_direct_enabled())
}

/// Zero-IPI 32-slot `CachePadded` TLS sequence epoch tables replacing
/// `FlushProcessWriteBuffers()` kernel IPIs on the direct ReBAR fast path.
static DIRECT_TLS_EPOCHS: space::TlsEpochTable = space::TlsEpochTable::new();
static DIRECT_FH_TLS_EPOCHS: space::TlsEpochTable = space::TlsEpochTable::new();

/// Legacy 128-slot pool retained strictly for unit-test coverage of slot
/// reuse/re-entrancy invariants (production uses [`DIRECT_TLS_EPOCHS`]).
#[cfg(test)]
const MAX_DIRECT_THREADS: usize = 128;

#[cfg(test)]
#[repr(align(64))]
struct ThreadDirectSlot {
    depth: AtomicU32,
    fh_depth: AtomicU32,
    alive: AtomicBool,
}

#[cfg(test)]
static DIRECT_SLOTS: [ThreadDirectSlot; MAX_DIRECT_THREADS] = [const {
    ThreadDirectSlot {
        depth: AtomicU32::new(0),
        fh_depth: AtomicU32::new(0),
        alive: AtomicBool::new(false),
    }
}; MAX_DIRECT_THREADS];

#[cfg(test)]
static DIRECT_SLOT_HIGH_WATER: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
struct ThreadDirectGuard {
    slot: Option<usize>,
}

#[cfg(test)]
impl ThreadDirectGuard {
    #[cold]
    #[inline(never)]
    fn acquire() -> Self {
        for (idx, slot) in DIRECT_SLOTS.iter().enumerate() {
            if !slot.alive.load(Ordering::Relaxed)
                && slot
                    .alive
                    .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
            {
                DIRECT_SLOT_HIGH_WATER.fetch_max(idx + 1, Ordering::Release);
                return Self { slot: Some(idx) };
            }
        }
        Self { slot: None }
    }
}

#[cfg(test)]
const SLOT_CACHE_UNINIT: usize = 0;
#[cfg(test)]
const SLOT_CACHE_NONE: usize = 1;

#[cfg(test)]
impl Drop for ThreadDirectGuard {
    fn drop(&mut self) {
        // Poison the `const`-TLS fast cache BEFORE publishing `alive = false` so
        // any subsequent TLS destructor on this thread falls back to `DIRECT_IN_FLIGHT`.
        THREAD_DIRECT_SLOT_CACHE.set(SLOT_CACHE_NONE);
        if let Some(idx) = self.slot {
            DIRECT_SLOTS[idx].depth.store(0, Ordering::Release);
            DIRECT_SLOTS[idx].fh_depth.store(0, Ordering::Release);
            DIRECT_SLOTS[idx].alive.store(false, Ordering::Release);
        }
    }
}

#[cfg(test)]
thread_local! {
    static THREAD_DIRECT_SLOT_CACHE: std::cell::Cell<usize> = const { std::cell::Cell::new(SLOT_CACHE_UNINIT) };
    static THREAD_DIRECT_SLOT: ThreadDirectGuard = ThreadDirectGuard::acquire();
}

#[cfg(test)]
#[cold]
#[inline(never)]
fn thread_direct_slot_slow(cached: usize) -> Option<usize> {
    if cached == SLOT_CACHE_NONE {
        return None;
    }
    let slot = THREAD_DIRECT_SLOT.try_with(|g| g.slot).ok().flatten();
    THREAD_DIRECT_SLOT_CACHE.set(match slot {
        Some(idx) => idx + 2,
        None => SLOT_CACHE_NONE,
    });
    slot
}

#[cfg(test)]
#[inline(always)]
fn thread_direct_slot() -> Option<usize> {
    let cached = THREAD_DIRECT_SLOT_CACHE.get();
    if cached >= 2 {
        Some(cached - 2)
    } else {
        thread_direct_slot_slow(cached)
    }
}

#[cfg(test)]
#[inline]
fn any_thread_slot_in_flight() -> bool {
    let high = DIRECT_SLOT_HIGH_WATER.load(Ordering::Acquire).min(MAX_DIRECT_THREADS);
    DIRECT_SLOTS[..high]
        .iter()
        .any(|slot| slot.depth.load(Ordering::Acquire) != 0)
}

enum DirectFlight {
    Stripe(usize),
    FhStripe(usize),
}

#[cold]
#[inline(never)]
fn enter_direct_flight_stripe(from: usize, fh_pre_ok: bool) -> (DirectFlight, u64, u64) {
    let in_flight_idx = (from >> direct_stripe_shift()) & (DIRECT_IN_FLIGHT_STRIPES - 1);
    if fh_pre_ok {
        DIRECT_FH_IN_FLIGHT[in_flight_idx].0.fetch_add(1, Ordering::SeqCst);
        (
            DirectFlight::FhStripe(in_flight_idx),
            COPY_FENCES.frame_heap_fence.load(Ordering::SeqCst),
            u64::MAX,
        )
    } else {
        DIRECT_IN_FLIGHT[in_flight_idx].0.fetch_add(1, Ordering::SeqCst);
        (
            DirectFlight::Stripe(in_flight_idx),
            COPY_FENCES.frame_heap_fence.load(Ordering::SeqCst),
            COPY_FENCES.other_fence.load(Ordering::SeqCst),
        )
    }
}

#[inline(always)]
fn exit_direct_flight(flight: DirectFlight) {
    match flight {
        DirectFlight::Stripe(idx) => {
            DIRECT_IN_FLIGHT[idx].0.fetch_sub(1, Ordering::Release);
        }
        DirectFlight::FhStripe(idx) => {
            DIRECT_FH_IN_FLIGHT[idx].0.fetch_sub(1, Ordering::Release);
        }
    }
}

#[inline]
fn fence_idle(fence: &AtomicU64) -> bool {
    let target = fence.load(Ordering::Acquire);
    if target == 0 {
        return true;
    }
    if target >= FENCE_BLOCKED_UNFLUSHED {
        return false;
    }
    if crate::host::copy_completed_at_least(target) {
        let _ = fence.compare_exchange(target, 0, Ordering::Release, Ordering::Relaxed);
        return true;
    }
    false
}

/// Arms a domain copy fence for fallback copy-queue ingestion without issuing
/// redundant `FlushProcessWriteBuffers()` IPIs when the domain fence is already
/// blocked and flushed (`FENCE_BLOCKED_FLUSHED`).
///
/// Returns:
/// - `0`: fence is already `FENCE_BLOCKED_FLUSHED` (no IPI needed);
/// - `1`: caller transitioned `< FENCE_BLOCKED_UNFLUSHED -> FENCE_BLOCKED_UNFLUSHED`
///   and MUST issue `FlushProcessWriteBuffers()` then promote to `FENCE_BLOCKED_FLUSHED`;
/// - `2`: another thread is currently executing the IPI for `FENCE_BLOCKED_UNFLUSHED`.
#[inline]
fn arm_fallback_fence(fence: &AtomicU64, epoch: &AtomicU64, lockless: bool) -> u8 {
    epoch.fetch_add(1, Ordering::AcqRel);
    if !lockless {
        fence.store(FENCE_BLOCKED_FLUSHED, Ordering::SeqCst);
        return 0;
    }
    loop {
        let cur = fence.load(Ordering::Acquire);
        if cur == FENCE_BLOCKED_FLUSHED {
            return 0;
        }
        if cur == FENCE_BLOCKED_UNFLUSHED {
            return 2;
        }
        if fence
            .compare_exchange(cur, FENCE_BLOCKED_UNFLUSHED, Ordering::SeqCst, Ordering::Acquire)
            .is_ok()
        {
            return 1;
        }
    }
}

#[inline]
fn frame_heap_copy_dma_idle() -> bool {
    fence_idle(&COPY_FENCES.frame_heap_fence)
}

#[inline(always)]
fn copy_dma_idle() -> bool {
    let fh = COPY_FENCES.frame_heap_fence.load(Ordering::Acquire);
    let other = COPY_FENCES.other_fence.load(Ordering::Acquire);
    if (fh | other) == 0 {
        return true;
    }
    fence_idle(&COPY_FENCES.frame_heap_fence) && fence_idle(&COPY_FENCES.other_fence)
}

#[allow(clippy::too_many_arguments)]
fn apply_copy_signaled(
    fh_fence: &AtomicU64,
    other_fence: &AtomicU64,
    fh_gen_cur: u64,
    other_gen_cur: u64,
    queued_mask: u8,
    in_send_mask: &mut u8,
    last_signaled: &mut [u64; 2],
    copy_gen: u64,
    fence_val: u64,
) {
    let (batch_mask, fh_gen, other_gen) = unpack_copy_gen(copy_gen);
    if batch_mask & COPY_MASK_FH != 0 {
        last_signaled[0] = last_signaled[0].max(fence_val);
        if (queued_mask & COPY_MASK_FH == 0) && (fh_gen_cur & GEN_MASK) == fh_gen {
            *in_send_mask &= !COPY_MASK_FH;
            fh_fence.store(last_signaled[0], Ordering::Release);
        }
    }
    if batch_mask & COPY_MASK_OTHER != 0 {
        last_signaled[1] = last_signaled[1].max(fence_val);
        if (queued_mask & COPY_MASK_OTHER == 0) && (other_gen_cur & GEN_MASK) == other_gen {
            *in_send_mask &= !COPY_MASK_OTHER;
            other_fence.store(last_signaled[1], Ordering::Release);
        }
    }
}

/// Restores any domain fence temporarily stamped `u64::MAX` by a fallback that
/// ended up queuing zero bytes (e.g., range entirely in `cards_own` or OOM)
/// when neither `feed.queued` nor an active `take_for_send` holds that domain.
fn restore_unused_fallback_fences(feed: &mut Feed, mask: u8) {
    if (mask & COPY_MASK_FH != 0) && ((feed.queued_mask | feed.in_send_mask) & COPY_MASK_FH == 0) {
        COPY_FENCES
            .frame_heap_fence
            .store(feed.last_signaled[0], Ordering::Release);
    }
    if (mask & COPY_MASK_OTHER != 0) && ((feed.queued_mask | feed.in_send_mask) & COPY_MASK_OTHER == 0) {
        COPY_FENCES
            .other_fence
            .store(feed.last_signaled[1], Ordering::Release);
    }
}

/// Records the copy-queue fence value signaled behind the fed-heap batch drained
/// by [`take_for_send`] with packed generation/domain mask `copy_gen`, updating
/// only the domain fence(s) touched by that batch so `TransientPool` copy-queue
/// traffic never blocks Frame Heap 1–3 direct ReBAR writes.
pub(crate) fn copy_signaled(copy_gen: u64, fence_val: u64) {
    if META.direct_ptr.load(Ordering::Relaxed) == 0 {
        return;
    }
    let mut feed = feed();
    let queued_mask = feed.queued_mask;
    let Feed { in_send_mask, last_signaled, .. } = &mut *feed;
    apply_copy_signaled(
        &COPY_FENCES.frame_heap_fence,
        &COPY_FENCES.other_fence,
        COPY_FENCES.frame_heap_gen.load(Ordering::Relaxed),
        COPY_FENCES.other_gen.load(Ordering::Relaxed),
        queued_mask,
        in_send_mask,
        last_signaled,
        copy_gen,
        fence_val,
    );
}
/// 8192-way cache-line-padded address-striped futex locks covering a 32 MiB wrap
/// window at 4 KiB granularity (`LARP_HEAPFEED_4K_STRIPE`, default ON; `shift=12`,
/// or `shift=14` = 16 KiB when set to `0|off|false|no`).
///
/// `[CLEAN-ROOM]` W14C-10 note: 4 KiB stripe sizing reduces false contention on
/// overlapping ReBAR direct writes (independent clean-room derivation alongside
/// `83-vividia bbd024e` idea).
///
/// Uncontended lock/unlock is a single `cmpxchg`/`xchg`; contention spins briefly
/// (64 pauses + `SwitchToThread`) then sleeps via `WaitOnAddress`.
const DIRECT_STRIPE_SHIFT_4K: usize = 12;
const DIRECT_STRIPE_SHIFT_16K: usize = 14;
const DIRECT_STRIPES: usize = 8192;

#[cfg(test)]
fn parse_heapfeed_4k_stripe(val: Option<&str>) -> bool {
    !val.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

#[inline(always)]
fn direct_stripe_shift() -> usize {
    static SHIFT: OnceLock<usize> = OnceLock::new();
    *SHIFT.get_or_init(|| {
        let on_4k = true;
        let shift = if on_4k {
            DIRECT_STRIPE_SHIFT_4K
        } else {
            DIRECT_STRIPE_SHIFT_16K
        };
        tracing::info!(
            stripe_bytes = 1usize << shift,
            on_4k,
            "fed graphics heap: direct write stripe granularity (LARP_HEAPFEED_4K_STRIPE, default ON)"
        );
        shift
    })
}

/// Bounded spin -> yield -> 1 ms sleep backoff (`P1-Z13`) for waiting on
/// short-lived cross-thread writers (`DIRECT_SLOTS` / `STAGING_IN_FLIGHT`) so
/// a preempted writer thread can never pin `larp-submit` at 100% CPU.
#[inline]
fn wait_backoff(spins: &mut u32) {
    let s = *spins;
    *spins = s.saturating_add(1);
    if s < 64 {
        std::hint::spin_loop();
    } else if s < 128 {
        std::thread::yield_now();
    } else {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// Double-buffered epoch (`0` or `1`) for unlocked staging-buffer copies.
/// `take_for_send()` flips `STAGING_EPOCH` under `FEED.lock()`, drops `FEED.lock()`,
/// and waits ONLY on `STAGING_IN_FLIGHT[drain_epoch] == 0` via fast spin + condvar
/// so new writers arriving in the opposite epoch can never starve `larp-submit`
/// and there is zero 1 ms `thread::sleep` overshoot.
static STAGING_EPOCH: AtomicUsize = AtomicUsize::new(0);
static STAGING_IN_FLIGHT: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];
static STAGING_WAITERS: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];
static STAGING_DONE: [(Mutex<()>, Condvar); 2] = [
    (Mutex::new(()), Condvar::new()),
    (Mutex::new(()), Condvar::new()),
];

struct StagingFlightGuard {
    epoch: usize,
    count: usize,
}

impl Drop for StagingFlightGuard {
    #[inline(always)]
    fn drop(&mut self) {
        if self.count != 0 {
            let prev = STAGING_IN_FLIGHT[self.epoch].fetch_sub(self.count, Ordering::SeqCst);
            if prev == self.count && STAGING_WAITERS[self.epoch].load(Ordering::SeqCst) != 0 {
                let _g = STAGING_DONE[self.epoch].0.lock().unwrap_or_else(|e| e.into_inner());
                STAGING_DONE[self.epoch].1.notify_all();
            }
        }
    }
}

fn wait_staging_epoch(epoch: usize) {
    for _ in 0..64 {
        if STAGING_IN_FLIGHT[epoch].load(Ordering::Acquire) == 0 {
            return;
        }
        std::hint::spin_loop();
    }
    STAGING_WAITERS[epoch].fetch_add(1, Ordering::SeqCst);
    let mut g = STAGING_DONE[epoch].0.lock().unwrap_or_else(|e| e.into_inner());
    while STAGING_IN_FLIGHT[epoch].load(Ordering::SeqCst) != 0 {
        g = STAGING_DONE[epoch].1.wait(g).unwrap_or_else(|e| e.into_inner());
    }
    drop(g);
    STAGING_WAITERS[epoch].fetch_sub(1, Ordering::Relaxed);
}

#[repr(align(64))]
struct StripeLock(AtomicU32);

impl StripeLock {
    #[inline(always)]
    fn try_lock(&self) -> bool {
        self.0
            .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
    }

    #[inline(always)]
    fn lock(&self) {
        if self
            .0
            .compare_exchange_weak(0, 1, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            self.lock_slow();
        }
    }

    #[cold]
    #[inline(never)]
    fn lock_slow(&self) {
        let mut spins = 0u32;
        let mut yielded = false;
        loop {
            let mut state = self.0.load(Ordering::Relaxed);
            if state == 0 {
                if self
                    .0
                    .compare_exchange_weak(0, 1, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
                {
                    return;
                }
                continue;
            }
            if spins < 64 {
                spins += 1;
                std::hint::spin_loop();
                continue;
            }
            if !yielded {
                yielded = true;
                // SAFETY: yields the current timeslice to another runnable thread
                // before escalating to a kernel `WaitOnAddress` sleep.
                unsafe {
                    windows_sys::Win32::System::Threading::SwitchToThread();
                }
                continue;
            }
            if state != 2 {
                match self.0.compare_exchange(1, 2, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => state = 2,
                    Err(0) => {
                        if self.0.compare_exchange(0, 2, Ordering::Acquire, Ordering::Relaxed).is_ok() {
                            return;
                        }
                        continue;
                    }
                    Err(s) => state = s,
                }
            }
            if state == 2 {
                let expected: u32 = 2;
                // SAFETY: `self.0` and `expected` are aligned 4-byte live values.
                unsafe {
                    let _ = crate::fence::wait_on_address(
                        (&self.0 as *const AtomicU32).cast(),
                        (&expected as *const u32).cast(),
                        4,
                        u32::MAX,
                    );
                }
            }
            if self.0.swap(2, Ordering::Acquire) == 0 {
                return;
            }
        }
    }

    #[inline(always)]
    fn unlock(&self) {
        // On x86-64, `xchg` (`swap(0, AcqRel)`) carries an implicit `LOCK` prefix
        // that drains this core's WC line-fill buffers to PCIe/VRAM before handing
        // off the stripe, making an explicit `_mm_sfence()` redundant.
        if self.0.swap(0, Ordering::AcqRel) == 2 {
            self.wake_slow();
        }
    }

    #[cold]
    #[inline(never)]
    fn wake_slow(&self) {
        crate::fence::wake_address_single((&self.0 as *const AtomicU32).cast());
    }
}

static DIRECT_LOCKS: [StripeLock; DIRECT_STRIPES] =
    [const { StripeLock(AtomicU32::new(0)) }; DIRECT_STRIPES];

#[cfg(test)]
struct SingleStripeGuard(usize);

#[cfg(test)]
impl Drop for SingleStripeGuard {
    #[inline(always)]
    fn drop(&mut self) {
        DIRECT_LOCKS[self.0].unlock();
    }
}

#[cfg(test)]
#[inline(always)]
fn lock_single_stripe(addr: usize) -> SingleStripeGuard {
    lock_single_stripe_with_shift(addr, direct_stripe_shift())
}

#[cfg(test)]
#[inline(always)]
fn lock_single_stripe_with_shift(addr: usize, shift: usize) -> SingleStripeGuard {
    let idx = (addr >> shift) & (DIRECT_STRIPES - 1);
    DIRECT_LOCKS[idx].lock();
    SingleStripeGuard(idx)
}

/// Maximum consecutive non-wrapping stripes acquired opportunistically via
/// `try_lock` in one batched [`copy_chunked`] transfer.
const MAX_STRIPE_BATCH: usize = 32;

/// Acquires the stripe covering `cur` with a blocking `lock()`, then extends up
/// to [`MAX_STRIPE_BATCH`] strictly consecutive ascending non-wrapping stripes
/// (`next_idx < DIRECT_STRIPES`) via non-blocking `try_lock()`. Because extra
/// stripes are strictly `try_lock` and never wrap, this cannot deadlock or
/// double-lock a stripe even for copies `> 32 MiB`.
///
/// Returns `(start_idx, count, locked_end)` where `DIRECT_LOCKS[start_idx..start_idx + count]`
/// are locked and `[cur, locked_end)` is covered (`cur < locked_end <= b`).
#[inline]
fn lock_stripe_run_with_shift(cur: usize, b: usize, shift: usize) -> (usize, usize, usize) {
    let mut stripe = cur >> shift;
    let start_idx = stripe & (DIRECT_STRIPES - 1);
    DIRECT_LOCKS[start_idx].lock();
    let mut locked_end = ((stripe + 1) << shift).min(b);
    let mut count = 1usize;
    while locked_end < b && count < MAX_STRIPE_BATCH {
        let next_idx = start_idx + count;
        if next_idx >= DIRECT_STRIPES {
            break;
        }
        if !DIRECT_LOCKS[next_idx].try_lock() {
            break;
        }
        stripe += 1;
        locked_end = ((stripe + 1) << shift).min(b);
        count += 1;
    }
    (start_idx, count, locked_end)
}

#[inline]
fn unlock_stripe_run(start_idx: usize, count: usize) {
    for lock in &DIRECT_LOCKS[start_idx..start_idx + count] {
        lock.unlock();
    }
}

/// Copies `[a, b)` into `direct` under [`DIRECT_LOCKS`], batching up to
/// [`MAX_STRIPE_BATCH`] contiguous uncontended stripes into a single `take()`
/// call so large `WriteBack > 16 KiB` / `Material` / `RecordPool` runs keep
/// `avx2_wide`'s prefetch stream warm and avoid staggered `xchg` WCB drains.
#[inline]
fn copy_chunked(start: usize, direct: usize, a: usize, b: usize) {
    copy_chunked_with_shift(start, direct, a, b, direct_stripe_shift());
}

#[inline]
fn copy_chunked_with_shift(start: usize, direct: usize, a: usize, b: usize, shift: usize) {
    if ((a ^ (b - 1)) >> shift) == 0 {
        let lock = &DIRECT_LOCKS[(a >> shift) & (DIRECT_STRIPES - 1)];
        lock.lock();
        let dst = (direct + (a - start)) as *mut u8;
        // `take()` calls VEH-protected `safecopy` + `ReadProcessMemory` fallback and
        // cannot Rust-unwind, so direct lock/unlock avoids drop-glue unwind blocks.
        take(a, dst, b - a);
        lock.unlock();
        return;
    }
    let mut cur = a;
    while cur < b {
        let (start_idx, count, locked_end) = lock_stripe_run_with_shift(cur, b, shift);
        let dst = (direct + (cur - start)) as *mut u8;
        take(cur, dst, locked_end - cur);
        if locked_end < b {
            #[cfg(target_arch = "x86_64")]
            {
                let next_lock_idx = (locked_end >> shift) & (DIRECT_STRIPES - 1);
                // SAFETY: non-faulting read prefetch of the next static stripe lock
                // right before unlocking the current run.
                unsafe {
                    std::arch::x86_64::_mm_prefetch(
                        (&DIRECT_LOCKS[next_lock_idx] as *const StripeLock).cast::<i8>(),
                        std::arch::x86_64::_MM_HINT_T0,
                    );
                }
            }
        }
        unlock_stripe_run(start_idx, count);
        cur = locked_end;
    }
}

/// Lock-free-readable snapshot of GPU-owned ranges (frame heaps 4 & 5) for the
/// direct `GPU_UPLOAD` write fast path, updated alongside `feed().cards_own`.
/// Fast seqlock inline cache holds up to `CARDS_OWN_INLINE_CAP` ranges with zero
/// `RwLock` atomic RMW contention on reads; overflows cleanly to `CARDS_OWN`.
const CARDS_OWN_INLINE_CAP: usize = 8;

#[repr(align(64))]
struct CardsOwnMeta {
    seq: AtomicU64,
    len: AtomicUsize,
    min: AtomicUsize,
    max: AtomicUsize,
}

static CARDS_OWN_META: CardsOwnMeta = CardsOwnMeta {
    seq: AtomicU64::new(0),
    len: AtomicUsize::new(0),
    min: AtomicUsize::new(usize::MAX),
    max: AtomicUsize::new(0),
};
static CARDS_OWN_SLOTS: [[AtomicUsize; 2]; CARDS_OWN_INLINE_CAP] =
    [const { [AtomicUsize::new(0), AtomicUsize::new(0)] }; CARDS_OWN_INLINE_CAP];
static CARDS_OWN: RwLock<Vec<(usize, usize)>> = RwLock::new(Vec::new());

/// Lock-free envelope check on `META` (same 64B cache line as `range` & `direct_ptr`):
/// returns `true` when `[from, to)` lies strictly outside every GPU-owned frame-heap
/// range (skipping the 16-load seqlock + scan and avoiding a second cache line).
#[inline(always)]
fn outside_cards_own_envelope(from: usize, to: usize) -> bool {
    let s1 = META.cards_own_seq.load(Ordering::Acquire);
    if s1 & 1 != 0 {
        return false;
    }
    let min = META.cards_own_min.load(Ordering::Relaxed);
    let max = META.cards_own_max.load(Ordering::Relaxed);
    let outside = to <= min || from >= max;
    std::sync::atomic::fence(Ordering::Acquire);
    outside && META.cards_own_seq.load(Ordering::Relaxed) == s1
}

/// Reads the inline `cards_own` snapshot without any atomic RMW. Returns `None`
/// only when there are more than `CARDS_OWN_INLINE_CAP` ranges or a frame-flip
/// writer is actively updating (caller falls back to `CARDS_OWN.read()`).
#[inline]
fn try_read_cards_own_inline() -> Option<(usize, [(usize, usize); CARDS_OWN_INLINE_CAP])> {
    let s1 = CARDS_OWN_META.seq.load(Ordering::Acquire);
    if s1 & 1 != 0 {
        return None;
    }
    let len = CARDS_OWN_META.len.load(Ordering::Relaxed);
    if len > CARDS_OWN_INLINE_CAP {
        return None;
    }
    let mut buf = [(0usize, 0usize); CARDS_OWN_INLINE_CAP];
    for (dst, slot) in buf.iter_mut().take(len).zip(CARDS_OWN_SLOTS.iter()) {
        *dst = (slot[0].load(Ordering::Relaxed), slot[1].load(Ordering::Relaxed));
    }
    std::sync::atomic::fence(Ordering::Acquire);
    if CARDS_OWN_META.seq.load(Ordering::Relaxed) != s1 {
        return None;
    }
    Some((len, buf))
}

/// Since the last frame line: per [`Event`], copies queued and their bytes;
/// then ranges refused (in the card's own memory) and their bytes; ranges
/// dropped before the card buffer was made and their bytes; reads of title
/// memory that faulted and went through the kernel; microseconds the
/// feed's lock was held by announcements.
const COUNTS_LEN: usize = 2 * EVENTS + 6;
static COUNTS: [AtomicU64; COUNTS_LEN] = [const { AtomicU64::new(0) }; COUNTS_LEN];
const REFUSED: usize = 2 * EVENTS;
const DROPPED: usize = 2 * EVENTS + 2;
const FAULTED: usize = 2 * EVENTS + 4;
const HELD_US: usize = 2 * EVENTS + 5;

struct LocalCounts {
    vals: [std::cell::Cell<u64>; COUNTS_LEN],
    ops: std::cell::Cell<u32>,
}

thread_local! {
    static LOCAL_COUNTS: LocalCounts = const {
        LocalCounts {
            vals: [const { std::cell::Cell::new(0) }; COUNTS_LEN],
            ops: std::cell::Cell::new(0),
        }
    };
}

/// Flushes CPU write-combining / NT store buffers for direct `GPU_UPLOAD`
/// ReBAR writes with **one** coalesced `_mm_sfence()` at turn close or queue
/// execute (skips the fence when this thread issued zero deferred WC writes).
#[inline]
pub(crate) fn flush_wc() {
    let _ = space::flush_wc_if_dirty();
}

#[inline(always)]
fn count(at: usize, n: u64) {
    if !cfg!(feature = "diagnostics") && !META.debug_counts.load(Ordering::Relaxed) {
        return;
    }
    count_slow(at, n);
}

#[cold]
#[inline(never)]
fn count_slow(at: usize, n: u64) {
    LOCAL_COUNTS.with(|l| {
        l.vals[at].set(l.vals[at].get() + n);
        let ops = l.ops.get() + 1;
        if ops >= 64 {
            l.ops.set(0);
            for (slot, dst) in l.vals.iter().zip(COUNTS.iter()) {
                let v = slot.replace(0);
                if v != 0 {
                    dst.fetch_add(v, Ordering::Relaxed);
                }
            }
        } else {
            l.ops.set(ops);
        }
    });
}

/// Upload buffers made for the feed since the start: arenas, buffers of
/// their own; and their bytes.
static MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`Staging`]'s note of an upload buffer made.
fn uploads_made(arena: bool, bytes: u64) {
    let i = usize::from(!arena);
    MADE[i].fetch_add(1, Ordering::Relaxed);
    MADE[2 + i].fetch_add(bytes, Ordering::Relaxed);
}

/// Copies `len` bytes of title memory at `src` into `dst` (upload memory
/// of ours). The source lies in the heap's range, which the runtime's views
/// showed whole when the card buffer was made and which stays reserved for
/// the run, so it is read where it is; a fault all the same goes to the
/// kernel's read, and a range the kernel cannot read either is zeros.
#[inline(always)]
fn take(src: usize, dst: *mut u8, len: usize) {
    if crate::safecopy::copy_known(src as *const u8, dst, len) {
        return;
    }
    take_faulted(src, dst, len);
}

#[cold]
#[inline(never)]
fn take_faulted(src: usize, dst: *mut u8, len: usize) {
    count(FAULTED, 1);
    // SAFETY: `dst` is mapped upload memory of `len` bytes, written only
    // by this thread.
    let into = unsafe { std::slice::from_raw_parts_mut(dst, len) };
    if !crate::host::read_title(src as *const u8, into) {
        into.fill(0);
    }
}

/// Matches `staging::ARENA_PIECE_MOST` (4 MiB): pieces strictly larger than this
/// use dedicated upload buffers rather than 16 MiB staging arenas.
const OWN_UPLOAD_MIN: u64 = 4 << 20;

enum UploadWant {
    Staging(Want),
    Own(u64),
}

enum PendingUpload {
    Staging(Made),
    Own(keep::Own),
}

impl UploadWant {
    fn make(self) -> Option<PendingUpload> {
        match self {
            Self::Staging(want) => want.make().map(PendingUpload::Staging),
            Self::Own(len) => keep::make_own(len, uploads_made).map(PendingUpload::Own),
        }
    }
}

impl Feed {
    fn cut_upload(
        &mut self,
        len: u64,
        made: &mut Option<PendingUpload>,
    ) -> Result<(Option<ID3D12Resource>, u64, *mut u8, Option<usize>), UploadWant> {
        if len > OWN_UPLOAD_MIN && keep::on() {
            return match made.take() {
                Some(PendingUpload::Own(own)) if own.len >= len => Ok((Some(own.buffer), 0, own.data, None)),
                other => {
                    *made = other;
                    Err(UploadWant::Own(len))
                }
            };
        }
        let mut staging_made = match made.take() {
            Some(PendingUpload::Staging(m)) => Some(m),
            other => {
                *made = other;
                None
            }
        };
        let res = self.staging.cut_ref_from(len, &mut staging_made).map_err(UploadWant::Staging);
        if let Some(m) = staging_made {
            *made = Some(PendingUpload::Staging(m));
        }
        res
    }

    /// Reserves staging upload memory under `FEED.lock()` and queues the copy,
    /// returning `Ok(Some((from, dst, len)))` with `STAGING_IN_FLIGHT` incremented
    /// so the caller performs the WC `take()` copy completely OUTSIDE `FEED.lock()`.
    /// Falls back to synchronous `queue()` only when `LARP_HEAP_CHECK` model is active
    /// or on an idle in-place tail overwrite.
    fn reserve_copy(
        &mut self,
        start: usize,
        from: usize,
        to: usize,
        epoch: usize,
        made: &mut Option<PendingUpload>,
    ) -> Result<Option<(usize, *mut u8, usize)>, UploadWant> {
        #[cfg(feature = "diagnostics")]
        if self.model.is_some() {
            self.queue(start, from, to, made)?;
            return Ok(None);
        }
        let at = (from - start) as u64;
        let len = (to - from) as u64;
        let my_seq = FEED_SEQ.fetch_add(1, Ordering::AcqRel);
        if let Some(last) = self.queued.last_mut()
            && self.queued_seqs.last() == Some(&my_seq.wrapping_sub(1))
            && let Some(arena) = last.arena
        {
            let old_end = last.at + last.len;
            if at == old_end {
                // Strictly disjoint adjacent extension: safe to copy unlocked!
                if self.staging.try_extend(arena, last.offset + last.len, len).is_some()
                    && let Some(data) = self.staging.arena_data(arena, last.offset + last.len)
                {
                    last.len += len;
                    if let Some(seq_slot) = self.queued_seqs.last_mut() {
                        *seq_slot = my_seq;
                    }
                    STAGING_IN_FLIGHT[epoch].fetch_add(1, Ordering::AcqRel);
                    return Ok(Some((from, data, to - from)));
                }
            } else if at >= last.at
                && at + len <= old_end
                && STAGING_IN_FLIGHT[epoch].load(Ordering::Acquire) == 0
                && let Some(data) = self.staging.arena_data(arena, last.offset + (at - last.at))
            {
                // Idle in-place sub-range overwrite: copy synchronously under lock.
                take(from, data, to - from);
                if let Some(seq_slot) = self.queued_seqs.last_mut() {
                    *seq_slot = my_seq;
                }
                return Ok(None);
            }
        }
        let (own_buffer, offset, data, arena) = self.cut_upload(len, made)?;
        self.queued.push(Queued { own_buffer, offset, arena, at, len });
        self.queued_seqs.push(my_seq);
        if !QUEUED.0.load(Ordering::Relaxed) {
            QUEUED.0.store(true, Ordering::Release);
        }
        STAGING_IN_FLIGHT[epoch].fetch_add(1, Ordering::AcqRel);
        Ok(Some((from, data, to - from)))
    }
    /// Title bytes `[from, to)` of the heap into upload memory, and their
    /// copy queued, in this one section of the feed's lock. `made`: upload
    /// memory made for this range's [`Want`] with the lock let go, taken
    /// first; what of it is not used stays there for the caller to drop
    /// with the lock let go. `Err`: the range needs upload memory not yet
    /// made, and nothing was taken or queued.
    fn queue(&mut self, start: usize, from: usize, to: usize, made: &mut Option<PendingUpload>) -> Result<(), UploadWant> {
        let at = (from - start) as u64;
        let len = (to - from) as u64;
        let my_seq = FEED_SEQ.fetch_add(1, Ordering::AcqRel);
        // Coalesce with the tail queued arena entry when no TLS lane write intervened
        // and this write overwrites a sub-range, touches its end, or overlaps its tail.
        if let Some(last) = self.queued.last_mut()
            && self.queued_seqs.last() == Some(&my_seq.wrapping_sub(1))
            && let Some(arena) = last.arena
            && at >= last.at
            && at <= last.at + last.len
        {
            let new_end = at + len;
            let old_end = last.at + last.len;
            if new_end <= old_end {
                if let Some(data) = self.staging.arena_data(arena, last.offset + (at - last.at)) {
                    #[cfg(feature = "diagnostics")]
                    if let Some(model) = &mut self.model {
                        let beside = &mut model[from - start..to - start];
                        take(from, beside.as_mut_ptr(), to - from);
                        // SAFETY: `data` is mapped upload memory of `to - from` bytes, apart from `model`.
                        unsafe { std::ptr::copy_nonoverlapping(beside.as_ptr(), data, to - from) };
                        if let Some(seq_slot) = self.queued_seqs.last_mut() {
                            *seq_slot = my_seq;
                        }
                        return Ok(());
                    }
                    take(from, data, to - from);
                    if let Some(seq_slot) = self.queued_seqs.last_mut() {
                        *seq_slot = my_seq;
                    }
                    return Ok(());
                }
            } else {
                let extra = new_end - old_end;
                if self.staging.try_extend(arena, last.offset + last.len, extra).is_some()
                    && let Some(data) = self.staging.arena_data(arena, last.offset + (at - last.at))
                {
                    #[cfg(feature = "diagnostics")]
                    if let Some(model) = &mut self.model {
                        let beside = &mut model[from - start..to - start];
                        take(from, beside.as_mut_ptr(), to - from);
                        // SAFETY: `data` is mapped upload memory of `to - from` bytes, apart from `model`.
                        unsafe { std::ptr::copy_nonoverlapping(beside.as_ptr(), data, to - from) };
                        last.len += extra;
                        if let Some(seq_slot) = self.queued_seqs.last_mut() {
                            *seq_slot = my_seq;
                        }
                        return Ok(());
                    }
                    take(from, data, to - from);
                    last.len += extra;
                    if let Some(seq_slot) = self.queued_seqs.last_mut() {
                        *seq_slot = my_seq;
                    }
                    return Ok(());
                }
            }
        }
        let (own_buffer, offset, data, arena) = self.cut_upload(len, made)?;
        // With the check: taken into the model, and from there into the
        // upload memory (write-combined: not read back).
        #[cfg(feature = "diagnostics")]
        if let Some(model) = &mut self.model {
            let beside = &mut model[from - start..to - start];
            take(from, beside.as_mut_ptr(), to - from);
            // SAFETY: `data` is mapped upload memory of `to - from` bytes,
            // apart from the model.
            unsafe { std::ptr::copy_nonoverlapping(beside.as_ptr(), data, to - from) };
            self.queued.push(Queued { own_buffer, offset, arena, at, len });
            self.queued_seqs.push(my_seq);
            if !QUEUED.0.load(Ordering::Relaxed) {
                QUEUED.0.store(true, Ordering::Release);
            }
            return Ok(());
        }
        take(from, data, to - from);
        self.queued.push(Queued { own_buffer, offset, arena, at, len });
        self.queued_seqs.push(my_seq);
        if !QUEUED.0.load(Ordering::Relaxed) {
            QUEUED.0.store(true, Ordering::Release);
        }
        Ok(())
    }
}

/// Per-thread 64 KiB cached staging lanes for `<= 4 KiB` fallback announcements
/// (`LARP_TLS_FEED_LANES`, default ON; `0|off|false|no` disables; ported from
/// `46-ravana 8166e520`, GPL-3.0-or-later).
const LANE_BLOCK_BYTES: u64 = 64 << 10;
const LANE_WRITE_MAX: usize = 4 << 10;
const LANE_ALIGN: usize = 16;
const LANE_PENDING: u64 = u64::MAX;

static FEED_SEQ: AtomicU64 = AtomicU64::new(1);
static FEED_LANES_COUNT: AtomicUsize = AtomicUsize::new(0);
static FEED_LANES: Mutex<Vec<Arc<FeedLane>>> = Mutex::new(Vec::new());

#[cfg(test)]
fn parse_tls_feed_lanes(val: Option<&str>) -> bool {
    !val.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

#[inline(always)]
const fn tls_feed_lanes_enabled() -> bool {
    true
}

#[repr(align(128))]
struct FeedLane {
    /// `0` idle, `LANE_PENDING` while reserving `FEED_SEQ`, else `seq + 1`.
    busy: AtomicU64,
    sleepers: AtomicU32,
    gone: AtomicBool,
    state: Mutex<FeedLaneState>,
}

struct LaneBlock {
    arena: usize,
    base_offset: u64,
    base_ptr: *mut u8,
    used: usize,
    cap: usize,
}
// SAFETY: `base_ptr` lies inside an arena owned by `FEED.staging` whose
// `usage.waiting` remains `>= 1` until `arena` is released in `take_for_send`.
unsafe impl Send for LaneBlock {}

struct LaneWrite {
    seq: u64,
    arena: usize,
    offset: u64,
    at: u64,
    len: u64,
    mask: u8,
}

#[derive(Default)]
struct FeedLaneState {
    writes: Vec<LaneWrite>,
    block: Option<LaneBlock>,
    carved: bool,
    retired_arenas: Vec<usize>,
}

impl FeedLane {
    fn new() -> Self {
        Self {
            busy: AtomicU64::new(0),
            sleepers: AtomicU32::new(0),
            gone: AtomicBool::new(false),
            state: Mutex::new(FeedLaneState::default()),
        }
    }

    #[inline]
    fn state(&self) -> std::sync::MutexGuard<'_, FeedLaneState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[inline]
    fn idle(&self) {
        self.busy.store(0, Ordering::SeqCst);
        if self.sleepers.load(Ordering::SeqCst) != 0 {
            crate::fence::wake_address((&self.busy as *const AtomicU64).cast());
        }
    }

    fn wait_below(&self, cut_seq: u64) {
        for _ in 0..256 {
            let b = self.busy.load(Ordering::Acquire);
            if b == 0 || (b != LANE_PENDING && b - 1 >= cut_seq) {
                return;
            }
            std::hint::spin_loop();
        }
        let mut yields = 0u32;
        loop {
            let b = self.busy.load(Ordering::Acquire);
            if b == 0 || (b != LANE_PENDING && b - 1 >= cut_seq) {
                return;
            }
            if yields < 64 {
                yields += 1;
                std::thread::yield_now();
                continue;
            }
            self.sleepers.fetch_add(1, Ordering::SeqCst);
            let b2 = self.busy.load(Ordering::SeqCst);
            if b2 != 0 && (b2 == LANE_PENDING || b2 - 1 < cut_seq) {
                // SAFETY: `self.busy` and `b2` are aligned live 8-byte values.
                unsafe {
                    let _ = crate::fence::wait_on_address(
                        (&self.busy as *const AtomicU64).cast(),
                        (&b2 as *const u64).cast(),
                        8,
                        1,
                    );
                }
            }
            self.sleepers.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

struct ThreadLaneHandle(Arc<FeedLane>);

impl Drop for ThreadLaneHandle {
    fn drop(&mut self) {
        self.0.gone.store(true, Ordering::Release);
    }
}

thread_local! {
    static THREAD_FEED_LANE: std::cell::RefCell<Option<ThreadLaneHandle>> =
        const { std::cell::RefCell::new(None) };
}

fn current_feed_lane() -> Arc<FeedLane> {
    THREAD_FEED_LANE.with_borrow_mut(|slot| {
        if let Some(handle) = slot {
            return Arc::clone(&handle.0);
        }
        let lane = Arc::new(FeedLane::new());
        {
            let mut lanes = FEED_LANES.lock().unwrap_or_else(|e| e.into_inner());
            lanes.push(Arc::clone(&lane));
            FEED_LANES_COUNT.store(lanes.len(), Ordering::Release);
        }
        *slot = Some(ThreadLaneHandle(Arc::clone(&lane)));
        lane
    })
}

/// Attempts to place a `<= 4 KiB` fallback write onto this thread's 64 KiB
/// cached staging lane without holding `FEED.lock()` per announcement.
/// Returns `false` if any precondition fails (caller falls back to `FEED.lock()`).
fn try_tls_feed_lane(
    start: usize,
    from: usize,
    to: usize,
    event: Event,
    fallback_mask: u8,
) -> bool {
    let copy_len = to - from;
    if copy_len == 0
        || copy_len > LANE_WRITE_MAX
        || !tls_feed_lanes_enabled()
        || check_on()
        || !outside_cards_own_envelope(from, to)
    {
        return false;
    }
    let aligned_len = copy_len.next_multiple_of(LANE_ALIGN);
    let lane = current_feed_lane();

    // Ensure the lane has a 64 KiB block while `lane.busy == 0` so there is
    // never a cycle between `lane.state -> FEED.lock()` and `take_for_send`'s
    // wait on `lane.busy`.
    {
        let mut state = lane.state();
        let need_block = state
            .block
            .as_ref()
            .is_none_or(|b| b.used.saturating_add(aligned_len) > b.cap);
        if need_block {
            if let Some(old) = state.block.take() {
                state.retired_arenas.push(old.arena);
            }
            drop(state);
            let mut made: Option<PendingUpload> = None;
            let mut carved_ok = false;
            for _ in 0..2 {
                let mut state = lane.state();
                if state
                    .block
                    .as_ref()
                    .is_some_and(|b| b.used.saturating_add(aligned_len) <= b.cap)
                {
                    carved_ok = true;
                    break;
                }
                let want = {
                    let mut feed = feed();
                    #[cfg(feature = "diagnostics")]
                    if feed.model.is_some() {
                        drop(feed);
                        drop(state);
                        drop(made);
                        return false;
                    }
                    if feed.heap.as_ref().is_none_or(|h| h.start != start || to > h.end) {
                        drop(feed);
                        drop(state);
                        drop(made);
                        return false;
                    }
                    match feed.cut_upload(LANE_BLOCK_BYTES, &mut made) {
                        Ok((None, base_offset, base_ptr, Some(arena))) => {
                            state.block = Some(LaneBlock {
                                arena,
                                base_offset,
                                base_ptr,
                                used: 0,
                                cap: LANE_BLOCK_BYTES as usize,
                            });
                            state.carved = true;
                            carved_ok = true;
                            None
                        }
                        Ok((own, _, _, arena)) => {
                            if let Some(a) = arena {
                                feed.staging.taken(Some(a), 0);
                            }
                            drop(own);
                            drop(feed);
                            drop(state);
                            drop(made);
                            return false;
                        }
                        Err(want) => Some(want),
                    }
                };
                if carved_ok {
                    break;
                }
                drop(state);
                let Some(want) = want else {
                    drop(made);
                    return false;
                };
                match want.make() {
                    Some(m) => made = Some(m),
                    None => return false,
                }
            }
            drop(made);
            if !carved_ok {
                return false;
            }
        }
    }

    let own_seq = CARDS_OWN_META.seq.load(Ordering::Acquire);
    if (own_seq & 1 != 0) || !outside_cards_own_envelope(from, to) {
        return false;
    }
    lane.busy.store(LANE_PENDING, Ordering::SeqCst);
    let my_seq = FEED_SEQ.fetch_add(1, Ordering::AcqRel);
    lane.busy.store(my_seq.saturating_add(1), Ordering::SeqCst);

    let committed = {
        let mut state = lane.state();
        if CARDS_OWN_META.seq.load(Ordering::Acquire) != own_seq
            || !outside_cards_own_envelope(from, to)
        {
            false
        } else if let Some((local_off, arena, base_offset, base_ptr)) = state.block.as_mut().and_then(|block| {
            if block.used.saturating_add(aligned_len) <= block.cap {
                let local_off = block.used;
                block.used += aligned_len;
                Some((local_off, block.arena, block.base_offset, block.base_ptr))
            } else {
                None
            }
        }) {
            state.carved = true;
            // SAFETY: `local_off + copy_len <= block.cap` inside the arena mapping.
            let dst = unsafe { base_ptr.add(local_off) };
            take(from, dst, copy_len);
            state.writes.push(LaneWrite {
                seq: my_seq,
                arena,
                offset: base_offset + local_off as u64,
                at: (from - start) as u64,
                len: copy_len as u64,
                mask: fallback_mask,
            });
            if !QUEUED.0.load(Ordering::Relaxed) {
                QUEUED.0.store(true, Ordering::Release);
            }
            true
        } else {
            false
        }
    };
    lane.idle();
    if committed {
        count(2 * event as usize, 1);
        count(2 * event as usize + 1, copy_len as u64);
    }
    committed
}

#[cfg(test)]
fn drain_feed_lanes_for_test() -> (Vec<(u64, Queued)>, Vec<usize>, u8) {
    let cut_seq = FEED_SEQ.load(Ordering::SeqCst);
    let lanes = FEED_LANES.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let mut writes = Vec::new();
    let mut released_arenas = Vec::new();
    let mut mask = 0u8;
    for lane in &lanes {
        lane.wait_below(cut_seq);
        let mut state = lane.state();
        let mut keep = Vec::new();
        for w in state.writes.drain(..) {
            if w.seq < cut_seq {
                mask |= w.mask;
                writes.push((
                    w.seq,
                    Queued {
                        own_buffer: None,
                        offset: w.offset,
                        arena: Some(w.arena),
                        at: w.at,
                        len: w.len,
                    },
                ));
            } else {
                keep.push(w);
            }
        }
        state.writes = keep;
        released_arenas.append(&mut state.retired_arenas);
        if (!state.carved || lane.gone.load(Ordering::Acquire))
            && let Some(block) = state.block.take()
        {
            released_arenas.push(block.arena);
        }
        state.carved = false;
    }
    (writes, released_arenas, mask)
}

/// No upload memory could be made for a range of the heap: it did not go
/// up (said once). An announced range is kept for a later flip ([`missed`]);
/// without its first fill the heap is not fed.
fn no_upload_memory() {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| tracing::warn!("the fed graphics heap: no upload memory; a range did not go up (said once)"));
}

/// Announced ranges `[from, to)` there was no upload memory for, until they
/// are announced again ([`announce_missed`]).
static MISSED: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
/// Whether [`MISSED`] has any: asked with no lock.
static ANY_MISSED: AtomicBool = AtomicBool::new(false);

/// Keeps `ranges`, whose bytes did not go up. The title announces most of the
/// heap once (a material's constants, an object's records), so the card would
/// hold the old bytes until the title loads the object anew.
fn missed(ranges: impl IntoIterator<Item = (usize, usize)>) {
    let mut kept = MISSED.lock().unwrap_or_else(|e| e.into_inner());
    kept.extend(ranges);
    // With no flip for long, the same ranges are not kept over and over.
    if kept.len() >= 4096 && kept.len().is_power_of_two() {
        *kept = crate::shadow::joined(std::mem::take(&mut *kept));
    }
    ANY_MISSED.store(!kept.is_empty(), Ordering::Release);
}

/// How many tries that find no upload memory a flip makes, here and for the
/// streamed buffers (`crate::pieces::fill_late`). Each may ask the host for new
/// memory, so not everything is tried while there is none; and what fits the
/// memory already there is not kept back by one thing that does not.
pub(crate) const FAILS_A_FLIP: usize = 2;

/// Where in the heap the next flip begins with [`MISSED`]: behind the last
/// range tried that found no upload memory.
static MISSED_NEXT: AtomicUsize = AtomicUsize::new(0);

/// Announces the ranges of [`MISSED`] again, up to the [`FAILS_A_FLIP`]th there
/// is no upload memory for. Their bytes are taken as they are now, which are
/// never older than those missed; what the title is writing there now it
/// announces itself afterwards.
fn announce_missed() {
    if !ANY_MISSED.load(Ordering::Acquire) || !on() {
        return;
    }
    let stop = META.range[1].load(Ordering::Acquire) as usize;
    if stop == 0 {
        return;
    }
    let start = META.range[0].load(Ordering::Relaxed) as usize;
    let direct = META.direct_ptr.load(Ordering::Relaxed);
    let ranges = {
        let mut kept = MISSED.lock().unwrap_or_else(|e| e.into_inner());
        ANY_MISSED.store(false, Ordering::Release);
        crate::shadow::joined(std::mem::take(&mut *kept))
    };
    if ranges.is_empty() {
        return;
    }
    let mut next = MISSED_NEXT.load(Ordering::Relaxed);
    let mut partial_misses = Vec::new();
    let rest = tried_again(ranges, &mut next, |from, to| {
        let Some(len) = to.checked_sub(from).filter(|&n| n > 0) else {
            return true;
        };
        match written_fallback_with_diff(from, to, len, start, stop, direct, Event::Flip, None, None) {
            None => true,
            Some(tail) => {
                partial_misses.push(tail);
                false
            }
        }
    });
    MISSED_NEXT.store(next, Ordering::Relaxed);
    if !partial_misses.is_empty() || !rest.is_empty() {
        missed(partial_misses.into_iter().chain(rest));
    }
}

/// Has `goes` try `ranges`, in the order of their addresses and none meeting
/// another, from the first at or past `next` on and round to it, until
/// [`FAILS_A_FLIP`] of them found no upload memory (false). `next` is then
/// behind the last of these, so none is tried twice before each of the others
/// was. Returns those not tried.
fn tried_again(
    mut ranges: Vec<(usize, usize)>,
    next: &mut usize,
    mut goes: impl FnMut(usize, usize) -> bool,
) -> Vec<(usize, usize)> {
    let first = ranges.partition_point(|&(from, _)| from < *next);
    ranges.rotate_left(first);
    let (mut tried, mut fails) = (0, 0);
    for &(from, to) in &ranges {
        if fails == FAILS_A_FLIP {
            break;
        }
        tried += 1;
        if !goes(from, to) {
            fails += 1;
            *next = to;
        }
    }
    ranges.split_off(tried)
}

/// The fed heap `shadow` (`Shadow::fed`) is made: it is registered, and its
/// whole range goes up from title memory, under the feed's lock (an
/// announcement is then either before it, and inside it, or after it, and
/// queued). Its upload memory is made first with no lock held
/// ([`Feed`]); the lock is then taken again, and if another fill came first
/// what was made is dropped with the lock let go. False if no upload memory
/// could be had for it (the heap is then not fed), or if another fill came
/// first.
pub(crate) fn fill(shadow: &Arc<Shadow>) -> bool {
    let (start, len) = shadow.span();
    let (start, end) = (start as usize, (start + len) as usize);
    let direct = shadow.fed_direct_ptr() as usize;
    if CONTIGUOUS_ACTIVE.load(Ordering::Acquire)
        && let Some(win) = CONTIGUOUS_WINDOW.get()
    {
        let mut feed = feed();
        if feed.heap.is_some() {
            return false;
        }
        if !win.rebar_cpu_ptr.is_null() {
            let rebar_len = (win.rebar_bytes as usize).min(end - start);
            const CHUNK: usize = 64 << 10;
            let mut off = 0usize;
            while off < rebar_len {
                let step = (rebar_len - off).min(CHUNK);
                // SAFETY: non-overlapping initial fill into mapped `GPU_UPLOAD` ReBAR tiles;
                // defers `_mm_sfence()` to the single trailing `flush_wc()` right below.
                let did_nt = unsafe {
                    space::stream_copy_wc_unfenced(
                        (start + off) as *const u8,
                        win.rebar_cpu_ptr.add(off),
                        step,
                    )
                };
                if did_nt {
                    space::record_wc_sfence_elided();
                } else {
                    space::mark_wc_dirty();
                }
                off += step;
            }
            space::record_rebar_direct_bytes_tls(rebar_len as u64);
            flush_wc();
        }
        if let Some(cached) = &win.cached {
            let (own_start, cached_len) = cached.span();
            let _ = win.whole_copy(own_start, cached_len);
        }
        #[cfg(test)]
        moment::reached(moment::Moment::FillReadTheHeap);
        feed.heap = Some(Heap { start, end, shadow: shadow.clone() });
        let _ = FED.set(shadow.clone());
        META.direct_ptr.store(win.rebar_cpu_ptr as usize, Ordering::Release);
        META.range[0].store(start as u64, Ordering::Release);
        META.range[1].store(end as u64, Ordering::Release);
        drop(feed);
        tracing::info!(
            start = format_args!("{start:#x}"),
            len_mib = len >> 20,
            rebar_mib = win.rebar_bytes >> 20,
            cached_mib = win.cached_bytes >> 20,
            "the title's graphics heap: contiguous 4 GiB CreateReservedResource split active (LARP_CONTIGUOUS_GFX_HEAP=1)"
        );
        return true;
    }
    if direct != 0 && !check_on() {
        let mut feed = feed();
        if feed.heap.is_some() {
            return false;
        }
        // Copy initial contents in 64 KiB page-safe chunks directly into the
        // GPU_UPLOAD ReBAR buffer without allocating any staging upload buffer.
        const CHUNK: usize = 64 << 10;
        let mut at = start;
        while at < end {
            let step = (end - at).min(CHUNK);
            let dst = (direct + (at - start)) as *mut u8;
            take(at, dst, step);
            at += step;
        }
        space::mark_wc_dirty();
        flush_wc();
        #[cfg(test)]
        moment::reached(moment::Moment::FillReadTheHeap);
        feed.heap = Some(Heap { start, end, shadow: shadow.clone() });
        let _ = FED.set(shadow.clone());
        META.direct_ptr.store(direct, Ordering::Release);
        META.range[0].store(start as u64, Ordering::Release);
        META.range[1].store(end as u64, Ordering::Release);
        drop(feed);
        tracing::info!(
            "the title's graphics heap {start:#x}+{len:#x}: direct GPU_UPLOAD ReBAR buffer (LARP_FED_HEAP_DIRECT=1); \
             zero copy-queue staging or fence waits for fed-heap announcements"
        );
        return true;
    }
    let mut made: Option<PendingUpload> = None;
    loop {
        let mut feed = feed();
        if feed.heap.is_some() {
            drop(feed);
            drop(made);
            return false;
        }
        #[cfg(feature = "diagnostics")]
        if check_on() {
            feed.model = Some(vec![0; end - start]);
        }
        if let Err(want) = feed.queue(start, start, end, &mut made) {
            #[cfg(feature = "diagnostics")]
            {
                feed.model = None;
            }
            drop(feed);
            drop(made.take());
            match want.make() {
                Some(m) => {
                    made = Some(m);
                    continue;
                }
                None => {
                    no_upload_memory();
                    return false;
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        if check_on() {
            tracing::debug!(
                "the fed graphics heap's check (LARP_HEAP_CHECK=1): title memory against what went up, at each flip and at \
                 each list's submission over the ranges its binds read"
            );
        }
        #[cfg(test)]
        moment::reached(moment::Moment::FillReadTheHeap);
        feed.heap = Some(Heap { start, end, shadow: shadow.clone() });
        // (Before the range: a caller that finds the range finds the copy.)
        let _ = FED.set(shadow.clone());
        META.range[0].store(start as u64, Ordering::Release);
        META.range[1].store(end as u64, Ordering::Release);
        drop(feed);
        drop(made);
        tracing::info!(
            "the title's graphics heap {start:#x}+{len:#x}: one buffer in the card's memory, fed from title memory at the \
             title's announcements through the copy queue; nothing compared, nothing fetched back, no guards"
        );
        return true;
    }
}

/// The fed heap, if it holds title memory `[start, start + len)`: another
/// title buffer inside the heap's shares its copy.
pub(crate) fn holding(start: u64, len: u64) -> Option<Arc<Shadow>> {
    holds(start, len).then(|| feed().heap.as_ref().map(|h| h.shadow.clone())).flatten()
}

/// Whether title memory `[at, at + len)` lies in the fed heap (two loads).
#[inline]
pub(crate) fn holds(at: u64, len: u64) -> bool {
    let end = META.range[1].load(Ordering::Acquire);
    end != 0 && at >= META.range[0].load(Ordering::Relaxed) && at.saturating_add(len) <= end
}

/// The fed heap's `[start, end)` title address range once its card buffer is made.
#[inline(always)]
pub(crate) fn range() -> Option<(u64, u64)> {
    let end = META.range[1].load(Ordering::Acquire);
    (end != 0).then(|| (META.range[0].load(Ordering::Relaxed), end))
}

/// The fed heap's copy once its card buffer is made, with no lock: it is
/// made once and never let go (the feed holds it for the run), so what
/// is made on its buffer or answers with it needs no count of its own.
static FED: OnceLock<Arc<Shadow>> = OnceLock::new();

/// [`FED`], if title memory `[at, at + len)` lies in the fed heap.
#[inline(always)]
pub(crate) fn copy_holding(at: u64, len: u64) -> Option<&'static Arc<Shadow>> {
    if !holds(at, len) {
        return None;
    }
    FED.get()
}

/// The fed heap's `Shadow` copy once initialized (lock-free, for `W9A-5`
/// `fills_after::plan` GPU-written CBV fill recovery).
#[inline(always)]
pub(crate) fn fed_shadow() -> Option<&'static Arc<Shadow>> {
    FED.get()
}

/// Returns `true` if title range `[at, at + len)` overlaps any GPU-owned
/// frame-heap range (`cards_own`). Zero-RMW fast path via seqlock envelope.
#[inline]
pub(crate) fn overlaps_card_owned(at: u64, len: u64) -> bool {
    if len == 0 {
        return false;
    }
    let from = at as usize;
    let to = from.saturating_add(len as usize);
    if outside_cards_own_envelope(from, to) {
        return false;
    }
    if let Some((n, buf)) = try_read_cards_own_inline() {
        return buf[..n].iter().any(|&(a, b)| a < to && b > from);
    }
    CARDS_OWN
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|&(a, b)| a < to && b > from)
}

/// Writes sorted, non-overlapping title ranges in the fed heap that only the GPU
/// writes (`cards_own`) into `out`, clearing prior entries and reusing its
/// allocation. Snaps lock-free when `<= CARDS_OWN_INLINE_CAP` (`W9A-5`).
pub(crate) fn card_owned_snapshot_into(out: &mut Vec<(u64, u64)>) {
    out.clear();
    if let Some((len, buf)) = try_read_cards_own_inline() {
        out.extend(buf[..len].iter().map(|&(a, b)| (a as u64, b as u64)));
        return;
    }
    out.extend(
        CARDS_OWN
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|&(a, b)| (a as u64, b as u64)),
    );
}

/// Sorted, non-overlapping title ranges in the fed heap that only the GPU writes
/// (`cards_own`), snapped lock-free when `<= CARDS_OWN_INLINE_CAP` (`W9A-5`).
#[cfg(test)]
pub(crate) fn card_owned_snapshot() -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    card_owned_snapshot_into(&mut out);
    out
}

/// The card buffer, with the title range it is of (start, bytes), once it
/// is made.
pub(crate) fn card_buffer() -> Option<(ID3D12Resource, u64, u64)> {
    let feed = feed();
    let heap = feed.heap.as_ref()?;
    Some((heap.shadow.buffer.clone(), heap.start as u64, (heap.end - heap.start) as u64))
}

/// Lock-free cached `(width, gpu_base)` of the fed heap's card buffer for
/// `draw::State::direct_place` (`LARP_DRAW_LEAN`), avoiding mutex lock, COM
/// clone, `GetDesc().Width`, and `GetGPUVirtualAddress()`.
#[inline(always)]
pub(crate) fn card_buffer_meta() -> Option<(u64, u64)> {
    let shadow = FED.get()?;
    Some((shadow.host_shape().0, shadow.buffer_gpu()))
}

/// `[from, to)` without the ranges in `skip` (sorted and apart), in order.
fn outside(from: usize, to: usize, skip: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut at = from;
    for &(a, b) in skip.iter().filter(|&&(a, b)| a < to && b > from) {
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at, to));
    }
    out
}

/// These bytes of title memory, `[address, address + len)`, are final now
/// (`event`: what the title's announcement was). Cut to the heap's range:
/// their copy into the card buffer is queued, with the bytes as they are
/// now, ahead of the next host submission; what lies in the card's own
/// ranges ([`cards_own`]) is refused (counted). Before the card buffer is
/// made they are dropped (counted): its first fill carries them. Called
/// from any title thread.
///
/// Where a range needs upload memory not yet made, the feed's lock is let
/// go while it is made ([`Feed`]) and the announcement goes on from that
/// range with the lock taken again, the ranges worked out again with the
/// card's own ranges as they are then. Each range's bytes are taken and
/// its copy queued in one section of the lock, so a later copy of the same
/// bytes holds later bytes.
#[inline(always)]
fn direct_write_whole(start: usize, direct: usize, from: usize, to: usize, event: Event, use_locks: bool) {
    if use_locks {
        copy_chunked(start, direct, from, to);
        space::mark_wc_dirty();
    } else {
        let dst = (direct + (from - start)) as *mut u8;
        take(from, dst, to - from);
        // Defer WC drain to the single trailing `_mm_sfence()` at turn close /
        // `flush_wc()` instead of stalling every individual write.
        space::record_wc_sfence_elided();
    }
    count(2 * event as usize, 1);
    count(2 * event as usize + 1, (to - from) as u64);
    record_direct_bytes((to - from) as u64);
}

#[inline]
fn direct_write_against(
    start: usize,
    direct: usize,
    from: usize,
    to: usize,
    event: Event,
    use_locks: bool,
    own: &[(usize, usize)],
) {
    if !own.iter().any(|&(a, b)| a < to && b > from) {
        direct_write_whole(start, direct, from, to, event, use_locks);
        return;
    }
    let pieces = coalesce_adjacent_spans(outside(from, to, own));
    let mut kept = 0usize;
    for (i, &(a, b)) in pieces.iter().enumerate() {
        if let Some(&(na, nb)) = pieces.get(i + 1) {
            crate::safecopy::prefetch_read_nta(na as *const u8, nb - na);
        }
        if use_locks {
            copy_chunked(start, direct, a, b);
        } else {
            let dst = (direct + (a - start)) as *mut u8;
            take(a, dst, b - a);
        }
        kept += b - a;
        count(2 * event as usize, 1);
        count(2 * event as usize + 1, (b - a) as u64);
    }
    if kept != 0 {
        record_direct_bytes(kept as u64);
        if !use_locks {
            space::record_wc_sfence_elided();
        } else {
            space::mark_wc_dirty();
        }
    }
    let passed = to - from;
    if kept < passed {
        count(REFUSED, 1);
        count(REFUSED + 1, (passed - kept) as u64);
    }
}

#[cold]
#[inline(never)]
fn direct_write_checked(start: usize, direct: usize, from: usize, to: usize, event: Event, use_locks: bool) {
    if let Some((len, buf)) = try_read_cards_own_inline() {
        direct_write_against(start, direct, from, to, event, use_locks, &buf[..len]);
    } else {
        let own = CARDS_OWN.read().unwrap_or_else(|e| e.into_inner());
        direct_write_against(start, direct, from, to, event, use_locks, &own);
    }
}

#[cold]
#[inline(never)]
fn can_direct_slow(from: usize, to: usize, event: Event, fh_target: u64, other_target: u64, fh_only: bool) -> bool {
    let fh_idle =
        fh_target == 0 || (fh_target < FENCE_BLOCKED_UNFLUSHED && crate::host::copy_completed_at_least(fh_target));
    if fh_only {
        return fh_idle && selective_rebar_enabled() && is_safe_frame_heap_ahead_range(from, to, event);
    }
    let other_idle = other_target == 0
        || (other_target < FENCE_BLOCKED_UNFLUSHED && crate::host::copy_completed_at_least(other_target));
    if !crate::queue::ahead::is_outstanding() && fh_idle && other_idle {
        true
    } else {
        fh_idle && selective_rebar_enabled() && is_safe_frame_heap_ahead_range(from, to, event)
    }
}

/// Outlined bulk `Event::WriteBack > 16 KiB` stripe-lock classification so the
/// 99% hot path in [`written`] (`WriteBack <= 16 KiB` and `Transient*`) stays
/// compact in L1I/OpCache and never touches [`WRITEBACK_REGIONS`] or
/// [`FRAME_HEAPS`] cache lines.
#[inline(never)]
fn writeback_needs_stripe_lock_slow(from: usize, to: usize, known_in_fh: bool) -> bool {
    let layer_overlaps = if META.layer_in_fed_heap.load(Ordering::Acquire) {
        let lmin = WRITEBACK_REGIONS.layer_env[0].load(Ordering::Acquire);
        let lmax = WRITEBACK_REGIONS.layer_env[1].load(Ordering::Acquire);
        from < lmax && to > lmin
    } else {
        false
    };
    let transient = (
        WRITEBACK_REGIONS.transient[0].load(Ordering::Relaxed) as usize,
        WRITEBACK_REGIONS.transient[1].load(Ordering::Relaxed) as usize,
    );
    needs_stripe_lock_for_range_ex(
        Event::WriteBack,
        from,
        to,
        true,
        known_in_fh,
        layer_overlaps,
        transient,
        &FRAME_HEAPS,
    )
}

#[cold]
#[inline(always)]
fn dispatch_direct_write(
    start: usize,
    direct: usize,
    from: usize,
    to: usize,
    event: Event,
    lockless: bool,
    known_in_fh: bool,
) {
    let use_locks = if !lockless {
        true
    } else if event == Event::WriteBack {
        if to - from <= LOCKLESS_WRITEBACK_MAX {
            false
        } else {
            writeback_needs_stripe_lock_slow(from, to, known_in_fh)
        }
    } else {
        needs_stripe_lock_with(event, to - from, true)
    };
    if outside_cards_own_envelope(from, to) {
        direct_write_whole(start, direct, from, to, event, use_locks);
    } else {
        direct_write_checked(start, direct, from, to, event, use_locks);
    }
}

/// Handles frame-ahead selective ReBAR (`17E-1`), lazy copy-fence clearing, and
/// fallback copy-queue ingestion when the single-check fast path in [`written`]
/// sees `ahead::is_outstanding()` or a non-zero copy fence.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn written_slow_or_ahead(
    address: usize,
    end: usize,
    len: usize,
    start: usize,
    stop: usize,
    direct: usize,
    from: usize,
    to: usize,
    event: Event,
) {
    let my_slot = space::current_tls_epoch_slot();
    // 1. If not in frame-ahead, lazily retire any completed GPU copy fences back to 0.
    if !crate::queue::ahead::is_outstanding() && copy_dma_idle() {
        let _epoch = DIRECT_TLS_EPOCHS.guard_dekker(my_slot);
        let fh_target = COPY_FENCES.frame_heap_fence.load(Ordering::Acquire);
        let other_target = COPY_FENCES.other_fence.load(Ordering::Acquire);
        if ((fh_target | other_target) == 0 && !crate::queue::ahead::is_outstanding())
            || can_direct_slow(from, to, event, fh_target, other_target, false)
        {
            dispatch_direct_write(start, direct, from, to, event, true, false);
            return;
        }
    }
    // 2. Selective Frame-Ahead (`17E-1`): verified `count >= 3` Frame Heaps 1–3
    //    stay on lockless direct ReBAR whenever `frame_heap_fence` is idle.
    if matches!(event, Event::WriteBack | Event::Flip)
        && selective_rebar_enabled()
        && frame_heap_copy_dma_idle()
        && let Some(fh_seq) = FRAME_HEAPS.is_safe_ahead_range_seq(from, to, event)
    {
        let _fh_epoch = DIRECT_FH_TLS_EPOCHS.guard_dekker(my_slot);
        let fh_target = COPY_FENCES.frame_heap_fence.load(Ordering::Acquire);
        if (fh_target == 0 && FRAME_HEAPS.seq.load(Ordering::Acquire) == fh_seq)
            || can_direct_slow(from, to, event, fh_target, u64::MAX, true)
        {
            #[cfg(feature = "diagnostics")]
            {
                DIAG_FH_AHEAD_WRITES.fetch_add(1, Ordering::Relaxed);
                DIAG_FH_AHEAD_BYTES.fetch_add((to - from) as u64, Ordering::Relaxed);
            }
            dispatch_direct_write(start, direct, from, to, event, true, true);
            return;
        }
    }
    written_fallback(address, end, len, start, stop, direct, event);
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn written_stripe_or_fallback(
    address: usize,
    end: usize,
    len: usize,
    start: usize,
    stop: usize,
    direct: usize,
    from: usize,
    to: usize,
    event: Event,
    lockless: bool,
) {
    let general_pre_ok = !crate::queue::ahead::is_outstanding() && copy_dma_idle();
    let fh_seq = if !general_pre_ok
        && matches!(event, Event::WriteBack | Event::Flip)
        && selective_rebar_enabled()
        && frame_heap_copy_dma_idle()
    {
        FRAME_HEAPS.is_safe_ahead_range_seq(from, to, event)
    } else {
        None
    };
    let fh_only = fh_seq.is_some();
    if general_pre_ok || fh_only {
        let (flight, fh_target, other_target) = enter_direct_flight_stripe(from, fh_only);
        let can_direct = if !fh_only {
            ((fh_target | other_target) == 0 && !crate::queue::ahead::is_outstanding())
                || can_direct_slow(from, to, event, fh_target, other_target, false)
        } else {
            (fh_target == 0 && FRAME_HEAPS.seq.load(Ordering::Acquire) == fh_seq.unwrap_or(1))
                || can_direct_slow(from, to, event, fh_target, other_target, true)
        };
        if can_direct {
            #[cfg(feature = "diagnostics")]
            if fh_only {
                DIAG_FH_AHEAD_WRITES.fetch_add(1, Ordering::Relaxed);
                DIAG_FH_AHEAD_BYTES.fetch_add((to - from) as u64, Ordering::Relaxed);
            }
            dispatch_direct_write(start, direct, from, to, event, lockless, fh_only);
            exit_direct_flight(flight);
            return;
        }
        exit_direct_flight(flight);
    }
    written_fallback(address, end, len, start, stop, direct, event);
}

/// Splits `[from, to)` cleanly into `(lower_rebar, upper_cached)` around
/// `rebar_end` (`[0, 120 MiB)` vs `[120, 220 MiB)`). Upper cached host RAM is
/// NEVER routed into `WRITE_COMBINE` ReBAR.
#[inline]
const fn classify_rebar_split_range(
    from: usize,
    to: usize,
    rebar_end: usize,
) -> (Option<(usize, usize)>, Option<(usize, usize)>) {
    if from >= to {
        return (None, None);
    }
    if from >= rebar_end {
        (None, Some((from, to)))
    } else if to <= rebar_end {
        (Some((from, to)), None)
    } else {
        (Some((from, rebar_end)), Some((rebar_end, to)))
    }
}

#[inline]
fn stream_rebar_span(
    win: &space::ContiguousWindow,
    from: usize,
    to: usize,
    event: Event,
) -> usize {
    let use_locks = if event == Event::WriteBack {
        if to - from <= LOCKLESS_WRITEBACK_MAX {
            false
        } else {
            writeback_needs_stripe_lock_slow(from, to, false)
        }
    } else {
        needs_stripe_lock_with(event, to - from, true)
    };
    if use_locks {
        let shift = direct_stripe_shift();
        let mut cur = from;
        let mut copied = 0usize;
        while cur < to {
            let (start_idx, count, locked_end) = lock_stripe_run_with_shift(cur, to, shift);
            copied += win.rebar_stream_copy(cur, locked_end - cur);
            unlock_stripe_run(start_idx, count);
            cur = locked_end;
        }
        copied
    } else {
        win.rebar_stream_copy(from, to - from)
    }
}

/// Single-Truth `[0, 120 MiB)` handler when `ContiguousWindow` is active:
/// streams directly via 256B-unrolled `vmovntdq` / inline non-overlapping
/// WC stores (`rebar_stream_copy`) bypassing `larp_read_in_place` `safecopy` and
/// deferring `_mm_sfence()` to one single trailing turn-close `flush_wc()`.
/// Note: `Turns` owns ONLY the upper cached split (`[120, 220 MiB)`), so
/// `Event::Flip` in `[0, 120 MiB)` must stream directly here and never skip.
#[inline(never)]
fn contiguous_write_rebar(from: usize, to: usize, event: Event) {
    let Some(win) = CONTIGUOUS_WINDOW.get() else {
        return;
    };
    if from >= to {
        return;
    }
    let write_spans = |a: usize, b: usize| -> usize {
        if outside_cards_own_envelope(a, b) {
            return stream_rebar_span(win, a, b, event);
        }
        let own_copy = |own: &[(usize, usize)]| -> usize {
            if !own.iter().any(|&(oa, ob)| oa < b && ob > a) {
                return stream_rebar_span(win, a, b, event);
            }
            let pieces = coalesce_adjacent_spans(outside(a, b, own));
            let mut kept = 0usize;
            for &(pa, pb) in &pieces {
                kept += stream_rebar_span(win, pa, pb, event);
            }
            kept
        };
        if let Some((len, buf)) = try_read_cards_own_inline() {
            own_copy(&buf[..len])
        } else {
            let own = CARDS_OWN.read().unwrap_or_else(|e| e.into_inner());
            own_copy(&own)
        }
    };
    let copied = write_spans(from, to);
    if copied != 0 {
        count(2 * event as usize, 1);
        count(2 * event as usize + 1, copied as u64);
    }
    let refused = (to - from).saturating_sub(copied);
    if refused != 0 {
        count(REFUSED, 1);
        count(REFUSED + 1, refused as u64);
    }
}

#[inline(never)]
fn contiguous_write_upper(from: usize, to: usize, event: Event) {
    let Some(win) = CONTIGUOUS_WINDOW.get() else {
        return;
    };
    route_contiguous_upper(from, to, event, CONTIGUOUS_TURNS.get(), |a, n| {
        if let Some(end) = a.checked_add(n) {
            lasting_diff::invalidate_overlap(a, end);
        }
        win.clwb_copy(a, n)
    });
}

pub fn written(address: usize, len: usize, event: Event) {
    if len == 0 || !on() {
        return;
    }
    let end = address.saturating_add(len);
    // `fill()` stores `direct_ptr` and `range[0]` before `range[1]` (`Release`),
    // so once `stop != 0` is observed `Acquire`, both are visible via `Relaxed`.
    let stop = META.range[1].load(Ordering::Acquire) as usize;
    let start = META.range[0].load(Ordering::Relaxed) as usize;
    let from = address.max(start);
    let to = end.min(stop);
    if from >= to {
        if stop == 0 {
            written_fallback(address, end, len, start, stop, META.direct_ptr.load(Ordering::Relaxed), event);
        }
        return;
    }
    let direct = META.direct_ptr.load(Ordering::Relaxed);
    if direct == 0 {
        // `written_fallback()` runs `lasting_diff::acquire_and_diff()` for
        // `>= MIN_BYTES` `LASTING` `WriteBack`s and calls `invalidate_overlap()`
        // itself when `pending_diff.is_none()`, so invalidating here would
        // self-wipe `LASTING`'s own shadow before diffing (`13c615be` P0 bug).
        written_fallback(address, end, len, start, stop, direct, event);
        return;
    }
    if CONTIGUOUS_ACTIVE.load(Ordering::Acquire) {
        let rebar_end = CONTIGUOUS_REBAR_END.load(Ordering::Acquire);
        let (rebar_span, upper_span) = classify_rebar_split_range(from, to, rebar_end);
        if let Some((ua, ub)) = upper_span {
            // Skip `Event::Flip` only when `Turns` still owns and grows an
            // un-taken FH1–FH3 snapshot covering `[ua, ub)`, and skip
            // `Event::WriteBack` slices already copied by `Turns::job_with_spans()`
            // inside `hook_frame_done()` on this thread. `contiguous_write_upper`
            // invalidates `lasting_diff` strictly for uncovered spans that actually
            // call `clwb_copy`, preventing `13c615be`-style shadow self-wipe.
            contiguous_write_upper(ua, ub, event);
        }
        if let Some((la, lb)) = rebar_span {
            lasting_diff::invalidate_overlap(la, lb);
            // Single-Truth `[0, 120 MiB)` direct streaming (`vmovntdq` / coalesced WC,
            // zero `safecopy`, zero per-call `_mm_sfence()`).
            contiguous_write_rebar(la, lb, event);
        }
        return;
    }
    if event == Event::WriteBack
        && to - from >= lasting_diff::MIN_BYTES
        && direct_lasting_diff_enabled()
        && outside_cards_own_envelope(from, to)
        && FRAME_HEAPS.classify_fallback_domains(from, to, event) == COPY_MASK_OTHER
        && let Some((guard, plan)) = lasting_diff::acquire_and_diff(from, to)
    {
        if plan.spans.is_empty() {
            lasting_diff::commit_plan(plan);
            drop(guard);
            return;
        }
        if lockless_direct_enabled() {
            let my_slot = space::current_tls_epoch_slot();
            let epoch = DIRECT_TLS_EPOCHS.guard_dekker(my_slot);
            let fh_target = COPY_FENCES.frame_heap_fence.load(Ordering::Acquire);
            let other_target = COPY_FENCES.other_fence.load(Ordering::Acquire);
            if (fh_target | other_target) == 0 && !crate::queue::ahead::is_outstanding() {
                for &(sa, sb) in &plan.spans {
                    dispatch_direct_write(start, direct, sa, sb, event, true, false);
                }
                flush_wc();
                let commit_ok = outside_cards_own_envelope(from, to);
                drop(epoch);
                if commit_ok {
                    lasting_diff::commit_plan(plan);
                } else {
                    drop(plan);
                    lasting_diff::invalidate_overlap(from, to);
                }
                drop(guard);
                return;
            }
            drop(epoch);
        }
        if let Some(miss) = written_fallback_with_diff(
            address,
            end,
            len,
            start,
            stop,
            direct,
            event,
            Some(guard),
            Some(plan),
        ) {
            missed([miss]);
        }
        return;
    }
    lasting_diff::invalidate_overlap(from, to);
    // Reserve `prefetchnta` for `>= 4096 B` single-pass streaming transfers;
    // use `prefetcht0` for `256..4096 B` shared frame-heap lines so reusable
    // structures stay warm in L2/L3. Tiny announcements (`< 256 B`, e.g. 92 B
    // `drawpacket_build`) are freshly written in L1D.
    let copy_len = to - from;
    if copy_len >= 4096 {
        crate::safecopy::prefetch_read_nta(from as *const u8, copy_len);
    } else if copy_len >= 256 {
        crate::safecopy::prefetch_read_t0(from as *const u8, copy_len);
    }
    let lockless = lockless_direct_enabled();
    if lockless {
        let my_slot = space::current_tls_epoch_slot();
        // Zero-IPI Dekker entry (`SeqCst` `store` on thread-private `CachePadded`
        // slot, paired with `DIRECT_TLS_EPOCHS.wait_all_idle()` in `written_fallback`
        // — zero `FlushProcessWriteBuffers()` kernel IPIs!).
        let epoch = DIRECT_TLS_EPOCHS.guard_dekker(my_slot);
        let fh_target = COPY_FENCES.frame_heap_fence.load(Ordering::Acquire);
        let other_target = COPY_FENCES.other_fence.load(Ordering::Acquire);
        if (fh_target | other_target) == 0 && !crate::queue::ahead::is_outstanding() {
            dispatch_direct_write(start, direct, from, to, event, true, false);
            return;
        }
        drop(epoch);
        written_slow_or_ahead(address, end, len, start, stop, direct, from, to, event);
        return;
    }
    written_stripe_or_fallback(address, end, len, start, stop, direct, from, to, event, lockless);
}

/// Universal OS-independent single-pass AVX2 64B-line diff-against-shadow for
/// large (`>= 8 MiB`, non-Frame-Heap) `Event::WriteBack` (`LASTING` / `gpupool`) flushes.
/// Works identically across `MapViewOfFile3` section views, `MEM_LARGE_PAGES`,
/// AWE, ReBAR, and non-ReBAR GPUs without `GetWriteWatch` or `clwb` reliance.
mod lasting_diff {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Mutex, OnceLock};

    pub(super) const MIN_BYTES: usize = 8 << 20;
    const CHUNK_BYTES: usize = 16 << 10;
    const PAGE_BYTES: usize = 4096;
    const LINE_BYTES: usize = 64;
    const MERGE_GAP: usize = 256;
    const SLOTS: usize = 4;
    const MAX_SHADOW_BYTES: usize = 64 << 20;
    const COLLAPSE_THRESHOLD: u32 = 3;
    const BYPASS_CALLS: u64 = 32;
    const MAX_LOGGED_RANGES: usize = 24;
    const MAX_IN_FLIGHT_INV: usize = 256;

    #[inline(always)]
    fn forced_words(len: usize) -> usize {
        len.div_ceil(PAGE_BYTES).div_ceil(64)
    }

    #[inline]
    fn mark_forced_range(bits: &mut Vec<u64>, slot_len: usize, rel_a: usize, rel_b: usize) {
        if slot_len == 0 || rel_a >= rel_b {
            return;
        }
        let end = rel_b.min(slot_len);
        if rel_a >= end {
            return;
        }
        let need = forced_words(slot_len);
        if bits.len() != need {
            bits.resize(need, 0);
        }
        let p0 = rel_a / PAGE_BYTES;
        let p1 = (end - 1) / PAGE_BYTES;
        for p in p0..=p1 {
            bits[p / 64] |= 1u64 << (p % 64);
        }
    }

    #[inline(always)]
    fn is_page_forced(bits: &[u64], page: usize) -> bool {
        let w = page / 64;
        w < bits.len() && (bits[w] & (1u64 << (page % 64))) != 0
    }

    #[inline(always)]
    fn any_forced_in_range(bits: &[u64], off: usize, len: usize) -> bool {
        if bits.is_empty() || len == 0 {
            return false;
        }
        let p0 = off / PAGE_BYTES;
        let p1 = (off + len - 1) / PAGE_BYTES;
        for p in p0..=p1 {
            if is_page_forced(bits, p) {
                return true;
            }
        }
        false
    }

    #[inline]
    fn clear_forced_bits(bits: &mut [u64], cleared: &[u64]) {
        for (dst, &mask) in bits.iter_mut().zip(cleared.iter()) {
            *dst &= !mask;
        }
    }

    #[repr(align(64))]
    struct AlignedChunk([u8; CHUNK_BYTES]);

    /// 64-byte-aligned owned byte buffer for `LASTING` diff shadows so
    /// `larp_diff_scan_avx512` executes `vmovdqa64` / aligned `vpxorq` loads
    /// without 16B-to-64B cache-line split penalties.
    pub(super) struct AlignedBuf64 {
        ptr: std::ptr::NonNull<u8>,
        len: usize,
    }

    // SAFETY: `AlignedBuf64` uniquely owns its heap allocation of `len` bytes
    // with no interior mutability (same thread-safety contract as `Box<[u8]>`).
    unsafe impl Send for AlignedBuf64 {}
    unsafe impl Sync for AlignedBuf64 {}

    impl AlignedBuf64 {
        pub(super) const ALIGN: usize = 64;

        pub(super) const fn empty() -> Self {
            Self {
                ptr: std::ptr::NonNull::dangling(),
                len: 0,
            }
        }

        pub(super) fn zeroed(len: usize) -> Self {
            if len == 0 {
                return Self::empty();
            }
            let layout = std::alloc::Layout::from_size_align(len, Self::ALIGN)
                .expect("AlignedBuf64 layout overflow");
            // SAFETY: `len > 0` and `Self::ALIGN` is a non-zero power of two.
            let raw = unsafe { std::alloc::alloc_zeroed(layout) };
            let Some(ptr) = std::ptr::NonNull::new(raw) else {
                std::alloc::handle_alloc_error(layout);
            };
            Self { ptr, len }
        }

        #[cfg(test)]
        pub(super) fn from_slice(src: &[u8]) -> Self {
            let mut buf = Self::zeroed(src.len());
            buf.copy_from_slice(src);
            buf
        }

        #[cfg(test)]
        pub(super) fn filled(val: u8, len: usize) -> Self {
            let mut buf = Self::zeroed(len);
            buf.fill(val);
            buf
        }

        #[inline(always)]
        pub(super) fn len(&self) -> usize {
            self.len
        }

        #[inline(always)]
        pub(super) fn is_empty(&self) -> bool {
            self.len == 0
        }
    }

    impl Drop for AlignedBuf64 {
        fn drop(&mut self) {
            if self.len != 0 {
                let layout = std::alloc::Layout::from_size_align(self.len, Self::ALIGN)
                    .expect("AlignedBuf64 drop layout");
                // SAFETY: `self.ptr` was allocated via `alloc_zeroed(layout)` with
                // identical `self.len` and `Self::ALIGN`.
                unsafe { std::alloc::dealloc(self.ptr.as_ptr(), layout) };
            }
        }
    }

    impl std::ops::Deref for AlignedBuf64 {
        type Target = [u8];

        #[inline(always)]
        fn deref(&self) -> &[u8] {
            if self.len == 0 {
                return &[];
            }
            // SAFETY: `self.ptr` points to `self.len` initialized bytes for `&self`.
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }

    impl std::ops::DerefMut for AlignedBuf64 {
        #[inline(always)]
        fn deref_mut(&mut self) -> &mut [u8] {
            if self.len == 0 {
                return &mut [];
            }
            // SAFETY: `self.ptr` points to `self.len` uniquely owned initialized bytes.
            unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
        }
    }

    struct Slot {
        from: usize,
        to: usize,
        shadow: AlignedBuf64,
        /// Per-`4 KiB`-page forced-send bitset (`384 B` for `12.28 MiB` `LASTING`).
        /// Partial overlapping writes set only their touched pages instead of wiping
        /// the entire shadow buffer, preserving `B -> A` soundness while keeping the
        /// untouched ~99% of `LASTING` skipped (`full_seeds=1`).
        forced_pages: Vec<u64>,
        last_used: u64,
        hits: u64,
        consecutive_collapses: u32,
        skip_until: u64,
    }

    struct InFlight {
        from: usize,
        to: usize,
        full_inv: bool,
        inv_ranges: Vec<(usize, usize)>,
    }

    struct Cache {
        tick: u64,
        slots: [Option<Slot>; SLOTS],
        in_flight: Option<InFlight>,
        dirty_bits: Vec<u64>,
        logged_ranges: [(usize, usize); MAX_LOGGED_RANGES],
        logged_count: usize,
    }

    impl Cache {
        const fn new() -> Self {
            Self {
                tick: 0,
                slots: [const { None }; SLOTS],
                in_flight: None,
                dirty_bits: Vec::new(),
                logged_ranges: [(0, 0); MAX_LOGGED_RANGES],
                logged_count: 0,
            }
        }

        fn active_bounds(&self) -> (usize, usize, u64) {
            let mut min_a = usize::MAX;
            let mut max_b = 0usize;
            let mut count = 0u64;
            for s in self.slots.iter().flatten() {
                if !s.shadow.is_empty() {
                    min_a = min_a.min(s.from);
                    max_b = max_b.max(s.to);
                    count += 1;
                }
            }
            (min_a, max_b, count)
        }

        fn invalidate_overlap(&mut self, from: usize, to: usize) -> bool {
            let mut bounds_changed = false;
            if from >= to {
                return false;
            }
            for s in self.slots.iter_mut().flatten() {
                if !s.shadow.is_empty() && s.from < to && s.to > from {
                    let ov_a = from.max(s.from) - s.from;
                    let ov_b = to.min(s.to) - s.from;
                    let slen = s.shadow.len();
                    if ov_b.saturating_sub(ov_a) >= (slen / 4) * 3 {
                        s.shadow = AlignedBuf64::empty();
                        s.forced_pages.clear();
                        s.consecutive_collapses = 0;
                        bounds_changed = true;
                    } else {
                        mark_forced_range(&mut s.forced_pages, slen, ov_a, ov_b);
                    }
                }
            }
            if let Some(ref mut inf) = self.in_flight
                && inf.from < to
                && inf.to > from
            {
                let ia = from.max(inf.from);
                let ib = to.min(inf.to);
                let ilen = inf.to.saturating_sub(inf.from);
                if ib.saturating_sub(ia) >= (ilen / 4) * 3 || inf.inv_ranges.len() >= MAX_IN_FLIGHT_INV {
                    inf.full_inv = true;
                } else if let Some(last) = inf.inv_ranges.last_mut()
                    && ia <= last.1
                    && ib >= last.0
                {
                    last.0 = last.0.min(ia);
                    last.1 = last.1.max(ib);
                } else {
                    inf.inv_ranges.push((ia, ib));
                }
            }
            bounds_changed
        }

        fn invalidate_overlap_except(&mut self, from: usize, to: usize) -> bool {
            let mut changed = false;
            for s in self.slots.iter_mut().flatten() {
                if (s.from != from || s.to != to)
                    && !s.shadow.is_empty()
                    && s.from < to
                    && s.to > from
                {
                    s.shadow = AlignedBuf64::empty();
                    s.forced_pages.clear();
                    s.consecutive_collapses = 0;
                    changed = true;
                }
            }
            changed
        }

        fn note_range_once(&mut self, from: usize, to: usize, reason: &str) {
            if self.logged_ranges[..self.logged_count].iter().any(|&(a, b)| a == from && b == to) {
                return;
            }
            if self.logged_count < MAX_LOGGED_RANGES {
                self.logged_ranges[self.logged_count] = (from, to);
                self.logged_count += 1;
                tracing::info!(
                    idx = self.logged_count,
                    from = format_args!("{from:#x}"),
                    to = format_args!("{to:#x}"),
                    len_kb = (to.saturating_sub(from)) / 1024,
                    reason,
                    "heapfeed: LASTING diff saw >=4 MiB WriteBack range"
                );
            }
        }

        fn total_shadow_bytes(&self) -> usize {
            self.slots.iter().filter_map(|s| s.as_ref()).map(|s| s.shadow.len()).sum()
        }

        fn pick_evict_idx(&self) -> Option<usize> {
            // Prefer evicting the oldest probation slot (`hits <= 1`) that holds shadow bytes,
            // so a burst of unique 1-shot buffers never evicts a hot `LASTING` slot.
            let probation = self
                .slots
                .iter()
                .enumerate()
                .filter_map(|(i, s)| s.as_ref().filter(|s| !s.shadow.is_empty() && s.hits <= 1).map(|s| (i, s.last_used)))
                .min_by_key(|&(_, lu)| lu)
                .map(|(i, _)| i);
            if probation.is_some() {
                return probation;
            }
            self.slots
                .iter()
                .enumerate()
                .filter_map(|(i, s)| s.as_ref().filter(|s| !s.shadow.is_empty()).map(|s| (i, s.last_used)))
                .min_by_key(|&(_, lu)| lu)
                .map(|(i, _)| i)
        }

        fn pick_empty_or_evict_meta_idx(&self) -> usize {
            if let Some(i) = self.slots.iter().position(|s| s.is_none()) {
                return i;
            }
            if let Some(i) = self.pick_evict_idx() {
                return i;
            }
            self.slots
                .iter()
                .enumerate()
                .filter_map(|(i, s)| s.as_ref().map(|s| (i, s.last_used)))
                .min_by_key(|&(_, lu)| lu)
                .map_or(0, |(i, _)| i)
        }

        fn insert_seed(&mut self, from: usize, to: usize, seed: AlignedBuf64) -> u64 {
            let mut evicts = 0u64;
            let need = seed.len();
            let _ = self.invalidate_overlap_except(from, to);
            if let Some(slot) = self.slots.iter_mut().find_map(|s| s.as_mut().filter(|s| s.from == from && s.to == to)) {
                slot.shadow = seed;
                slot.forced_pages.clear();
                slot.last_used = self.tick;
                slot.hits = slot.hits.saturating_add(1);
                return 0;
            }
            while self.total_shadow_bytes().saturating_add(need) > MAX_SHADOW_BYTES {
                let Some(idx) = self.pick_evict_idx() else {
                    break;
                };
                self.slots[idx] = None;
                evicts += 1;
            }
            let idx = self.pick_empty_or_evict_meta_idx();
            if self.slots[idx].is_some() {
                evicts += 1;
            }
            self.slots[idx] = Some(Slot {
                from,
                to,
                shadow: seed,
                forced_pages: Vec::new(),
                last_used: self.tick,
                hits: 1,
                consecutive_collapses: 0,
                skip_until: 0,
            });
            evicts
        }
    }

    static LOCK: Mutex<()> = Mutex::new(());
    static STATE: Mutex<Cache> = Mutex::new(Cache::new());
    // Fast lock-free filter for `invalidate_overlap`: `ACTIVE_COUNT == 0` when
    // zero slots hold shadow bytes AND no `acquire_and_diff` is in flight.
    static ACTIVE_COUNT: AtomicU64 = AtomicU64::new(0);
    static IN_FLIGHT: AtomicU64 = AtomicU64::new(0);
    static ACTIVE_MIN: AtomicUsize = AtomicUsize::new(usize::MAX);
    static ACTIVE_MAX: AtomicUsize = AtomicUsize::new(0);

    fn publish_bounds(cache: &Cache) {
        let (min_a, max_b, slots) = cache.active_bounds();
        let in_flight = u64::from(cache.in_flight.is_some());
        if slots == 0 {
            ACTIVE_MIN.store(usize::MAX, Ordering::Release);
            ACTIVE_MAX.store(0, Ordering::Release);
        } else {
            ACTIVE_MIN.fetch_min(min_a, Ordering::Release);
            ACTIVE_MAX.fetch_max(max_b, Ordering::Release);
            ACTIVE_MIN.store(min_a, Ordering::Release);
            ACTIVE_MAX.store(max_b, Ordering::Release);
        }
        ACTIVE_COUNT.store(slots + in_flight, Ordering::Release);
        IN_FLIGHT.store(in_flight, Ordering::Release);
    }

    #[inline(always)]
    pub(super) fn invalidate_overlap(from: usize, to: usize) {
        if from >= to || ACTIVE_COUNT.load(Ordering::Acquire) == 0 {
            return;
        }
        let in_flight = IN_FLIGHT.load(Ordering::Acquire);
        if in_flight == 0 {
            let min_a = ACTIVE_MIN.load(Ordering::Acquire);
            let max_b = ACTIVE_MAX.load(Ordering::Acquire);
            if from >= max_b || to <= min_a {
                return;
            }
        }
        invalidate_overlap_cold(from, to);
    }

    #[cold]
    #[inline(never)]
    fn invalidate_overlap_cold(from: usize, to: usize) {
        let mut cache = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if cache.invalidate_overlap(from, to) {
            publish_bounds(&cache);
        }
    }

    fn abort_in_flight() {
        let mut cache = STATE.lock().unwrap_or_else(|e| e.into_inner());
        cache.in_flight = None;
        publish_bounds(&cache);
    }

    struct InFlightDropGuard(bool);

    impl Drop for InFlightDropGuard {
        fn drop(&mut self) {
            if self.0 {
                abort_in_flight();
            }
        }
    }

    // `[calls, full_seeds, empty_skips, diff_us_sum, skipped_bytes, sent_bytes,
    //   spans_sum, dirty_bytes_sum, evicts, collapses, bypassed, cold_new, read_us_sum, cmp_us_sum]`
    static STATS: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];

    pub(super) struct DiffPlan {
        pub(super) spans: Vec<(usize, usize)>,
        pub(super) full_seed: Option<AlignedBuf64>,
        pub(super) line_updates: Vec<(usize, [u8; LINE_BYTES])>,
        pub(super) tail_update: Option<(usize, Vec<u8>)>,
        pub(super) forced_snap: Vec<u64>,
        pub(super) total_bytes: usize,
        pub(super) sent_bytes: usize,
        pub(super) dirty_bytes: usize,
        pub(super) diff_us: u64,
        pub(super) read_us: u64,
        pub(super) cmp_us: u64,
        pub(super) from: usize,
        pub(super) to: usize,
        pub(super) collapsed: bool,
        pub(super) cold_new: bool,
        pub(super) in_flight: bool,
    }

    impl Drop for DiffPlan {
        fn drop(&mut self) {
            if self.in_flight {
                self.in_flight = false;
                abort_in_flight();
            }
        }
    }

    #[inline(always)]
    fn has_avx2() -> bool {
        static AVX2: OnceLock<bool> = OnceLock::new();
        *AVX2.get_or_init(|| {
            #[cfg(target_arch = "x86_64")]
            {
                std::is_x86_feature_detected!("avx2")
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                false
            }
        })
    }

    fn read_chunk_safe(src: usize, dst: &mut [u8]) -> bool {
        if crate::safecopy::copy_known(src as *const u8, dst.as_mut_ptr(), dst.len()) {
            return true;
        }
        crate::host::read_title(src as *const u8, dst)
    }

    #[inline(always)]
    fn push_merged_span(spans: &mut Vec<(usize, usize)>, a: usize, b: usize) {
        if let Some(last) = spans.last_mut()
            && a <= last.1.saturating_add(MERGE_GAP)
        {
            last.1 = last.1.max(b);
        } else {
            spans.push((a, b));
        }
    }

    /// Scans an entire chunk in one `#[target_feature(enable = "avx2")]` frame,
    /// processing 4 lines (256 B) per branch with software prefetching on `old_ptr`
    /// (`shadow`) and aligned loads on `cur_ptr` (`AlignedChunk`), emitting ZERO
    /// per-line calls and ZERO per-line `vzeroupper`s.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn diff_chunk_avx2(
        cur_ptr: *const u8,
        old_ptr: *const u8,
        full_lines: usize,
        from: usize,
        base_off: usize,
        collapse_at: usize,
        dirty_bytes: &mut usize,
        spans: &mut Vec<(usize, usize)>,
        line_updates: &mut Vec<(usize, [u8; LINE_BYTES])>,
    ) -> bool {
        use std::arch::x86_64::{
            _MM_HINT_T0, _mm_prefetch, _mm256_load_si256, _mm256_loadu_si256, _mm256_or_si256,
            _mm256_testz_si256, _mm256_xor_si256,
        };
        const PF_AHEAD: usize = 1024;
        let total_bytes = full_lines * LINE_BYTES;
        let mut l = 0usize;
        let mut push_dirty = |line_idx: usize| -> bool {
            let ls = line_idx * LINE_BYTES;
            *dirty_bytes += LINE_BYTES;
            if *dirty_bytes > collapse_at {
                return true;
            }
            let mut copy = [0u8; LINE_BYTES];
            // SAFETY: `cur_ptr.add(ls)` holds `LINE_BYTES` valid readable bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(cur_ptr.add(ls), copy.as_mut_ptr(), LINE_BYTES);
            }
            if line_updates.is_empty() {
                line_updates.reserve(64);
                spans.reserve(32);
            }
            line_updates.push((base_off + ls, copy));
            push_merged_span(spans, from + base_off + ls, from + base_off + ls + LINE_BYTES);
            false
        };
        while l + 4 <= full_lines {
            let ls = l * LINE_BYTES;
            if ls + PF_AHEAD + 192 < total_bytes {
                // SAFETY: bounds checked above against `total_bytes`.
                unsafe {
                    _mm_prefetch::<_MM_HINT_T0>(old_ptr.add(ls + PF_AHEAD).cast::<i8>());
                    _mm_prefetch::<_MM_HINT_T0>(old_ptr.add(ls + PF_AHEAD + 64).cast::<i8>());
                    _mm_prefetch::<_MM_HINT_T0>(old_ptr.add(ls + PF_AHEAD + 128).cast::<i8>());
                    _mm_prefetch::<_MM_HINT_T0>(old_ptr.add(ls + PF_AHEAD + 192).cast::<i8>());
                }
            }
            // SAFETY: `cur_ptr` is 64B-aligned (`AlignedChunk`); both buffers cover `ls..ls+256`.
            unsafe {
                let d0 = _mm256_or_si256(
                    _mm256_xor_si256(_mm256_load_si256(cur_ptr.add(ls).cast()), _mm256_loadu_si256(old_ptr.add(ls).cast())),
                    _mm256_xor_si256(_mm256_load_si256(cur_ptr.add(ls + 32).cast()), _mm256_loadu_si256(old_ptr.add(ls + 32).cast())),
                );
                let d1 = _mm256_or_si256(
                    _mm256_xor_si256(_mm256_load_si256(cur_ptr.add(ls + 64).cast()), _mm256_loadu_si256(old_ptr.add(ls + 64).cast())),
                    _mm256_xor_si256(_mm256_load_si256(cur_ptr.add(ls + 96).cast()), _mm256_loadu_si256(old_ptr.add(ls + 96).cast())),
                );
                let d2 = _mm256_or_si256(
                    _mm256_xor_si256(_mm256_load_si256(cur_ptr.add(ls + 128).cast()), _mm256_loadu_si256(old_ptr.add(ls + 128).cast())),
                    _mm256_xor_si256(_mm256_load_si256(cur_ptr.add(ls + 160).cast()), _mm256_loadu_si256(old_ptr.add(ls + 160).cast())),
                );
                let d3 = _mm256_or_si256(
                    _mm256_xor_si256(_mm256_load_si256(cur_ptr.add(ls + 192).cast()), _mm256_loadu_si256(old_ptr.add(ls + 192).cast())),
                    _mm256_xor_si256(_mm256_load_si256(cur_ptr.add(ls + 224).cast()), _mm256_loadu_si256(old_ptr.add(ls + 224).cast())),
                );
                let any = _mm256_or_si256(_mm256_or_si256(d0, d1), _mm256_or_si256(d2, d3));
                if _mm256_testz_si256(any, any) == 0 {
                    if _mm256_testz_si256(d0, d0) == 0 && push_dirty(l) {
                        return true;
                    }
                    if _mm256_testz_si256(d1, d1) == 0 && push_dirty(l + 1) {
                        return true;
                    }
                    if _mm256_testz_si256(d2, d2) == 0 && push_dirty(l + 2) {
                        return true;
                    }
                    if _mm256_testz_si256(d3, d3) == 0 && push_dirty(l + 3) {
                        return true;
                    }
                }
            }
            l += 4;
        }
        while l < full_lines {
            let ls = l * LINE_BYTES;
            // SAFETY: caller guarantees `cur_ptr` and `old_ptr` cover `full_lines * 64` bytes.
            unsafe {
                let d = _mm256_or_si256(
                    _mm256_xor_si256(_mm256_load_si256(cur_ptr.add(ls).cast()), _mm256_loadu_si256(old_ptr.add(ls).cast())),
                    _mm256_xor_si256(_mm256_load_si256(cur_ptr.add(ls + 32).cast()), _mm256_loadu_si256(old_ptr.add(ls + 32).cast())),
                );
                if _mm256_testz_si256(d, d) == 0 && push_dirty(l) {
                    return true;
                }
            }
            l += 1;
        }
        false
    }

    fn diff_chunk_scalar(
        dst: &[u8],
        sh: &[u8],
        full_lines: usize,
        from: usize,
        base_off: usize,
        collapse_at: usize,
        dirty_bytes: &mut usize,
        spans: &mut Vec<(usize, usize)>,
        line_updates: &mut Vec<(usize, [u8; LINE_BYTES])>,
    ) -> bool {
        for l in 0..full_lines {
            let ls = l * LINE_BYTES;
            let le = ls + LINE_BYTES;
            let cur = &dst[ls..le];
            let old = &sh[ls..le];
            if cur != old {
                *dirty_bytes += LINE_BYTES;
                if *dirty_bytes > collapse_at {
                    return true;
                }
                let mut copy = [0u8; LINE_BYTES];
                copy.copy_from_slice(cur);
                line_updates.push((base_off + ls, copy));
                push_merged_span(spans, from + base_off + ls, from + base_off + le);
            }
        }
        false
    }

    /// Pure diff core (unit-testable without D3D12/title memory): compares
    /// `src_len` bytes yielded in chunks against `shadow` without mutating
    /// `shadow` until [`commit_plan`] succeeds.
    pub(super) fn diff_against_shadow(
        from: usize,
        to: usize,
        shadow: &[u8],
        use_avx2: bool,
        read_chunk: impl FnMut(usize, &mut [u8]) -> bool,
    ) -> Option<DiffPlan> {
        diff_against_shadow_forced(from, to, shadow, &[], use_avx2, read_chunk)
    }

    pub(super) fn build_plan_from_dirty_bits(
        from: usize,
        to: usize,
        shadow: &[u8],
        forced_pages: &[u64],
        dirty_bits: &[u64],
        cmp_ns: u64,
        t0: std::time::Instant,
        mut read_chunk: impl FnMut(usize, &mut [u8]) -> bool,
    ) -> Option<DiffPlan> {
        let len = to.saturating_sub(from);
        if shadow.len() != len {
            return None;
        }
        let full_lines = len / LINE_BYTES;
        let bits_len = full_lines.div_ceil(64);
        if dirty_bits.len() < bits_len {
            return None;
        }
        let collapse_at = (len / 4) * 3;
        let mut tmp = AlignedChunk([0u8; CHUNK_BYTES]);
        let mut spans: Vec<(usize, usize)> = Vec::new();
        let mut line_updates: Vec<(usize, [u8; LINE_BYTES])> = Vec::new();
        let mut tail_update: Option<(usize, Vec<u8>)> = None;
        let mut dirty_bytes = 0usize;

        for w in 0..bits_len {
            let valid_lines = (full_lines - w * 64).min(64);
            let valid_mask = if valid_lines == 64 {
                u64::MAX
            } else {
                (1u64 << valid_lines) - 1
            };
            // 64 lines * 64 B = 4,096 B == 1 page, so word `w` maps 1:1 to `forced_pages` bit `w`.
            let mut mask = if is_page_forced(forced_pages, w) {
                valid_mask
            } else {
                dirty_bits[w] & valid_mask
            };
            while mask != 0 {
                let start_bit = mask.trailing_zeros() as usize;
                let shifted = mask >> start_bit;
                let run_len = ((!shifted).trailing_zeros() as usize).min(64 - start_bit);
                let run_mask = if run_len == 64 {
                    u64::MAX
                } else {
                    ((1u64 << run_len) - 1) << start_bit
                };
                mask &= !run_mask;
                let run_bytes = run_len * LINE_BYTES;
                dirty_bytes += run_bytes;
                if dirty_bytes > collapse_at {
                    let diff_us = t0.elapsed().as_micros() as u64;
                    let cmp_us = cmp_ns / 1000;
                    let read_us = diff_us.saturating_sub(cmp_us);
                    return Some(DiffPlan {
                        spans: vec![(from, to)],
                        full_seed: None,
                        line_updates: Vec::new(),
                        tail_update: None,
                        forced_snap: Vec::new(),
                        total_bytes: len,
                        sent_bytes: len,
                        dirty_bytes,
                        diff_us,
                        read_us,
                        cmp_us,
                        from,
                        to,
                        collapsed: true,
                        cold_new: false,
                        in_flight: false,
                    });
                }
                let run_off = (w * 64 + start_bit) * LINE_BYTES;
                let dst = &mut tmp.0[..run_bytes];
                if !read_chunk(from + run_off, dst) {
                    return None;
                }
                push_merged_span(&mut spans, from + run_off, from + run_off + run_bytes);
                if line_updates.is_empty() {
                    line_updates.reserve(64);
                    spans.reserve(32);
                }
                for l in 0..run_len {
                    let ls = l * LINE_BYTES;
                    let mut copy = [0u8; LINE_BYTES];
                    copy.copy_from_slice(&dst[ls..ls + LINE_BYTES]);
                    line_updates.push((run_off + ls, copy));
                }
            }
        }

        let rem_start = full_lines * LINE_BYTES;
        if rem_start < len {
            let tail_len = len - rem_start;
            let mut tail = [0u8; LINE_BYTES];
            if !read_chunk(from + rem_start, &mut tail[..tail_len]) {
                return None;
            }
            let forced_tail = is_page_forced(forced_pages, rem_start / PAGE_BYTES);
            if forced_tail || &tail[..tail_len] != &shadow[rem_start..len] {
                dirty_bytes += tail_len;
                if dirty_bytes > collapse_at {
                    let diff_us = t0.elapsed().as_micros() as u64;
                    let cmp_us = cmp_ns / 1000;
                    let read_us = diff_us.saturating_sub(cmp_us);
                    return Some(DiffPlan {
                        spans: vec![(from, to)],
                        full_seed: None,
                        line_updates: Vec::new(),
                        tail_update: None,
                        forced_snap: Vec::new(),
                        total_bytes: len,
                        sent_bytes: len,
                        dirty_bytes,
                        diff_us,
                        read_us,
                        cmp_us,
                        from,
                        to,
                        collapsed: true,
                        cold_new: false,
                        in_flight: false,
                    });
                }
                tail_update = Some((rem_start, tail[..tail_len].to_vec()));
                push_merged_span(&mut spans, from + rem_start, from + len);
            }
        }

        let sent_bytes: usize = spans.iter().map(|&(a, b)| b - a).sum();
        let diff_us = t0.elapsed().as_micros() as u64;
        let cmp_us = cmp_ns / 1000;
        let read_us = diff_us.saturating_sub(cmp_us);
        Some(DiffPlan {
            spans,
            full_seed: None,
            line_updates,
            tail_update,
            forced_snap: forced_pages.to_vec(),
            total_bytes: len,
            sent_bytes,
            dirty_bytes,
            diff_us,
            read_us,
            cmp_us,
            from,
            to,
            collapsed: false,
            cold_new: false,
            in_flight: false,
        })
    }

    pub(super) fn diff_direct_avx2_with_scratch(
        from: usize,
        to: usize,
        shadow: &[u8],
        forced_pages: &[u64],
        dirty_bits: &mut Vec<u64>,
        read_chunk: impl FnMut(usize, &mut [u8]) -> bool,
    ) -> Option<DiffPlan> {
        let len = to.saturating_sub(from);
        if shadow.len() != len {
            return None;
        }
        let full_lines = len / LINE_BYTES;
        let need_words = full_lines.div_ceil(64);
        if dirty_bits.len() != need_words {
            dirty_bits.resize(need_words, 0);
        } else {
            dirty_bits.fill(0);
        }
        let t0 = std::time::Instant::now();
        let scan = crate::safecopy::diff_scan_avx2(
            from as *const u8,
            shadow.as_ptr(),
            full_lines,
            dirty_bits,
        );
        let cmp_ns = t0.elapsed().as_nanos() as u64;
        if scan != crate::safecopy::InPlace::Done {
            return diff_against_shadow_forced(
                from,
                to,
                shadow,
                forced_pages,
                has_avx2(),
                read_chunk,
            );
        }
        build_plan_from_dirty_bits(
            from,
            to,
            shadow,
            forced_pages,
            dirty_bits,
            cmp_ns,
            t0,
            read_chunk,
        )
    }

    #[cfg(test)]
    pub(super) fn diff_direct_avx2(
        from: usize,
        to: usize,
        shadow: &[u8],
        forced_pages: &[u64],
        read_chunk: impl FnMut(usize, &mut [u8]) -> bool,
    ) -> Option<DiffPlan> {
        let mut dirty_bits = Vec::new();
        diff_direct_avx2_with_scratch(from, to, shadow, forced_pages, &mut dirty_bits, read_chunk)
    }

    pub(super) fn diff_against_shadow_forced(
        from: usize,
        to: usize,
        shadow: &[u8],
        forced_pages: &[u64],
        use_avx2: bool,
        mut read_chunk: impl FnMut(usize, &mut [u8]) -> bool,
    ) -> Option<DiffPlan> {
        let len = to.saturating_sub(from);
        if shadow.len() != len {
            return None;
        }
        let t0 = std::time::Instant::now();
        let mut read_ns = 0u64;
        let mut buf = AlignedChunk([0u8; CHUNK_BYTES]);
        let mut spans: Vec<(usize, usize)> = Vec::new();
        let mut line_updates: Vec<(usize, [u8; LINE_BYTES])> = Vec::new();
        let mut tail_update: Option<(usize, Vec<u8>)> = None;
        let mut dirty_bytes = 0usize;
        let collapse_at = (len / 4) * 3;
        let mut off = 0usize;
        while off < len {
            let chunk_len = (len - off).min(CHUNK_BYTES);
            let dst = &mut buf.0[..chunk_len];
            let sh = &shadow[off..off + chunk_len];
            // Overlap `shadow` DRAM warmup with `copy_known` reading `src`.
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                let mut pf = 0usize;
                let pf_end = chunk_len.min(1024);
                while pf < pf_end {
                    // SAFETY: `pf < chunk_len`, strictly inside `sh`.
                    unsafe { _mm_prefetch::<_MM_HINT_T0>(sh.as_ptr().add(pf).cast::<i8>()) };
                    pf += LINE_BYTES;
                }
            }
            let tr = std::time::Instant::now();
            if !read_chunk(from + off, dst) {
                return None;
            }
            read_ns = read_ns.saturating_add(tr.elapsed().as_nanos() as u64);
            let chunk_has_forced = any_forced_in_range(forced_pages, off, chunk_len);
            if chunk_has_forced {
                let mut pg_off = 0usize;
                while pg_off < chunk_len {
                    let pg_abs = off + pg_off;
                    let pg_idx = pg_abs / PAGE_BYTES;
                    let pg_step = (PAGE_BYTES - (pg_abs % PAGE_BYTES)).min(chunk_len - pg_off);
                    let pg_dst = &dst[pg_off..pg_off + pg_step];
                    let pg_sh = &sh[pg_off..pg_off + pg_step];
                    if is_page_forced(forced_pages, pg_idx) {
                        dirty_bytes += pg_step;
                        if dirty_bytes > collapse_at {
                            let diff_us = t0.elapsed().as_micros() as u64;
                            let read_us = read_ns / 1000;
                            return Some(DiffPlan {
                                spans: vec![(from, to)],
                                full_seed: None,
                                line_updates: Vec::new(),
                                tail_update: None,
                                forced_snap: Vec::new(),
                                total_bytes: len,
                                sent_bytes: len,
                                dirty_bytes,
                                diff_us,
                                read_us,
                                cmp_us: diff_us.saturating_sub(read_us),
                                from,
                                to,
                                collapsed: true,
                                cold_new: false,
                                in_flight: false,
                            });
                        }
                        push_merged_span(&mut spans, from + pg_abs, from + pg_abs + pg_step);
                        let fl = pg_step / LINE_BYTES;
                        for l in 0..fl {
                            let ls = l * LINE_BYTES;
                            let mut copy = [0u8; LINE_BYTES];
                            copy.copy_from_slice(&pg_dst[ls..ls + LINE_BYTES]);
                            line_updates.push((pg_abs + ls, copy));
                        }
                        let rem = fl * LINE_BYTES;
                        if rem < pg_step {
                            tail_update = Some((pg_abs + rem, pg_dst[rem..pg_step].to_vec()));
                        }
                    } else {
                        let fl = pg_step / LINE_BYTES;
                        let collapsed = {
                            #[cfg(target_arch = "x86_64")]
                            if use_avx2 {
                                // SAFETY: caller verified AVX2 support; slices cover `fl * 64` bytes.
                                unsafe {
                                    diff_chunk_avx2(
                                        pg_dst.as_ptr(),
                                        pg_sh.as_ptr(),
                                        fl,
                                        from,
                                        pg_abs,
                                        collapse_at,
                                        &mut dirty_bytes,
                                        &mut spans,
                                        &mut line_updates,
                                    )
                                }
                            } else {
                                diff_chunk_scalar(
                                    pg_dst,
                                    pg_sh,
                                    fl,
                                    from,
                                    pg_abs,
                                    collapse_at,
                                    &mut dirty_bytes,
                                    &mut spans,
                                    &mut line_updates,
                                )
                            }
                            #[cfg(not(target_arch = "x86_64"))]
                            {
                                let _ = use_avx2;
                                diff_chunk_scalar(
                                    pg_dst,
                                    pg_sh,
                                    fl,
                                    from,
                                    pg_abs,
                                    collapse_at,
                                    &mut dirty_bytes,
                                    &mut spans,
                                    &mut line_updates,
                                )
                            }
                        };
                        if collapsed {
                            let diff_us = t0.elapsed().as_micros() as u64;
                            let read_us = read_ns / 1000;
                            return Some(DiffPlan {
                                spans: vec![(from, to)],
                                full_seed: None,
                                line_updates: Vec::new(),
                                tail_update: None,
                                forced_snap: Vec::new(),
                                total_bytes: len,
                                sent_bytes: len,
                                dirty_bytes,
                                diff_us,
                                read_us,
                                cmp_us: diff_us.saturating_sub(read_us),
                                from,
                                to,
                                collapsed: true,
                                cold_new: false,
                                in_flight: false,
                            });
                        }
                        let rem = fl * LINE_BYTES;
                        if rem < pg_step && &pg_dst[rem..pg_step] != &pg_sh[rem..pg_step] {
                            dirty_bytes += pg_step - rem;
                            if dirty_bytes > collapse_at {
                                let diff_us = t0.elapsed().as_micros() as u64;
                                let read_us = read_ns / 1000;
                                return Some(DiffPlan {
                                    spans: vec![(from, to)],
                                    full_seed: None,
                                    line_updates: Vec::new(),
                                    tail_update: None,
                                    forced_snap: Vec::new(),
                                    total_bytes: len,
                                    sent_bytes: len,
                                    dirty_bytes,
                                    diff_us,
                                    read_us,
                                    cmp_us: diff_us.saturating_sub(read_us),
                                    from,
                                    to,
                                    collapsed: true,
                                    cold_new: false,
                                    in_flight: false,
                                });
                            }
                            tail_update = Some((pg_abs + rem, pg_dst[rem..pg_step].to_vec()));
                            push_merged_span(&mut spans, from + pg_abs + rem, from + pg_abs + pg_step);
                        }
                    }
                    pg_off += pg_step;
                }
                off += chunk_len;
                continue;
            }
            let full_lines = chunk_len / LINE_BYTES;
            let collapsed = {
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    // SAFETY: caller verified AVX2 support; `dst` and `sh` both cover `full_lines * 64` bytes.
                    unsafe {
                        diff_chunk_avx2(
                            dst.as_ptr(),
                            sh.as_ptr(),
                            full_lines,
                            from,
                            off,
                            collapse_at,
                            &mut dirty_bytes,
                            &mut spans,
                            &mut line_updates,
                        )
                    }
                } else {
                    diff_chunk_scalar(
                        dst,
                        sh,
                        full_lines,
                        from,
                        off,
                        collapse_at,
                        &mut dirty_bytes,
                        &mut spans,
                        &mut line_updates,
                    )
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let _ = use_avx2;
                    diff_chunk_scalar(
                        dst,
                        sh,
                        full_lines,
                        from,
                        off,
                        collapse_at,
                        &mut dirty_bytes,
                        &mut spans,
                        &mut line_updates,
                    )
                }
            };
            if collapsed {
                let diff_us = t0.elapsed().as_micros() as u64;
                let read_us = read_ns / 1000;
                return Some(DiffPlan {
                    spans: vec![(from, to)],
                    full_seed: None,
                    line_updates: Vec::new(),
                    tail_update: None,
                    forced_snap: Vec::new(),
                    total_bytes: len,
                    sent_bytes: len,
                    dirty_bytes,
                    diff_us,
                    read_us,
                    cmp_us: diff_us.saturating_sub(read_us),
                    from,
                    to,
                    collapsed: true,
                    cold_new: false,
                    in_flight: false,
                });
            }
            let rem_start = full_lines * LINE_BYTES;
            if rem_start < chunk_len {
                let cur = &dst[rem_start..chunk_len];
                let old = &sh[rem_start..chunk_len];
                if cur != old {
                    dirty_bytes += cur.len();
                    if dirty_bytes > collapse_at {
                        let diff_us = t0.elapsed().as_micros() as u64;
                        let read_us = read_ns / 1000;
                        return Some(DiffPlan {
                            spans: vec![(from, to)],
                            full_seed: None,
                            line_updates: Vec::new(),
                            tail_update: None,
                            forced_snap: Vec::new(),
                            total_bytes: len,
                            sent_bytes: len,
                            dirty_bytes,
                            diff_us,
                            read_us,
                            cmp_us: diff_us.saturating_sub(read_us),
                            from,
                            to,
                            collapsed: true,
                            cold_new: false,
                            in_flight: false,
                        });
                    }
                    tail_update = Some((off + rem_start, cur.to_vec()));
                    push_merged_span(&mut spans, from + off + rem_start, from + off + chunk_len);
                }
            }
            off += chunk_len;
        }
        let sent_bytes: usize = spans.iter().map(|&(a, b)| b - a).sum();
        let diff_us = t0.elapsed().as_micros() as u64;
        let read_us = read_ns / 1000;
        Some(DiffPlan {
            spans,
            full_seed: None,
            line_updates,
            tail_update,
            forced_snap: forced_pages.to_vec(),
            total_bytes: len,
            sent_bytes,
            dirty_bytes,
            diff_us,
            read_us,
            cmp_us: diff_us.saturating_sub(read_us),
            from,
            to,
            collapsed: false,
            cold_new: false,
            in_flight: false,
        })
    }

    pub(super) fn apply_plan_to_shadow(shadow: &mut AlignedBuf64, plan: &mut DiffPlan) {
        if let Some(seed) = plan.full_seed.take() {
            *shadow = seed;
            return;
        }
        if shadow.len() != plan.to.saturating_sub(plan.from) {
            return;
        }
        for (off, bytes) in plan.line_updates.drain(..) {
            if let Some(dst) = shadow.get_mut(off..off + LINE_BYTES) {
                dst.copy_from_slice(&bytes);
            }
        }
        if let Some((off, bytes)) = plan.tail_update.take()
            && let Some(dst) = shadow.get_mut(off..off + bytes.len())
        {
            dst.copy_from_slice(&bytes);
        }
    }

    pub(super) fn acquire_and_diff(
        from: usize,
        to: usize,
    ) -> Option<(std::sync::MutexGuard<'static, ()>, DiffPlan)> {
        let len = to.saturating_sub(from);
        if len < MIN_BYTES {
            return None;
        }
        let guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        enum Lookup {
            Bypass,
            Diff(Option<DiffPlan>),
            Cold,
        }
        let mut flight_guard = InFlightDropGuard(false);
        let lookup = {
            let mut cache = STATE.lock().unwrap_or_else(|e| e.into_inner());
            cache.tick = cache.tick.wrapping_add(1);
            let tick = cache.tick;
            if let Some(slot_idx) = cache
                .slots
                .iter()
                .position(|s| s.as_ref().is_some_and(|s| s.from == from && s.to == to))
            {
                let (bypass, shadow_empty) = {
                    let slot = cache.slots[slot_idx].as_mut().unwrap();
                    slot.last_used = tick;
                    slot.hits = slot.hits.saturating_add(1);
                    (tick < slot.skip_until, slot.shadow.is_empty())
                };
                if bypass {
                    Lookup::Bypass
                } else {
                    cache.in_flight = Some(InFlight {
                        from,
                        to,
                        full_inv: false,
                        inv_ranges: Vec::new(),
                    });
                    publish_bounds(&cache);
                    flight_guard.0 = true;
                    if shadow_empty {
                        cache.note_range_once(from, to, "reprobe");
                        Lookup::Cold
                    } else if has_avx2() {
                        let mut dirty_bits = std::mem::take(&mut cache.dirty_bits);
                        let plan = {
                            let slot = cache.slots[slot_idx].as_ref().unwrap();
                            diff_direct_avx2_with_scratch(
                                from,
                                to,
                                &slot.shadow,
                                &slot.forced_pages,
                                &mut dirty_bits,
                                read_chunk_safe,
                            )
                        };
                        cache.dirty_bits = dirty_bits;
                        Lookup::Diff(plan)
                    } else {
                        let slot = cache.slots[slot_idx].as_ref().unwrap();
                        Lookup::Diff(diff_against_shadow_forced(
                            from,
                            to,
                            &slot.shadow,
                            &slot.forced_pages,
                            false,
                            read_chunk_safe,
                        ))
                    }
                }
            } else {
                cache.in_flight = Some(InFlight {
                    from,
                    to,
                    full_inv: false,
                    inv_ranges: Vec::new(),
                });
                publish_bounds(&cache);
                flight_guard.0 = true;
                cache.note_range_once(from, to, "cold_new");
                Lookup::Cold
            }
        };
        match lookup {
            Lookup::Bypass => {
                STATS[10].fetch_add(1, Ordering::Relaxed);
                return None;
            }
            Lookup::Diff(Some(mut plan)) => {
                // If `dirty_bytes` exceeded 75%, rebuild a full seed snapshot after commit.
                if plan.collapsed {
                    let mut seed = AlignedBuf64::zeroed(len);
                    let mut ok = true;
                    let mut off = 0usize;
                    while off < len {
                        let step = (len - off).min(CHUNK_BYTES);
                        if !read_chunk_safe(from + off, &mut seed[off..off + step]) {
                            ok = false;
                            break;
                        }
                        off += step;
                    }
                    if ok {
                        plan.full_seed = Some(seed);
                    }
                }
                flight_guard.0 = false;
                plan.in_flight = true;
                return Some((guard, plan));
            }
            Lookup::Diff(None) | Lookup::Cold => {}
        }
        // Cold seed (or range resized/relocated): snapshot once, commit only after queue succeeds.
        let t0 = std::time::Instant::now();
        let mut seed = AlignedBuf64::zeroed(len);
        let mut off = 0usize;
        while off < len {
            let step = (len - off).min(CHUNK_BYTES);
            if !read_chunk_safe(from + off, &mut seed[off..off + step]) {
                return None;
            }
            off += step;
        }
        let seed_us = t0.elapsed().as_micros() as u64;
        flight_guard.0 = false;
        let plan = DiffPlan {
            spans: vec![(from, to)],
            full_seed: Some(seed),
            line_updates: Vec::new(),
            tail_update: None,
            forced_snap: Vec::new(),
            total_bytes: len,
            sent_bytes: len,
            dirty_bytes: len,
            diff_us: seed_us,
            read_us: seed_us,
            cmp_us: 0,
            from,
            to,
            collapsed: false,
            cold_new: matches!(lookup, Lookup::Cold),
            in_flight: true,
        };
        Some((guard, plan))
    }

    pub(super) fn commit_plan(mut plan: DiffPlan) {
        let was_in_flight = plan.in_flight;
        plan.in_flight = false;
        let is_full = plan.full_seed.is_some();
        let is_empty = plan.spans.is_empty();
        let is_collapsed = plan.collapsed;
        let is_cold_new = plan.cold_new;
        let mut evicts = 0u64;
        {
            let mut cache = STATE.lock().unwrap_or_else(|e| e.into_inner());
            let inf = if was_in_flight { cache.in_flight.take() } else { None };
            let full_inv = inf.as_ref().is_some_and(|i| i.full_inv);
            if full_inv {
                let _ = cache.invalidate_overlap(plan.from, plan.to);
            } else if is_full || !is_empty || is_collapsed {
                let tick = cache.tick;
                let _ = cache.invalidate_overlap_except(plan.from, plan.to);
                if let Some(slot) = cache
                    .slots
                    .iter_mut()
                    .find_map(|s| s.as_mut().filter(|s| s.from == plan.from && s.to == plan.to))
                {
                    slot.last_used = tick;
                    if is_collapsed {
                        slot.consecutive_collapses = slot.consecutive_collapses.saturating_add(1);
                        if slot.consecutive_collapses >= COLLAPSE_THRESHOLD {
                            // Drop shadow bytes and bypass diffing briefly for genuinely dynamic buffers.
                            slot.shadow = AlignedBuf64::empty();
                            slot.forced_pages.clear();
                            slot.skip_until = tick.wrapping_add(BYPASS_CALLS);
                            slot.consecutive_collapses = 0;
                        } else {
                            apply_plan_to_shadow(&mut slot.shadow, &mut plan);
                            if is_full {
                                slot.forced_pages.clear();
                            } else if !plan.forced_snap.is_empty() {
                                clear_forced_bits(&mut slot.forced_pages, &plan.forced_snap);
                            }
                        }
                    } else {
                        slot.consecutive_collapses = 0;
                        apply_plan_to_shadow(&mut slot.shadow, &mut plan);
                        if is_full {
                            slot.forced_pages.clear();
                        } else if !plan.forced_snap.is_empty() {
                            clear_forced_bits(&mut slot.forced_pages, &plan.forced_snap);
                        }
                    }
                    if let Some(ref i) = inf {
                        let slen = slot.shadow.len();
                        for &(ia, ib) in &i.inv_ranges {
                            mark_forced_range(&mut slot.forced_pages, slen, ia.max(slot.from) - slot.from, ib.min(slot.to) - slot.from);
                        }
                    }
                } else if let Some(seed) = plan.full_seed.take() {
                    evicts = cache.insert_seed(plan.from, plan.to, seed);
                    if let Some(ref i) = inf
                        && !i.inv_ranges.is_empty()
                        && let Some(slot) = cache
                            .slots
                            .iter_mut()
                            .find_map(|s| s.as_mut().filter(|s| s.from == plan.from && s.to == plan.to))
                    {
                        let slen = slot.shadow.len();
                        for &(ia, ib) in &i.inv_ranges {
                            mark_forced_range(&mut slot.forced_pages, slen, ia.max(slot.from) - slot.from, ib.min(slot.to) - slot.from);
                        }
                    }
                }
            } else {
                // Clean diff resets collapse streak and clears any snapshotted forced bits.
                if let Some(slot) = cache
                    .slots
                    .iter_mut()
                    .find_map(|s| s.as_mut().filter(|s| s.from == plan.from && s.to == plan.to))
                {
                    slot.consecutive_collapses = 0;
                    if !plan.forced_snap.is_empty() {
                        clear_forced_bits(&mut slot.forced_pages, &plan.forced_snap);
                    }
                    if let Some(ref i) = inf {
                        let slen = slot.shadow.len();
                        for &(ia, ib) in &i.inv_ranges {
                            mark_forced_range(&mut slot.forced_pages, slen, ia.max(slot.from) - slot.from, ib.min(slot.to) - slot.from);
                        }
                    }
                }
            }
            publish_bounds(&cache);
        }
        let calls = STATS[0].fetch_add(1, Ordering::Relaxed) + 1;
        if is_full {
            STATS[1].fetch_add(1, Ordering::Relaxed);
        }
        if is_empty {
            STATS[2].fetch_add(1, Ordering::Relaxed);
        }
        STATS[3].fetch_add(plan.diff_us, Ordering::Relaxed);
        STATS[4].fetch_add(plan.total_bytes.saturating_sub(plan.sent_bytes) as u64, Ordering::Relaxed);
        STATS[5].fetch_add(plan.sent_bytes as u64, Ordering::Relaxed);
        STATS[6].fetch_add(plan.spans.len() as u64, Ordering::Relaxed);
        STATS[7].fetch_add(plan.dirty_bytes as u64, Ordering::Relaxed);
        if evicts != 0 {
            STATS[8].fetch_add(evicts, Ordering::Relaxed);
        }
        if is_collapsed {
            STATS[9].fetch_add(1, Ordering::Relaxed);
        }
        if is_cold_new {
            STATS[11].fetch_add(1, Ordering::Relaxed);
        }
        STATS[12].fetch_add(plan.read_us, Ordering::Relaxed);
        STATS[13].fetch_add(plan.cmp_us, Ordering::Relaxed);
        if calls % 600 == 0 {
            tracing::info!(
                calls,
                full_seeds = STATS[1].load(Ordering::Relaxed),
                empty_skips = STATS[2].load(Ordering::Relaxed),
                evicts = STATS[8].load(Ordering::Relaxed),
                collapses = STATS[9].load(Ordering::Relaxed),
                bypassed = STATS[10].load(Ordering::Relaxed),
                cold_new = STATS[11].load(Ordering::Relaxed),
                diff_ms_avg = format_args!("{:.2}", STATS[3].load(Ordering::Relaxed) as f64 / (calls as f64 * 1000.0)),
                read_ms_avg = format_args!("{:.2}", STATS[12].load(Ordering::Relaxed) as f64 / (calls as f64 * 1000.0)),
                cmp_ms_avg = format_args!("{:.2}", STATS[13].load(Ordering::Relaxed) as f64 / (calls as f64 * 1000.0)),
                skipped_mb = format_args!("{:.1}", STATS[4].load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0)),
                sent_mb = format_args!("{:.1}", STATS[5].load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0)),
                spans_avg = format_args!("{:.1}", STATS[6].load(Ordering::Relaxed) as f64 / calls as f64),
                dirty_kb_avg = format_args!("{:.1}", STATS[7].load(Ordering::Relaxed) as f64 / (calls as f64 * 1024.0)),
                avx2 = has_avx2(),
                "heapfeed: LASTING WriteBack AVX2 diff stats"
            );
        }
    }

    #[cfg(test)]
    pub(super) fn cache_eviction_and_hot_protection_check() {
        let mut cache = Cache::new();
        // Hot slot (hits=50) at index 0.
        let hot_from = 0x1000_0000usize;
        let hot_len = 8 << 20;
        cache.tick = 1;
        assert_eq!(cache.insert_seed(hot_from, hot_from + hot_len, AlignedBuf64::filled(1u8, hot_len)), 0);
        if let Some(s) = cache.slots[0].as_mut() {
            s.hits = 50;
            s.last_used = 1;
        }
        // Flood 24 unique 1-shot 8 MiB ranges (192 MiB > 128 MiB cap, 24 > 16 slots).
        for k in 1..=24usize {
            cache.tick += 1;
            let a = hot_from + k * (16 << 20);
            let _ = cache.insert_seed(a, a + hot_len, AlignedBuf64::filled(k as u8, hot_len));
        }
        assert!(cache.total_shadow_bytes() <= MAX_SHADOW_BYTES);
        assert!(
            cache.slots.iter().any(|s| s.as_ref().is_some_and(|s| s.from == hot_from)),
            "hot slot must survive a 1-shot burst"
        );
    }

    #[cfg(test)]
    pub(super) fn partial_write_invalidates_and_never_drops_b_to_a_check() {
        let mut cache = Cache::new();
        let base = 0x3000_0000usize;
        let len = 32 << 10;
        let end = base + len;

        // 1. Seed slot with bytes A.
        cache.tick = 1;
        assert_eq!(cache.insert_seed(base, end, AlignedBuf64::filled(0xAAu8, len)), 0);
        assert_eq!(cache.active_bounds(), (base, end, 1));

        // 2. Non-overlapping write MUST leave slot and forced_pages intact.
        assert!(!cache.invalidate_overlap(end, end + 4096));
        assert!(!cache.invalidate_overlap(base - 4096, base));
        assert_eq!(cache.active_bounds(), (base, end, 1));
        assert!(cache.slots[0].as_ref().unwrap().forced_pages.is_empty());

        // 3. Partial overlapping write (e.g. <8 MiB WriteBack or direct write with B)
        //    MUST preserve the cached shadow while marking ONLY touched 4 KiB page(s)
        //    so returning to A STILL uploads page 1 without nuking the untouched 28 KiB.
        assert!(!cache.invalidate_overlap(base + 4096, base + 8192));
        assert_eq!(cache.active_bounds(), (base, end, 1));
        {
            let slot = cache.slots[0].as_ref().unwrap();
            assert_eq!(slot.shadow.len(), len);
            assert!(!is_page_forced(&slot.forced_pages, 0));
            assert!(is_page_forced(&slot.forced_pages, 1));
            assert!(!is_page_forced(&slot.forced_pages, 2));
        }

        // 4. Subsequent full WriteBack with IDENTICAL bytes A MUST still emit ONLY page 1.
        let src_a = vec![0xAAu8; len];
        let mut plan = {
            let slot = cache.slots[0].as_ref().unwrap();
            diff_against_shadow_forced(base, end, &slot.shadow, &slot.forced_pages, true, |at, dst| {
                let o = at - base;
                dst.copy_from_slice(&src_a[o..o + dst.len()]);
                true
            })
            .expect("diff plan")
        };
        assert_eq!(plan.spans, vec![(base + 4096, base + 8192)]);
        assert_eq!(plan.sent_bytes, 4096);
        assert!(plan.full_seed.is_none());
        // Simulate commit clearing snapshotted forced bits -> next identical diff skips all 32 KiB.
        {
            let slot = cache.slots[0].as_mut().unwrap();
            apply_plan_to_shadow(&mut slot.shadow, &mut plan);
            clear_forced_bits(&mut slot.forced_pages, &plan.forced_snap);
        }
        let clean = {
            let slot = cache.slots[0].as_ref().unwrap();
            diff_against_shadow_forced(base, end, &slot.shadow, &slot.forced_pages, true, |at, dst| {
                let o = at - base;
                dst.copy_from_slice(&src_a[o..o + dst.len()]);
                true
            })
            .expect("clean diff plan")
        };
        assert!(clean.spans.is_empty());

        // 5. >=75% overlapping write still clears shadow bytes completely.
        assert!(cache.invalidate_overlap(base, base + (len / 4) * 3));
        assert_eq!(cache.active_bounds(), (usize::MAX, 0, 0));
        assert!(cache.slots[0].as_ref().unwrap().shadow.is_empty());
        assert!(cache.slots[0].as_ref().unwrap().forced_pages.is_empty());

        // 6. Overlapping resized seed invalidates the narrower slot so it cannot go stale.
        cache.tick = 2;
        assert_eq!(cache.insert_seed(base, end, AlignedBuf64::filled(0xAAu8, len)), 0);
        assert_eq!(cache.active_bounds(), (base, end, 1));
        cache.tick = 3;
        let _ = cache.insert_seed(base, end + 4096, AlignedBuf64::filled(0xBBu8, len + 4096));
        let narrow_shadow_empty = cache
            .slots
            .iter()
            .flatten()
            .find(|s| s.from == base && s.to == end)
            .is_none_or(|s| s.shadow.is_empty());
        assert!(narrow_shadow_empty, "resized overlapping seed must clear narrower slot");

        // 7. Verify bypass `skip_until` metadata survives >=75% invalidation.
        cache.slots[0] = Some(Slot {
            from: base,
            to: end,
            shadow: AlignedBuf64::filled(0xCCu8, 64),
            forced_pages: Vec::new(),
            last_used: 10,
            hits: 5,
            consecutive_collapses: 2,
            skip_until: 42,
        });
        assert!(cache.invalidate_overlap(base, base + 64));
        let s = cache.slots[0].as_ref().unwrap();
        assert!(s.shadow.is_empty());
        assert_eq!(s.skip_until, 42);
        assert_eq!(s.consecutive_collapses, 0);

        // 8. Mid-diff in-flight partial write records exact range without full_inv.
        cache.in_flight = Some(InFlight {
            from: base,
            to: end,
            full_inv: false,
            inv_ranges: Vec::new(),
        });
        assert!(!cache.invalidate_overlap(end, end + 128));
        assert!(cache.in_flight.as_ref().unwrap().inv_ranges.is_empty());
        assert!(!cache.invalidate_overlap(base + 128, base + 256));
        let inf = cache.in_flight.as_ref().unwrap();
        assert!(!inf.full_inv);
        assert_eq!(inf.inv_ranges, vec![(base + 128, base + 256)]);
    }

    #[cfg(test)]
    pub(super) fn aligned_buf64_check() {
        let mut empty = AlignedBuf64::empty();
        assert_eq!(empty.len(), 0);
        assert!(empty.is_empty());
        assert!((&*empty).is_empty());
        assert!((&mut *empty).is_empty());
        drop(empty);

        let z0 = AlignedBuf64::zeroed(0);
        assert!(z0.is_empty());
        drop(z0);

        for &len in &[1usize, 63, 64, 65, 4096, 32 * 1024 + 19] {
            let mut b = AlignedBuf64::zeroed(len);
            assert_eq!(b.len(), len);
            assert_eq!(b.as_ptr() as usize & 63, 0, "AlignedBuf64 not 64B-aligned for len={len}");
            assert!(b.iter().all(|&v| v == 0));
            b[0] = 0x5A;
            b[len - 1] = 0xA5;
            if len > 1 {
                assert_eq!(b[0], 0x5A);
            }
            assert_eq!(b[len - 1], 0xA5);
        }
    }
}

#[cold]
#[inline(never)]
fn written_fallback(address: usize, end: usize, len: usize, start: usize, stop: usize, direct: usize, event: Event) {
    if let Some(miss) = written_fallback_with_diff(address, end, len, start, stop, direct, event, None, None) {
        missed([miss]);
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn written_fallback_with_diff(
    address: usize,
    end: usize,
    len: usize,
    start: usize,
    stop: usize,
    direct: usize,
    event: Event,
    mut lasting_guard: Option<std::sync::MutexGuard<'static, ()>>,
    mut pending_diff: Option<lasting_diff::DiffPlan>,
) -> Option<(usize, usize)> {
    let has_direct = direct != 0;
    if pending_diff.is_none()
        && !has_direct
        && event == Event::WriteBack
        && len >= lasting_diff::MIN_BYTES
        && stop != 0
    {
        let cfrom = address.max(start);
        let cto = end.min(stop);
        // Never shadow dynamic Frame Heaps (`FH1`/`FH2`, variable `to` every frame).
        if FRAME_HEAPS.classify_fallback_domains(cfrom, cto, event) == COPY_MASK_OTHER
            && let Some((guard, plan)) = lasting_diff::acquire_and_diff(cfrom, cto)
        {
            if plan.spans.is_empty() {
                lasting_diff::commit_plan(plan);
                return None;
            }
            lasting_guard = Some(guard);
            pending_diff = Some(plan);
        }
    }
    // Where the bytes not yet queued begin, and upload memory made for the
    // range there.
    let mut at = address;
    let mut made: Option<PendingUpload> = None;
    // Whether this announcement is counted among those refused in part.
    let mut refused = false;
    loop {
        let fallback_mask = if has_direct {
            if stop != 0 {
                FRAME_HEAPS.classify_fallback_domains(at.max(start), end.min(stop), event)
            } else {
                COPY_MASK_FH | COPY_MASK_OTHER
            }
        } else {
            0
        };
        if has_direct && fallback_mask != 0 {
            // Zero-IPI Dekker handshake OUTSIDE `FEED.lock()`: bump ONLY the touched
            // domain generation(s), transition each touched fence to
            // `FENCE_BLOCKED_UNFLUSHED`, promote to `FENCE_BLOCKED_FLUSHED` with zero
            // kernel IPIs, and wait on the 32-slot `CachePadded` TLS epoch table.
            let lockless = lockless_direct_enabled();
            let fh_state = if fallback_mask & COPY_MASK_FH != 0 {
                arm_fallback_fence(&COPY_FENCES.frame_heap_fence, &COPY_FENCES.frame_heap_gen, lockless)
            } else {
                0
            };
            let other_state = if fallback_mask & COPY_MASK_OTHER != 0 {
                arm_fallback_fence(&COPY_FENCES.other_fence, &COPY_FENCES.other_gen, lockless)
            } else {
                0
            };
            if fh_state == 1 || other_state == 1 {
                // Zero-IPI Dekker handshake: writers execute `SeqCst` on their
                // thread-private `CachePadded<AtomicU64>` TLS epoch slot, so
                // promoting to `FENCE_BLOCKED_FLUSHED` and scanning the 32 cache
                // lines below replaces `FlushProcessWriteBuffers()` completely.
                space::CONTIG_IPI_AVOIDED.fetch_add(1, Ordering::Relaxed);
                if fh_state == 1 {
                    let _ = COPY_FENCES.frame_heap_fence.compare_exchange(
                        FENCE_BLOCKED_UNFLUSHED,
                        FENCE_BLOCKED_FLUSHED,
                        Ordering::Release,
                        Ordering::Relaxed,
                    );
                }
                if other_state == 1 {
                    let _ = COPY_FENCES.other_fence.compare_exchange(
                        FENCE_BLOCKED_UNFLUSHED,
                        FENCE_BLOCKED_FLUSHED,
                        Ordering::Release,
                        Ordering::Relaxed,
                    );
                }
            }
            if fh_state == 2 || other_state == 2 {
                let mut flush_spins = 0u32;
                while (fh_state == 2
                    && COPY_FENCES.frame_heap_fence.load(Ordering::Acquire) == FENCE_BLOCKED_UNFLUSHED)
                    || (other_state == 2
                        && COPY_FENCES.other_fence.load(Ordering::Acquire) == FENCE_BLOCKED_UNFLUSHED)
                {
                    wait_backoff(&mut flush_spins);
                }
            }
            let wait_fh = fallback_mask & COPY_MASK_FH != 0;
            let _ = DIRECT_TLS_EPOCHS.wait_all_idle(None);
            if wait_fh {
                let _ = DIRECT_FH_TLS_EPOCHS.wait_all_idle(None);
            }
            let mut spins = 0u32;
            while any_direct_in_flight() || (wait_fh && any_direct_fh_in_flight()) {
                wait_backoff(&mut spins);
            }
        }
        // Fast TLS 64 KiB staging lane for `<= 4 KiB` fallback writes
        // (`LARP_TLS_FEED_LANES`, `46-ravana 8166e520`).
        if stop != 0 && at < stop && end > start {
            let lfrom = at.max(start);
            let lto = end.min(stop);
            if lfrom < lto
                && lto - lfrom <= LANE_WRITE_MAX
                && try_tls_feed_lane(start, lfrom, lto, event, fallback_mask)
            {
                if pending_diff.is_none() {
                    lasting_diff::invalidate_overlap(lfrom, lto);
                }
                drop(made.take());
                return None;
            }
        }
        let mut feed = feed();
        #[cfg(feature = "diagnostics")]
        let held = std::time::Instant::now();
        if has_direct && fallback_mask != 0 {
            let fh_cleared = (fallback_mask & COPY_MASK_FH != 0)
                && COPY_FENCES.frame_heap_fence.load(Ordering::Relaxed) != FENCE_BLOCKED_FLUSHED;
            let other_cleared = (fallback_mask & COPY_MASK_OTHER != 0)
                && COPY_FENCES.other_fence.load(Ordering::Relaxed) != FENCE_BLOCKED_FLUSHED;
            if fh_cleared || other_cleared {
                // A concurrent `copy_signaled()` cleared a touched fence before we
                // entered `FEED.lock()`; drop lock and re-run Dekker handshake.
                drop(feed);
                continue;
            }
        }
        let Some(heap) = &feed.heap else {
            drop(feed);
            drop(made);
            count(DROPPED, 1);
            count(DROPPED + 1, len as u64);
            return None;
        };
        let (start, from, to) = (heap.start, at.max(heap.start), end.min(heap.end));
        if pending_diff.is_none() && from < to {
            lasting_diff::invalidate_overlap(from, to);
        }
        // The range that wants upload memory, and where it begins.
        let mut wanted: Option<(UploadWant, usize)> = None;
        let staging_epoch = STAGING_EPOCH.load(Ordering::Relaxed) & 1;
        let mut single_deferred: Option<(usize, *mut u8, usize)> = None;
        let mut extra_deferred: Vec<(usize, *mut u8, usize)> = Vec::new();
        let mut deferred_count = 0usize;
        let mut any_queued = false;
        let mut skipped_by_cards_own = false;
        if from < to {
            let mut kept = 0;
            let mut single_span = [(from, to); 1];
            let mut single_count = 0usize;
            let mut multi_spans: Vec<(usize, usize)> = Vec::new();
            let spans: &[(usize, usize)] = if let Some(plan) = &pending_diff {
                for &(sf, st) in &plan.spans {
                    let a = sf.max(from);
                    let b = st.min(to);
                    if a < b {
                        if !multi_spans.is_empty() {
                            multi_spans.push((a, b));
                        } else if single_count == 0 {
                            single_span[0] = (a, b);
                            single_count = 1;
                        } else {
                            multi_spans.reserve(plan.spans.len());
                            multi_spans.push(single_span[0]);
                            multi_spans.push((a, b));
                        }
                    }
                }
                if !multi_spans.is_empty() {
                    &multi_spans
                } else {
                    &single_span[..single_count]
                }
            } else {
                &single_span
            };
            for &(sf, st) in spans {
                if !feed.cards_own.iter().any(|&(a, b)| a < st && b > sf) {
                    match feed.reserve_copy(start, sf, st, staging_epoch, &mut made) {
                        Ok(def) => {
                            if let Some(d) = def {
                                if single_deferred.is_none() {
                                    single_deferred = Some(d);
                                } else {
                                    extra_deferred.push(d);
                                }
                                deferred_count += 1;
                            }
                            kept += st - sf;
                            any_queued = true;
                            count(2 * event as usize, 1);
                            count(2 * event as usize + 1, (st - sf) as u64);
                            #[cfg(feature = "diagnostics")]
                            if let Feed { follow, model: Some(model), .. } = &mut *feed {
                                follow.stated(sf, st, event, model, start);
                            }
                        }
                        Err(want) => {
                            wanted = Some((want, sf));
                            break;
                        }
                    }
                } else {
                    if pending_diff.is_some() {
                        // Never advance `shadow` past bytes withheld by `cards_own`.
                        skipped_by_cards_own = true;
                    }
                    let pieces = outside(sf, st, &feed.cards_own);
                    for (a, b) in pieces {
                        match feed.reserve_copy(start, a, b, staging_epoch, &mut made) {
                            Ok(def) => {
                                if let Some(d) = def {
                                    if single_deferred.is_none() {
                                        single_deferred = Some(d);
                                    } else {
                                        extra_deferred.push(d);
                                    }
                                    deferred_count += 1;
                                }
                                kept += b - a;
                                any_queued = true;
                                count(2 * event as usize, 1);
                                count(2 * event as usize + 1, (b - a) as u64);
                                // With the check: the differing runs this covers are stated.
                                #[cfg(feature = "diagnostics")]
                                if let Feed { follow, model: Some(model), .. } = &mut *feed {
                                    follow.stated(a, b, event, model, start);
                                }
                            }
                            Err(want) => {
                                wanted = Some((want, a));
                                break;
                            }
                        }
                    }
                    if wanted.is_some() {
                        break;
                    }
                }
            }
            // The card's own bytes passed over in this section.
            let passed = wanted.as_ref().map_or(to, |w| w.1).saturating_sub(from);
            if kept < passed {
                if !refused {
                    count(REFUSED, 1);
                    refused = true;
                }
                count(REFUSED + 1, (passed - kept) as u64);
            }
        }
        if has_direct && fallback_mask != 0 {
            if any_queued {
                feed.queued_mask |= fallback_mask;
            } else if wanted.is_none() {
                restore_unused_fallback_fences(&mut feed, fallback_mask);
            }
        }
        drop(feed);
        // Perform the WC staging copies completely OUTSIDE `FEED.lock()`!
        // `StagingFlightGuard` guarantees `STAGING_IN_FLIGHT[staging_epoch]` is
        // decremented even on unwind; `take_for_send()` waits ONLY on its drained epoch.
        if deferred_count != 0 {
            let _flight = StagingFlightGuard { epoch: staging_epoch, count: deferred_count };
            if let Some((src, dst, n)) = single_deferred {
                if let Some(&(nsrc, _, nn)) = extra_deferred.first() {
                    crate::safecopy::prefetch_read_nta(nsrc as *const u8, nn);
                }
                take(src, dst, n);
            }
            for (i, &(src, dst, n)) in extra_deferred.iter().enumerate() {
                if let Some(&(nsrc, _, nn)) = extra_deferred.get(i + 1) {
                    crate::safecopy::prefetch_read_nta(nsrc as *const u8, nn);
                }
                take(src, dst, n);
            }
        }
        #[cfg(feature = "diagnostics")]
        count(HELD_US, held.elapsed().as_micros() as u64);
        // Made for a range that came out otherwise: dropped unlocked.
        drop(made.take());
        let Some((want, a)) = wanted else {
            if let Some(plan) = pending_diff.take() {
                if !skipped_by_cards_own {
                    lasting_diff::commit_plan(plan);
                }
            }
            drop(lasting_guard);
            return None;
        };
        match want.make() {
            Some(m) => made = Some(m),
            None => {
                if has_direct && fallback_mask != 0 {
                    let mut guard = self::feed();
                    restore_unused_fallback_fences(&mut guard, fallback_mask);
                }
                no_upload_memory();
                let (mfrom, mto) = if stop != 0 {
                    (a.max(start), end.min(stop))
                } else {
                    (a, end)
                };
                return (mfrom < mto).then_some((mfrom, mto));
            }
        }
        at = a;
    }
}

/// Whether `[at, end)` meets the title's reserved graphics heap (`regions`).
#[inline]
fn meets_graphics_heap(at: usize, end: usize) -> bool {
    at < end
        && (crate::regions::in_graphics_heap(at, at + 1)
            || crate::regions::in_graphics_heap(end - 1, end))
}

/// The layer itself wrote title memory `[at, at + len)` on the CPU (a value
/// a title list writes when it has run, what a card wrote put back, a title
/// copy carried out in memory: `crate::watch::our_write`,
/// `crate::queue::Written`): what of it lies in the fed heap goes up to the
/// card buffer as an announcement does, since title memory is the truth of
/// every byte the CPU writes there.
///
/// Before the card buffer is made there is no range to look in, and the first
/// fill carries the bytes. A fill under way may have read them already, before
/// they were stored: the feed's lock is taken once for writes meeting the
/// reserved graphics heap, so the fill either comes after and reads them, or
/// is over and its range is visible (`02-larpcity` `f26d5dd96` `#1246`). Writes
/// elsewhere take no lock before the fill.
///
/// The caller may hold locks of its own, but none that is taken under the
/// feed's.
pub(crate) fn layer_wrote(at: usize, len: usize) {
    if len == 0 || !on() {
        return;
    }
    let write_end = at.saturating_add(len);
    let mut end = META.range[1].load(Ordering::Acquire) as usize;
    let mut start = META.range[0].load(Ordering::Relaxed) as usize;
    if end == 0 {
        if !meets_graphics_heap(at, write_end) {
            return;
        }
        #[cfg(test)]
        moment::reached(moment::Moment::LayerBeforeLock);
        drop(feed());
        end = META.range[1].load(Ordering::Acquire) as usize;
        start = META.range[0].load(Ordering::Relaxed) as usize;
    }
    if end != 0 && at < end && write_end > start {
        let from = at.max(start);
        let to = write_end.min(end);
        WRITEBACK_REGIONS.layer_env[0].fetch_min(from, Ordering::AcqRel);
        WRITEBACK_REGIONS.layer_env[1].fetch_max(to, Ordering::AcqRel);
        META.layer_in_fed_heap.store(true, Ordering::Release);
        written(at, len, Event::Layer);
    }
}

/// Deterministic test synchronization points for first-fill race tests.
#[cfg(test)]
mod moment {
    use std::cell::RefCell;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum Moment {
        #[allow(dead_code)]
        FillReadTheHeap,
        LayerBeforeLock,
    }

    type Then = Box<dyn FnOnce()>;

    std::thread_local! {
        static THEN: RefCell<Option<(Moment, Then)>> = const { RefCell::new(None) };
    }

    pub(super) fn at(at: Moment, then: impl FnOnce() + 'static) {
        THEN.set(Some((at, Box::new(then))));
    }

    pub(super) fn reached(here: Moment) {
        let then = THEN.with_borrow_mut(|then| then.take_if(|(at, _)| *at == here));
        if let Some((_, then)) = then {
            then();
        }
    }
}

/// The set of title address ranges `[from, to)` the card alone writes (the
/// title's frame heaps 4 and 5) is now `ranges`: what an announcement holds
/// there is refused ([`written`]). The hooks tell it at each frame flip.
pub fn cards_own(ranges: &[(usize, usize)]) {
    let mut own: Vec<(usize, usize)> = ranges.iter().copied().filter(|&(a, b)| a < b).collect();
    own.sort_unstable();
    let mut joined: Vec<(usize, usize)> = Vec::with_capacity(own.len());
    for (a, b) in own {
        match joined.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => joined.push((a, b)),
        }
    }
    {
        let mut guard = CARDS_OWN.write().unwrap_or_else(|e| e.into_inner());
        let env_min = joined.first().map_or(usize::MAX, |r| r.0);
        let env_max = joined.last().map_or(0, |r| r.1);
        let seq = CARDS_OWN_META.seq.load(Ordering::Relaxed);
        CARDS_OWN_META.seq.store(seq.wrapping_add(1), Ordering::Release);
        META.cards_own_seq.store(seq.wrapping_add(1), Ordering::Release);
        std::sync::atomic::fence(Ordering::Release);
        CARDS_OWN_META.min.store(env_min, Ordering::Relaxed);
        CARDS_OWN_META.max.store(env_max, Ordering::Relaxed);
        META.cards_own_min.store(env_min, Ordering::Relaxed);
        META.cards_own_max.store(env_max, Ordering::Relaxed);
        if joined.len() <= CARDS_OWN_INLINE_CAP {
            for (slot, &(a, b)) in CARDS_OWN_SLOTS.iter().zip(joined.iter()) {
                slot[0].store(a, Ordering::Relaxed);
                slot[1].store(b, Ordering::Relaxed);
            }
            CARDS_OWN_META.len.store(joined.len(), Ordering::Relaxed);
        } else {
            CARDS_OWN_META.len.store(CARDS_OWN_INLINE_CAP + 1, Ordering::Relaxed);
        }
        META.cards_own_seq.store(seq.wrapping_add(2), Ordering::Release);
        CARDS_OWN_META.seq.store(seq.wrapping_add(2), Ordering::Release);
        *guard = joined.clone();
    }
    let reclaim_snapshot = joined.clone();
    feed().cards_own = joined;
    reclaim_cards_own_host_ram(&reclaim_snapshot);
}

/// The heap's named parts are now `named` (the title's frame heaps' buffers
/// and pools, as the hooks know them): the check reports the bytes that
/// differ by them. The hooks tell it at each frame flip.
pub fn regions(named: &[Region]) {
    #[cfg(not(feature = "diagnostics"))]
    let _ = named;
    #[cfg(feature = "diagnostics")]
    if check_on() {
        let mut feed = feed();
        if feed.regions.len() != named.len() || feed.regions.iter().zip(named).any(|(a, b)| (a.from, a.to) != (b.from, b.to)) {
            feed.regions = named.to_vec();
        }
    }
}

/// The title's frame heaps flipped (after the flip's own [`written`]
/// calls): what found no upload memory since the last one is tried again,
/// here and for the streamed buffers (`crate::pieces::fill_late`).
/// With the check, title memory is compared with what went up, the
/// flip is counted ([`FLIPS`]), and the differing ranges of lists' reads
/// that are followed far enough are settled ([`Follow::flipped`]).
pub fn flipped() {
    flush_wc();
    announce_missed();
    crate::pieces::fill_late();
    #[cfg(feature = "diagnostics")]
    crate::passrec::flip();
    #[cfg(feature = "diagnostics")]
    if check_on() && on() {
        check();
        let flips = FLIPS.fetch_add(1, Ordering::Relaxed) + 1;
        let lines = feed().follow.flipped(flips);
        for line in lines {
            tracing::debug!("{line}");
        }
    }
}

/// The check's counts since the last report: flips checked, bytes that
/// differed, the 4 KiB pages they lay in, and of the bytes those in the
/// card's own ranges.
#[cfg(feature = "diagnostics")]
static CHECKED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// At a flip, with the check: title memory over the heap's range but the
/// transient pool against the model, under the feed's lock (no announcement
/// changes either meanwhile). One line when something differs: the bytes,
/// the 4 KiB pages they lie in, those in the card's own ranges, and the
/// first sixteen differing bytes with what went up and what is there now.
#[cfg(feature = "diagnostics")]
fn check() {
    const CHUNK: usize = 1 << 20;
    let feed = feed();
    let (Some(heap), Some(model)) = (&feed.heap, &feed.model) else { return };
    let transient = (
        WRITEBACK_REGIONS.transient[0].load(Ordering::Relaxed) as usize,
        WRITEBACK_REGIONS.transient[1].load(Ordering::Relaxed) as usize,
    );
    // Not before the transient pool is known: its pages would be compared.
    if transient.0 >= transient.1 {
        return;
    }
    let skip = [transient];
    // The bytes that differ, by named part; the last count is of those in
    // none.
    let mut by_part = vec![0u64; feed.regions.len() + 1];
    let own = |at: usize| {
        let i = feed.cards_own.partition_point(|&(_, b)| b <= at);
        feed.cards_own.get(i).is_some_and(|&(a, _)| a <= at)
    };
    let mut now = vec![0u8; CHUNK];
    let (mut bytes, mut pages, mut in_own, mut unread) = (0u64, 0u64, 0u64, 0u64);
    let mut last_page = usize::MAX;
    // The first differing bytes: the address, what went up, what title
    // memory holds.
    let mut first: Vec<(usize, u8, u8)> = Vec::new();
    for (a, b) in outside(heap.start, heap.end, &skip) {
        let mut at = a;
        while at < b {
            let n = (b - at).min(CHUNK);
            let now = &mut now[..n];
            if !crate::safecopy::copy_known(at as *const u8, now.as_mut_ptr(), n) && !crate::host::read_title(at as *const u8, now) {
                unread += n as u64;
                at += n;
                continue;
            }
            let was = &model[at - heap.start..at - heap.start + n];
            if now != was {
                for (i, (&is, &went)) in now.iter().zip(was).enumerate().filter(|(_, (x, y))| x != y) {
                    let address = at + i;
                    bytes += 1;
                    if address >> 12 != last_page {
                        last_page = address >> 12;
                        pages += 1;
                    }
                    in_own += u64::from(own(address));
                    let part = feed.regions.iter().position(|r| (r.from..r.to).contains(&address));
                    by_part[part.unwrap_or(feed.regions.len())] += 1;
                    if first.len() < 16 {
                        first.push((address, went, is));
                    }
                }
            }
            at += n;
        }
    }
    let parts: Vec<String> = by_part
        .iter()
        .enumerate()
        .filter(|(_, n)| **n > 0)
        .map(|(i, n)| format!("{} {n}", feed.regions.get(i).map_or("elsewhere in the heap", |r| r.name)))
        .collect();
    drop(feed);
    for (c, v) in CHECKED.iter().zip([1, bytes, pages, in_own]) {
        c.fetch_add(v, Ordering::Relaxed);
    }
    if bytes > 0 || unread > 0 {
        let first: Vec<String> = first.iter().map(|(a, went, is)| format!("{a:#x} {went:02x}>{is:02x}")).collect();
        tracing::debug!(
            "the fed graphics heap at the flip: {bytes} bytes of title memory differ from what went up, in {pages} pages \
             of 4 KiB, {in_own} of them in the card's own ranges; by part: {}; the first (address, the byte that went \
             up > the byte there now) {}; {unread} bytes could not be read",
            parts.join(", "),
            first.join(", ")
        );
    }
}

/// The frame heaps' flips since the check began ([`flipped`]): the clock
/// the check measures lists and announcements by. The title records the
/// lists of frame k between the flip that begins k and the next one, and
/// states frame k's frame-heap bytes final at its write-back job (after
/// the first flip) and at the next flip's ranges.
#[cfg(feature = "diagnostics")]
static FLIPS: AtomicU64 = AtomicU64::new(0);

/// A program whose bind asked for a range: its stage and the first 8 bytes
/// of its hash, as other lines print programs.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq)]
struct Program {
    stage: &'static str,
    hash: u64,
}

#[cfg(feature = "diagnostics")]
fn program_words(program: Option<Program>) -> String {
    match program {
        Some(p) => format!("{} {:016x}", p.stage, p.hash),
        None => "no program (a bind outside a stage's roots and tables)".to_owned(),
    }
}

#[cfg(feature = "diagnostics")]
thread_local! {
    /// With the check: the program whose stage this thread binds
    /// ([`Binding`]).
    static PROGRAM: std::cell::Cell<Option<Program>> = const { std::cell::Cell::new(None) };
    /// With the check: the submission this thread prepares: its host
    /// queue ([`Submitting`], `usize::MAX` none), and whether its lists are
    /// a part a queue held behind a wait and released ([`Released`]).
    static SUBMITTING: std::cell::Cell<(usize, bool)> = const { std::cell::Cell::new((usize::MAX, false)) };
}

/// With the check, while a stage of a draw or dispatch is bound
/// (`crate::draw`, `State::bind`): the asks of the fed heap this thread
/// makes meanwhile are that stage's program's. Nothing without the check.
#[cfg(feature = "diagnostics")]
#[must_use]
pub(crate) struct Binding(Option<Option<Program>>);

#[cfg(feature = "diagnostics")]
impl Binding {
    /// The stage `stage` of the program whose hash is `hash` (as logged).
    pub(crate) fn stage(stage: &'static str, hash: &str) -> Binding {
        if !check_on() {
            return Binding(None);
        }
        let hash = hash.get(..16).and_then(|h| u64::from_str_radix(h, 16).ok()).unwrap_or(0);
        Binding(Some(PROGRAM.replace(Some(Program { stage, hash }))))
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Binding {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            PROGRAM.set(before);
        }
    }
}

/// With the check, while `Host::submit` prepares a submission on this
/// thread: the host queue its lists go to (`crate::queues`).
#[cfg(feature = "diagnostics")]
#[must_use]
pub(crate) struct Submitting(Option<usize>);

#[cfg(feature = "diagnostics")]
impl Submitting {
    pub(crate) fn to(queue: usize) -> Submitting {
        if !check_on() {
            return Submitting(None);
        }
        let (before, held) = SUBMITTING.get();
        SUBMITTING.set((queue, held));
        Submitting(Some(before))
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Submitting {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            SUBMITTING.set((before, SUBMITTING.get().1));
        }
    }
}

/// With the check, while a part a queue held behind a wait is submitted
/// (`crate::queue::release_held`): its lists are such a part.
#[cfg(feature = "diagnostics")]
#[must_use]
pub(crate) struct Released(Option<bool>);

#[cfg(feature = "diagnostics")]
impl Released {
    pub(crate) fn part() -> Released {
        if !check_on() {
            return Released(None);
        }
        let (queue, before) = SUBMITTING.get();
        SUBMITTING.set((queue, true));
        Released(Some(before))
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Released {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            SUBMITTING.set((SUBMITTING.get().0, before));
        }
    }
}

/// Who asked for a range: the bind's kind (`crate::askwhy`), and the
/// program whose bind it was.
#[cfg(feature = "diagnostics")]
type Asker = (&'static str, Option<Program>);

/// With the check: the ranges of the fed heap a list's binds read (each
/// ask of the fed heap's copy, `Shadow::refresh`), each once, compared with
/// the model at the list's submission ([`Reads::check`]). Left out: asks
/// that declare no size, asks of what the card writes (unordered views, a
/// copy's destination), asks spanning a whole copy, and asks of more than
/// [`reads::WIDEST`] bytes (a view of a pool, a frame heap or the heap
/// itself that its stage reads a part of by an index: most of it is other
/// lists' memory, some still being written), each counted. A range asked
/// for twice in a list is its first asker's.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
pub(crate) struct Reads {
    /// The first address, the bytes, and who asked.
    ranges: Vec<(u64, u64, Asker)>,
    seen: std::collections::HashSet<(u64, u64)>,
    /// [`FLIPS`] when the first range was noted: the frame the list's
    /// binds were recorded in.
    recorded: u64,
}

/// The reads' counts since the last report: ranges compared and their
/// bytes; ranges that differed, their differing bytes, and of the ranges
/// those in the transient pool; asks left out for no size, for their kind;
/// ranges cut for the card's own memory; ranges that could not be read;
/// asks left out for their width.
#[cfg(feature = "diagnostics")]
static READS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
#[cfg(feature = "diagnostics")]
mod reads {
    pub(super) const RANGES: usize = 0;
    pub(super) const BYTES: usize = 1;
    pub(super) const DIFFER: usize = 2;
    pub(super) const DIFFER_BYTES: usize = 3;
    pub(super) const DIFFER_TRANSIENT: usize = 4;
    pub(super) const NO_SIZE: usize = 5;
    pub(super) const KIND: usize = 6;
    pub(super) const OWN: usize = 7;
    pub(super) const UNREAD: usize = 8;
    pub(super) const WIDE: usize = 9;
    /// The bytes of the widest ask compared.
    pub(super) const WIDEST: u64 = 1 << 20;
    /// The differing ranges said in full between two reports, at most:
    /// this many for each part of the heap, none of them said before (the
    /// ranges of a run's start do not use up the world's).
    pub(super) const SAID_MOST: u32 = 8;
    /// And in a whole run, at most: each differing range is looked for
    /// among those said.
    pub(super) const SAID_IN_ALL: usize = 1024;
    /// The readers the report names, the most differing ranges first.
    pub(super) const READERS_SAID: usize = 16;
}

/// The list being submitted, for the check ([`Reads::check`]): its host
/// queue (`usize::MAX`: not known), whether it is a part a queue held and
/// released, its submission's number (`crate::host::started`), and
/// [`FLIPS`] when its binds were recorded.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct Sent {
    queue: usize,
    held: bool,
    number: u64,
    recorded: u64,
}

/// A reader of a differing range in the tally: who asked, the heap's part,
/// the host queue, whether the list was a released part, and whether it was
/// submitted after a flip that followed the recording of its binds.
#[cfg(feature = "diagnostics")]
type ReaderKey = (Asker, &'static str, usize, bool, bool);

/// The differing ranges and their differing bytes since the last report, by
/// reader.
#[cfg(feature = "diagnostics")]
static READS_BY: Mutex<Vec<(ReaderKey, (u64, u64))>> = Mutex::new(Vec::new());

/// The differing ranges said in full so far (their first address and
/// bytes), and how many of each part of the heap since the last report
/// ([`reads::SAID_MOST`]).
#[cfg(feature = "diagnostics")]
type Said = (Vec<(usize, usize)>, Vec<(&'static str, u32)>);
#[cfg(feature = "diagnostics")]
static READS_SAID: Mutex<Said> = Mutex::new((Vec::new(), Vec::new()));

/// Whether the differing range `[a, b)` in `part` is to be said in full:
/// not said before, and its part's count not full.
#[cfg(feature = "diagnostics")]
fn say(a: usize, b: usize, part: &'static str) -> bool {
    let mut said = READS_SAID.lock().unwrap_or_else(|e| e.into_inner());
    let (ranges, parts) = &mut *said;
    if ranges.len() >= reads::SAID_IN_ALL || ranges.contains(&(a, b - a)) {
        return false;
    }
    let at = match parts.iter().position(|(p, _)| *p == part) {
        Some(at) => at,
        None => {
            parts.push((part, 0));
            parts.len() - 1
        }
    };
    if parts[at].1 >= reads::SAID_MOST {
        return false;
    }
    parts[at].1 += 1;
    ranges.push((a, b - a));
    true
}

#[cfg(feature = "diagnostics")]
impl Reads {
    /// A bind asks for `len` bytes at title address `address` of the fed
    /// heap (cut to the heap's end), by `ask`, for the program this thread
    /// binds ([`Binding`]).
    pub(crate) fn note(&mut self, address: u64, len: u64, ask: crate::askwhy::Ask) {
        use crate::askwhy::Who;
        if matches!(ask.who(), Who::RootUav | Who::TableUav | Who::CopyDest | Who::HeapViews | Who::RtWhole) {
            READS[reads::KIND].fetch_add(1, Ordering::Relaxed);
            return;
        }
        let Some(declared) = ask.declared() else {
            READS[reads::NO_SIZE].fetch_add(1, Ordering::Relaxed);
            return;
        };
        let len = len.min(declared);
        if len > reads::WIDEST {
            READS[reads::WIDE].fetch_add(1, Ordering::Relaxed);
            return;
        }
        if len != 0 && self.seen.insert((address, len)) {
            if self.ranges.is_empty() {
                self.recorded = FLIPS.load(Ordering::Relaxed);
            }
            self.ranges.push((address, len, (ask.who_words(), PROGRAM.get())));
        }
    }

    /// At the list's submission, before the copies queued are sent: each
    /// range's bytes in title memory against the model, the submission
    /// as this thread prepares it ([`Submitting`], [`Released`]).
    pub(crate) fn check(&mut self) {
        if !self.ranges.is_empty() {
            let (queue, held) = SUBMITTING.get();
            compare(&self.ranges, Sent { queue, held, number: crate::host::started(), recorded: self.recorded });
        }
        self.ranges.clear();
        self.seen.clear();
    }

    /// At the list's reset.
    pub(crate) fn reuse(&mut self) {
        use crate::host::Reuse;
        self.ranges.reuse();
        self.seen.reuse();
    }
}

/// Differing bytes less than this far apart are one run.
#[cfg(feature = "diagnostics")]
const RUN_GAP: usize = 16;
/// The runs of a differing range said and followed, at most: its first.
#[cfg(feature = "diagnostics")]
const RUNS: usize = 8;
/// The bytes of title memory kept from a run's start at the submission,
/// against which an announcement's are held ([`Stated::same`]).
#[cfg(feature = "diagnostics")]
const SAMPLE: usize = 16;
/// The flips after a submission over which its differing ranges are
/// followed: as many as a frame heap has buffers at most, so a range of a
/// frame heap is not followed into its buffer's next frame.
#[cfg(feature = "diagnostics")]
const FOLLOW_FLIPS: u64 = 3;
/// The differing ranges followed at once, at most; more are counted.
#[cfg(feature = "diagnostics")]
const FOLLOW_MOST: usize = 4096;

/// An announcement ([`written`]) that covered the first byte of a run of
/// differing bytes after the list's submission.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct Stated {
    event: Event,
    /// Whether the list's flight had landed (`crate::host::finished`).
    landed: bool,
    /// Flips between the submission and the announcement.
    flips: u64,
    /// Whether the announcement carried, from the run's start, the bytes
    /// title memory held at the submission: the bytes the list was sent
    /// beside are the ones the title stated final then.
    same: bool,
}

/// A run of differing bytes of a followed range: title memory `[from, to)`,
/// the first [`SAMPLE`] bytes from `from` at the submission (`n` of them),
/// and the first announcement that covered `from`.
#[cfg(feature = "diagnostics")]
struct Run {
    from: usize,
    to: usize,
    now: [u8; SAMPLE],
    n: u8,
    stated: Option<Stated>,
}

/// A differing range of a list's reads, followed from the list's
/// submission until each of its runs is stated or [`FOLLOW_FLIPS`] flips
/// have passed.
#[cfg(feature = "diagnostics")]
struct Followed {
    /// Its number in the lines.
    id: u64,
    /// Whether the range was said in full: its outcome is said too.
    said: bool,
    /// Title memory `[at, at + len)`, in the heap's part `part`.
    at: usize,
    len: usize,
    part: &'static str,
    asker: Asker,
    sent: Sent,
    /// [`FLIPS`] at the submission.
    flip: u64,
    runs: Vec<Run>,
    /// The range's runs beyond those followed.
    more: u32,
}

#[cfg(feature = "diagnostics")]
impl Followed {
    /// The line said when a range said in full is settled.
    fn line(&self) -> String {
        let stated = self.runs.iter().filter(|r| r.stated.is_some()).count();
        let runs: Vec<String> = self
            .runs
            .iter()
            .map(|r| {
                let place = format!("+{:#x} ({} bytes)", r.from - self.at, r.to - r.from);
                match r.stated {
                    None => format!("{place}: not stated"),
                    Some(s) => format!(
                        "{place}: {} {} {} flips after the submission, {} bytes",
                        s.event.words(),
                        if s.landed { "after its flight landed," } else { "before its flight landed," },
                        s.flips,
                        if s.same { "the same" } else { "other" },
                    ),
                }
            })
            .collect();
        format!(
            "the fed graphics heap's range {} ({:#x} bytes at {:#x} in {}, read by a {} of {}, submission {}) followed to the \
             title's statements: {stated} of its first {} runs of differing bytes (of {}) stated by the flip {FOLLOW_FLIPS} \
             after the submission: {}",
            self.id,
            self.len,
            self.at,
            self.part,
            self.asker.0,
            program_words(self.asker.1),
            self.sent.number,
            self.runs.len(),
            self.runs.len() + self.more as usize,
            runs.join(", "),
        )
    }
}

/// The outcome of a settled range, by its first run: stated before the
/// list's flight landed (the same bytes, other bytes), after it landed and
/// before the next flip (same, other), by flip [`FOLLOW_FLIPS`] (same,
/// other), or not by then.
#[cfg(feature = "diagnostics")]
const OUTCOMES: usize = 7;

#[cfg(feature = "diagnostics")]
fn outcome(stated: Option<Stated>) -> usize {
    match stated {
        Some(s) if !s.landed => usize::from(!s.same),
        Some(s) if s.flips == 0 => 2 + usize::from(!s.same),
        Some(s) => 4 + usize::from(!s.same),
        None => 6,
    }
}

/// The ranges settled since the last report, by the heap's part, whether
/// the list was submitted after a flip that followed its recording, and
/// whether it was a released part ([`outcome`]); and the differing ranges
/// not followed ([`FOLLOW_MOST`]).
#[cfg(feature = "diagnostics")]
type OutcomeKey = (&'static str, bool, bool);
#[cfg(feature = "diagnostics")]
static SETTLED: Mutex<Vec<(OutcomeKey, [u64; OUTCOMES])>> = Mutex::new(Vec::new());
#[cfg(feature = "diagnostics")]
static UNFOLLOWED: AtomicU64 = AtomicU64::new(0);

/// The differing ranges being followed, under the feed's lock: a range is
/// added at its list's submission ([`compare`]), every announcement queued
/// marks the runs whose first byte it covers ([`Follow::stated`]), and at
/// each flip the ranges whose runs are all stated, or whose
/// [`FOLLOW_FLIPS`] flips have passed, are settled ([`Follow::flipped`]).
#[cfg(feature = "diagnostics")]
struct Follow {
    ranges: Vec<Followed>,
    /// Each followed run's first byte, its range's place in `ranges` and
    /// its place in that range's runs; sorted by the first byte when
    /// `sorted`.
    index: Vec<(usize, u32, u8)>,
    sorted: bool,
    next: u64,
}

#[cfg(feature = "diagnostics")]
impl Follow {
    const fn new() -> Follow {
        Follow { ranges: Vec::new(), index: Vec::new(), sorted: true, next: 0 }
    }

    /// A differing range `[at, at + now.len())` of a list's reads at its
    /// submission: `runs` its first runs of differing bytes (offsets from
    /// `at`), `more` the others, `now` title memory over it. Its number,
    /// unless [`FOLLOW_MOST`] are followed already.
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        at: usize,
        now: &[u8],
        part: &'static str,
        asker: Asker,
        sent: Sent,
        runs: &[(usize, usize)],
        more: u32,
        said: bool,
    ) -> Option<u64> {
        if self.ranges.len() >= FOLLOW_MOST {
            UNFOLLOWED.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let id = self.next;
        self.next += 1;
        let place = self.ranges.len() as u32;
        let index = &mut self.index;
        let runs = runs
            .iter()
            .enumerate()
            .map(|(k, &(from, to))| {
                let n = SAMPLE.min(now.len() - from);
                let mut sample = [0; SAMPLE];
                sample[..n].copy_from_slice(&now[from..from + n]);
                index.push((at + from, place, k as u8));
                Run { from: at + from, to: at + to, now: sample, n: n as u8, stated: None }
            })
            .collect();
        self.sorted = false;
        self.ranges.push(Followed {
            id,
            said,
            at,
            len: now.len(),
            part,
            asker,
            sent,
            flip: FLIPS.load(Ordering::Relaxed),
            runs,
            more,
        });
        Some(id)
    }

    /// An announcement `event` of `[from, to)` was queued, its bytes now in
    /// `model` (the heap's from `start`): each followed run whose first
    /// byte it covers and that nothing stated yet is stated by it.
    fn stated(&mut self, from: usize, to: usize, event: Event, model: &[u8], start: usize) {
        if self.index.is_empty() {
            return;
        }
        if !self.sorted {
            self.index.sort_unstable_by_key(|r| r.0);
            self.sorted = true;
        }
        let Follow { ranges, index, .. } = self;
        let (flips, finished) = (FLIPS.load(Ordering::Relaxed), crate::host::finished());
        let first = index.partition_point(|r| r.0 < from);
        for &(at, place, k) in index[first..].iter().take_while(|r| r.0 < to) {
            let range = &mut ranges[place as usize];
            let run = &mut range.runs[usize::from(k)];
            if run.stated.is_some() {
                continue;
            }
            let n = usize::from(run.n).min(to - at);
            run.stated = Some(Stated {
                event,
                landed: finished >= range.sent.number,
                flips: flips.saturating_sub(range.flip),
                same: model[at - start..at - start + n] == run.now[..n],
            });
        }
    }

    /// Flip `now` ([`FLIPS`]): the ranges whose runs are all stated, or
    /// whose [`FOLLOW_FLIPS`] flips have passed, are settled and counted;
    /// the lines of those said in full come back.
    fn flipped(&mut self, now: u64) -> Vec<String> {
        let mut lines = Vec::new();
        let before = self.ranges.len();
        let mut settled = SETTLED.lock().unwrap_or_else(|e| e.into_inner());
        self.ranges.retain(|r| {
            if now < r.flip + FOLLOW_FLIPS && r.runs.iter().any(|run| run.stated.is_none()) {
                return true;
            }
            let key = (r.part, r.flip > r.sent.recorded, r.sent.held);
            let at = match settled.iter().position(|(k, _)| *k == key) {
                Some(at) => at,
                None => {
                    settled.push((key, [0; OUTCOMES]));
                    settled.len() - 1
                }
            };
            settled[at].1[outcome(r.runs.first().and_then(|run| run.stated))] += 1;
            if r.said {
                lines.push(r.line());
            }
            false
        });
        if self.ranges.len() != before {
            self.index.clear();
            for (place, r) in self.ranges.iter().enumerate() {
                for (k, run) in r.runs.iter().enumerate() {
                    self.index.push((run.from, place as u32, k as u8));
                }
            }
            self.sorted = false;
        }
        lines
    }
}

/// The ranges a list being submitted reads in the fed heap (the first
/// address, the bytes, who asked), outside the card's own: title memory now
/// against the model, under the feed's lock (every announcement so far is
/// in the model, and its copy goes ahead of the submission). A range that
/// differs is counted by its reader ([`ReaderKey`]), followed ([`Follow`]),
/// and the first [`reads::SAID_MOST`] apart ones of each part since the
/// last report are said with
/// the list's submission, the runs of differing bytes, and sixteen bytes of
/// both from the first that differs.
#[cfg(feature = "diagnostics")]
fn compare(ranges: &[(u64, u64, Asker)], sent: Sent) {
    let add = |at: usize, n: u64| {
        READS[at].fetch_add(n, Ordering::Relaxed);
    };
    let mut feed = feed();
    let Feed { heap, model, follow, cards_own, regions, .. } = &mut *feed;
    let (Some(heap), Some(model)) = (heap.as_ref(), model.as_ref()) else { return };
    let transient = (
        WRITEBACK_REGIONS.transient[0].load(Ordering::Relaxed) as usize,
        WRITEBACK_REGIONS.transient[1].load(Ordering::Relaxed) as usize,
    );
    let late = FLIPS.load(Ordering::Relaxed).saturating_sub(sent.recorded);
    let mut now: Vec<u8> = Vec::new();
    for &(address, len, asker) in ranges {
        let (from, to) = ((address as usize).max(heap.start), (address.saturating_add(len) as usize).min(heap.end));
        if from >= to {
            continue;
        }
        let pieces = outside(from, to, cards_own.as_slice());
        if pieces.iter().map(|&(a, b)| b - a).sum::<usize>() < to - from {
            add(reads::OWN, 1);
        }
        for (a, b) in pieces {
            now.resize(b - a, 0);
            if !crate::safecopy::copy_known(a as *const u8, now.as_mut_ptr(), b - a) && !crate::host::read_title(a as *const u8, &mut now) {
                add(reads::UNREAD, 1);
                continue;
            }
            add(reads::RANGES, 1);
            add(reads::BYTES, (b - a) as u64);
            let went = &model[a - heap.start..b - heap.start];
            if now.as_slice() == went {
                continue;
            }
            // The differing bytes, and their runs (offsets from `a`): the
            // first [`RUNS`] kept, the others counted.
            let mut runs: Vec<(usize, usize)> = Vec::new();
            let (mut differing, mut more, mut end, mut kept) = (0u64, 0u32, None::<usize>, false);
            for (i, _) in now.iter().zip(went).enumerate().filter(|(_, (x, y))| x != y) {
                differing += 1;
                if end.is_some_and(|e| i < e + RUN_GAP) {
                    if kept && let Some(run) = runs.last_mut() {
                        run.1 = i + 1;
                    }
                } else {
                    kept = runs.len() < RUNS;
                    if kept {
                        runs.push((i, i + 1));
                    } else {
                        more += 1;
                    }
                }
                end = Some(i + 1);
            }
            let first = runs.first().map_or(0, |r| r.0);
            let in_transient = (transient.0..transient.1).contains(&a);
            let part = if in_transient {
                "the transient pool"
            } else {
                regions.iter().find(|r| (r.from..r.to).contains(&a)).map_or("elsewhere in the heap", |r| r.name)
            };
            add(reads::DIFFER, 1);
            add(reads::DIFFER_BYTES, differing);
            add(reads::DIFFER_TRANSIENT, u64::from(in_transient));
            {
                let key = (asker, part, sent.queue, sent.held, late > 0);
                let mut by = READS_BY.lock().unwrap_or_else(|e| e.into_inner());
                match by.iter_mut().find(|(k, _)| *k == key) {
                    Some((_, n)) => {
                        n.0 += 1;
                        n.1 += differing;
                    }
                    None => by.push((key, (1, differing))),
                }
            }
            let said = say(a, b, part);
            let id = follow.add(a, &now, part, asker, sent, &runs, more, said);
            if said {
                let hex = |bytes: &[u8]| bytes[first..bytes.len().min(first + 16)].iter().map(|b| format!("{b:02x}")).collect::<String>();
                let places: Vec<String> = runs.iter().map(|&(x, y)| format!("+{x:#x} ({} bytes)", y - x)).collect();
                tracing::warn!(
                    "the fed graphics heap at a list's submission (frame {}, submission {} to the {} queue{}, {late} flips after \
                     its binds were recorded): the {:#x} bytes at {a:#x} in {part} that a {} of {} reads differ from what \
                     went up in {differing} bytes, in {} runs (bytes under {RUN_GAP} apart are one run), the first {}; at \
                     +{first:#x}: went up {}, there now {}; the ask was {len:#x} bytes at {address:#x}; {}",
                    crate::frame::current(),
                    sent.number,
                    queue_words(sent.queue),
                    if sent.held { ", a part held behind a wait and released" } else { "" },
                    b - a,
                    asker.0,
                    program_words(asker.1),
                    runs.len() + more as usize,
                    places.join(", "),
                    hex(went),
                    hex(&now),
                    match id {
                        Some(id) => format!("followed as range {id}"),
                        None => format!("not followed ({FOLLOW_MOST} are)"),
                    },
                );
            }
        }
    }
}

/// A host queue's name for the check's lines.
#[cfg(feature = "diagnostics")]
fn queue_words(queue: usize) -> &'static str {
    if queue == usize::MAX { "unknown" } else { crate::queues::name(queue) }
}

/// The diagnostics report's lines of the check ([`CHECKED`], [`READS`],
/// [`SETTLED`]), per frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    if !check_on() {
        return;
    }
    let [flips, bytes, pages, own] = CHECKED.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::debug!(
        "the fed graphics heap's check per frame: {flips:.2} flips checked, {bytes:.0} bytes of title memory differing \
         from what went up, in {pages:.1} pages of 4 KiB, {own:.0} of the bytes in the card's own ranges"
    );
    let r = READS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    let mut by = std::mem::take(&mut *READS_BY.lock().unwrap_or_else(|e| e.into_inner()));
    by.sort_unstable_by_key(|&(_, (ranges, _))| std::cmp::Reverse(ranges));
    let (named, rest) = by.split_at(by.len().min(reads::READERS_SAID));
    let mut readers: Vec<String> = named
        .iter()
        .map(|&(((who, program), part, queue, held, late), (ranges, bytes))| {
            format!(
                "a {who} of {} in {part}, {} queue{}{}: {ranges} ({bytes} bytes)",
                program_words(program),
                queue_words(queue),
                if held { ", released parts" } else { "" },
                if late { ", submitted after a flip since their recording" } else { "" },
            )
        })
        .collect();
    if !rest.is_empty() {
        readers.push(format!(
            "{} other readers: {} ({} bytes)",
            rest.len(),
            rest.iter().map(|(_, (n, _))| n).sum::<u64>(),
            rest.iter().map(|(_, (_, b))| b).sum::<u64>()
        ));
    }
    tracing::debug!(
        "the fed graphics heap's reads at lists' submissions per frame: {:.1} ranges ({:.2} MB) of binds compared with \
         what went up, {:.2} differing ({:.1} bytes), {:.2} of them in the transient pool; not compared: {:.1} asks with \
         no size, {:.1} of what the card writes or of a whole copy, {:.1} wider than {} bytes, {:.2} ranges cut for the \
         card's own memory, {:.2} not readable; differing since the last line, by reader (ranges, not per frame): [{}]; \
         said in full since the start {} (at most {} apart ones of each part between two lines)",
        r[reads::RANGES],
        r[reads::BYTES] / 1e6,
        r[reads::DIFFER],
        r[reads::DIFFER_BYTES],
        r[reads::DIFFER_TRANSIENT],
        r[reads::NO_SIZE],
        r[reads::KIND],
        r[reads::WIDE],
        reads::WIDEST,
        r[reads::OWN],
        r[reads::UNREAD],
        readers.join(", "),
        READS_SAID.lock().unwrap_or_else(|e| e.into_inner()).0.len(),
        reads::SAID_MOST,
    );
    READS_SAID.lock().unwrap_or_else(|e| e.into_inner()).1.clear();
    let settled = std::mem::take(&mut *SETTLED.lock().unwrap_or_else(|e| e.into_inner()));
    let settled: Vec<String> = settled
        .iter()
        .map(|&((part, late, held), n)| {
            format!(
                "{part}, lists submitted {}{}: before their flights landed {}/{}, after and before the next flip {}/{}, by \
                 flip {FOLLOW_FLIPS} {}/{}, not stated {}",
                if late { "after a flip since their recording" } else { "in the frame they were recorded in" },
                if held { ", released parts" } else { "" },
                n[0],
                n[1],
                n[2],
                n[3],
                n[4],
                n[5],
                n[6],
            )
        })
        .collect();
    tracing::debug!(
        "the fed graphics heap's differing ranges settled since the last line (ranges, not per frame), by the first \
         announcement after the submission that covered the first byte of their first run of differing bytes, the \
         same/other bytes as title memory held there at the submission: [{}]; {} differing ranges not followed",
        settled.join("; "),
        UNFOLLOWED.swap(0, Ordering::Relaxed),
    );
}

/// For the frame line, when the heap is fed: per frame, the copies queued
/// and their megabytes by [`Event`], the ranges refused and dropped, and
/// the microseconds announcements held the feed's lock. (What the copy
/// queue was sent, and the submissions put behind it: `crate::host`
/// `copy_line`.)
pub(crate) fn line(frames: f64) {
    META.debug_counts
        .store(tracing::enabled!(tracing::Level::DEBUG), Ordering::Relaxed);
    let c: [u64; 2 * EVENTS + 6] = std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    if !made() {
        return;
    }
    let n = |v: u64| v as f64 / frames;
    let mb = |v: u64| v as f64 / 1e6 / frames;
    let e = |event: Event| (n(c[2 * event as usize]), mb(c[2 * event as usize + 1]));
    let [w, f, r, k, t, m, p, i, l] = [
        Event::WriteBack,
        Event::Flip,
        Event::TransientRelease,
        Event::TransientKick,
        Event::TransientRetired,
        Event::Material,
        Event::RecordPool,
        Event::InstanceLists,
        Event::Layer,
    ]
    .map(e);
    tracing::debug!(
        "the fed graphics heap per frame: copies queued (MB) at cache write-backs {:.1} ({:.2}), the frame heaps' flip \
         {:.1} ({:.2}), transient releases {:.1} ({:.2}), transient kicks {:.1} ({:.2}), retired transient pages still held at an \
         enqueue {:.1} ({:.2}), the material constants {:.1} \
         ({:.2}), the record pool {:.1} ({:.2}), views' instance lists {:.1} ({:.2}), writes of ours {:.1} ({:.2}); ranges refused in the card's own \
         memory {:.2} ({:.3} MB), dropped before \
         the card buffer was made {:.2} ({:.3} MB); the feed's lock held by announcements {:.0} microseconds; reads of \
         title memory that faulted {:.2}",
        w.0,
        w.1,
        f.0,
        f.1,
        r.0,
        r.1,
        k.0,
        k.1,
        t.0,
        t.1,
        m.0,
        m.1,
        p.0,
        p.1,
        i.0,
        i.1,
        l.0,
        l.1,
        n(c[REFUSED]),
        mb(c[REFUSED + 1]),
        n(c[DROPPED]),
        mb(c[DROPPED + 1]),
        n(c[HELD_US]),
        n(c[FAULTED]),
    );
    #[cfg(feature = "diagnostics")]
    {
        let fh_w = DIAG_FH_AHEAD_WRITES.swap(0, Ordering::Relaxed);
        let fh_b = DIAG_FH_AHEAD_BYTES.swap(0, Ordering::Relaxed);
        if fh_w > 0 {
            tracing::debug!(
                "the fed graphics heap per frame: selective frame-ahead ReBAR writes {:.1} ({:.2} MB)",
                n(fh_w),
                mb(fh_b),
            );
        }
    }
    let (rebar_bytes, reclaimed_mib) = split_heap_stage0_stats();
    let (rebar_tiles, clwb_bytes, draw92_copies, turns_snaps, double_leave_saved, on256_sites) =
        contiguous_stage0_stats();
    let (tls_epoch_clean_skips, wc_sfences_elided, wc_sfences_emitted, rebar_direct_bytes, ipi_calls) =
        contiguous_ns3_2_1_stats();
    tracing::debug!(
        "mem_singletruth_heap: heapfeed_rebar_copy_bytes={rebar_bytes} \
         heapfeed_cards_own_reclaimed_mib={reclaimed_mib} (decommitted_mib={}, discarded_mib={})",
        CARDS_OWN_RECLAIMED_BYTES.load(Ordering::Relaxed) >> 20,
        CARDS_OWN_DISCARDED_BYTES.load(Ordering::Relaxed) >> 20,
    );
    tracing::debug!(
        "fn2_mem3_cointosser: contiguous_rebar_tiles={rebar_tiles} \
         contiguous_clwb_bytes={clwb_bytes} contiguous_draw92_copies={draw92_copies} \
         turns_snapshots={turns_snaps} granule_double_leave_saved={double_leave_saved} \
         on256_sites_patched={on256_sites} tls_epoch_clean_skips={tls_epoch_clean_skips} \
         wc_sfences_elided={wc_sfences_elided} wc_sfences_emitted={wc_sfences_emitted} \
         rebar_direct_bytes={rebar_direct_bytes} ipi_calls={ipi_calls}"
    );
    maybe_log_split_heap_stage0();
    lie_line(frames);
}

/// How the copies of the sends since the last line lie in the card buffer
/// ([`lie`]): sends, their copies; of the copies, sorted by where they go
/// in their send and each held against the furthest byte those before it
/// reach, those that begin before it, at it (and of these, those whose
/// upload piece also begins where that copy's ends), within [`LIE_NEAR`]
/// bytes behind it and those bytes, within [`LIE_CLOSE`] and those bytes,
/// and further.
static LIE: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
const LIE_NEAR: u64 = 64;
const LIE_CLOSE: u64 = 4096;

/// Counts how the copies of one send lie in the card buffer ([`LIE`]), for
/// what fewer and larger copies could be: copies that touch are one copy
/// if their upload pieces touch as well; copies with a gap between are one
/// only by a copy that writes the gap too.
fn lie(queued: &[Queued]) {
    let mut order: Vec<&Queued> = queued.iter().collect();
    order.sort_unstable_by_key(|q| q.at);
    let mut counts = [0u64; 10];
    (counts[0], counts[1]) = (1, order.len() as u64);
    // The copy before that reaches furthest.
    let mut reach: Option<&Queued> = None;
    for q in order {
        if let Some(r) = reach {
            let end = r.at + r.len;
            match q.at.checked_sub(end) {
                None => counts[2] += 1,
                Some(0) => {
                    counts[3] += 1;
                    let same_src = match (q.arena, r.arena) {
                        (Some(a), Some(b)) => a == b,
                        (None, None) => q.own_buffer == r.own_buffer,
                        _ => false,
                    };
                    counts[4] += u64::from(same_src && q.offset == r.offset + r.len);
                }
                Some(gap) if gap <= LIE_NEAR => (counts[5], counts[6]) = (counts[5] + 1, counts[6] + gap),
                Some(gap) if gap <= LIE_CLOSE => (counts[7], counts[8]) = (counts[7] + 1, counts[8] + gap),
                Some(_) => counts[9] += 1,
            }
            if q.at + q.len <= end {
                continue;
            }
        }
        reach = Some(q);
    }
    for (sum, n) in LIE.iter().zip(counts) {
        sum.fetch_add(n, Ordering::Relaxed);
    }
}

/// Behind [`line`], where sends were counted ([`lie`]).
fn lie_line(frames: f64) {
    let c = LIE.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    if c[0] == 0.0 {
        return;
    }
    tracing::info!(
        "the fed graphics heap's copies by where they lie (LARP_CARD_TIMES), per frame: {:.1} sends of {:.1} copies; sorted by where they go in their send, each against the furthest byte those before it reach: {:.1} begin          before it, {:.1} at it ({:.1} of them with their upload pieces touching too), {:.1} within {LIE_NEAR} bytes          behind it ({:.0} bytes between), {:.1} within {LIE_CLOSE} ({:.1} KB between), {:.1} further; the first of          each send and those further make {:.1} blocks",
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        c[5],
        c[6],
        c[7],
        c[8] / 1e3,
        c[9],
        c[0] + c[9],
    );
}

/// Whether copies wait for a submission ([`send`]).
pub(crate) fn queued() -> bool {
    QUEUED.0.load(Ordering::Acquire)
}

/// Sweep-line deduplication planner for overlapping staged fed-heap copies
/// (`W9C-8` / `04-jaxe 0d0dc76`): resolves each destination byte to the newest
/// covering write before recording D3D12 `CopyBufferRegion`s.
mod plan {
    use std::collections::BinaryHeap;

    #[derive(Default)]
    pub(super) struct Plan {
        starts: Vec<(u64, usize)>,
        /// Max-heap keyed by `(seq, index, end)` so newer `seq` always wins
        /// overlapping destination bytes without pre-sorting `Queued` entries by `seq`.
        active: BinaryHeap<(u64, usize, u64)>,
        pub(super) spans: Vec<Span>,
    }

    pub(super) struct Span {
        pub(super) index: usize,
        pub(super) at: u64,
        pub(super) len: u64,
    }

    impl Plan {
        pub(super) fn build(&mut self, n: usize, range: impl Fn(usize) -> (u64, u64, u64)) {
            self.starts.clear();
            self.active.clear();
            self.spans.clear();
            self.starts.extend((0..n).map(|i| (range(i).0, i)));
            self.starts.sort_unstable_by_key(|&(at, _)| at);
            let mut next = self.starts.iter().copied().peekable();
            let mut at = 0u64;
            loop {
                if self.active.is_empty() {
                    let Some(&(start, _)) = next.peek() else {
                        break;
                    };
                    at = start;
                }
                while let Some((_, i)) = next.next_if(|&(start, _)| start == at) {
                    let (_, len, seq) = range(i);
                    self.active.push((seq, i, at + len));
                }
                let Some(&(_, index, end)) = self.active.peek() else {
                    break;
                };
                if end <= at {
                    self.active.pop();
                    continue;
                }
                let until = next.peek().map_or(end, |&(start, _)| end.min(start));
                if let Some(last) = self.spans.last_mut()
                    && last.index == index
                    && last.at + last.len == at
                {
                    last.len += until - at;
                } else {
                    self.spans.push(Span { index, at, len: until - at });
                }
                at = until;
            }
        }
    }
}

#[inline(always)]
const fn resolve_uploads_enabled() -> bool {
    true
}

/// Drains queued fed-heap copies for submission `number` so `Host::submit`
/// can batch them with disjoint `small_send` copies in one `copy_send_refs` call.
/// Returns `(queued, arena_buffers, card_buffer, copy_gen)`; callers must call
/// [`copy_signaled`] with `copy_gen` and the signaled copy-queue fence value.
pub(crate) fn take_for_send(
    number: u64,
) -> Option<(Vec<Queued>, Vec<Option<ID3D12Resource>>, ID3D12Resource, u64)> {
    let has_lanes = FEED_LANES_COUNT.load(Ordering::Acquire) != 0;
    let (mut queued, queued_seqs, mut arenas, buffer, mut copy_gen, mut batch_mask, drain_epoch) = {
        let mut feed = feed();
        QUEUED.0.store(false, Ordering::Release);
        if feed.queued.is_empty() && !has_lanes {
            return None;
        }
        let drain_epoch = STAGING_EPOCH.fetch_xor(1, Ordering::AcqRel) & 1;
        let queued = std::mem::take(&mut feed.queued);
        let queued_seqs = std::mem::take(&mut feed.queued_seqs);
        let batch_mask = std::mem::replace(&mut feed.queued_mask, 0);
        let mut arenas: Vec<Option<ID3D12Resource>> = Vec::new();
        for q in &queued {
            feed.staging.taken(q.arena, number);
            if let Some(i) = q.arena {
                if arenas.len() <= i {
                    arenas.resize(i + 1, None);
                }
                if arenas[i].is_none() {
                    arenas[i] = feed.staging.arena_buffer(i).cloned();
                }
            }
        }
        let copy_gen = if !has_lanes && META.direct_ptr.load(Ordering::Relaxed) != 0 {
            let mask = if batch_mask != 0 {
                batch_mask
            } else {
                COPY_MASK_FH | COPY_MASK_OTHER
            };
            if mask & COPY_MASK_FH != 0 {
                COPY_FENCES.frame_heap_fence.store(u64::MAX, Ordering::Release);
            }
            if mask & COPY_MASK_OTHER != 0 {
                COPY_FENCES.other_fence.store(u64::MAX, Ordering::Release);
            }
            feed.in_send_mask |= mask;
            pack_copy_gen(
                mask,
                COPY_FENCES.frame_heap_gen.load(Ordering::Relaxed),
                COPY_FENCES.other_gen.load(Ordering::Relaxed),
            )
        } else {
            0
        };
        let heap = feed.heap.as_ref()?;
        (queued, queued_seqs, arenas, heap.shadow.buffer.clone(), copy_gen, batch_mask, drain_epoch)
    };
    // Wait ONLY for unlocked staging writers in `drain_epoch` (new writers land
    // in `drain_epoch ^ 1` and cannot starve `larp-submit`, with zero 1 ms sleep).
    wait_staging_epoch(drain_epoch);
    let mut lane_writes: Vec<LaneWrite> = Vec::new();
    if has_lanes {
        let cut_seq = FEED_SEQ.load(Ordering::SeqCst);
        let lanes = {
            let guard = FEED_LANES.lock().unwrap_or_else(|e| e.into_inner());
            guard.clone()
        };
        let mut released_arenas: Vec<usize> = Vec::new();
        let mut dead_lanes: Vec<usize> = Vec::new();
        for (idx, lane) in lanes.iter().enumerate() {
            lane.wait_below(cut_seq);
            let mut state = lane.state();
            if !state.writes.is_empty() {
                let mut keep = Vec::new();
                for w in state.writes.drain(..) {
                    if w.seq < cut_seq {
                        batch_mask |= w.mask;
                        lane_writes.push(w);
                    } else {
                        keep.push(w);
                    }
                }
                state.writes = keep;
            }
            released_arenas.append(&mut state.retired_arenas);
            let gone = lane.gone.load(Ordering::Acquire);
            if (!state.carved || gone)
                && let Some(block) = state.block.take()
            {
                released_arenas.push(block.arena);
            }
            state.carved = false;
            if gone && state.writes.is_empty() && state.block.is_none() && state.retired_arenas.is_empty() {
                dead_lanes.push(idx);
            }
        }
        if !dead_lanes.is_empty() {
            let mut guard = FEED_LANES.lock().unwrap_or_else(|e| e.into_inner());
            for idx in dead_lanes.into_iter().rev() {
                let target = &lanes[idx];
                guard.retain(|l| !Arc::ptr_eq(l, target));
            }
            FEED_LANES_COUNT.store(guard.len(), Ordering::Release);
        }
        if !lane_writes.is_empty() || !released_arenas.is_empty() || !queued.is_empty() {
            let mut feed = feed();
            for w in &lane_writes {
                feed.staging.shared(Some(w.arena));
                feed.staging.taken(Some(w.arena), number);
                if arenas.len() <= w.arena {
                    arenas.resize(w.arena + 1, None);
                }
                if arenas[w.arena].is_none() {
                    arenas[w.arena] = feed.staging.arena_buffer(w.arena).cloned();
                }
            }
            for arena in released_arenas {
                feed.staging.taken(Some(arena), number);
            }
            if (!queued.is_empty() || !lane_writes.is_empty())
                && META.direct_ptr.load(Ordering::Relaxed) != 0
            {
                let mask = if batch_mask != 0 {
                    batch_mask
                } else {
                    COPY_MASK_FH | COPY_MASK_OTHER
                };
                if mask & COPY_MASK_FH != 0 {
                    COPY_FENCES.frame_heap_fence.store(u64::MAX, Ordering::Release);
                }
                if mask & COPY_MASK_OTHER != 0 {
                    COPY_FENCES.other_fence.store(u64::MAX, Ordering::Release);
                }
                feed.in_send_mask |= mask;
                copy_gen = pack_copy_gen(
                    mask,
                    COPY_FENCES.frame_heap_gen.load(Ordering::Relaxed),
                    COPY_FENCES.other_gen.load(Ordering::Relaxed),
                );
            }
        }
    }
    let q_len = queued.len();
    let total = q_len + lane_writes.len();
    if total == 0 {
        return None;
    }
    debug_assert_eq!(q_len, queued_seqs.len());
    if crate::cardzones::times() {
        if !lane_writes.is_empty() {
            let mut all = Vec::with_capacity(total);
            all.extend(queued.iter().map(|q| (q.at, q.len, q.arena, q.offset)));
            all.extend(lane_writes.iter().map(|w| (w.at, w.len, Some(w.arena), w.offset)));
            // Only runs when `LARP_CARD_TIMES` diagnostic logging is enabled.
            let diag: Vec<Queued> = all
                .into_iter()
                .map(|(at, len, arena, offset)| Queued {
                    own_buffer: None,
                    offset,
                    arena,
                    at,
                    len,
                })
                .collect();
            lie(&diag);
        } else {
            lie(&queued);
        }
    }
    if total > 1 && resolve_uploads_enabled() {
        thread_local! {
            static PLAN: std::cell::RefCell<plan::Plan> = std::cell::RefCell::default();
        }
        queued = PLAN.with_borrow_mut(|p| {
            p.build(total, |i| {
                if i < q_len {
                    (queued[i].at, queued[i].len, queued_seqs[i])
                } else {
                    let w = &lane_writes[i - q_len];
                    (w.at, w.len, w.seq)
                }
            });
            p.spans
                .iter()
                .map(|span| {
                    if span.index < q_len {
                        let q = &queued[span.index];
                        Queued {
                            own_buffer: q.own_buffer.clone(),
                            offset: q.offset + (span.at - q.at),
                            arena: q.arena,
                            at: span.at,
                            len: span.len,
                        }
                    } else {
                        let w = &lane_writes[span.index - q_len];
                        Queued {
                            own_buffer: None,
                            offset: w.offset + (span.at - w.at),
                            arena: Some(w.arena),
                            at: span.at,
                            len: span.len,
                        }
                    }
                })
                .collect()
        });
    } else if lane_writes.len() == 1 {
        let w = lane_writes.pop().unwrap();
        queued.push(Queued {
            own_buffer: None,
            offset: w.offset,
            arena: Some(w.arena),
            at: w.at,
            len: w.len,
        });
    }
    coalesce_adjacent_queued(&mut queued);
    Some((queued, arenas, buffer, copy_gen))
}

/// Ahead of host submission `number`'s lists: every copy queued so far goes
/// to the copy queue (`Host::copy_send_refs`), in the order queued, the staging
/// pieces taken by `number`. The submission's queue goes behind them where
/// its lists are sent (`Host::behind_copies`).
pub(crate) fn send(host: &crate::host::Host, number: u64) {
    let Some((queued, arenas, buffer, copy_gen)) = take_for_send(number) else {
        return;
    };
    let copies: Vec<CopyRef<'_>> = queued.iter().map(|q| q.copy_to(&buffer, &arenas)).collect();
    host.copy_send_refs(number, &copies);
    drop(copies);
    let copy_fence_val = host.signal_copies();
    copy_signaled(copy_gen, copy_fence_val);
    // A buffer of its own is kept until this submission has finished (its
    // queue ran behind the copy); an arena's piece by its arena.
    let mut retired = Vec::new();
    for q in queued {
        if let Some(buf) = q.own_buffer
            && let Some(buf) = keep::keep(buf, number)
        {
            retired.push(buf);
        }
    }
    if !retired.is_empty() {
        crate::host::retire_release(0, retired);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staged_spans_match_sequential_writes() {
        let mut p = plan::Plan::default();
        let mut state = 17u32;
        let mut rand = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 16) as usize
        };
        for n in (0..128).cycle().take(512) {
            let mut reference = [None; 512];
            let mut actual = [None; 512];
            let mut copies = Vec::new();
            for index in 0..n {
                let start = rand() % 448;
                let len = rand() % 65;
                copies.push((start as u64, len as u64));
                for byte in 0..len {
                    reference[start + byte] = Some((index, byte));
                }
            }
            p.build(n, |i| (copies[i].0, copies[i].1, i as u64 + 1));
            let mut cursor = 0;
            for span in &p.spans {
                let (start, len) = copies[span.index];
                assert!(span.at >= cursor && span.len > 0);
                cursor = span.at + span.len;
                assert!(span.at >= start && cursor <= start + len);
                for at in span.at..cursor {
                    actual[at as usize] = Some((span.index, (at - start) as usize));
                }
            }
            assert_eq!(reference, actual);
        }
    }

    #[test]
    fn lasting_diff_tracks_cold_clean_dirty_merge_and_non64_tail() {
        let base = 0x2000_0000usize;
        let len = 32 * 1024 + 19; // unaligned tail (19 B)
        let mut src = vec![0x11u8; len];
        let mut shadow = lasting_diff::AlignedBuf64::from_slice(&src);

        // Clean pass yields zero spans and zero updates.
        let clean = lasting_diff::diff_against_shadow(base, base + len, &shadow, true, |at, dst| {
            let off = at - base;
            dst.copy_from_slice(&src[off..off + dst.len()]);
            true
        })
        .unwrap();
        assert!(clean.spans.is_empty());
        assert!(clean.line_updates.is_empty());
        assert!(clean.tail_update.is_none());

        // Dirty byte at offset 10 + offset 200 (gap <= 256 -> merges),
        // offset 2048 (gap > 256 -> separate), and unaligned tail byte.
        src[10] = 0xAA;
        src[200] = 0xBB;
        src[2048] = 0xCC;
        src[len - 1] = 0xDD;
        let dirty = lasting_diff::diff_against_shadow(base, base + len, &shadow, false, |at, dst| {
            let off = at - base;
            dst.copy_from_slice(&src[off..off + dst.len()]);
            true
        })
        .unwrap();
        // Shadow MUST remain untouched until `apply_plan_to_shadow` (retry safety!).
        assert_eq!(shadow[10], 0x11);
        assert_eq!(shadow[len - 1], 0x11);
        assert_eq!(
            dirty.spans,
            vec![
                (base, base + 256),
                (base + 2048, base + 2112),
                (base + 32 * 1024, base + len),
            ]
        );
        let mut dirty = dirty;
        lasting_diff::apply_plan_to_shadow(&mut shadow, &mut dirty);
        assert_eq!(&*shadow, src.as_slice());

        // Next pass is clean again.
        let after = lasting_diff::diff_against_shadow(base, base + len, &shadow, true, |at, dst| {
            let off = at - base;
            dst.copy_from_slice(&src[off..off + dst.len()]);
            true
        })
        .unwrap();
        assert!(after.spans.is_empty());

        // Verify `use_avx2=true` (256B unrolled) matches scalar across 4-line block edges.
        src[64 + 1] = 0x55;
        src[192 + 63] = 0x66;
        src[256 + 7] = 0x77;
        src[16 * 1024 + 128 + 3] = 0x88;
        let avx_plan = lasting_diff::diff_against_shadow(base, base + len, &shadow, true, |at, dst| {
            let off = at - base;
            dst.copy_from_slice(&src[off..off + dst.len()]);
            true
        })
        .unwrap();
        let sc_plan = lasting_diff::diff_against_shadow(base, base + len, &shadow, false, |at, dst| {
            let off = at - base;
            dst.copy_from_slice(&src[off..off + dst.len()]);
            true
        })
        .unwrap();
        assert_eq!(avx_plan.spans, sc_plan.spans);
        assert_eq!(avx_plan.line_updates.len(), sc_plan.line_updates.len());
        assert_eq!(avx_plan.dirty_bytes, sc_plan.dirty_bytes);

        // >75% dirty collapses to a single full span.
        for b in src.iter_mut() {
            *b ^= 0xFF;
        }
        let full = lasting_diff::diff_against_shadow(base, base + len, &shadow, true, |at, dst| {
            let off = at - base;
            dst.copy_from_slice(&src[off..off + dst.len()]);
            true
        })
        .unwrap();
        assert_eq!(full.spans, vec![(base, base + len)]);
        assert_eq!(full.sent_bytes, len);
        assert!(full.collapsed);
    }

    #[test]
    fn lasting_diff_slru_protects_hot_slot_and_caps_memory() {
        lasting_diff::cache_eviction_and_hot_protection_check();
    }

    #[test]
    fn lasting_diff_direct_avx2_matches_chunk_diff_and_forced_pages() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let len = 32 * 1024 + 128 + 19; // partial final 4K page + unaligned 19B tail
        let mut src = vec![0x22u8; len];
        let shadow = lasting_diff::AlignedBuf64::filled(0x22u8, len);
        let base = src.as_ptr() as usize;
        // Dirty lines across block, word (64-line = 4K), partial-page, and tail boundaries.
        src[10] = 0xAA;
        src[200] = 0xBB; // merges with line 0 (gap <= 256)
        src[4096 - 64 + 5] = 0xCC; // line 63
        src[4096 + 7] = 0xDD; // line 64 (page 1)
        src[32 * 1024 + 64 + 3] = 0xEE; // partial final page line
        src[len - 1] = 0x99; // unaligned tail
        // Force page 3 (12 KiB..16 KiB) despite identical bytes (B -> A soundness).
        let forced = vec![1u64 << 3];
        let mut direct = lasting_diff::diff_direct_avx2(base, base + len, &shadow, &forced, |at, dst| {
            let off = at - base;
            dst.copy_from_slice(&src[off..off + dst.len()]);
            true
        })
        .expect("direct plan");
        let chunk = lasting_diff::diff_against_shadow_forced(base, base + len, &shadow, &forced, true, |at, dst| {
            let off = at - base;
            dst.copy_from_slice(&src[off..off + dst.len()]);
            true
        })
        .expect("chunk plan");
        assert_eq!(direct.spans, chunk.spans);
        assert_eq!(direct.sent_bytes, chunk.sent_bytes);
        assert_eq!(direct.dirty_bytes, chunk.dirty_bytes);
        assert_eq!(direct.line_updates, chunk.line_updates);
        assert_eq!(direct.tail_update, chunk.tail_update);
        assert_eq!(direct.collapsed, chunk.collapsed);
        // Apply and verify exact convergence.
        let mut sh2 = lasting_diff::AlignedBuf64::from_slice(&shadow);
        lasting_diff::apply_plan_to_shadow(&mut sh2, &mut direct);
        assert_eq!(&*sh2, src.as_slice());
    }

    #[test]
    fn lasting_diff_partial_and_direct_writes_invalidate_overlap() {
        lasting_diff::partial_write_invalidates_and_never_drops_b_to_a_check();
    }

    #[test]
    fn whole_lasting_diff_preserves_plain_cpu_writes_skips_clean_and_handles_overlap() {
        let len = 32 * 1024 + 13; // 8 full 4 KiB pages + unaligned 13 B tail
        let mut live = vec![0x33u8; len];
        let mut gpu_mirror = vec![0x00u8; len];
        let mut shadow = lasting_diff::AlignedBuf64::from_slice(&live);
        let base = live.as_ptr() as usize;

        // 1. Cold seed copies 100% into GPU mirror.
        unsafe {
            let copied = space::write_diff_payload_to_wc(
                gpu_mirror.as_mut_ptr(),
                len,
                &[],
                None,
            );
            assert_eq!(copied, 0);
        }
        gpu_mirror.copy_from_slice(&shadow);

        // 2. Clean turn: 0 bytes copied, full range skipped.
        let clean = lasting_diff::diff_against_shadow_forced(
            base,
            base + len,
            &shadow,
            &[],
            true,
            |at, dst| {
                let off = at - base;
                dst.copy_from_slice(&live[off..off + dst.len()]);
                true
            },
        )
        .expect("clean diff");
        assert!(clean.spans.is_empty());
        assert!(clean.line_updates.is_empty());
        assert!(clean.tail_update.is_none());
        assert_eq!(clean.sent_bytes, 0);

        // 3. Plain CPU store (NO `clwb`, NO `forced_pages`) in page 2 + unaligned tail:
        //    must be detected and written into `gpu_mirror` while skipping untouched pages.
        live[2 * 4096 + 128 + 7] = 0xAB;
        live[len - 1] = 0xCD;
        let mut dirty = lasting_diff::diff_against_shadow_forced(
            base,
            base + len,
            &shadow,
            &[],
            true,
            |at, dst| {
                let off = at - base;
                dst.copy_from_slice(&live[off..off + dst.len()]);
                true
            },
        )
        .expect("plain cpu dirty diff");
        let copied = unsafe {
            space::write_diff_payload_to_wc(
                gpu_mirror.as_mut_ptr(),
                len,
                &dirty.line_updates,
                dirty.tail_update.as_ref(),
            )
        };
        assert_eq!(copied, 64 + 13);
        assert_eq!(gpu_mirror, live);
        lasting_diff::apply_plan_to_shadow(&mut shadow, &mut dirty);

        // 4. Overlapping invalidation marks forced 4 KiB page 5 despite identical bytes (B -> A).
        gpu_mirror[5 * 4096 + 16] = 0xEE; // simulate stale GPU byte before B -> A rollback
        let forced = vec![1u64 << 5];
        let mut overlap = lasting_diff::diff_against_shadow_forced(
            base,
            base + len,
            &shadow,
            &forced,
            true,
            |at, dst| {
                let off = at - base;
                dst.copy_from_slice(&live[off..off + dst.len()]);
                true
            },
        )
        .expect("forced overlap diff");
        let forced_cnt: usize = overlap
            .forced_snap
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum();
        assert_eq!(forced_cnt, 1);
        let forced_copied = unsafe {
            space::write_diff_payload_to_wc(
                gpu_mirror.as_mut_ptr(),
                len,
                &overlap.line_updates,
                overlap.tail_update.as_ref(),
            )
        };
        assert_eq!(forced_copied, 4096);
        assert_eq!(gpu_mirror[5 * 4096 + 16], 0x33, "forced page restored B -> A byte");
        assert!(forced_copied < len, "untouched pages remained skipped");
        lasting_diff::apply_plan_to_shadow(&mut shadow, &mut overlap);
        assert_eq!(&*shadow, live.as_slice());
    }

    #[test]
    fn lasting_diff_aligned_buf64_alignment_and_zero_len() {
        lasting_diff::aligned_buf64_check();
    }

    #[test]
    fn staged_spans_resolve_out_of_order_seq_and_same_offset_ties() {
        let mut p = plan::Plan::default();
        // Same-offset ties and overlapping ranges in arbitrary input order:
        // higher `seq` must win regardless of slice position.
        let entries = [
            (10u64, 20u64, 50u64), // newest among [10,30)
            (10u64, 20u64, 10u64), // oldest at same offset
            (15u64, 10u64, 70u64), // newest middle [15,25)
            (10u64, 5u64, 40u64),  // older than seq=50 at same offset
            (0u64, 12u64, 60u64),  // overrides [10,12) over seq=50
            (25u64, 10u64, 20u64), // older than seq=50 on [25,30), wins [30,35)
        ];
        let mut expected = [None; 40];
        let mut ordered: Vec<(usize, (u64, u64, u64))> = entries.into_iter().enumerate().collect();
        ordered.sort_unstable_by_key(|&(_, (_, _, seq))| seq);
        for (idx, (start, len, _)) in ordered {
            for b in 0..len {
                expected[(start + b) as usize] = Some((idx, b as usize));
            }
        }
        p.build(entries.len(), |i| entries[i]);
        let mut actual = [None; 40];
        let mut cursor = 0u64;
        for span in &p.spans {
            let (start, len, _) = entries[span.index];
            assert!(span.at >= cursor && span.len > 0);
            cursor = span.at + span.len;
            assert!(span.at >= start && cursor <= start + len);
            for at in span.at..cursor {
                actual[at as usize] = Some((span.index, (at - start) as usize));
            }
        }
        assert_eq!(expected, actual);

        // Randomized shuffled `seq` stress across 256 batches (incl. duplicate offsets).
        let mut state = 91u32;
        let mut rand = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 16) as usize
        };
        for n in (0..96).cycle().take(256) {
            let mut items = Vec::with_capacity(n);
            for seq in 0..n {
                let start = (rand() % 64) as u64 * 4;
                let len = (rand() % 49) as u64;
                items.push((start, len, seq as u64 + 1));
            }
            for i in (1..n).rev() {
                let j = rand() % (i + 1);
                items.swap(i, j);
            }
            let mut by_seq: Vec<(usize, (u64, u64, u64))> = items.iter().copied().enumerate().collect();
            by_seq.sort_unstable_by_key(|&(_, (_, _, seq))| seq);
            let mut ref_buf = [None; 320];
            for (idx, (start, len, _)) in by_seq {
                for b in 0..len {
                    ref_buf[(start + b) as usize] = Some((idx, b as usize));
                }
            }
            p.build(n, |i| items[i]);
            let mut got = [None; 320];
            let mut cur = 0u64;
            for span in &p.spans {
                let (start, len, _) = items[span.index];
                assert!(span.at >= cur && span.len > 0);
                cur = span.at + span.len;
                assert!(span.at >= start && cur <= start + len);
                for at in span.at..cur {
                    got[at as usize] = Some((span.index, (at - start) as usize));
                }
            }
            assert_eq!(ref_buf, got);
        }
    }

    #[test]
    fn direct_stripe_locks_cover_single_and_contended_stripes_without_deadlock() {
        {
            let _g1 = lock_single_stripe(0x1000);
        }
        {
            let _g2 = lock_single_stripe(0xF000);
            let _g3 = lock_single_stripe(0x1_F000);
        }
        // Contended futex stress across 4 threads on the same stripe.
        let counter = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut handles = Vec::new();
        for _ in 0..4 {
            let c = counter.clone();
            handles.push(std::thread::spawn(move || {
                for _ in 0..2000 {
                    let _g = lock_single_stripe(0x12_0000);
                    let cur = c.load(Ordering::Relaxed);
                    c.store(cur + 1, Ordering::Relaxed);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(counter.load(Ordering::Relaxed), 8000);
    }

    #[test]
    fn parse_lockless_direct_handles_default_and_falsy_values() {
        assert!(parse_lockless_direct(None));
        assert!(parse_lockless_direct(Some("1")));
        assert!(parse_lockless_direct(Some("true")));
        assert!(parse_lockless_direct(Some("yes")));
        assert!(parse_lockless_direct(Some("")));
        assert!(!parse_lockless_direct(Some("0")));
        assert!(!parse_lockless_direct(Some("false")));
        assert!(!parse_lockless_direct(Some("FALSE")));
        assert!(!parse_lockless_direct(Some(" off ")));
        assert!(!parse_lockless_direct(Some("No")));
        assert!(parse_direct_lasting_diff(None));
        assert!(parse_direct_lasting_diff(Some("1")));
        assert!(!parse_direct_lasting_diff(Some("0")));
        assert!(!parse_direct_lasting_diff(Some(" off ")));
        assert!(!parse_direct_lasting_diff(Some("false")));
        assert!(!parse_direct_lasting_diff(Some("No")));
    }

    #[test]
    fn route_contiguous_upper_skips_turns_owned_flip_and_keeps_non_fh_coherent() {
        let mut mem = vec![0u64; 0x100 / 8];
        let base = mem.as_mut_ptr() as usize;
        const COUNT_RVA: usize = 0x00;
        const CUR_RVA: usize = 0x10;
        const AT_RVA: usize = 0x40;
        const LASTING_RVA: usize = 0x80;
        const FH1: usize = 0x2000_0000;
        const FH2: usize = 0x2010_0000;
        const FH3: usize = 0x2020_0000;
        const LASTING: (usize, usize) = (0x2040_0000, 0x2000);
        mem[LASTING_RVA / 8] = LASTING.0 as u64;
        mem[LASTING_RVA / 8 + 1] = LASTING.1 as u64;
        mem[(AT_RVA / 8) + 1] = FH1 as u64;
        mem[(AT_RVA / 8) + 2] = FH2 as u64;
        mem[(AT_RVA / 8) + 3] = FH3 as u64;
        mem[(CUR_RVA / 8) + 1] = 0x1000;
        mem[(CUR_RVA / 8) + 2] = 0x800;
        mem[(CUR_RVA / 8) + 3] = 0x400;

        let t = turns::Turns::new(turns::TurnsLayout {
            base,
            count_rva: COUNT_RVA,
            frame_heaps_cur_rva: CUR_RVA,
            frame_heaps_at_rva: AT_RVA,
            lasting_rva: LASTING_RVA,
        });
        // SAFETY: `mem` outlives `t`.
        unsafe {
            assert_eq!(t.counts(), 1);
        }
        mem[(CUR_RVA / 8) + 1] = 0x2000;

        let mut copied: Vec<(Event, usize, usize)> = Vec::new();
        let record = |copied: &mut Vec<(Event, usize, usize)>, from: usize, to: usize, ev: Event| {
            route_contiguous_upper(from, to, ev, Some(&t), |a, n| {
                copied.push((ev, a, n));
                true
            });
        };

        // 1. Turns-owned FH1 Event::Flip is skipped (and grows snapshot cursor to 0x2000).
        record(&mut copied, FH1 + 0x1000, FH1 + 0x2000, Event::Flip);
        assert!(copied.is_empty(), "Turns-owned FH1 Flip must skip clwb_copy");

        // 2. Non-FH events inside upper split (Material, Transient*, RecordPool,
        //    InstanceLists, Layer, WriteBack outside FRAME_DONE) MUST still copy.
        for ev in [
            Event::Material,
            Event::TransientRelease,
            Event::TransientKick,
            Event::TransientRetired,
            Event::RecordPool,
            Event::InstanceLists,
            Event::Layer,
            Event::WriteBack,
        ] {
            let addr = 0x2060_0000;
            record(&mut copied, addr, addr + 256, ev);
        }
        assert_eq!(copied.len(), 8);
        copied.clear();

        // 3. Even Event::Flip outside FH1-FH3 MUST still copy.
        record(&mut copied, 0x2060_0000, 0x2060_0200, Event::Flip);
        assert_eq!(copied, vec![(Event::Flip, 0x2060_0000, 0x200)]);
        copied.clear();

        // 4. Inside FrameDoneGuard (`FRAME_DONE_COPIED`), covered WriteBack skips
        //    re-copy while uncovered tail and disjoint Material still copy.
        {
            let _g = FrameDoneGuard(FRAME_DONE_COPIED.get());
            FRAME_DONE_COPIED.set(Some([
                (FH1, FH1 + 0x2000),
                (FH2, FH2 + 0x800),
                (FH3, FH3 + 0x400),
                (LASTING.0, LASTING.0 + LASTING.1),
            ]));
            record(&mut copied, FH1, FH1 + 0x2000, Event::WriteBack);
            assert!(copied.is_empty(), "covered WriteBack inside FRAME_DONE orig must skip");
            record(&mut copied, FH1 + 0x1800, FH1 + 0x2400, Event::WriteBack);
            assert_eq!(copied, vec![(Event::WriteBack, FH1 + 0x2000, 0x400)]);
            copied.clear();
            record(&mut copied, 0x2060_0000, 0x2060_0100, Event::Material);
            assert_eq!(copied, vec![(Event::Material, 0x2060_0000, 0x100)]);
        }

        // 5. After guard drop, WriteBack copies again and draw92 dedup clears after 1 hit.
        copied.clear();
        record(&mut copied, FH1, FH1 + 0x100, Event::WriteBack);
        assert_eq!(copied, vec![(Event::WriteBack, FH1, 0x100)]);
        assert!(take_draw92_deduped(FH1, FH1 + 0x100, 0x1F00_0000));
        assert!(!take_draw92_deduped(FH1, FH1 + 0x100, 0x1F00_0000));

        // 6. Straddling draw92 dedup matches upper half `[rebar_end, end)`.
        LAST_CONTIG_CLWB_SPAN.set((1000, 1052));
        assert!(take_draw92_deduped(960, 1052, 1000));

        // 7. `subtract_covered_spans` preserves all 5 uncovered gaps across 4 spans.
        let mut out = [(0usize, 0usize); 5];
        let covered = [(100, 200), (300, 400), (500, 600), (700, 800)];
        assert_eq!(subtract_covered_spans(120, 180, &covered, &mut out), 0);
        let n = subtract_covered_spans(50, 850, &covered, &mut out);
        assert_eq!(&out[..n], &[(50, 100), (200, 300), (400, 500), (600, 700), (800, 850)]);

        // 8. Every upper-split write event outside FRAME_DONE routes through `CachedSplit::written_back_with`.
        let g = space::GRANULE as usize;
        let own = vec![0x22u8; 4 * g];
        let own_base = own.as_ptr() as usize;
        let split = space::CachedSplit::new(own_base, 4 * g);
        let mut routed_runs = Vec::new();
        for (idx, ev) in [
            Event::Material,
            Event::RecordPool,
            Event::Layer,
            Event::WriteBack,
        ]
        .into_iter()
        .enumerate()
        {
            let target = own_base + idx * g + 64;
            route_contiguous_upper(target, target + 92, ev, None, |a, len| {
                split.written_back_with(a, len, |off, n| routed_runs.push((off, n)))
            });
        }
        assert_eq!(routed_runs, vec![(64, 92), (g + 64, 92), (2 * g + 64, 92), (3 * g + 64, 92)]);

        // 9. `NS3-2.1` shadow-preservation invariant: `contiguous_write_upper` invalidates
        //    `lasting_diff` strictly inside the `copy_span` callback so covered `FRAME_DONE`
        //    `LASTING` `WriteBack`s never self-wipe the shadow, while uncovered/partial writes do.
        let mut invalidated: Vec<(usize, usize)> = Vec::new();
        {
            let _g = FrameDoneGuard(FRAME_DONE_COPIED.get());
            FRAME_DONE_COPIED.set(Some([
                (FH1, FH1 + 0x2000),
                (FH2, FH2 + 0x800),
                (FH3, FH3 + 0x400),
                (LASTING.0, LASTING.0 + LASTING.1),
            ]));
            route_contiguous_upper(LASTING.0, LASTING.0 + LASTING.1, Event::WriteBack, Some(&t), |a, n| {
                invalidated.push((a, a + n));
                true
            });
            assert!(invalidated.is_empty(), "covered LASTING WriteBack must never invalidate shadow");

            route_contiguous_upper(
                LASTING.0 + 0x1000,
                LASTING.0 + LASTING.1 + 0x400,
                Event::WriteBack,
                Some(&t),
                |a, n| {
                    invalidated.push((a, a + n));
                    true
                },
            );
            assert_eq!(invalidated, vec![(LASTING.0 + LASTING.1, LASTING.0 + LASTING.1 + 0x400)]);
        }
        invalidated.clear();
        route_contiguous_upper(LASTING.0 + 0x100, LASTING.0 + 0x200, Event::WriteBack, Some(&t), |a, n| {
            invalidated.push((a, a + n));
            true
        });
        assert_eq!(invalidated, vec![(LASTING.0 + 0x100, LASTING.0 + 0x200)]);
    }

    #[test]
    fn needs_stripe_lock_classifies_all_events_and_writeback_threshold() {
        let disjoint = [
            Event::Flip,
            Event::InstanceLists,
            Event::TransientRelease,
            Event::TransientKick,
            Event::TransientRetired,
        ];
        for event in disjoint {
            for len in [0usize, 64, 92, 16_384, 16_385, 65_536] {
                assert!(!needs_stripe_lock_with(event, len, true), "{event:?} len={len} should be lockless");
                assert!(needs_stripe_lock_with(event, len, false), "{event:?} len={len} must lock when disabled");
            }
        }

        // WriteBack: <= 16 KiB lockless, > 16 KiB locked.
        for len in [0usize, 1, 92, 4096, 8192, 16_384] {
            assert!(!needs_stripe_lock_with(Event::WriteBack, len, true), "WriteBack len={len} should be lockless");
            assert!(needs_stripe_lock_with(Event::WriteBack, len, false), "WriteBack len={len} must lock when disabled");
        }
        for len in [16_385usize, 32_768, 65_536, 1 << 20] {
            assert!(needs_stripe_lock_with(Event::WriteBack, len, true), "WriteBack len={len} must lock");
            assert!(needs_stripe_lock_with(Event::WriteBack, len, false), "WriteBack len={len} must lock when disabled");
        }

        // Shared/layered events always serialize via DIRECT_LOCKS.
        for event in [Event::Material, Event::RecordPool, Event::Layer] {
            for len in [0usize, 64, 92, 16_384, 16_385, 65_536] {
                assert!(needs_stripe_lock_with(event, len, true), "{event:?} len={len} must lock");
                assert!(needs_stripe_lock_with(event, len, false), "{event:?} len={len} must lock");
            }
        }

        // Verify `needs_stripe_lock` delegates to `lockless_direct_enabled()`.
        let all_events = [
            Event::WriteBack,
            Event::Flip,
            Event::TransientRelease,
            Event::TransientKick,
            Event::TransientRetired,
            Event::Material,
            Event::RecordPool,
            Event::InstanceLists,
            Event::Layer,
        ];
        let enabled = lockless_direct_enabled();
        for event in all_events {
            for len in [0usize, 92, 16_384, 16_385, 65_536] {
                assert_eq!(
                    needs_stripe_lock(event, len),
                    needs_stripe_lock_with(event, len, enabled),
                );
            }
        }
    }

    #[test]
    fn thread_direct_slot_alloc_reentrancy_in_flight_and_tls_drop_reuse() {
        assert_eq!(std::mem::align_of::<ThreadDirectSlot>(), 64);
        assert_eq!(std::mem::size_of::<ThreadDirectSlot>(), 64);
        assert!(!any_thread_slot_in_flight());

        // Thread A: allocate slot, verify stability, nested re-entrancy (`prev + 1` / `prev`),
        // `any_thread_slot_in_flight()`, and TLS drop cleanup.
        let idx_a = std::thread::spawn(|| {
            let idx = thread_direct_slot().expect("first thread should acquire a slot");
            assert!(idx < MAX_DIRECT_THREADS);
            assert_eq!(THREAD_DIRECT_SLOT_CACHE.get(), idx + 2);
            assert_eq!(thread_direct_slot(), Some(idx));
            assert!(DIRECT_SLOTS[idx].alive.load(Ordering::Acquire));
            assert!(DIRECT_SLOT_HIGH_WATER.load(Ordering::Acquire) > idx);
            assert!(!any_thread_slot_in_flight());

            let slot = &DIRECT_SLOTS[idx];
            // Outer direct write entry.
            let prev0 = slot.depth.load(Ordering::Relaxed);
            assert_eq!(prev0, 0);
            slot.depth.store(prev0 + 1, Ordering::Relaxed);
            std::sync::atomic::compiler_fence(Ordering::SeqCst);
            assert_eq!(slot.depth.load(Ordering::Acquire), 1);
            assert!(any_thread_slot_in_flight());

            // Nested re-entrant direct write entry.
            let prev1 = slot.depth.load(Ordering::Relaxed);
            assert_eq!(prev1, 1);
            slot.depth.store(prev1 + 1, Ordering::Relaxed);
            std::sync::atomic::compiler_fence(Ordering::SeqCst);
            assert_eq!(slot.depth.load(Ordering::Acquire), 2);
            assert!(any_thread_slot_in_flight());

            // Inner exit keeps outer in-flight visible.
            slot.depth.store(prev1, Ordering::Release);
            assert_eq!(slot.depth.load(Ordering::Acquire), 1);
            assert!(any_thread_slot_in_flight());

            // Outer exit clears in-flight.
            slot.depth.store(prev0, Ordering::Release);
            assert_eq!(slot.depth.load(Ordering::Acquire), 0);
            assert!(!any_thread_slot_in_flight());

            idx
        })
        .join()
        .unwrap();

        // After Thread A exits, TLS Drop must release its slot and clear depth.
        assert!(!DIRECT_SLOTS[idx_a].alive.load(Ordering::Acquire));
        assert_eq!(DIRECT_SLOTS[idx_a].depth.load(Ordering::Acquire), 0);
        assert!(!any_thread_slot_in_flight());

        // Thread B reuses Thread A's released slot while Thread C acquires a distinct
        // concurrent slot; verify cross-thread visibility after `FlushProcessWriteBuffers`.
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let handle_b = std::thread::spawn(move || {
            let idx_b = thread_direct_slot().expect("reused slot");
            let slot = &DIRECT_SLOTS[idx_b];
            let prev = slot.depth.load(Ordering::Relaxed);
            slot.depth.store(prev + 1, Ordering::Relaxed);
            std::sync::atomic::compiler_fence(Ordering::SeqCst);
            entered_tx.send(idx_b).unwrap();
            release_rx.recv().unwrap();
            slot.depth.store(prev, Ordering::Release);
            idx_b
        });

        let idx_b = entered_rx.recv().unwrap();
        assert_eq!(idx_b, idx_a, "exited thread's slot must be reused");

        #[cfg(windows)]
        unsafe {
            windows_sys::Win32::System::Threading::FlushProcessWriteBuffers();
        }
        assert!(any_thread_slot_in_flight());

        // Concurrent Thread C must get a distinct live slot while Thread B is alive.
        let idx_c = std::thread::spawn(|| {
            thread_direct_slot().expect("concurrent thread should acquire distinct slot")
        })
        .join()
        .unwrap();
        assert_ne!(idx_c, idx_b);
        assert!(!DIRECT_SLOTS[idx_c].alive.load(Ordering::Acquire));

        release_tx.send(()).unwrap();
        assert_eq!(handle_b.join().unwrap(), idx_b);
        assert!(!DIRECT_SLOTS[idx_b].alive.load(Ordering::Acquire));
        assert_eq!(DIRECT_SLOTS[idx_b].depth.load(Ordering::Acquire), 0);
        assert!(!any_thread_slot_in_flight());

        // Verify `SLOT_CACHE_NONE` (post-drop / overflow sentinel) returns `None` without touching slots.
        std::thread::spawn(|| {
            THREAD_DIRECT_SLOT_CACHE.set(SLOT_CACHE_NONE);
            assert_eq!(thread_direct_slot(), None);
        })
        .join()
        .unwrap();

        // Verify zero slot leaks across more sequential thread lifetimes than MAX_DIRECT_THREADS.
        for _ in 0..(MAX_DIRECT_THREADS + 16) {
            let idx = std::thread::spawn(|| {
                thread_direct_slot().expect("slot must recycle without leaking past MAX_DIRECT_THREADS")
            })
            .join()
            .unwrap();
            assert_eq!(idx, idx_a);
            assert!(!DIRECT_SLOTS[idx].alive.load(Ordering::Acquire));
        }
    }

    #[test]
    fn ns3_2_1_zero_ipi_dekker_epochs_and_rebar_split_guard() {
        // 1. Lower [0, 120 MiB) vs upper [120, 220 MiB) split classifier.
        let rebar_end = 0x1000_0000usize + space::REBAR_SPLIT_BYTES as usize;
        assert_eq!(
            classify_rebar_split_range(0x1000_0000, 0x1000_1000, rebar_end),
            (Some((0x1000_0000, 0x1000_1000)), None)
        );
        assert_eq!(
            classify_rebar_split_range(rebar_end, rebar_end + 0x1000, rebar_end),
            (None, Some((rebar_end, rebar_end + 0x1000)))
        );
        assert_eq!(
            classify_rebar_split_range(rebar_end - 64, rebar_end + 64, rebar_end),
            (Some((rebar_end - 64, rebar_end)), Some((rebar_end, rebar_end + 64)))
        );
        assert_eq!(classify_rebar_split_range(rebar_end, rebar_end, rebar_end), (None, None));

        // 2. Zero-IPI Dekker epoch guard blocks `wait_all_idle` until outer exit.
        let table = std::sync::Arc::new(space::TlsEpochTable::new());
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let t_writer = table.clone();
        let writer = std::thread::spawn(move || {
            let outer = t_writer.guard_dekker(Some(5));
            let inner = t_writer.guard_dekker(Some(5));
            assert!(t_writer.is_any_odd(None));
            entered_tx.send(()).unwrap();
            release_rx.recv().unwrap();
            drop(inner);
            assert!(t_writer.is_any_odd(None), "outer guard must stay odd after inner drop");
            drop(outer);
        });
        entered_rx.recv().unwrap();
        let t_wait = table.clone();
        let waiter = std::thread::spawn(move || t_wait.wait_all_idle(None));
        std::thread::sleep(std::time::Duration::from_millis(2));
        release_tx.send(()).unwrap();
        assert!(waiter.join().unwrap());
        writer.join().unwrap();
        assert!(!table.is_any_odd(None));

        // 3. Stage-0 tuple reports `ipi_calls == 0`.
        let (_, _, _, _, ipi_calls) = contiguous_ns3_2_1_stats();
        assert_eq!(ipi_calls, 0);
    }

    #[test]
    fn parse_selective_rebar_handles_default_and_falsy_values() {
        assert!(parse_selective_rebar(None));
        assert!(parse_selective_rebar(Some("1")));
        assert!(parse_selective_rebar(Some("true")));
        assert!(parse_selective_rebar(Some("yes")));
        assert!(parse_selective_rebar(Some("")));
        assert!(!parse_selective_rebar(Some("0")));
        assert!(!parse_selective_rebar(Some("false")));
        assert!(!parse_selective_rebar(Some("FALSE")));
        assert!(!parse_selective_rebar(Some(" off ")));
        assert!(!parse_selective_rebar(Some("No")));
    }

    #[test]
    fn selective_rebar_rejects_count_lt_3_and_cold_start_flips_lt_2() {
        let win = FrameHeapWindow::new();
        let sz = 0x10_0000usize; // 1 MiB per buffer
        // Before any publish: cold start rejected.
        assert!(!win.is_safe_ahead_range(0x1000_0000, 0x1000_1000, Event::WriteBack));

        // Slots with count < 3 (0, 1, 2) must NEVER be accepted even after >= 3 publishes.
        win.publish(&[(0x1000_0000, sz, 2), (0x2000_0000, sz, 1), (0x3000_0000, sz, 0)]);
        win.publish(&[(0x1010_0000, sz, 2), (0x2010_0000, sz, 1), (0x3010_0000, sz, 0)]);
        win.publish(&[(0x1020_0000, sz, 2), (0x2020_0000, sz, 1), (0x3020_0000, sz, 0)]);
        assert!(!win.is_safe_ahead_range(0x1020_0000, 0x1020_0100, Event::WriteBack));
        assert!(!win.is_safe_ahead_range(0x2020_0000, 0x2020_0100, Event::WriteBack));
        assert!(!win.is_safe_ahead_range(0x3020_0000, 0x3020_0100, Event::Flip));

        // Valid count == 3 cold-start progression:
        // Publish 1 (flips = 0): prev_rings empty -> rejected.
        win.publish(&[(0x4000_0000, sz, 3), (0x5000_0000, sz, 3), (0x6000_0000, sz, 3)]);
        assert!(!win.is_safe_ahead_range(0x4000_0000, 0x4000_1000, Event::WriteBack));
        // Publish 2 (flips = 1): prev_rings[1] still empty -> rejected.
        win.publish(&[(0x4010_0000, sz, 3), (0x5010_0000, sz, 3), (0x6010_0000, sz, 3)]);
        assert!(!win.is_safe_ahead_range(0x4010_0000, 0x4010_1000, Event::WriteBack));
        // Publish 3 (flips = 2): both prev_rings[0] and prev_rings[1] populated -> accepted!
        win.publish(&[(0x4020_0000, sz, 3), (0x5020_0000, sz, 3), (0x6020_0000, sz, 3)]);
        assert!(win.is_safe_ahead_range(0x4020_0000, 0x4020_1000, Event::WriteBack));
        assert!(win.is_safe_ahead_range(0x5020_0000, 0x5030_0000, Event::Flip));
        assert!(win.is_safe_ahead_range(0x602F_F000, 0x6030_0000, Event::WriteBack));
        // Empty or partially out-of-bounds range rejected.
        assert!(!win.is_safe_ahead_range(0x4020_1000, 0x4020_1000, Event::WriteBack));
        assert!(!win.is_safe_ahead_range(0x402F_F000, 0x4030_0001, Event::WriteBack));
        assert!(!win.is_safe_ahead_range(0x401F_FFFF, 0x4020_1000, Event::WriteBack));
    }

    #[test]
    fn selective_rebar_rejects_non_frame_heap_events_and_prev_ring_overlaps() {
        let win = FrameHeapWindow::new();
        let sz = 0x10_0000usize;
        // Frame 0 -> B0, Frame 1 -> B1, Frame 2 -> B2 (strictly disjoint 3-slot ring).
        win.publish(&[(0x4000_0000, sz, 3), (0x5000_0000, sz, 3), (0x6000_0000, sz, 3)]);
        win.publish(&[(0x4010_0000, sz, 3), (0x5010_0000, sz, 3), (0x6010_0000, sz, 3)]);
        win.publish(&[(0x4020_0000, sz, 3), (0x5020_0000, sz, 3), (0x6020_0000, sz, 3)]);

        // TransientPool / Material / RecordPool / InstanceLists / Layer MUST ALWAYS
        // be rejected during frame-ahead, even if their address happens to fall inside current!
        for forbidden in [
            Event::TransientRelease,
            Event::TransientKick,
            Event::TransientRetired,
            Event::Material,
            Event::RecordPool,
            Event::InstanceLists,
            Event::Layer,
        ] {
            assert!(
                !win.is_safe_ahead_range(0x4020_0000, 0x4020_1000, forbidden),
                "{forbidden:?} must NEVER bypass copy_queue during frame-ahead"
            );
        }

        // WriteBack/Flip inside prev_rings[0] (Frame N) or prev_rings[1] (Frame N-1) rejected.
        assert!(!win.is_safe_ahead_range(0x4010_0000, 0x4010_1000, Event::WriteBack));
        assert!(!win.is_safe_ahead_range(0x4000_0000, 0x4000_1000, Event::WriteBack));

        // If a flip fails to rotate (current repeats prev_rings[0]) or aliases prev_rings[1]
        // (e.g. a 2-buffered heap misreported as count=3), overlap check MUST reject!
        win.publish(&[(0x4020_0000, sz, 3), (0x5010_0000, sz, 3), (0x6000_0000, sz, 3)]);
        // Heap 1 repeated prev_rings[0] (0x4020_0000) -> rejected!
        assert!(!win.is_safe_ahead_range(0x4020_0000, 0x4020_1000, Event::WriteBack));
        // Heap 2 aliased prev_rings[1] (0x5010_0000) -> rejected!
        assert!(!win.is_safe_ahead_range(0x5010_0000, 0x5010_1000, Event::WriteBack));
        // Heap 3 rotated cleanly to B0 (0x6000_0000) while prev_rings holds [B2=0x6020_0000, B1=0x6010_0000] -> accepted!
        assert!(win.is_safe_ahead_range(0x6000_0000, 0x6000_1000, Event::WriteBack));
        assert!(win.is_safe_ahead_range(0x6000_0000, 0x6000_1000, Event::Flip));
    }

    #[test]
    fn split_copy_fences_keep_frame_heap_rebar_independent_of_transient_pool_dma() {
        let win = FrameHeapWindow::new();
        let sz = 0x10_0000usize;
        // Cold start: WriteBack conservatively touches both domains, TransientRelease touches OTHER only.
        assert_eq!(
            win.classify_fallback_domains(0x4000_0000, 0x4000_1000, Event::WriteBack),
            COPY_MASK_FH | COPY_MASK_OTHER
        );
        assert_eq!(
            win.classify_fallback_domains(0x3800_0000, 0x3801_0000, Event::TransientRelease),
            COPY_MASK_OTHER
        );

        // Populate all 3 buffers across 3 publishes (flips = 2).
        win.publish(&[(0x4000_0000, sz, 3), (0x5000_0000, sz, 3), (0x6000_0000, sz, 3)]);
        win.publish(&[(0x4010_0000, sz, 3), (0x5010_0000, sz, 3), (0x6010_0000, sz, 3)]);
        win.publish(&[(0x4020_0000, sz, 3), (0x5020_0000, sz, 3), (0x6020_0000, sz, 3)]);

        // Pure Frame Heap 1-3 writes classify as COPY_MASK_FH only.
        assert_eq!(
            win.classify_fallback_domains(0x4020_0000, 0x4020_4000, Event::WriteBack),
            COPY_MASK_FH
        );
        assert_eq!(
            win.classify_fallback_domains(0x5000_0000, 0x5000_4000, Event::Flip),
            COPY_MASK_FH
        );
        // TransientPool, Material, RecordPool, InstanceLists, and gpupool WriteBack outside
        // Frame Heaps 1-3 classify as COPY_MASK_OTHER only.
        assert_eq!(
            win.classify_fallback_domains(0x3800_0000, 0x3801_0000, Event::TransientRelease),
            COPY_MASK_OTHER
        );
        assert_eq!(
            win.classify_fallback_domains(0x3900_0000, 0x3900_0100, Event::Material),
            COPY_MASK_OTHER
        );
        assert_eq!(
            win.classify_fallback_domains(0x3950_0000, 0x3950_4000, Event::WriteBack),
            COPY_MASK_OTHER
        );
        // A range spanning a Frame Heap boundary touches BOTH domains.
        assert_eq!(
            win.classify_fallback_domains(0x3FFF_F000, 0x4000_1000, Event::Layer),
            COPY_MASK_FH | COPY_MASK_OTHER
        );

        // Verify pack/unpack and split fence independence in `apply_copy_signaled`:
        // TransientPool (`COPY_MASK_OTHER`) batch signaled at fence 42 updates ONLY `other_fence`,
        // leaving `fh_fence == 0` (idle for Frame Heap 1-3 direct ReBAR writes!).
        let fh_fence = AtomicU64::new(0);
        let other_fence = AtomicU64::new(u64::MAX);
        let mut in_send = COPY_MASK_OTHER;
        let mut last_signaled = [0u64, 0u64];
        let packed_other = pack_copy_gen(COPY_MASK_OTHER, 17, 5);
        assert_eq!(unpack_copy_gen(packed_other), (COPY_MASK_OTHER, 17, 5));
        apply_copy_signaled(
            &fh_fence,
            &other_fence,
            17,
            5,
            0,
            &mut in_send,
            &mut last_signaled,
            packed_other,
            42,
        );
        assert_eq!(fh_fence.load(Ordering::Acquire), 0);
        assert_eq!(other_fence.load(Ordering::Acquire), 42);
        assert_eq!(in_send, 0);

        // A stale `copy_signaled` for an older generation must NOT overwrite a newer
        // `u64::MAX` barrier in that domain, while updating `last_signaled`.
        fh_fence.store(u64::MAX, Ordering::SeqCst);
        in_send |= COPY_MASK_FH;
        let packed_fh_old = pack_copy_gen(COPY_MASK_FH, 18, 5);
        apply_copy_signaled(
            &fh_fence,
            &other_fence,
            19, // newer fallback bumped FH gen to 19!
            5,
            0,
            &mut in_send,
            &mut last_signaled,
            packed_fh_old,
            50,
        );
        assert_eq!(fh_fence.load(Ordering::Acquire), u64::MAX);
        assert_eq!(other_fence.load(Ordering::Acquire), 42);
        assert_eq!(last_signaled[0], 50);

        // Matching generation clears `in_send` and publishes the signaled fence value.
        let packed_fh_new = pack_copy_gen(COPY_MASK_FH, 19, 5);
        apply_copy_signaled(
            &fh_fence,
            &other_fence,
            19,
            5,
            0,
            &mut in_send,
            &mut last_signaled,
            packed_fh_new,
            55,
        );
        assert_eq!(fh_fence.load(Ordering::Acquire), 55);
        assert_eq!(other_fence.load(Ordering::Acquire), 42);
        assert_eq!(in_send, 0);
    }

    #[test]
    fn arm_fallback_fence_elides_redundant_ipis() {
        let fence = AtomicU64::new(42);
        let epoch = AtomicU64::new(10);

        // First transition (< UNFLUSHED -> UNFLUSHED) must request exactly ONE IPI (`1`).
        assert_eq!(arm_fallback_fence(&fence, &epoch, true), 1);
        assert_eq!(fence.load(Ordering::Acquire), FENCE_BLOCKED_UNFLUSHED);
        assert_eq!(epoch.load(Ordering::Acquire), 11);

        // Concurrent caller while first IPI is in flight gets `2` (wait, no second IPI).
        assert_eq!(arm_fallback_fence(&fence, &epoch, true), 2);
        assert_eq!(epoch.load(Ordering::Acquire), 12);

        // First caller completes IPI and promotes UNFLUSHED -> FLUSHED.
        assert!(
            fence
                .compare_exchange(FENCE_BLOCKED_UNFLUSHED, FENCE_BLOCKED_FLUSHED, Ordering::Release, Ordering::Relaxed)
                .is_ok()
        );

        // All subsequent announcements while FLUSHED take the wait-free `0` path (ZERO IPIs!).
        for _ in 0..100 {
            assert_eq!(arm_fallback_fence(&fence, &epoch, true), 0);
        }
        assert_eq!(fence.load(Ordering::Acquire), FENCE_BLOCKED_FLUSHED);

        // After `copy_signaled` clears the fence back to a signaled value, the next
        // fallback transitions `< UNFLUSHED -> UNFLUSHED` again (`1`).
        fence.store(99, Ordering::Release);
        assert_eq!(arm_fallback_fence(&fence, &epoch, true), 1);
        assert_eq!(fence.load(Ordering::Acquire), FENCE_BLOCKED_UNFLUSHED);
    }

    #[test]
    fn copy_gen_ahead_barrier_distinguishes_disjoint_frame_heaps() {
        // Non-ReBAR fallback (`0`) conservatively requires ahead barrier.
        assert!(copy_gen_needs_ahead_barrier(0));
        // Strictly verified 3-buffered Frame Heap 1-3 (`COPY_MASK_FH` only) skips whole-frame stall.
        let fh_only = pack_copy_gen(COPY_MASK_FH, 12, 7);
        assert!(!copy_gen_needs_ahead_barrier(fh_only));
        // Any `COPY_MASK_OTHER` (TransientPool/Material/RecordPool) requires ahead barrier.
        let other_only = pack_copy_gen(COPY_MASK_OTHER, 12, 8);
        assert!(copy_gen_needs_ahead_barrier(other_only));
        let both = pack_copy_gen(COPY_MASK_FH | COPY_MASK_OTHER, 13, 8);
        assert!(copy_gen_needs_ahead_barrier(both));
    }

    #[test]
    fn card_owned_snapshot_into_reuses_capacity_inline_and_overflow() {
        let mut buf = Vec::with_capacity(16);
        buf.push((0xdead, 0xbeef));
        let ptr = buf.as_ptr();
        let cap = buf.capacity();

        // Inline path (<= CARDS_OWN_INLINE_CAP): clears stale entries, merges/sorts, reuses buffer.
        cards_own(&[(0x3000, 0x4000), (0x1000, 0x2000), (0x2000, 0x2500)]);
        card_owned_snapshot_into(&mut buf);
        assert_eq!(buf, vec![(0x1000, 0x2500), (0x3000, 0x4000)]);
        assert_eq!(buf.as_ptr(), ptr);
        assert_eq!(buf.capacity(), cap);
        assert_eq!(card_owned_snapshot(), buf);

        // Overflow path (> CARDS_OWN_INLINE_CAP): falls back to `CARDS_OWN` RwLock, still reuses buffer.
        let many: Vec<(usize, usize)> = (0..CARDS_OWN_INLINE_CAP + 4)
            .map(|i| (0x10_0000 + i * 0x2000, 0x10_0000 + i * 0x2000 + 0x1000))
            .collect();
        let expected: Vec<(u64, u64)> = many.iter().map(|&(a, b)| (a as u64, b as u64)).collect();
        cards_own(&many);
        card_owned_snapshot_into(&mut buf);
        assert_eq!(buf, expected);
        assert_eq!(buf.as_ptr(), ptr);
        assert_eq!(buf.capacity(), cap);
        assert_eq!(card_owned_snapshot(), expected);

        // Empty restore.
        cards_own(&[]);
        card_owned_snapshot_into(&mut buf);
        assert!(buf.is_empty());
        assert_eq!(buf.as_ptr(), ptr);
    }

    #[test]
    fn stripe_batch_and_cache_line_layout_invariants() {
        assert_eq!(std::mem::align_of::<ReadMostlyMeta>(), 64);
        assert_eq!(std::mem::align_of::<AlignedQueued>(), 64);
        assert_eq!(std::mem::align_of::<CopyFences>(), 64);
        assert_eq!(std::mem::align_of::<CardsOwnMeta>(), 64);
        let meta_line = std::ptr::addr_of!(META) as usize >> 6;
        let queued_line = std::ptr::addr_of!(QUEUED) as usize >> 6;
        let fences_line = std::ptr::addr_of!(COPY_FENCES) as usize >> 6;
        let own_line = std::ptr::addr_of!(CARDS_OWN_META) as usize >> 6;
        assert_ne!(meta_line, queued_line);
        assert_ne!(meta_line, fences_line);
        assert_ne!(queued_line, fences_line);
        assert_ne!(own_line, queued_line);

        for shift in [DIRECT_STRIPE_SHIFT_4K, DIRECT_STRIPE_SHIFT_16K] {
            let stripe_bytes = 1usize << shift;
            // High stripe block disjoint from other unit tests (indices 1500..1532).
            let base = 1500 * stripe_bytes + 123;

            // Multi-stripe uncontended run caps at `MAX_STRIPE_BATCH`.
            let end = base + (MAX_STRIPE_BATCH + 3) * stripe_bytes;
            let (s0, c0, e0) = lock_stripe_run_with_shift(base, end, shift);
            assert_eq!(s0, 1500);
            assert_eq!(c0, MAX_STRIPE_BATCH);
            assert_eq!(e0, (1500 + MAX_STRIPE_BATCH) * stripe_bytes);
            unlock_stripe_run(s0, c0);

            // Contended middle stripe stops cleanly without deadlock or double-locking.
            let held = lock_single_stripe_with_shift((1500 + 2) * stripe_bytes, shift);
            let (s1, c1, e1) = lock_stripe_run_with_shift(base, base + 6 * stripe_bytes, shift);
            assert_eq!(s1, 1500);
            assert_eq!(c1, 2);
            assert_eq!(e1, (1500 + 2) * stripe_bytes);
            unlock_stripe_run(s1, c1);
            drop(held);

            // Wrap-around across `DIRECT_STRIPES - 1 -> 0` stops before wrapping.
            let wrap_base = (DIRECT_STRIPES - 2) * stripe_bytes + 17;
            let wrap_end = (DIRECT_STRIPES + 3) * stripe_bytes + 99;
            let (sw, cw, ew) = lock_stripe_run_with_shift(wrap_base, wrap_end, shift);
            assert_eq!(sw, DIRECT_STRIPES - 2);
            assert_eq!(cw, 2);
            assert_eq!(ew, DIRECT_STRIPES * stripe_bytes);
            unlock_stripe_run(sw, cw);
            let (sw2, cw2, ew2) = lock_stripe_run_with_shift(ew, wrap_end, shift);
            assert_eq!(sw2, 0);
            assert_eq!(cw2, 4);
            assert_eq!(ew2, wrap_end);
            unlock_stripe_run(sw2, cw2);

            // `copy_chunked_with_shift` byte fidelity across single-stripe and multi-stripe unaligned buffers.
            let len = MAX_STRIPE_BATCH * stripe_bytes + 13_579;
            let src: Vec<u8> = (0..len).map(|i| ((i * 97 + 19) & 0xFF) as u8).collect();
            let mut dst = vec![0xCCu8; len];
            let a = src.as_ptr() as usize;
            copy_chunked_with_shift(a, dst.as_mut_ptr() as usize, a, a + 100, shift);
            assert_eq!(&dst[..100], &src[..100]);
            assert_eq!(dst[100], 0xCC);
            copy_chunked_with_shift(a, dst.as_mut_ptr() as usize, a + 17, a + len - 11, shift);
            assert_eq!(&dst[17..len - 11], &src[17..len - 11]);
            assert_eq!(dst[len - 11], 0xCC);
        }
    }

    #[test]
    fn frame_heap_window_hot_line_layout_and_disjoint_seq() {
        assert_eq!(std::mem::align_of::<FrameHeapWindow>(), 64);
        assert!(std::mem::offset_of!(FrameHeapWindow, seq) < 64);
        assert!(std::mem::offset_of!(FrameHeapWindow, ready) < 64);
        assert!(std::mem::offset_of!(FrameHeapWindow, disjoint_mask) < 64);
        assert!(
            std::mem::offset_of!(FrameHeapWindow, current)
                + std::mem::size_of::<[[AtomicUsize; 2]; FRAME_HEAP_SLOTS]>()
                <= 64
        );
        assert!(std::mem::offset_of!(FrameHeapWindow, prev_rings) >= 64);

        let win = FrameHeapWindow::new();
        // Publish 3 disjoint rotations (flips -> 2 => ready).
        win.publish(&[(0x1000_0000, 0x10000, 3)]);
        assert_eq!(win.is_safe_ahead_range_seq(0x1000_0000, 0x1000_0100, Event::WriteBack), None);
        win.publish(&[(0x1001_0000, 0x10000, 3)]);
        assert_eq!(win.is_safe_ahead_range_seq(0x1001_0000, 0x1001_0100, Event::WriteBack), None);
        win.publish(&[(0x1002_0000, 0x10000, 3)]);
        assert_eq!(win.disjoint_mask.load(Ordering::Relaxed), 1);
        let s = win
            .is_safe_ahead_range_seq(0x1002_0000, 0x1002_0100, Event::WriteBack)
            .expect("disjoint WriteBack accepted");
        assert_eq!(s & 1, 0);
        assert_eq!(win.is_safe_ahead_range_seq(0x1002_0000, 0x1002_0100, Event::TransientRelease), None);

        // Partial overlap with previous ring clears `disjoint_mask` bit 0, rejects the
        // overlapping slice, and still allows the strictly disjoint tail slice via fallback.
        win.publish(&[(0x1002_8000, 0x10000, 3)]);
        assert_eq!(win.disjoint_mask.load(Ordering::Relaxed), 0);
        assert_eq!(win.is_safe_ahead_range_seq(0x1002_8000, 0x1002_9000, Event::WriteBack), None);
        let s2 = win
            .is_safe_ahead_range_seq(0x1003_0000, 0x1003_1000, Event::WriteBack)
            .expect("disjoint tail accepted");
        assert_ne!(s2, s);
    }

    #[test]
    fn meta_hot_line_packs_cards_own_and_fh_writeback_bypasses_stripe_locks() {
        // Entire ReadMostlyMeta (including cards_own envelope mirror) stays in ONE 64B line.
        assert_eq!(std::mem::size_of::<ReadMostlyMeta>(), 64);
        assert_eq!(std::mem::align_of::<ReadMostlyMeta>(), 64);

        // `cards_own` updates `META`'s envelope mirror atomically.
        cards_own(&[(0x5000_0000, 0x5010_0000), (0x5020_0000, 0x5030_0000)]);
        assert!(outside_cards_own_envelope(0x4FFF_0000, 0x5000_0000));
        assert!(outside_cards_own_envelope(0x5030_0000, 0x5040_0000));
        assert!(!outside_cards_own_envelope(0x5008_0000, 0x5009_0000));
        assert!(!outside_cards_own_envelope(0x5015_0000, 0x5016_0000));
        cards_own(&[]);
        assert!(outside_cards_own_envelope(0x5008_0000, 0x5009_0000));

        // Disjoint Frame Heap 1–3 bulk `WriteBack > 16 KiB` skips `DIRECT_LOCKS`
        // while `gpupool` `WriteBack > 16 KiB`, `RecordPool`, `Material`, `Layer`,
        // or any write after `layer_seen == true` continues to serialize.
        let win = FrameHeapWindow::new();
        let sz = 0x20_0000usize;
        win.publish(&[(0x6000_0000, sz, 3), (0x6100_0000, sz, 3), (0x6200_0000, sz, 3)]);
        assert!(win.contains_current(0x6000_0000, 0x6010_0000));
        assert!(win.contains_current(0x6101_0000, 0x6120_0000));
        assert!(!win.contains_current(0x601F_0000, 0x6020_0001));
        assert!(!win.contains_current(0x7000_0000, 0x7010_0000));

        // Inside Frame Heap 1–3, lockless=true, layer_seen=false -> NO stripe locks!
        assert!(!needs_stripe_lock_for_range_with(
            Event::WriteBack,
            0x6000_0000,
            0x6010_0000,
            true,
            false,
            false,
            &win,
        ));
        // Already known in FH (selective frame-ahead) -> NO stripe locks!
        assert!(!needs_stripe_lock_for_range_with(
            Event::WriteBack,
            0x7000_0000,
            0x7010_0000,
            true,
            true,
            false,
            &win,
        ));
        // Outside Frame Heap 1–3 (`gpupool` bulk WriteBack > 16 KiB) -> MUST lock!
        assert!(needs_stripe_lock_for_range_with(
            Event::WriteBack,
            0x7000_0000,
            0x7010_0000,
            true,
            false,
            false,
            &win,
        ));
        // Once `layer_seen == true`, Frame Heap bulk WriteBack conservatively locks again.
        assert!(needs_stripe_lock_for_range_with(
            Event::WriteBack,
            0x6000_0000,
            0x6010_0000,
            true,
            true,
            true,
            &win,
        ));
        // When `lockless == false`, always locks.
        assert!(needs_stripe_lock_for_range_with(
            Event::WriteBack,
            0x6000_0000,
            0x6010_0000,
            false,
            true,
            false,
            &win,
        ));
        // RecordPool / Material / Layer ALWAYS lock even if address happens to match.
        for ev in [Event::RecordPool, Event::Material, Event::Layer] {
            assert!(needs_stripe_lock_for_range_with(ev, 0x6000_0000, 0x6000_1000, true, true, false, &win));
        }

        // Double-buffered (`count == 2`) Frame Heap 1–3 is excluded from 2-frame-ahead
        // selective ReBAR (`is_safe_ahead_range`), yet still bypasses `DIRECT_LOCKS`
        // for disjoint bulk `WriteBack > 16 KiB` via `all_current`.
        let win2 = FrameHeapWindow::new();
        win2.publish(&[(0x8000_0000, sz, 2), (0x8100_0000, sz, 3)]);
        assert!(win2.contains_current(0x8000_0000, 0x8010_0000));
        assert!(win2.contains_current(0x8100_0000, 0x8110_0000));
        assert_eq!(win2.is_safe_ahead_range_seq(0x8000_0000, 0x8010_0000, Event::WriteBack), None);
        assert!(!needs_stripe_lock_for_range_ex(
            Event::WriteBack,
            0x8000_0000,
            0x8010_0000,
            true,
            false,
            false,
            (0, 0),
            &win2,
        ));

        // Transient-pool bulk `WriteBack > 16 KiB` bypasses `DIRECT_LOCKS` unless
        // overlapped by `layer_wrote`.
        let transient = (0x9000_0000, 0x9100_0000);
        assert!(!needs_stripe_lock_for_range_ex(
            Event::WriteBack,
            0x9001_0000,
            0x9005_0000,
            true,
            false,
            false,
            transient,
            &win2,
        ));
        assert!(needs_stripe_lock_for_range_ex(
            Event::WriteBack,
            0x9001_0000,
            0x9005_0000,
            true,
            false,
            true,
            transient,
            &win2,
        ));
        assert!(needs_stripe_lock_for_range_ex(
            Event::WriteBack,
            0x90FF_0000,
            0x9101_0000,
            true,
            false,
            false,
            transient,
            &win2,
        ));
    }

    #[test]
    fn heapfeed_4k_stripe_and_tls_feed_lanes_flag_parsers() {
        assert!(parse_heapfeed_4k_stripe(None));
        assert!(parse_heapfeed_4k_stripe(Some("1")));
        assert!(!parse_heapfeed_4k_stripe(Some("0")));
        assert!(!parse_heapfeed_4k_stripe(Some("off")));
        assert!(!parse_heapfeed_4k_stripe(Some("false")));
        assert!(!parse_heapfeed_4k_stripe(Some("no")));
        assert!(parse_tls_feed_lanes(None));
        assert!(parse_tls_feed_lanes(Some("1")));
        assert!(!parse_tls_feed_lanes(Some("0")));
        assert!(!parse_tls_feed_lanes(Some("off")));
    }

    #[test]
    fn tls_feed_lane_drain_orders_by_seq_and_releases_idle_or_gone_blocks() {
        let mut buf = vec![0u8; LANE_BLOCK_BYTES as usize];
        let lane = Arc::new(FeedLane::new());
        {
            let mut st = lane.state();
            st.block = Some(LaneBlock {
                arena: 7,
                base_offset: 0,
                base_ptr: buf.as_mut_ptr(),
                used: 32,
                cap: buf.len(),
            });
            st.carved = true;
            st.writes.push(LaneWrite { seq: 50, arena: 7, offset: 0, at: 0, len: 16, mask: 1 });
            st.writes.push(LaneWrite { seq: 10, arena: 7, offset: 16, at: 0, len: 16, mask: 2 });
        }
        {
            let mut lanes = FEED_LANES.lock().unwrap_or_else(|e| e.into_inner());
            lanes.push(Arc::clone(&lane));
        }
        let prev_seq = FEED_SEQ.fetch_max(100, Ordering::SeqCst);
        assert!(prev_seq < 100);
        // First drain takes writes (sorted later by caller) and clears `carved`, keeping active block.
        let (mut writes, released, mask) = drain_feed_lanes_for_test();
        writes.sort_unstable_by_key(|(seq, _)| *seq);
        let my_writes: Vec<_> = writes.into_iter().filter(|(_, q)| q.arena == Some(7)).collect();
        assert_eq!(my_writes.len(), 2);
        assert_eq!(my_writes[0].0, 10);
        assert_eq!(my_writes[1].0, 50);
        assert_eq!(mask & 3, 3);
        assert!(!released.contains(&7));

        // Second drain with `carved == false` releases the idle block arena.
        let (_, released2, _) = drain_feed_lanes_for_test();
        assert!(released2.contains(&7));

        let mut lanes = FEED_LANES.lock().unwrap_or_else(|e| e.into_inner());
        lanes.retain(|l| !Arc::ptr_eq(l, &lane));
    }

    #[test]
    fn split_heap_cards_own_reclaim_math_and_span_coalescing() {
        // Strictly interior 64 KiB pages only; partial edges are excluded.
        assert_eq!(interior_cards_own_64k(0x10_1000, 0x11_F000, 0x10_0000, 0x20_0000), None);
        assert_eq!(
            interior_cards_own_64k(0x10_1000, 0x13_F000, 0x10_0000, 0x20_0000),
            Some((0x11_0000, 0x13_0000))
        );
        // Clamped strictly inside `[heap_start, heap_end)`.
        assert_eq!(
            interior_cards_own_64k(0x0E_0000, 0x22_0000, 0x10_0000, 0x20_0000),
            Some((0x10_0000, 0x20_0000))
        );
        assert_eq!(interior_cards_own_64k(0x12_0000, 0x12_0000, 0x10_0000, 0x20_0000), None);

        // Adjacent and overlapping direct ReBAR spans coalesce into one burst.
        let merged = coalesce_adjacent_spans(vec![
            (0x4000, 0x5000),
            (0x1000, 0x2000),
            (0x2000, 0x3000),
            (0x2800, 0x3800),
            (0x6000, 0x6000),
        ]);
        assert_eq!(merged, vec![(0x1000, 0x3800), (0x4000, 0x5000)]);

        // Adjacent same-arena Queued DMA copies coalesce in place; gaps/different arenas stay separate.
        let mut q = vec![
            Queued { own_buffer: None, offset: 0, arena: Some(1), at: 100, len: 64 },
            Queued { own_buffer: None, offset: 64, arena: Some(1), at: 164, len: 32 },
            Queued { own_buffer: None, offset: 128, arena: Some(1), at: 228, len: 16 }, // gap
            Queued { own_buffer: None, offset: 144, arena: Some(2), at: 244, len: 16 }, // other arena
        ];
        coalesce_adjacent_queued(&mut q);
        assert_eq!(q.len(), 3);
        assert_eq!((q[0].offset, q[0].at, q[0].len), (0, 100, 96));
        assert_eq!((q[1].offset, q[1].at, q[1].len), (128, 228, 16));
        assert_eq!((q[2].arena, q[2].len), (Some(2), 16));
    }

    static L0_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn layer_wrote_locks_once_before_first_fill_only_for_graphics_heap() {
        let _guard = L0_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        struct MetaGuard {
            hooked: bool,
            not_fed: bool,
            range0: u64,
            range1: u64,
            layer_in_fed: bool,
            env0: usize,
            env1: usize,
        }
        impl Drop for MetaGuard {
            fn drop(&mut self) {
                META.range[1].store(self.range1, Ordering::Release);
                META.range[0].store(self.range0, Ordering::Release);
                META.not_fed.store(self.not_fed, Ordering::Release);
                META.hooked.store(self.hooked, Ordering::Release);
                META.layer_in_fed_heap.store(self.layer_in_fed, Ordering::Release);
                WRITEBACK_REGIONS.layer_env[0].store(self.env0, Ordering::Release);
                WRITEBACK_REGIONS.layer_env[1].store(self.env1, Ordering::Release);
            }
        }
        let _restore = MetaGuard {
            hooked: META.hooked.load(Ordering::Relaxed),
            not_fed: META.not_fed.load(Ordering::Relaxed),
            range0: META.range[0].load(Ordering::Relaxed),
            range1: META.range[1].load(Ordering::Relaxed),
            layer_in_fed: META.layer_in_fed_heap.load(Ordering::Relaxed),
            env0: WRITEBACK_REGIONS.layer_env[0].load(Ordering::Relaxed),
            env1: WRITEBACK_REGIONS.layer_env[1].load(Ordering::Relaxed),
        };

        const HEAP: usize = 0x0000_5F00_0000_0000;
        const LEN: usize = 1 << 20;
        META.hooked.store(false, Ordering::Release);
        META.not_fed.store(false, Ordering::Release);
        META.range[0].store(0, Ordering::Release);
        META.range[1].store(0, Ordering::Release);
        META.layer_in_fed_heap.store(false, Ordering::Release);
        WRITEBACK_REGIONS.layer_env[0].store(usize::MAX, Ordering::Release);
        WRITEBACK_REGIONS.layer_env[1].store(0, Ordering::Release);

        let took_lock = |at: usize, len: usize| {
            let seen = std::rc::Rc::new(std::cell::Cell::new(false));
            let flag = seen.clone();
            moment::at(moment::Moment::LayerBeforeLock, move || flag.set(true));
            layer_wrote(at, len);
            seen.get()
        };

        // Feed off: never takes lock.
        assert!(!took_lock(HEAP, 512));

        // Feed on, range unknown: locks ONLY when [at, at+len) meets the reserved graphics heap.
        META.hooked.store(true, Ordering::Release);
        crate::regions::reserved(HEAP, LEN, 0x2000, 0x27, 0x2004, false);
        for (at, len) in [(HEAP - 512, 512), (HEAP + LEN, 512), (HEAP + 512, 0)] {
            assert!(!took_lock(at, len), "must skip lock for {at:#x}+{len:#x}");
        }
        for (at, len) in [(HEAP - 511, 512), (HEAP, 512), (HEAP + LEN - 1, 512)] {
            assert!(took_lock(at, len), "must lock once for {at:#x}+{len:#x}");
        }

        // Concurrent first fill holding `FEED.lock()`: writer blocks until `fill()`
        // publishes `META.range` and drops the lock, then observes the published range.
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let fill_lock = feed();
        let writer = std::thread::spawn(move || {
            moment::at(moment::Moment::LayerBeforeLock, move || {
                entered_tx.send(()).unwrap();
            });
            layer_wrote(HEAP + 0x100, 64);
            done_tx.send(()).unwrap();
        });
        entered_rx.recv().unwrap();
        assert!(
            done_rx.recv_timeout(std::time::Duration::from_millis(80)).is_err(),
            "layer_wrote must block on FEED.lock() during in-flight first fill"
        );
        META.range[0].store(HEAP as u64, Ordering::Release);
        META.range[1].store((HEAP + LEN) as u64, Ordering::Release);
        drop(fill_lock);
        done_rx.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
        writer.join().unwrap();
        assert!(META.layer_in_fed_heap.load(Ordering::Acquire));
        assert_eq!(WRITEBACK_REGIONS.layer_env[0].load(Ordering::Acquire), HEAP + 0x100);
        assert_eq!(WRITEBACK_REGIONS.layer_env[1].load(Ordering::Acquire), HEAP + 0x140);
    }

    #[test]
    fn contiguous_stage0_snapshot_tracks_dirty_range_whole_fh_and_sfences() {
        let _ = space::flush_wc_if_dirty();
        let before = contiguous_stage0_snapshot();
        space::record_clwb_event_tls(true, 184);
        space::record_draw92_op_tls(false, 92);
        space::record_rebar_direct_op_tls(4096, true);
        space::record_whole_fh_bytes(65536);
        assert!(space::flush_wc_if_dirty());
        let after = contiguous_stage0_snapshot();
        assert!(after.whole_fh_bytes >= before.whole_fh_bytes + 65536);
        assert!(after.dirty_range_bytes >= before.dirty_range_bytes + 184 + 92 + 4096 + 65536);
        assert!(after.clwb_sfences >= before.clwb_sfences + 1);
    }

    /// As long as nothing goes, each range is tried once before any is tried
    /// again; and a small one among big ones goes in as many flips at most.
    #[test]
    fn every_missed_range_gets_its_turn() {
        for n in 1..12usize {
            let turns = n.div_ceil(FAILS_A_FLIP);
            let ranges: Vec<_> = (0..n).map(|i| (10 * i, 10 * i + 5)).collect();
            for next in 0..10 * n + 1 {
                let (mut at, mut tried) = (next, Vec::new());
                for flip in 1..=turns {
                    let before = tried.len();
                    let rest = tried_again(ranges.clone(), &mut at, |from, _| {
                        tried.push(from);
                        false
                    });
                    let now = tried.len() - before;
                    assert_eq!(
                        (now, rest.len()),
                        (n.min(FAILS_A_FLIP), n - now),
                        "flip {flip}: bounded, and none is lost"
                    );
                }
                let mut once = tried[..n].to_vec();
                once.sort_unstable();
                assert_eq!(
                    once,
                    ranges.iter().map(|r| r.0).collect::<Vec<_>>(),
                    "{n} ranges from {next}: {tried:?}"
                );
            }
            for small in 0..n {
                let (mut at, mut left, mut flips) = (0, ranges.clone(), 0);
                while left.contains(&ranges[small]) {
                    let mut kept = Vec::new();
                    let rest = tried_again(left, &mut at, |from, to| {
                        let goes = from == ranges[small].0;
                        if !goes {
                            kept.push((from, to));
                        }
                        goes
                    });
                    kept.extend(rest);
                    left = crate::shadow::joined(kept);
                    flips += 1;
                    assert!(flips <= turns, "{small} of {n} waits past flip {flips}");
                }
                assert_eq!(left.len(), n - 1);
            }
        }
        // With upload memory there is no limit.
        let rest = tried_again((0..99).map(|i| (10 * i, 10 * i + 5)).collect(), &mut 0, |_, _| true);
        assert!(rest.is_empty());
    }

    #[test]
    fn missed_queue_coalesces_and_sets_any_flag() {
        let _ = MISSED.lock().unwrap_or_else(|e| e.into_inner()).drain(..);
        ANY_MISSED.store(false, Ordering::Release);
        missed([(0x3000, 0x4000), (0x1000, 0x2000), (0x2000, 0x3000)]);
        assert!(ANY_MISSED.load(Ordering::Acquire));
        let drained = {
            let mut kept = MISSED.lock().unwrap_or_else(|e| e.into_inner());
            ANY_MISSED.store(false, Ordering::Release);
            crate::shadow::joined(std::mem::take(&mut *kept))
        };
        assert_eq!(drained, vec![(0x1000, 0x4000)]);
        assert!(!ANY_MISSED.load(Ordering::Acquire));
    }
}
