//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: write
//! watching, or read-only guards on physical-page views), all of it where
//! neither works. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! Root views of the engine's size are taken exactly that far, whole
//! (`crate::rootsize`, `Shadow::take_exact`).
//! The rules about ranges shaders write are the same there.
//!
//! The copy-back of what shaders wrote runs on a thread of its own (the
//! relay), beside the submitting thread and outside the submission lock;
//! `crate::host::late` says what it does (it is off in the timing run;
//! what follows is not). So a copy keeps:
//!
//! - the ranges shaders may be writing are counted per submission
//!   ([`Flights`]): a range two flights declared stays closed to refreshes
//!   until both have been copied back;
//! - the merge of what the card wrote never stores into memory the card
//!   may be writing ([`merge_piece`]): what it learns goes into title
//!   memory and into the copy's reference (the snapshot, or the CPU's side
//!   of a copy in the card's memory), under that reference's lock. Into
//!   title memory it stores only the bytes the card changed: the title's
//!   threads may be writing the bytes between them ([`store_runs`]);
//! - what goes up to a copy in the card's memory is numbered
//!   ([`card_dirty`]), so that a merge can tell the title's bytes the card
//!   had not received from bytes the card wrote.
//!
//! The table of title buffers' lock, and the lock of the uploads waiting
//! ([`first_sends`]), protect what they hold; a host call that makes memory
//! is made with no such lock held, since the frame's threads wait for
//! them, and its result is stored under the lock with the entry looked up
//! again ([`lookup`], [`owned_upload`], `crate::staging`).
//!
//! shortcut: only the ranges draws are known to read are brought up to
//! date (vertex and index buffer views, constant buffers in tables, root
//! descriptors, buffer views in tables); buffers read through directly
//! indexed heaps keep what their first use copied.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{HostList, host};
pub(crate) mod cold_skip;
pub(crate) mod radix;
pub(crate) mod wide_small;

use crate::watch::PAGE;

/// Zero-sized 64-byte alignment marker used to isolate write-hot fields of
/// [`Shadow`] onto distinct cache lines without wasting an extra trailing line.
#[repr(C, align(64))]
struct Align64;

/// Immutable per-shadow classification bits + precomputed hot predicates
/// packed into a single CL0 byte (`Shadow::hot_flags`, offset 56).
const FLAG_FED: u8 = 1 << 0;
const FLAG_OWNED: u8 = 1 << 1;
const FLAG_TAKEN: u8 = 1 << 2;
const FLAG_PIECES: u8 = 1 << 3;
const FLAG_WINDOW: u8 = 1 << 4;
const FLAG_HAS_GATHER: u8 = 1 << 5;
/// Precomputed `owned && !has_gather` for single-instruction [`Shadow::only_held`].
const FLAG_ONLY_HELD: u8 = 1 << 6;
/// Precomputed `!direct.is_null() || ((uploaded.is_some() || taken) && !fed && !pieces && !has_gather)`
/// for single-instruction [`Shadow::tracks_inflight`].
const FLAG_TRACKS_INFLIGHT: u8 = 1 << 7;

#[allow(clippy::too_many_arguments)]
#[inline(always)]
const fn pack_hot_flags(
    fed: bool,
    owned: bool,
    taken: bool,
    pieces: bool,
    window: bool,
    has_gather: bool,
    has_direct: bool,
    has_uploaded: bool,
) -> u8 {
    let only_held = owned && !has_gather;
    let tracks_inflight = has_direct || ((has_uploaded || taken) && !fed && !pieces && !has_gather);
    (fed as u8)
        | ((owned as u8) << 1)
        | ((taken as u8) << 2)
        | ((pieces as u8) << 3)
        | ((window as u8) << 4)
        | ((has_gather as u8) << 5)
        | ((only_held as u8) << 6)
        | ((tracks_inflight as u8) << 7)
}

/// A title buffer's host copy.
///
/// Laid out as `#[repr(C, align(64))]` so:
/// - `ArcInner<Shadow>`'s refcounts (`0..16 B`) sit on their own preceding cache
///   line (never false-shared with `Shadow`'s read-mostly CL0/CL1).
/// - CL0 (`0..64 B`) packs EVERY hot read-mostly bind/tracking field: `buffer`,
///   `gpu`, `start`, `len`, `direct`, `uploaded`, `base: u32`, `slot_len: u32`,
///   packed `hot_flags` (`only_held` / `tracks_inflight` / `fed` / `owned` /
///   `taken` / `pieces` / `window` / `has_gather`), `mapped`, `skip_taken`,
///   `wb_l0`, `needs_zero`, `unzeroed`, and write-once `direct_ready`.
/// - CL1 (`64..128 B`) holds secondary read-mostly metadata (`data`, `fed_direct`,
///   `readback`, `host_shape`, `watched`) with ZERO hot runtime writes.
/// - Write-hot atomic groups (`held_lists`, submission/fence stamps, direct
///   upload state incl. `tail_zeroed`, usage counters) each occupy a dedicated
///   64-byte cache line.
/// - `buffer` stays first so D3D12 placed resources still drop before `slab`,
///   `_owned_slab`, `card`, and `lines`.
#[repr(C, align(64))]
pub(crate) struct Shadow {
    // --- CL0 (0..64 B): immutable / write-once bind, slab & tracking hot fields ---
    pub(crate) buffer: ID3D12Resource,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// When [`Shadow::uploaded_copy`] (`bufobj`) is backed by a `GPU_UPLOAD`
    /// ReBAR heap (standalone or `DIRECT_SLABS`) or AMD APU UMA `CUSTOM
    /// WRITE_BACK L0`, its persistent CPU mapping at `self.base` so safe
    /// updates write directly without staging buffer allocation or copy-queue traffic.
    direct: *mut u8,
    /// Of such a copy: a buffer object the CPU writes and the GPU only
    /// reads (`crate::bufobj`). Shaped as the copy of memory the GPU owns,
    /// but its truth is title memory, whose bytes go up to it at its first
    /// use and at each close of a write lock on it.
    uploaded: Option<Arc<crate::bufobj::Object>>,
    /// Byte offset of this shadow inside `buffer` (`0` for standalone buffers,
    /// `1536`-byte aligned inside `8 MiB` small-buffer slabs). Fits in `u32`.
    base: u32,
    /// Sub-allocated slab slot capacity in bytes (`0` for standalone buffers,
    /// `<= 96 KiB` for slabs). Packed beside `base` in CL0 so `is_slab()` and
    /// `room()` never spill to CL1.
    slot_len: u32,
    /// Immutable classification bits (`FLAG_*`) + precomputed `FLAG_ONLY_HELD`
    /// and `FLAG_TRACKS_INFLIGHT` predicates computed once at construction.
    hot_flags: u8,
    /// `buffer` is in the card's memory and `data` maps it there
    /// (write-combined, over the bus): the CPU writes it and must not read
    /// it ([`WINDOW_MAPPED_MOST`]).
    mapped: bool,
    /// For a loose window clamped clear of taken buffers (`#392`): skip any
    /// later-taken sub-ranges in [`Shadow::copy`] so title-memory mirrors never
    /// read stale bytes inside a taken buffer.
    skip_taken: bool,
    /// True only when `self.direct` maps an AMD APU UMA `CUSTOM WRITE_BACK L0`
    /// buffer (CPU-cached system RAM safe to read/diff via [`diff_copy_wb`];
    /// always `false` for discrete `GPU_UPLOAD` WC heaps).
    wb_l0: bool,
    /// Recycled non-virgin slab slot for `owned_copy` that requires a GPU zero-fill
    /// if no initial title-memory upload overwrites it.
    needs_zero: bool,
    /// Backing memory was placed in a recycled card heap (not guaranteed zeroed, `#5119`):
    /// its first upload must zero the tail `[len .. host_shape().0]` and OOM must fall back
    /// to a committed zeroed buffer instead of publishing an unfilled copy.
    unzeroed: bool,
    /// False while `lookup()` is completing `Upload::First` directly into
    /// `self.direct`; set `true` once on publication and read-only thereafter
    /// (kept in CL0 beside `direct` so `lookup()` checks stay in one cache line).
    direct_ready: AtomicBool,
    _cl0_pad: u8,

    // --- CL1 (64..128 B): secondary read-mostly metadata (zero hot writes) ---
    data: *mut u8,
    /// When [`Shadow::fed_copy`] is backed by a `GPU_UPLOAD` ReBAR heap, its
    /// persistent write-combined CPU mapping for direct `heapfeed::written`
    /// copies (kept separate from `self.data`, which remains null so no
    /// readback/refresh path ever reads WC VRAM).
    fed_direct: *mut u8,
    /// Of a taken buffer's copy: a readback object (`crate::copyback`),
    /// whose ranges the lists declare written are copied back into title
    /// memory behind their submission.
    readback: Option<Arc<crate::copyback::readbacks::Readback>>,
    /// `buffer`'s bytes and creation flags, asked of the host once
    /// ([`Shadow::host_shape`]).
    host_shape: std::sync::OnceLock<(u64, windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS)>,
    /// Whether the memory is write-watched: unknown, yes, no, or guarded view.
    watched: AtomicU8,

    // --- CL2 (128..192 B): recording/retirement hold counter ---
    _cl_held: Align64,
    /// Number of `HostList`s currently holding this `direct` shadow in
    /// `Deferred::copies_held` (from recording until GPU retirement & clear).
    held_lists: AtomicU32,

    // --- CL3 (192..256 B): submission & per-queue reader fence stamps (`V4-B4b`) ---
    _cl_submit: Align64,
    /// Highest submission number that referenced this tracked buffer shadow
    /// (including a submission currently being prepared in `Host::submit`, before
    /// `send_groups`). Covers `direct` shadows plus non-direct `uploaded`/`taken`
    /// shadows; direct CPU writes run only when `held_lists == 0`,
    /// `HEAP_PASS_UNSUBMITTED == 0`, `last_sub <= submissions().1`,
    /// `queued_copies == 0`, and `last_copy_sub <= submissions().1`.
    last_sub: AtomicU64,
    /// Highest submission number already submitted to a host GPU queue and
    /// finalized via [`Shadow::note_read_fence`] or [`Shadow::note_unfenced_submitted`].
    /// Kept separate from [`Shadow::last_sub`] so `Host::small_and_heap_send`
    /// (which executes on `COPY_FRAME` *before* `this_submission`) does not
    /// self-classify against the submission currently being prepared.
    submitted_sub: AtomicU64,
    /// Highest submission number whose exact per-queue host fences have been
    /// recorded into [`Shadow::last_fence`] (`V4-B4b`).
    last_fence_sub: AtomicU64,
    /// Highest submission number stamped without a finalized per-queue fence
    /// (e.g. `rt_at` async RT-build submissions, open-lock `object_written_at_submit`,
    /// or slab/readback `PreBatch` uploads); while `> finished`, `inflight_read`
    /// fails closed to [`InflightRead::Ahead`].
    unfenced_sub: AtomicU64,
    /// Highest `[GRAPHICS, COMPUTE]` host fence values signalled behind tracked
    /// submissions that held this shadow (`Release`-ordered before `last_fence_sub`).
    last_fence: [AtomicU64; 2],
    /// True once this `direct` shadow has been placed in a descriptor-heap
    /// `HeapPassSpans::direct_bufobjs` list. Shadows never placed in a heap
    /// (`VB`/`IB`/`CBV`/root views/direct-bound taken rings) are fully guarded
    /// by `held_lists` + `last_sub` and do not need the global
    /// `HEAP_PASS_UNSUBMITTED` gate.
    in_heap_spans: AtomicBool,

    // --- CL4 (256..320 B): direct upload & copy-queue synchronization ---
    _cl_direct: Align64,
    /// Serializes `Upload::First`, `direct_bufobj_upload`, and `OWNED_SENDS`
    /// enqueue for this `direct` shadow (lock order: `direct_lock` -> `OWNED_SENDS`).
    direct_lock: Mutex<()>,
    /// Highest submission number that queued a graphics-queue upload (`PreBatch`
    /// for slabs/readbacks) into this `direct` shadow; direct CPU writes must
    /// wait until this submission completes (`last_copy_sub <= submissions().1`).
    last_copy_sub: AtomicU64,
    /// Copy-queue fence value signaled behind the latest copy-queue DMA for a
    /// standalone `direct` shadow (`0` = idle, `u64::MAX` = drained from
    /// `OWNED_SENDS` and not yet signaled). Lets direct writes resume within
    /// `<0.2 ms` of copy-queue completion instead of waiting ~20-30 ms for a
    /// graphics submission fence.
    last_copy_fence: AtomicU64,
    /// Last fresh `watch::writes_fresh` asking number synced for `>= 128 KiB`
    /// direct `bufobj` shadows (both `wb_l0` and discrete ReBAR `GPU_UPLOAD`),
    /// with high 2 bits holding the full-rewrite backoff streak.
    watch_since: AtomicU64,
    /// Number of queued staging/copy-queue uploads currently pending in
    /// `OWNED_SENDS` for this `direct` shadow (prevents newer direct writes from
    /// being overwritten by an older queued copy).
    queued_copies: AtomicU32,
    /// For an `unzeroed` copy: whether the tail zero-fill has already been
    /// queued/written. Isolated on CL4 alongside `direct_lock`/`watch_since` so
    /// direct uploads never dirty CL0/CL1 read-mostly lines.
    tail_zeroed: AtomicBool,

    // --- CL5 (320..384 B): relaxed usage & diagnostics counters ---
    _cl_counters: Align64,
    /// When the copy was last asked for (`crate::host::moment`): a window
    /// outside buffers nothing asked for in a while, and nothing holds, is
    /// let go ([`let_go_idle`]).
    used: AtomicU64,
    /// Last frame stamp (`frame + 1`) when an unwatched copy was refreshed in
    /// `HostList::heap_pass_refresh` (`Shadow::whole_due`, OceanDrive `740f0a7`).
    whole_at: AtomicU64,
    /// The frame a title buffer's copy was last asked for in (for the
    /// count of small copies asked for per frame, [`SMALL`]).
    seen: AtomicU64,
    /// Asks for the copy that gave no length (root views: they read from
    /// their address to the copy's end, whatever lies there).
    unsized_asks: AtomicU64,
    /// The lowest and highest title address asked for in the copy (a
    /// window is 4 MiB whatever was asked: measured for the memory line).
    asked: [AtomicU64; 2],

    // --- CL6+ (384..): cold read-only backing guards & drop-ordered resources ---
    _cl_cold_ro: Align64,
    /// A number no other copy has had. Its address is no name for a copy:
    /// one let go and another made may share it.
    id: u64,
    /// Opt-in `LARP_PLACE_MOVE` mark (zero-cost when unset).
    pub(crate) place: crate::cardmem::placeline::Mark,
    /// For a read-only view spanning allocations (`W9C-6` / `50-larp-nerr 8952554`):
    /// immutable taken sources in ascending address order.
    gather: Box<[Arc<Shadow>]>,
    /// Slab lease returned via `retire_release` when this `Shadow` drops.
    slab: Option<slab::Lease>,
    /// Shared 16 MiB owned-copy heap accounting guard (`crate::ownedslab`, #6276).
    _owned_slab: Option<crate::ownedslab::Placed>,
    /// With [`cards`], for a big title buffer: `buffer` is in the card's
    /// own memory, and this is the rest of the copy.
    card: Option<Card>,
    /// Of the fed heap: the host heap `buffer` is placed over, for buffers
    /// of the same bytes on another element grid ([`Shadow::on_element`]).
    lines: Option<Lines>,
    /// Of a zero-copy `L0` sub-range (`OpenExistingHeapFromAddress1` /
    /// `OpenExistingHeapFromAddress`, `FN2-MEM.3`): keeps the underlying
    /// `ID3D12Heap` alive strictly longer than `self.buffer` (CL0 drops first).
    l0_heap: Option<windows::Win32::Graphics::Direct3D12::ID3D12Heap>,

    // --- Mirror-refresh & tracking mutexes (isolated from cold RO & atomics) ---
    _cl_mutexes: Align64,
    /// Per page of title memory from `start`'s on: the write-watch asking
    /// after which it was last copied (0: never).
    copied: Mutex<Vec<u64>>,
    /// Per-4KiB-page checksums/fingerprints of the last upload for non-direct
    /// buffer objects (`W14C-1` `37-legend 850a781`+`69404f4` CRC-32 + 4x
    /// interleaved CRC-32C under `LARP_SHADOW_CRC_SKIP`, or legacy multiply-rotate
    /// `LARP_OBJECT_PAGES` when `LARP_SHADOW_CRC_SKIP=0`).
    sent: Mutex<SentPages>,
    /// Per 2 MiB chunk (`cold_skip::CHUNK_PAGES`) from `start`: last journal
    /// mark seen when a walk left every page fresh.
    verified: Mutex<Vec<u64>>,
    /// Clean spans `(from, to) -> (guarded, asked_at, region_epoch)` for O(1)
    /// skip checks without scanning `copied`.
    clean_spans: Mutex<crate::host::FastMap<(usize, usize), (bool, u64, u64)>>,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy.
    pending: Mutex<Pending>,
    /// How many submissions not yet copied back declared each range of `pending` ([`Flights`]). Locked inside `pending`'s
    /// lock.
    flights: Mutex<Flights>,
    /// The copy's bytes before the submission ran, for the ranges its
    /// shaders write (`pending`), each at its offset in the copy: what the
    /// GPU wrote differs. Room for the whole copy; only those ranges' bytes
    /// are set (and read).
    before: Mutex<Option<Vec<u8>>>,
    /// What the copy holds of final ranges (streamed chunks, the
    /// write-combined heap's buffers), and at which generation
    /// (`crate::finals`).
    held: crate::finals::Held,
    /// Lock-free hint mirroring `!self.pending.is_empty()` (`W11C-7h`, `02-larpcity 97b769c1`
    /// adapted from `sher1y/Jagermeister`, GPL-3.0-or-later): stored `true` (`Release`) inside
    /// `publish_pending_write` under `pending`'s lock and cleared `false` (`Release`) only when
    /// `pending` is empty under `pending`'s lock. Placed after `held` to preserve CL0..CL6 offsets.
    has_pending: std::sync::atomic::AtomicBool,
}

/// The host heap a copy's buffer is placed over (at `origin`), and the buffers
/// placed in it from another 64 KiB line on ([`Shadow::on_element`]).
struct Lines {
    heap: windows::Win32::Graphics::Direct3D12::ID3D12Heap,
    /// Byte offset in `heap` where the copy's main buffer begins (128 KiB pad
    /// on the fed heap so 12-byte `R32G32B32` views at any offset >= 0 have
    /// valid `-64 KiB` and `-128 KiB` aliases).
    origin: u64,
    /// The heap's total bytes (`origin + copy_size`).
    bytes: u64,
    /// By heap offset `from`: the buffer from `from` to `bytes`. Made at the
    /// first view that needs the line and kept while the copy stands.
    made: Mutex<Vec<(u64, ID3D12Resource)>>,
}

/// What a copy in the card's memory ([`cards`]) has beside the buffer
/// shaders see.
struct Card {
    /// The CPU's side, in the PC's memory: what `data` maps. Title memory
    /// is copied into it as into any copy, and what changed in it goes to
    /// the card's side before the next submission.
    staging: ID3D12Resource,
    /// The card side's bytes as they were when the submission's shaders
    /// started, in the card's memory too: made when shader writes are
    /// first declared for the copy, and compared with the card's side, on
    /// the card, after each submission that declares some.
    before: Mutex<Option<ID3D12Resource>>,
    /// Offsets of the copy whose bytes changed on the CPU's side and have
    /// not gone to the card's side yet.
    dirty: Mutex<Vec<(usize, usize)>>,
    /// The offsets that went from `dirty` to the card's side, each with the number of the send that took it
    /// ([`card_dirty`]), kept until a fetch sent after it has been merged.
    /// Locked inside `dirty`'s lock.
    sent: Mutex<Vec<(usize, usize, u64)>>,
    /// The buffers' bytes (the title buffer's, rounded up to 64 KiB).
    size: u64,
}

/// Small title buffers' copies (under [`CARD_LEAST`]), alive
/// (they stay in the PC's memory). Then per frame line (taken): 1/2 copies
/// asked for (bound, or brought up to date) in the card's memory and in
/// the PC's only.
pub(crate) static SMALL: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Since the last frame line, why `Shadow::merge_under_writes` asked for
/// a settle: the copy not write-watched, the journal could not say what
/// the title wrote, no snapshot, more changed runs than a submission
/// takes for copies in the card's memory.
pub(crate) static MERGE_SETTLES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Stage 0 counters for `LARP_SHADOW_HOST_SETTLE` (Cycle 12 Lane 1):
/// - `HOST_MERGE_SETTLES`: Bug A — `!carded()` `merge_under_writes` forced `WHY_STALE`
///   settle instead of writing title bytes directly into live GPU-in-use `self.data`.
/// - `HOST_RELAY_GUARDS`: Bug B — `relay_worker` / `relay_hand_back_guarded` deferred
///   or waited on overlapping unfinished GPU writers before reading `!carded()` `self.data`.
pub(crate) static HOST_MERGE_SETTLES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HOST_RELAY_GUARDS: AtomicU64 = AtomicU64::new(0);

/// Fast `AtomicU8`-cached kill-switch for `LARP_SHADOW_HOST_SETTLE`
/// (`0=uninit, 1=off, 2=on`). Default ON; `0`/`off`/`false`/`no` restores the
/// legacy unsafe `!carded()` direct write/read paths for bisecting.
static HOST_SETTLE_CACHE: AtomicU8 = AtomicU8::new(0);

fn parse_host_settle(val: Option<&str>) -> bool {
    !val.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no")
    })
}

#[cold]
#[inline(never)]
fn init_host_settle_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| {
        let on = parse_host_settle(std::env::var("LARP_SHADOW_HOST_SETTLE").ok().as_deref());
        tracing::info!(
            on,
            "shadow: host-RAM (!carded) settle + relay overlap guard (LARP_SHADOW_HOST_SETTLE)"
        );
        on
    });
    HOST_SETTLE_CACHE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

#[inline(always)]
pub(crate) fn host_settle_enabled() -> bool {
    match HOST_SETTLE_CACHE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_host_settle_enabled(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HostMergeAction {
    NoChange,
    Settle,
    DirectWrite,
}

#[inline]
fn host_merge_action(title: &[u8], held: &[u8], host_settle: bool) -> HostMergeAction {
    if title == held {
        HostMergeAction::NoChange
    } else if host_settle {
        HostMergeAction::Settle
    } else {
        HostMergeAction::DirectWrite
    }
}

/// Applies a `!carded()` page merge check under in-flight GPU writes.
/// Returns `true` when the caller must force a `WHY_STALE` settle instead of
/// writing `title` into live GPU-in-use `data`.
///
/// # Safety
/// When `host_settle` is `false` (legacy `LARP_SHADOW_HOST_SETTLE=0`), `data`
/// must be valid for writes of `title.len()` bytes.
unsafe fn apply_host_merge_page(
    title: &[u8],
    held: &mut [u8],
    data: *mut u8,
    host_settle: bool,
) -> (bool, u64, u64) {
    match host_merge_action(title, held, host_settle) {
        HostMergeAction::NoChange => (false, 0, 0),
        HostMergeAction::Settle => (true, 0, 0),
        HostMergeAction::DirectWrite => {
            let mut runs = 0u64;
            let mut bytes = 0u64;
            for (r, m) in changed_runs(title, held) {
                // SAFETY: caller upholds `data` validity for legacy path.
                unsafe { std::ptr::copy_nonoverlapping(title.as_ptr().add(r), data.add(r), m) };
                held[r..r + m].copy_from_slice(&title[r..r + m]);
                runs += 1;
                bytes += m as u64;
            }
            (false, runs, bytes)
        }
    }
}

/// Checks whether any `!carded()` writeback read range in `reads`
/// (`(shadow_ptr, start, end)`) overlaps any active unfinished GPU writer range
/// in `writers` (`(shadow_ptr, start, end, queue, fence)`). Returns the max
/// blocking fence per host queue (`[GRAPHICS, COMPUTE]`) when any overlaps.
#[inline]
pub(crate) fn overlapping_host_writer_fences(
    reads: &[(usize, usize, usize)],
    writers: &[(usize, usize, usize, usize, u64)],
) -> Option<[Option<u64>; 2]> {
    let mut wait: [Option<u64>; 2] = [None, None];
    let mut any = false;
    for &(rs, ra, rb) in reads {
        if ra >= rb {
            continue;
        }
        for &(ws, wa, wb, queue, fence) in writers {
            if rs == ws && ra < wb && wa < rb && queue < 2 {
                any = true;
                wait[queue] = Some(wait[queue].map_or(fence, |prev| prev.max(fence)));
            }
        }
    }
    any.then_some(wait)
}

/// The host copies of big title buffers are in the card's own memory
/// (since one run showed it holds: the BVH skinning list went from 50.5 to
/// 4.5 ms on the card).
///
/// Every host copy was a buffer in the PC's memory that the card reads
/// and writes over the bus, so that our code can fill it and compare it.
/// The title's shaders read almost all their buffer data from a few big
/// title buffers (in the gameplay frame of one run, 190-330 MB of distinct
/// ranges of the 174 MB heap per list against 0-13 MB elsewhere), and a
/// skinning dispatch of ONE group of 32 threads took 1.8 ms on the card:
/// the time of some 170 loads one after the other, not of the
/// arithmetic.
///
/// A title buffer of [`CARD_LEAST`] bytes or more has two
/// sides. Shaders see `Shadow::buffer`, in the card's memory. The CPU's
/// side (`Card::staging`, what `Shadow::data` maps) takes title memory as
/// before, and the ranges that changed in it are copied to the card's side
/// before each submission (`Host::card_before`). What shaders wrote is
/// found on the card: after the submission's lists a compute pass of ours
/// compares each declared range, by 64 KiB piece, with the card side's
/// bytes from before (`Card::before`), and only the pieces that differ are
/// fetched and merged into title memory, byte by byte as
/// [`Shadow::copy_back_with`] does (`Host::card_back`, [`Shadow::card_merge`]).
/// No snapshot is taken and nothing is compared on the CPU for such a copy.
///
/// What it assumes: shaders write a copy only in
/// ranges declared as written. A write outside them is seen by later
/// shaders, as before, and goes back to the title the next time a declared
/// range holds its piece (before: never).
///
/// The smallest title buffer whose copy goes to the card's memory, in
/// bytes. One run's gameplay has ten title buffers of 16 MiB or more, 494
/// MB, and 1,650 MB of the card's budget free. From 1 MiB up and 1,024 MB
/// in all ([`CARD_MOST`]; it was 16 and 512): the shader writes of the
/// smaller buffers are then found by the card's hashes too, and with that
/// the first room's walls were drawn in every run.
const CARD_LEAST: u64 = 1 << 20;
/// The most bytes of copies in the card's memory (`Card::before` holds
/// 128-bit piece hashes — ~32 KiB per 128 MiB, NOT a full VRAM twin — while
/// `Card::staging` lives in host RAM).
const CARD_MOST: u64 = 1024 << 20;
const CARD_MOST_LOW_VRAM: u64 = 384 << 20;
const CARD_MOST_ULTRA_LOW_VRAM: u64 = 64 << 20;

/// Resolves the card-side copy byte cap (`LARP_SHADOW_CARD_MOST_MB`, `0` disables
/// card-side copies). On `<= 4.5 GiB` GPUs (`ultra_low_vram`), defaults to
/// `64 MiB` so hot `>= 1 MiB` writable buffers keep card-local VRAM bandwidth
/// and hash-compare readback while staying bounded (`Card::before` hashes add
/// only ~16 KiB per 64 MiB). `LARP_SHADOW_CARD_MOST_MB=0` still disables card
/// copies completely (relying on `LARP_SHADOW_HOST_SETTLE` for coherency).
fn card_most_bytes_for(low_vram: bool, ultra_low_vram: bool, env_mb: Option<&str>) -> u64 {
    if let Some(mb) = env_mb.and_then(|v| v.trim().parse::<u64>().ok()) {
        return mb.min(4096) << 20;
    }
    if ultra_low_vram {
        CARD_MOST_ULTRA_LOW_VRAM
    } else if low_vram {
        CARD_MOST_LOW_VRAM
    } else {
        CARD_MOST
    }
}

fn card_most_bytes() -> u64 {
    static ENV: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let env_raw = ENV.get_or_init(|| std::env::var("LARP_SHADOW_CARD_MOST_MB").ok());
    let figs = crate::cardmem::cached_figures().or_else(crate::cardmem::figures);
    let ultra_low = figs.is_some_and(|f| crate::texheap::is_ultra_low_vram_budget(f.budget));
    let low = crate::cardmem::low_vram();
    let most = card_most_bytes_for(low, ultra_low, env_raw.as_deref());
    if !LOGGED.load(Ordering::Relaxed)
        && (figs.is_some() || env_raw.is_some())
        && !LOGGED.swap(true, Ordering::Relaxed)
    {
        tracing::info!(
            card_most_mb = most >> 20,
            low_vram = low,
            ultra_low_vram = ultra_low,
            env_override = env_raw.as_deref().unwrap_or(""),
            "shadow: card-side copy cap (LARP_SHADOW_CARD_MOST_MB)"
        );
    }
    most
}

/// Bytes alive of copies' card sides, and of their "before" twins.
static CARD_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The copies in the card's memory.
static CARDED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());
/// Fast-path flag set whenever any carded shadow records dirty ranges; lets
/// `card_dirty()` return immediately without locking `CARDED` + every shadow's
/// `dirty`/`sent` mutexes when nothing changed.
static CARD_ANY_DIRTY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Lock-free check for whether any carded shadow has pending dirty ranges.
#[inline(always)]
pub(crate) fn has_card_dirty() -> bool {
    CARD_ANY_DIRTY.load(Ordering::Acquire)
}

/// Since the last frame line: bytes copied to card sides and the ranges
/// they were; pieces compared on the card, pieces fetched and their
/// bytes; the waits for the card the fetches added and their microseconds.
pub(crate) static CARD_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// [`CARD_STATS`], taken; then the copies in the card's memory, their
/// bytes and their "before" twins' bytes.
pub(crate) fn card_stats() -> [u64; 10] {
    let mut out = [0u64; 10];
    for (i, stat) in CARD_STATS.iter().enumerate() {
        out[i] = stat.swap(0, Ordering::Relaxed);
    }
    out[7] = CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|w| w.strong_count() > 0).count() as u64;
    out[8] = CARD_BYTES[0].load(Ordering::Relaxed);
    out[9] = CARD_BYTES[1].load(Ordering::Relaxed);
    out
}

/// The bytes of the hashes kept on the card for a copy of `size` bytes: 16
/// for each 64 KiB piece (a copy that does not start on a piece boundary
/// has one piece more).
pub(crate) fn card_hash_bytes(size: u64) -> u64 {
    (size / PIECE as u64 + 2) * 16
}

/// A buffer of `size` bytes in the card's memory for a title buffer's
/// copy, if the copy is to be there: the size is at least [`CARD_LEAST`]
/// and below 1 GiB (the compare counts in 32 bits), and the
/// host has what it takes (`Host::card_ready`).
fn card_for(size: u64) -> Option<ID3D12Resource> {
    let least = CARD_LEAST;
    let most = card_most_bytes();
    if most == 0 || size < least || size >= 1 << 30 {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    // Below the host RAM floor (Kelvaroq 0091/0099, ported) a new card
    // copy is not made either: the copy stays on the host. Uploads that
    // return host memory are never gated on this.
    if !crate::host::host_ram_ok() {
        return None;
    }
    // Only while the card has room by the layer's budget
    // (`crate::cardmem::may_place`), and [`CARD_MOST`] at most.
    if !crate::cardmem::may_place(size) {
        return None;
    }
    if CARD_BYTES[0].fetch_add(size, Ordering::Relaxed) + size > most {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let buffer = host.uav_buffer(crate::hostmem::Pool::Copies, size);
    if buffer.is_none() {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// The most bytes of windows outside buffers whose copies are buffers in
/// the card's memory that the CPU maps (a GPU upload heap: write-combined
/// over the large BAR): 4,096 MB.
///
/// Windows hold what draws and dispatches read from the title's own
/// allocator (root views, vertices, indices, views of memory): one run had
/// 1,452 of them alive, 5,976 MB, every one in the PC's memory, so every
/// such read crossed the bus (the walks' page directory, in that memory,
/// cost the walks 71 ms a frame against 12 in the card's). A mapped window
/// is one buffer: the refresh copies title memory into it as before, the
/// stores going over the bus as the card's copies do now ("sent up"), and
/// shaders read it in the card's memory. Nothing is staged, hashed or sent.
///
/// What it needs is that the CPU never reads the copy: the refresh writes
/// it, and the paths that read a copy are those for shader writes (the
/// snapshot before a submission, the compare and copy-back after), which
/// windows do not take (that run: "0.0 MB compared in 0 ranges of windows outside
/// buffers"; counted on the memory line if one does: it works, slowly),
/// and diagnostics.
///
/// A window is mapped while the bytes are under this number and the card
/// has room by the layer's budget, as for title buffers (`card_for`).
const WINDOW_MAPPED_MOST: u64 = 1536 << 20;
const WINDOW_MAPPED_MOST_ULTRA_LOW_VRAM: u64 = 0;
const WINDOW_MAPPED_MOST_LOW_VRAM: u64 = 768 << 20;
const WINDOW_MAPPED_MOST_HIGH_VRAM: u64 = 4096 << 20;
const WINDOW_MAPPED_MOST_ULTRA_VRAM: u64 = 6144 << 20;

/// Effective ReBAR `GPU_UPLOAD` budget for loose windows (`LARP_WINDOWS_BAR_MB`
/// overrides; otherwise `0` on `<=4.5 GiB` ultra-low VRAM, `768 MiB` on `<=8 GiB`,
/// `1536 MiB` on `10-14 GiB`, `4096 MiB` on `16-19 GiB`, and `6144 MiB` on `>=20 GiB` cards).
fn window_mapped_limit_for(
    low_vram: bool,
    ultra_low_vram: bool,
    mid_or_low_vram: bool,
    adapter_memory: u64,
    override_bytes: Option<u64>,
) -> u64 {
    if let Some(bytes) = override_bytes {
        return bytes;
    }
    if ultra_low_vram {
        WINDOW_MAPPED_MOST_ULTRA_LOW_VRAM
    } else if low_vram {
        WINDOW_MAPPED_MOST_LOW_VRAM
    } else if adapter_memory >= (20u64 << 30) {
        WINDOW_MAPPED_MOST_ULTRA_VRAM
    } else if !mid_or_low_vram {
        WINDOW_MAPPED_MOST_HIGH_VRAM
    } else {
        WINDOW_MAPPED_MOST
    }
}

#[inline]
fn is_ultra_low_vram_gpu() -> bool {
    crate::cardmem::cached_figures()
        .or_else(crate::cardmem::figures)
        .is_some_and(|f| crate::texheap::is_ultra_low_vram_budget(f.budget))
}

fn window_mapped_limit() -> u64 {
    static OVERRIDE: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let override_bytes = *OVERRIDE.get_or_init(|| {
        std::env::var("LARP_WINDOWS_BAR_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(|mb| mb << 20)
    });
    let ultra_low = is_ultra_low_vram_gpu();
    let adapter_memory = host().map_or(0, |h| h.adapter_memory());
    window_mapped_limit_for(
        crate::cardmem::low_vram(),
        ultra_low,
        crate::cardmem::mid_or_low_vram(),
        adapter_memory,
        override_bytes,
    )
}

/// Mapped windows ([`WINDOW_MAPPED_MOST`]): bytes alive, windows made,
/// windows left in the PC's memory for room, and declarations of shader
/// writes to them (each makes the CPU read the copy over the bus).
pub(crate) static MAPPED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Bytes the CPU read from copies mapped in the card's memory (`data` of a
/// copy with `mapped`, write-combined over the bus) since the last
/// frame-rate line, by caller: a snapshot of a declared range (0), the
/// compare of the relay's landing and of a waited-for submission (1,
/// `find_all`), unused (2), the relay's merge (3), diagnostics (4:
/// `cpu_side`).
pub(crate) static MAPPED_READ: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Counts `bytes` read by the CPU from a mapped copy, for `caller` of
/// [`MAPPED_READ`].
fn mapped_read(caller: usize, bytes: usize) {
    MAPPED_READ[caller].fetch_add(bytes as u64, Ordering::Relaxed);
}

/// What can lose or spoil bytes shaders wrote between their submission
/// and its landing, counted since the last frame-rate line (each also said
/// in a warning, the first few times):
///
/// 0. a declared range released (no longer closed to refreshes, its
///    snapshot free to be given back or taken again) by a landing flight
///    while another flight still in the air declared it too
///    (`crate::host`'s landing);
/// 1. a range a landing flight would have released twice, once as a range
///    its shaders write and once as a range its card copies write (it is
///    released once);
/// 2. a snapshot given back with parts still noted for
///    [`take_snapshots`] (they would be copied into memory handed to
///    another copy, and the range compared with nothing);
/// 3. unused;
/// 4. a landing's compare or merge of a declared range of a copy in the
///    PC's memory that found no snapshot: what shaders wrote there is not
///    put back;
/// 5. pieces a landing's merge left because title memory was not there
///    (for a copy in the card's memory: its CPU side took the card's bytes
///    and title memory did not);
/// 6. snapshot parts taken by [`take_snapshots`] (for scale);
/// 7. 4 KiB pieces of our writes into title memory
///    (`crate::host::write_mapped`) that failed: a page not there, or one
///    guarded again between its opening and the write
///    (`crate::watch::our_write`).
pub(crate) static RACE: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Counts one of [`RACE`]'s kinds and, the first eight times of each,
/// says it with `what`.
pub(crate) fn race(kind: usize, what: impl FnOnce() -> String) {
    let n = RACE[kind].fetch_add(1, Ordering::Relaxed);
    static SAID: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
    if kind != 6 && SAID[kind].fetch_add(1, Ordering::Relaxed) < 8 {
        tracing::warn!(kind, count = n + 1, "shader-written bytes at risk: {}", what());
    }
}

/// A buffer of `size` bytes in the card's memory that the CPU maps, for a
/// window, if it is to be there ([`WINDOW_MAPPED_MOST`]).
fn window_mapped_for(size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let host = host()?;
    let most = window_mapped_limit();
    if most == 0 {
        MAPPED[2].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let room = crate::cardmem::may_place(size);
    if !room || MAPPED[0].fetch_add(size, Ordering::Relaxed) + size > most {
        if room {
            MAPPED[0].fetch_sub(size, Ordering::Relaxed);
        }
        MAPPED[2].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let made = host.card_mapped_buffer_as(crate::hostmem::Pool::Copies, size, true);
    if made.is_none() {
        MAPPED[0].fetch_sub(size, Ordering::Relaxed);
    } else {
        MAPPED[1].fetch_add(1, Ordering::Relaxed);
    }
    made
}

/// The copies in the card's memory whose CPU side changed since they were
/// last asked: each with the changed offsets, in order and joined where
/// they touch. The ranges are taken: the caller copies them to the card's
/// side (`Host::card_before`).
///
/// `sent_as` is the number of the send that takes them
/// (`crate::host`'s order of the queue): each range is noted with it, in
/// the same lock that took it, so that a merge of pieces fetched before
/// that send knows the card did not hold these bytes yet
/// ([`Shadow::card_merge_relay`]). Notes of sends that every fetch still to
/// be merged came after are dropped.
/// Registers `shadow` in `carded` while pruning any previously dropped entries.
fn note_carded_in<T>(carded: &Mutex<Vec<std::sync::Weak<T>>>, shadow: &Arc<T>) {
    let mut carded = carded.lock().unwrap_or_else(|e| e.into_inner());
    carded.retain(|weak| weak.strong_count() > 0);
    carded.push(Arc::downgrade(shadow));
}

fn card_dirty_from<T>(
    carded: &Mutex<Vec<std::sync::Weak<T>>>,
    mut take_dirty: impl FnMut(&T) -> Vec<(usize, usize)>,
) -> Vec<(Arc<T>, Vec<(usize, usize)>)> {
    let mut out = Vec::new();
    let mut carded = carded.lock().unwrap_or_else(|e| e.into_inner());
    carded.retain(|weak| {
        let Some(shadow) = weak.upgrade() else {
            return false;
        };
        let ranges = take_dirty(&shadow);
        if !ranges.is_empty() {
            out.push((shadow, joined(ranges)));
        }
        true
    });
    out
}

pub(crate) fn card_dirty(sent_as: u64) -> Vec<(Arc<Shadow>, Vec<(usize, usize)>)> {
    if !CARD_ANY_DIRTY.swap(false, Ordering::AcqRel) {
        return Vec::new();
    }
    let fetched = RELAY_FETCHED.load(Ordering::Acquire);
    card_dirty_from(&CARDED, |shadow| {
        shadow
            .card
            .as_ref()
            .map(|c| {
                let mut dirty = c.dirty.lock().unwrap_or_else(|e| e.into_inner());
                let ranges = std::mem::take(&mut *dirty);
                let mut sent = c.sent.lock().unwrap_or_else(|e| e.into_inner());
                sent.retain(|s| s.2 > fetched);
                sent.extend(ranges.iter().map(|&(a, b)| (a, b, sent_as)));
                ranges
            })
            .unwrap_or_default()
    })
}

/// Ranges in order, those that overlap or touch as one.
pub(crate) fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (from, to) in ranges {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    out
}

/// A declared range of a copy in the card's memory, as the compare on the
/// card takes it: its offsets in the copy, its first 64 KiB piece (pieces
/// are cut at multiples of 64 KiB of title memory; piece 0 holds offset
/// 0), how many pieces hold it, and where the copy starts in piece 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardSpan {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) first: u32,
    pub(crate) pieces: u32,
    pub(crate) skew: u32,
}

/// [`CardSpan`] for offsets `[from, to)` (`from < to`) of a copy of title
/// memory from `start` on.
fn card_span_of(start: usize, from: usize, to: usize) -> CardSpan {
    let pieces = pieces_of(start, from, to);
    CardSpan {
        from: from as u32,
        to: to as u32,
        first: pieces.start as u32,
        pieces: pieces.len() as u32,
        skew: (start % PIECE) as u32,
    }
}

/// The offsets of piece `i` of `span` that lie in the span, for a copy of
/// `len` bytes of title memory from `start` on: what is fetched and merged
/// of a piece the compare found differing.
fn card_piece_of(start: usize, len: usize, span: &CardSpan, i: u32) -> (usize, usize) {
    let (lo, hi) = piece_at(start, len, (span.first + i) as usize);
    (lo.max(span.from as usize), hi.min(span.to as usize))
}

/// The submission being prepared (its number among those started): what
/// [`Shadow::writing`] counts a declared range for ([`Flights`]).
static PREPARED: AtomicU64 = AtomicU64::new(0);

/// A submission's preparing begins (`crate::host`, under the submission
/// lock).
pub(crate) fn preparing(number: u64) {
    PREPARED.store(number, Ordering::Relaxed);
}

/// The number of the last send of changed ranges to the
/// card (`crate::host`'s order of the queue) that every fetch still to be
/// merged came after. Notes of sends up to it are of no use any more.
static RELAY_FETCHED: AtomicU64 = AtomicU64::new(0);

/// A fetch sent after send `number` is the oldest one that may still be
/// merged ([`RELAY_FETCHED`]).
pub(crate) fn relay_fetched(number: u64) {
    RELAY_FETCHED.fetch_max(number, Ordering::AcqRel);
}

/// How many submissions that are not copied back yet declared each range shaders may be writing (range, count, the last
/// submission that declared it).
///
/// Without it a range declared by two flights was one entry, and the end
/// of the first flight's copy-back removed it while the second was still
/// writing: the next refresh would have put title bytes over what the
/// second flight's shaders were writing.
///
/// A map by range (one run: a list searched from the start at each of the
/// 6,900 declarations a frame, with every flight in the air holding its
/// ranges once the settles were gone).
/// A copy's ranges shaders may be writing ([`Shadow::writing`]), in the
/// order declared, with a set of them: whether a range is there already is
/// asked at every declaration (6,900 a frame in that run), and a list of the
/// ranges of every flight in the air was searched from the start each
/// time.
///
/// Reference-counted disjoint interval map (`W11C-7h`, `02-larpcity 97b769c1`
/// adapted from `sher1y/Jagermeister`, GPL-3.0-or-later).
///
/// Invariants:
/// - Every entry `s -> (e, c)` satisfies `s < e` and `c >= 1`.
/// - Segments are disjoint (`e1 <= s2`) and adjacent equal-count segments are coalesced.
#[derive(Default, Debug, Clone)]
struct IntervalSet {
    spans: BTreeMap<usize, (usize, u32)>,
    gap_scratch: Vec<(usize, usize)>,
    remove_scratch: Vec<usize>,
}

impl IntervalSet {
    #[inline]
    fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    fn push_part(out: &mut Vec<(usize, usize)>, from: usize, to: usize) {
        if from >= to {
            return;
        }
        if let Some(last) = out.last_mut()
            && last.1 == from
        {
            last.1 = to;
        } else {
            out.push((from, to));
        }
    }

    fn split_at(&mut self, x: usize) {
        let tail = self.spans.range_mut(..x).next_back().and_then(|(_, (e, c))| {
            if *e > x {
                let old_e = *e;
                *e = x;
                Some((old_e, *c))
            } else {
                None
            }
        });
        if let Some((old_e, c)) = tail {
            self.spans.insert(x, (old_e, c));
        }
    }

    fn coalesce_at(&mut self, x: usize) {
        let Some(&(e2, c2)) = self.spans.get(&x) else {
            return;
        };
        let merged = self.spans.range_mut(..x).next_back().is_some_and(|(_, (e1, c1))| {
            if *e1 == x && *c1 == c2 {
                *e1 = e2;
                true
            } else {
                false
            }
        });
        if merged {
            self.spans.remove(&x);
        }
    }

    fn insert_inner(
        &mut self,
        from: usize,
        to: usize,
        carve: Option<(usize, usize, usize, &mut Vec<(usize, usize)>)>,
    ) {
        if from >= to {
            return;
        }
        self.split_at(from);
        self.split_at(to);
        let mut cursor = from;
        let mut first_gap: Option<(usize, usize)> = None;
        let Self { spans, gap_scratch, .. } = self;
        gap_scratch.clear();
        for (&s, &mut (e, ref mut c)) in spans.range_mut(from..to) {
            if s > cursor {
                if first_gap.is_none() {
                    first_gap = Some((cursor, s));
                } else {
                    gap_scratch.push((cursor, s));
                }
            }
            *c = c.saturating_add(1);
            cursor = e;
        }
        if cursor < to {
            if first_gap.is_none() {
                first_gap = Some((cursor, to));
            } else {
                gap_scratch.push((cursor, to));
            }
        }
        if let Some((clamp_from, clamp_to, base, out)) = carve
            && clamp_from < clamp_to
        {
            debug_assert!(from <= clamp_from && clamp_to <= to);
            for (ga, gb) in first_gap.into_iter().chain(gap_scratch.iter().copied()) {
                let ca = ga.max(clamp_from);
                let cb = gb.min(clamp_to);
                if ca < cb {
                    Self::push_part(out, ca - base, cb - base);
                }
            }
        }
        for (ga, gb) in first_gap.into_iter().chain(gap_scratch.drain(..)) {
            spans.insert(ga, (gb, 1));
        }
        self.coalesce_at(from);
        self.coalesce_at(to);
    }

    fn insert(&mut self, from: usize, to: usize) {
        self.insert_inner(from, to, None);
    }

    fn insert_carving(
        &mut self,
        from: usize,
        to: usize,
        clamp_from: usize,
        clamp_to: usize,
        base: usize,
        out: &mut Vec<(usize, usize)>,
    ) {
        self.insert_inner(from, to, Some((clamp_from, clamp_to, base, out)));
    }

    fn remove(&mut self, from: usize, to: usize) {
        if from >= to || self.spans.is_empty() {
            return;
        }
        self.split_at(from);
        self.split_at(to);
        let mut first_remove: Option<usize> = None;
        let Self { spans, remove_scratch, .. } = self;
        remove_scratch.clear();
        for (&s, &mut (_e, ref mut c)) in spans.range_mut(from..to) {
            if *c <= 1 {
                if first_remove.is_none() {
                    first_remove = Some(s);
                } else {
                    remove_scratch.push(s);
                }
            } else {
                *c -= 1;
            }
        }
        for s in first_remove.into_iter().chain(remove_scratch.drain(..)) {
            spans.remove(&s);
        }
        self.coalesce_at(from);
        self.coalesce_at(to);
    }

    fn overlaps_clamped(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        if from >= to || self.spans.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        if let Some((&_s, &(e, _c))) = self.spans.range(..from).next_back()
            && e > from
        {
            Self::push_part(&mut out, from, e.min(to));
            if e >= to {
                return out;
            }
        }
        for (&s, &(e, _c)) in self.spans.range(from..to) {
            Self::push_part(&mut out, s, e.min(to));
            if e >= to {
                break;
            }
        }
        out
    }

    #[cfg(test)]
    fn assert_invariants(&self) {
        let mut prev: Option<(usize, usize, u32)> = None;
        for (&s, &(e, c)) in &self.spans {
            assert!(s < e, "empty/inverted segment [{s}, {e})");
            assert!(c >= 1, "zero-count segment [{s}, {e})");
            if let Some((ps, pe, pc)) = prev {
                assert!(pe <= s, "overlapping segments [{ps}, {pe}) and [{s}, {e})");
                if pe == s {
                    assert_ne!(pc, c, "uncoalesced adjacent equal-count segments");
                }
            }
            prev = Some((s, e, c));
        }
    }
}

/// Inner state of [`Pending`], allocated lazily on the first shader write or
/// close declaration so read-only and GPU-owned shadows avoid carrying two
/// `BTreeMap`s + two `FastSet`s + four scratch `Vec`s inline (preserving
/// `size_of::<Shadow>() <= 1024` in `shadow_cache_line_layout`). Once
/// allocated, the `Box` and its capacities stay retained across clears.
#[derive(Default)]
struct PendingInner {
    set: crate::host::FastSet<(usize, usize)>,
    closed: crate::host::FastSet<(usize, usize)>,
    covered: IntervalSet,
    open_covered: IntervalSet,
}

/// Exact declared ranges live in `set` (closed-only in `closed`) for `Flights`,
/// while `covered` and `open_covered` back `O(log N + k)` overlap queries and
/// `O((k + 1) log N)` snapshot carving and flight releases on `BTreeMap`.
#[derive(Default)]
struct Pending {
    inner: Option<Box<PendingInner>>,
}

impl Pending {
    #[inline]
    fn inner_mut(&mut self) -> &mut PendingInner {
        self.inner.get_or_insert_with(Box::default)
    }

    #[cfg(any(test, feature = "diagnostics"))]
    fn len(&self) -> usize {
        self.inner.as_ref().map_or(0, |i| i.set.len())
    }

    fn is_empty(&self) -> bool {
        self.inner.as_ref().is_none_or(|i| i.set.is_empty())
    }

    #[cfg(any(test, feature = "diagnostics"))]
    fn contains(&self, range: &(usize, usize)) -> bool {
        self.inner.as_ref().is_some_and(|i| i.set.contains(range))
    }

    fn insert_closed(&mut self, range: (usize, usize)) -> bool {
        let i = self.inner_mut();
        if !i.set.insert(range) {
            return false;
        }
        i.closed.insert(range);
        i.covered.insert(range.0, range.1);
        true
    }

    fn insert_open(&mut self, range: (usize, usize)) -> bool {
        let i = self.inner_mut();
        let inserted = i.set.insert(range);
        let reopened = !inserted && i.closed.remove(&range);
        if inserted {
            i.covered.insert(range.0, range.1);
        }
        if inserted || reopened {
            i.open_covered.insert(range.0, range.1);
        }
        inserted || reopened
    }

    fn insert_open_carving(
        &mut self,
        range: (usize, usize),
        clamp_from: usize,
        clamp_to: usize,
        base: usize,
        out: &mut Vec<(usize, usize)>,
    ) -> bool {
        let i = self.inner_mut();
        if i.set.contains(&range) {
            if i.closed.is_empty() || !i.closed.remove(&range) {
                return false;
            }
        } else {
            i.set.insert(range);
            i.covered.insert(range.0, range.1);
        }
        i.open_covered
            .insert_carving(range.0, range.1, clamp_from, clamp_to, base, out);
        true
    }

    fn overlaps_clamped(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        self.inner
            .as_ref()
            .map_or_else(Vec::new, |i| i.covered.overlaps_clamped(from, to))
    }

    fn overlaps_open_clamped(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        self.inner
            .as_ref()
            .map_or_else(Vec::new, |i| i.open_covered.overlaps_clamped(from, to))
    }

    fn remove_many(&mut self, ranges: &[(usize, usize)]) {
        let Some(i) = self.inner.as_deref_mut() else {
            return;
        };
        for &r in ranges {
            if i.set.remove(&r) {
                i.covered.remove(r.0, r.1);
                if !i.closed.remove(&r) {
                    i.open_covered.remove(r.0, r.1);
                }
            }
        }
        if i.set.is_empty() {
            debug_assert!(i.closed.is_empty());
            debug_assert!(i.covered.is_empty());
            debug_assert!(i.open_covered.is_empty());
        }
    }

    #[cfg(test)]
    fn assert_invariants(&self) {
        if let Some(i) = self.inner.as_deref() {
            i.covered.assert_invariants();
            i.open_covered.assert_invariants();
        }
    }
}

#[inline]
fn publish_pending_write<R>(
    flag: &std::sync::atomic::AtomicBool,
    pending: &mut Pending,
    mutate: impl FnOnce(&mut Pending) -> R,
) -> R {
    flag.store(true, Ordering::Release);
    mutate(pending)
}

#[inline]
fn clear_pending_if_empty(flag: &std::sync::atomic::AtomicBool, pending: &Pending) -> bool {
    if !pending.is_empty() {
        return false;
    }
    flag.store(false, Ordering::Release);
    true
}

#[derive(Default)]
struct Flights(crate::host::FastMap<(usize, usize), (u32, u64)>);

impl Flights {
    /// Submission `number` declares `range`: counted once for it, however
    /// often it declares it.
    fn declare(&mut self, range: (usize, usize), number: u64) {
        let f = self.0.entry(range).or_insert((0, 0));
        if f.0 == 0 || f.1 != number {
            f.0 += 1;
            f.1 = number;
        }
    }

    /// One submission that declared `ranges` (each once) is copied back:
    /// the ranges no other submission still holds.
    fn done(&mut self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut free = Vec::new();
        for range in ranges {
            match self.0.get_mut(range) {
                Some(f) => {
                    f.0 = f.0.saturating_sub(1);
                    if f.0 == 0 {
                        self.0.remove(range);
                        free.push(*range);
                    }
                }
                // Not counted (declared before anything counted): free.
                None => free.push(*range),
            }
        }
        free
    }
}

/// The merge of what the card wrote in a stretch of a copy. `now` is what
/// the card's memory holds there, read once; `was` is the copy's reference
/// for the stretch (its snapshot, or the CPU's side of a copy in the card's
/// memory): what the card's memory held when it was last looked at;
/// `title` is title memory as just read. Every byte the card changed
/// (`now` differs from `was`) goes into `title`; every other byte of
/// `title` keeps what was read, so a byte the title wrote and the card did
/// not keeps the title's value. The runs of changed bytes that title memory
/// did not already hold are added to `runs`, as (offset in the stretch plus
/// `at`, bytes): those, and only those, are stored into title memory
/// ([`store_runs`]). A byte between them is not stored, not even with the
/// value just read: a title thread may write it between the read and the
/// store, and nothing excludes it (title writes to write-watched memory
/// fault nowhere), so the store would undo the title's write.
///
/// Nothing is stored into `now`'s source here, and the relay's callers
/// store nothing there: the card may be writing it for a later flight at
/// this moment, and a store there, even of the value just read, could undo
/// that write. Each caller sets the reference itself. (The merge of a
/// waited-for submission stores the merged stretch back into the copy.)
/// Always-on Stage 0 `FN2-MEM.6` counters (`shadow_merge_piece_*`,
/// `shadow_store_runs_*`, `shadow_declared_writes_total`,
/// `shadow_readback_ring_bytes`, `shadow_gpu_internal_taken_skips`).
static SHADOW_MERGE_PIECE_BYTES: AtomicU64 = AtomicU64::new(0);
static SHADOW_MERGE_PIECE_CALLS: AtomicU64 = AtomicU64::new(0);
static SHADOW_STORE_RUNS_BYTES: AtomicU64 = AtomicU64::new(0);
static SHADOW_STORE_RUNS_CALLS: AtomicU64 = AtomicU64::new(0);
static SHADOW_DECLARED_WRITES_TOTAL: AtomicU64 = AtomicU64::new(0);
static SHADOW_READBACK_RING_BYTES: AtomicU64 = AtomicU64::new(0);
static SHADOW_GPU_INTERNAL_TAKEN_SKIPS: AtomicU64 = AtomicU64::new(0);
static MEM6_SHUTDOWN_ONCE: std::sync::Once = std::sync::Once::new();

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Mem6Counters {
    pub(crate) merge_piece_bytes: u64,
    pub(crate) merge_piece_calls: u64,
    pub(crate) store_runs_bytes: u64,
    pub(crate) store_runs_calls: u64,
    pub(crate) declared_writes_total: u64,
    pub(crate) readback_ring_bytes: u64,
    pub(crate) gpu_internal_taken_skips: u64,
}

#[inline]
pub(crate) fn note_declared_writes(count: u64) {
    if count > 0 {
        SHADOW_DECLARED_WRITES_TOTAL.fetch_add(count, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn note_readback_ring_bytes(bytes: u64) {
    if bytes > 0 {
        SHADOW_READBACK_RING_BYTES.fetch_add(bytes, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn note_gpu_internal_taken_skip() {
    SHADOW_GPU_INTERNAL_TAKEN_SKIPS.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn mem6_counters() -> Mem6Counters {
    Mem6Counters {
        merge_piece_bytes: SHADOW_MERGE_PIECE_BYTES.load(Ordering::Relaxed),
        merge_piece_calls: SHADOW_MERGE_PIECE_CALLS.load(Ordering::Relaxed),
        store_runs_bytes: SHADOW_STORE_RUNS_BYTES.load(Ordering::Relaxed),
        store_runs_calls: SHADOW_STORE_RUNS_CALLS.load(Ordering::Relaxed),
        declared_writes_total: SHADOW_DECLARED_WRITES_TOTAL.load(Ordering::Relaxed),
        readback_ring_bytes: SHADOW_READBACK_RING_BYTES.load(Ordering::Relaxed),
        gpu_internal_taken_skips: SHADOW_GPU_INTERNAL_TAKEN_SKIPS.load(Ordering::Relaxed),
    }
}

/// Fast `AtomicU8`-cached gate for `LARP_READBACK_AUDIT=1`
/// (`0=uninit, 1=off, 2=on`; default OFF).
static READBACK_AUDIT_CACHE: AtomicU8 = AtomicU8::new(0);

fn parse_readback_audit(val: Option<&str>) -> bool {
    val.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes")
    })
}

#[cold]
#[inline(never)]
fn init_readback_audit_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| {
        let on = parse_readback_audit(std::env::var("LARP_READBACK_AUDIT").ok().as_deref());
        if on {
            tracing::info!("FN2-MEM.6: LARP_READBACK_AUDIT=1 enabled (top non-taken diff offenders)");
        }
        on
    });
    READBACK_AUDIT_CACHE.store(if on { 2 } else { 1 }, Ordering::Release);
    on
}

#[inline(always)]
pub(crate) fn readback_audit_enabled() -> bool {
    match READBACK_AUDIT_CACHE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_readback_audit_enabled(),
    }
}

const READBACK_AUDIT_CAP: usize = 256;
const READBACK_AUDIT_TOP: usize = 12;

#[derive(Clone, Copy, Default)]
struct AuditOffender {
    guest_addr: u64,
    byte_len: u64,
    declared_writes: u64,
    merged_bytes: u64,
    is_window: bool,
    is_card: bool,
}

static READBACK_AUDIT: Mutex<BTreeMap<u64, AuditOffender>> = Mutex::new(BTreeMap::new());

fn audit_record(
    guest_addr: u64,
    byte_len: u64,
    declared_delta: u64,
    merged_delta: u64,
    is_window: bool,
    is_card: bool,
) {
    let mut map = READBACK_AUDIT.lock().unwrap_or_else(|e| e.into_inner());
    if !map.contains_key(&guest_addr) && map.len() >= READBACK_AUDIT_CAP {
        if let Some((&victim, _)) = map
            .iter()
            .min_by_key(|(_, e)| (e.merged_bytes, e.declared_writes, e.byte_len))
        {
            if merged_delta == 0 {
                return;
            }
            map.remove(&victim);
        }
    }
    let entry = map.entry(guest_addr).or_insert(AuditOffender {
        guest_addr,
        byte_len,
        declared_writes: 0,
        merged_bytes: 0,
        is_window,
        is_card,
    });
    entry.byte_len = entry.byte_len.max(byte_len);
    entry.declared_writes = entry.declared_writes.saturating_add(declared_delta);
    entry.merged_bytes = entry.merged_bytes.saturating_add(merged_delta);
    entry.is_window |= is_window;
    entry.is_card |= is_card;
}

/// Records a non-taken `Shadow` entering `host::declared_writes` when
/// `LARP_READBACK_AUDIT=1` is enabled.
#[inline]
pub(crate) fn audit_declared_write(shadow: &Shadow, range_len: usize) {
    if !readback_audit_enabled() || shadow.is_owned_flag() {
        return;
    }
    audit_record(
        shadow.start,
        shadow.len.max(range_len as u64),
        1,
        0,
        shadow.is_window_flag(),
        shadow.card.is_some(),
    );
}

#[inline]
fn audit_merge_piece(shadow: &Shadow, merged_bytes: usize) {
    if merged_bytes == 0 || !readback_audit_enabled() || shadow.is_owned_flag() {
        return;
    }
    audit_record(
        shadow.start,
        shadow.len,
        0,
        merged_bytes as u64,
        shadow.is_window_flag(),
        shadow.card.is_some(),
    );
}

fn format_readback_audit_summary(map: &BTreeMap<u64, AuditOffender>) -> String {
    let mut rows: Vec<AuditOffender> = map.values().copied().collect();
    rows.sort_by(|a, b| {
        b.merged_bytes
            .cmp(&a.merged_bytes)
            .then_with(|| b.declared_writes.cmp(&a.declared_writes))
            .then_with(|| b.byte_len.cmp(&a.byte_len))
    });
    rows.truncate(READBACK_AUDIT_TOP);
    let mut out = String::new();
    for (i, r) in rows.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        use std::fmt::Write;
        let _ = write!(
            out,
            "{:#x}(len={}B,w={},diff={}B,{}{})",
            r.guest_addr,
            r.byte_len,
            r.declared_writes,
            r.merged_bytes,
            if r.is_window { "win" } else { "buf" },
            if r.is_card { "+card" } else { "" },
        );
    }
    out
}

/// Detects whether the title CPU concurrently mutated any byte inside the
/// declared GPU-write range where the GPU did NOT change the byte
/// (`now == was && title != was`), disqualifying blind `ReadbackRing` landing.
#[inline]
fn has_concurrent_cpu_write(now: &[u8], was: &[u8], title: &[u8]) -> bool {
    now.iter()
        .zip(was)
        .zip(title)
        .any(|((&n, &w), &t)| n == w && t != w)
}

#[inline]
fn mem6_candidate_conflict_check(shadow: &Shadow, now: &[u8], was: &[u8], title: &[u8]) {
    if !shadow.is_owned_flag()
        && !shadow.is_window_flag()
        && shadow.len <= crate::copyback::readbacks::PROMOTE_MAX_BYTES as u64
        && crate::copyback::readbacks::explicit_rings_enabled()
        && has_concurrent_cpu_write(now, was, title)
    {
        crate::copyback::readbacks::mark_cpu_conflict(shadow.id);
    }
}

extern "C" fn log_mem6_shutdown() {
    let _ = std::panic::catch_unwind(|| {
        let c = mem6_counters();
        let ring = crate::copyback::readbacks::ring_totals();
        let (pr_calls, pr_bufs) = crate::copyback::post_read_barrier_totals();
        let (rb_skipped, rb_direct) = crate::copyback::readbacks::stage0_counters();
        let mem_faults = crate::memory::faults_seen();
        let wc_saved = crate::wcheap::shadow_bytes_saved();
        tracing::info!(
            shadow_merge_piece_bytes = c.merge_piece_bytes,
            shadow_merge_piece_calls = c.merge_piece_calls,
            shadow_store_runs_bytes = c.store_runs_bytes,
            shadow_store_runs_calls = c.store_runs_calls,
            shadow_declared_writes_total = c.declared_writes_total,
            shadow_readback_ring_bytes = c.readback_ring_bytes,
            shadow_gpu_internal_taken_skips = c.gpu_internal_taken_skips,
            ring_reused = ring.reused,
            ring_wraps = ring.wraps,
            ring_retired = ring.retired,
            ring_overflows = ring.overflows,
            ring_promoted_buffers = ring.promoted_buffers,
            ring_promoted_bytes = ring.promoted_bytes,
            ring_demoted_conflicts = ring.demoted_conflicts,
            post_read_barriers = pr_calls,
            post_read_sources = pr_bufs,
            readback_hash_scans_skipped = rb_skipped,
            readback_direct_landings = rb_direct,
            memory_faults_seen = mem_faults,
            wcheap_shadow_bytes_saved = wc_saved,
            "FN2-MEM.6 shutdown summary"
        );
        if readback_audit_enabled()
            && let Ok(map) = READBACK_AUDIT.try_lock()
            && !map.is_empty()
        {
            tracing::info!(
                offenders = %format_readback_audit_summary(&map),
                "FN2-MEM.6 LARP_READBACK_AUDIT shutdown top offenders"
            );
        }
    });
}

fn ensure_mem6_shutdown_log() {
    MEM6_SHUTDOWN_ONCE.call_once(|| {
        unsafe extern "C" {
            fn atexit(func: extern "C" fn()) -> std::ffi::c_int;
        }
        // SAFETY: `log_mem6_shutdown` is a plain `extern "C"` fn with panic guard.
        unsafe {
            let _ = atexit(log_mem6_shutdown);
        }
    });
}

fn merge_piece(now: &[u8], was: &[u8], title: &mut [u8], at: usize, runs: &mut Vec<(usize, usize)>) -> usize {
    SHADOW_MERGE_PIECE_CALLS.fetch_add(1, Ordering::Relaxed);
    let mut merged = 0usize;
    for (a, n) in changed_runs(now, was) {
        let (card, title) = (&now[a..a + n], &mut title[a..a + n]);
        if title != card {
            title.copy_from_slice(card);
            runs.push((at + a, n));
            merged += n;
        }
    }
    if merged > 0 {
        SHADOW_MERGE_PIECE_BYTES.fetch_add(merged as u64, Ordering::Relaxed);
    }
    merged
}

/// Stores the runs of a merge ([`merge_piece`]) into title memory: `runs`
/// are (offset, bytes) in `bytes`, whose offset 0 is title address `start`,
/// in order. One [`crate::watch::our_write`] over the runs' cover, from the
/// first run's first byte to the last run's last: the notices of a layer
/// write (final ranges, buffer objects, the title's textures, the fed heap)
/// and the opening of the guarded blocks are made once for the cover, under
/// one hold of the guards' lock, and the runs are written one by one
/// inside it. The notices over the cover are more than was stored, never
/// less: each only makes its consumer take title memory again. The bytes
/// between runs are not written, so the kernel's write watch marks only
/// the pages of runs; a title write between them marks its own.
///
/// What it costs: one kernel write (`crate::host::write_mapped`) per run,
/// all of them inside the one hold of the guards' lock, which a title
/// write to a guarded block anywhere waits for. A stretch of values the
/// card changed in some bytes and not others (floats whose high byte
/// stays) is a run every few bytes ([`STORED`] counts them). The bytes
/// stored.
fn store_runs(
    start: usize,
    bytes: &[u8],
    runs: &[(usize, usize)],
    failed: &mut Vec<(usize, usize)>,
) -> usize {
    let (Some(&(first, _)), Some(&(last, n))) = (runs.first(), runs.last()) else {
        return 0;
    };
    let mut stored = 0;
    crate::watch::our_write(start + first, last + n - first, || {
        for &(a, n) in runs {
            if crate::host::write_mapped((start + a) as *mut u8, bytes[a..a + n].as_ptr(), n) {
                stored += n;
            } else {
                failed.push((a, n));
            }
        }
    });
    SHADOW_STORE_RUNS_CALLS.fetch_add(1, Ordering::Relaxed);
    if stored > 0 {
        SHADOW_STORE_RUNS_BYTES.fetch_add(stored as u64, Ordering::Relaxed);
    }
    #[cfg(feature = "diagnostics")]
    for (count, v) in STORED.iter().zip([1, runs.len(), last + n - first, stored]) {
        count.fetch_add(v as u64, Ordering::Relaxed);
    }
    stored
}

/// A relay's reference (`held`, the stretch of the copy's reference that
/// starts at offset `from` of the merged stretch) takes what the card wrote
/// (`now`), except where a run of the merge could not be stored (`failed`,
/// offsets in the merged stretch, in order): there it keeps what it held, so
/// the next merge retries storing those runs.
fn take_stored(held: &mut [u8], now: &[u8], from: usize, failed: &[(usize, usize)]) {
    let end = from + held.len();
    let mut at = from;
    for &(a, n) in failed {
        let (a, b) = (a.max(from), (a + n).min(end));
        if a >= b {
            continue;
        }
        if at < a {
            held[at - from..a - from].copy_from_slice(&now[at - from..a - from]);
        }
        at = at.max(b);
    }
    if at < end {
        held[at - from..].copy_from_slice(&now[at - from..]);
    }
}

/// Diagnostics, since the last frame-rate line, of [`store_runs`]: stores,
/// their runs, the bytes from each store's first run to its last, and the
/// bytes stored ([`back_line`] says them).
#[cfg(feature = "diagnostics")]
static STORED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// `[from, to)` without the ranges of `skip`, in order.
/// Exclude GPU-owned (`Owner::Taken`) bytes from a mirror refresh, keeping the
/// common miss allocation-free via `regions::touches_taken` before querying
/// `regions::taken_in` (`W12A-10`, `51-larp-battlemage 1c59951`, `Fuad`, GPL-3.0-or-later).
#[inline]
fn skip_taken(from: usize, to: usize, skip: &mut Vec<(usize, usize)>) {
    if to > from && crate::regions::touches_taken(from, to - from) {
        for (a, b) in crate::regions::taken_in(from, to) {
            let lo = a.max(from);
            let hi = b.min(to);
            if lo < hi {
                skip.push((lo, hi));
            }
        }
    }
}

pub(crate) fn outside(from: usize, to: usize, skip: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    outside_ranges(&[(from, to)], skip)
}

/// Sorted, disjoint `ranges` without the ranges of `skip`, in order (O(N log N),
/// `20-tequila` single-sort sweep across all requested ranges).
fn outside_ranges(ranges: &[(usize, usize)], mut skip: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    skip.sort_unstable();
    let mut skip = skip.into_iter().peekable();
    let mut out = Vec::new();
    for &(from, to) in ranges {
        let mut at = from;
        while let Some(&(a, b)) = skip.peek() {
            if a >= to {
                break;
            }
            if a > at {
                out.push((at, a));
            }
            at = at.max(b);
            if b > to {
                // This write may cover more than one requested range.
                break;
            }
            skip.next();
        }
        if at < to {
            out.push((at, to));
        }
    }
    out
}

/// Snapshot memory kept for reuse (already touched, so no page faults).
static POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// Opt-in `LARP_MEM`: frees cached snapshot buffers and returns reclaimed bytes.
pub(crate) fn ram_trim_pool() -> u64 {
    let Ok(mut pool) = POOL.try_lock() else { return 0 };
    let bytes: u64 = pool.iter().map(|v| v.capacity() as u64).sum();
    pool.clear();
    pool.shrink_to_fit();
    bytes
}

/// An empty buffer with room for `n` bytes, from the pool if it has one
/// of about that size: a small copy's snapshot took the 174 MB buffer kept
/// for the big heap's, which then got another, until eight of them were
/// reserved (1.4 GB in one run).
fn pooled(n: usize) -> Vec<u8> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let most = n.saturating_mul(4).max(1 << 20);
    let fit = pool
        .iter()
        .enumerate()
        .filter(|(_, v)| v.capacity() >= n && v.capacity() <= most)
        .min_by_key(|(_, v)| v.capacity())
        .map(|(i, _)| i);
    let mut v = match fit {
        Some(i) => pool.swap_remove(i),
        None => Vec::with_capacity(n),
    };
    v.clear();
    v
}

/// Returns a snapshot buffer to the pool: at most 8 kept, the largest, and
/// of those up to `KEPT` bytes in all. Evicted buffers are dropped *outside*
/// `POOL.lock()` so `VirtualFree` never blocks sibling streaming/submit threads
/// (adapted from `DelusionFix 1.4.0` / `larp-dilih` `c39a5354`).
fn give_back(v: Vec<u8>) {
    const KEPT: usize = 128 << 20;
    if v.capacity() > KEPT {
        drop(v);
        return;
    }
    let mut dropped: Vec<Vec<u8>> = Vec::new();
    {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.push(v);
        pool.sort_by_key(|v| std::cmp::Reverse(v.capacity()));
        if pool.len() > 8 {
            dropped.extend(pool.drain(8..));
        }
        let mut total = 0usize;
        let mut keep_n = 0usize;
        for buf in pool.iter() {
            let next = total.saturating_add(buf.capacity());
            if next > KEPT {
                break;
            }
            total = next;
            keep_n += 1;
        }
        if keep_n < pool.len() {
            dropped.extend(pool.drain(keep_n..));
        }
    }
    drop(dropped);
}

const NOT_WATCHED: u8 = 2;
const WATCHED_GUARDED: u8 = 3;

/// Whether `copy_stale` skips 2 MiB chunks with unchanged journal marks
/// (`LARP_COLD_SKIP=0` disables, `LARP_COLD_SKIP=alt` alternates; on by default).
fn cold_skip() -> bool {
    match cold_skip::mode() {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20)
                .is_multiple_of(2);
            static LAST: AtomicU8 = AtomicU8::new(2);
            if LAST.swap(u8::from(on), Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "refreshes pass over chunks with no write since from now (LARP_COLD_SKIP=alt): {}",
                    if on {
                        "ON"
                    } else {
                        "off, every page looked at as usual"
                    }
                );
            }
            on
        }
    }
}

/// With [`cold_skip`], since the last log: pages looked at one by one, pages
/// passed over without walking.
static COLD_SKIP: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Logs [`cold_skip`] stats alongside periodic frame metrics when active.
#[cfg(feature = "diagnostics")]
fn cold_skip_log(frames: f64) {
    let [walked, passed] = COLD_SKIP.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
    if walked + passed == 0 {
        return;
    }
    let frames = frames.max(1.0);
    tracing::info!(
        "refreshes with LARP_COLD_SKIP per frame: {:.0} pages of 64 KiB passed over, {:.0} looked at ({:.1}% passed over)",
        passed as f64 / frames,
        walked as f64 / frames,
        passed as f64 * 100.0 / (walked + passed) as f64
    );
}

thread_local! {
    /// Reusable lists ([`Scratch`]) for refresh scratch work so hot-path
    /// `update_free` / `update_pieces` / `copy_stale` / `copy_stale_pieces`
    /// calls avoid per-call heap allocations (adapted from `01-vodka b867175`,
    /// GPL-3.0-or-later).
    static MARKS_SCRATCH: std::cell::Cell<Vec<(usize, u64)>> = const { std::cell::Cell::new(Vec::new()) };
    static RUNS_SCRATCH: std::cell::Cell<Vec<(usize, usize)>> = const { std::cell::Cell::new(Vec::new()) };
    static GROUP_SCRATCH: std::cell::Cell<Vec<(usize, usize)>> = const { std::cell::Cell::new(Vec::new()) };
    static STALE_PIECE_SCRATCH: std::cell::Cell<Vec<(PiecePage, bool)>> = const { std::cell::Cell::new(Vec::new()) };
    #[cfg(feature = "diagnostics")]
    static WHY_SCRATCH: std::cell::Cell<Vec<(usize, usize, bool)>> = const { std::cell::Cell::new(Vec::new()) };
}

/// Panic-safe, re-entrancy-safe reusable TLS `Vec<T>`, empty when taken.
/// Taken out of its `Cell` rather than borrowed in place, so nested refreshes
/// or fault paths simply allocate a temporary `Vec` instead of panicking.
/// Returns cleared to TLS on drop (including unwind), releasing capacity above
/// `crate::host::KEEP_BYTES` (256 KiB).
struct Scratch<T: 'static> {
    list: Vec<T>,
    home: &'static std::thread::LocalKey<std::cell::Cell<Vec<T>>>,
}

impl<T: 'static> Scratch<T> {
    #[inline]
    fn take(home: &'static std::thread::LocalKey<std::cell::Cell<Vec<T>>>) -> Self {
        let mut list = home.try_with(std::cell::Cell::take).unwrap_or_default();
        list.clear();
        Self { list, home }
    }
}

impl<T: 'static> std::ops::Deref for Scratch<T> {
    type Target = Vec<T>;

    #[inline]
    fn deref(&self) -> &Vec<T> {
        &self.list
    }
}

impl<T: 'static> std::ops::DerefMut for Scratch<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Vec<T> {
        &mut self.list
    }
}

impl<T: 'static> Drop for Scratch<T> {
    #[inline]
    fn drop(&mut self) {
        use crate::host::Reuse;
        let mut list = std::mem::take(&mut self.list);
        list.reuse();
        let _ = self.home.try_with(|home| home.set(list));
    }
}

#[cfg(test)]
struct StalePlan {
    runs: Vec<(usize, usize)>,
    #[cfg(feature = "diagnostics")]
    why: Vec<(usize, usize, bool)>,
    walked: usize,
    passed: usize,
}

#[derive(Clone, Copy)]
enum PiecePage {
    Clean,
    Whole,
    Sub(u16),
}

fn push_contiguous_run(runs: &mut Vec<(usize, usize)>, a: usize, b: usize) {
    if a >= b {
        return;
    }
    if let Some(last) = runs.last_mut()
        && a <= last.1
    {
        last.1 = last.1.max(b);
    } else {
        runs.push((a, b));
    }
}

#[allow(clippy::too_many_arguments)]
fn plan_stale_spans_into(
    start: usize,
    len: usize,
    copied: &mut [u64],
    verified: Option<&mut Vec<u64>>,
    from: usize,
    to: usize,
    now: u64,
    written: &[(usize, u64)],
    subs: &[(usize, u64, u64, u16)],
    marks: Option<&[(usize, u64)]>,
    runs: &mut Vec<(usize, usize)>,
    #[cfg(feature = "diagnostics")] why: &mut Vec<(usize, usize, bool)>,
) -> (usize, usize) {
    const KERNEL_PAGE: usize = 4096;
    const SUB_PAGES: usize = PAGE / KERNEL_PAGE;
    runs.clear();
    #[cfg(feature = "diagnostics")]
    why.clear();
    let base = start / PAGE;
    let end = start + len;
    let pages = base..base + copied.len();
    let mut chunks = marks
        .zip(verified)
        .map(|(marks, v)| cold_skip::Chunks::new(v, pages, marks));
    let mut writes = written.iter().peekable();
    let mut sub_iter = subs.iter().peekable();
    let mut run: Option<usize> = None;
    let (mut walked, mut passed) = (0usize, 0usize);
    let last = (to - 1) / PAGE;
    for span in cold_skip::spans(from / PAGE, last) {
        if chunks.as_ref().is_some_and(|c| c.unchanged(&span)) {
            if let Some(first) = run.take() {
                push_contiguous_run(runs, (first * PAGE).max(from), (span.start * PAGE).min(to));
            }
            passed += span.len();
            continue;
        }
        walked += span.len();
        let mut all_fresh = true;
        for page in span.clone() {
            while writes.peek().is_some_and(|w| w.0 < page) {
                writes.next();
            }
            let write = match writes.peek() {
                Some(&&(p, w)) if p == page => {
                    writes.next();
                    w
                }
                _ => 0,
            };
            while sub_iter.peek().is_some_and(|s| s.0 < page) {
                sub_iter.next();
            }
            let sub = sub_iter
                .peek()
                .filter(|s| s.0 == page && s.1 == write && write != 0)
                .map(|s| (s.2, s.3));
            let at = &mut copied[page - base];
            let taken = *at;
            if taken == 0 || write > taken {
                #[cfg(feature = "diagnostics")]
                {
                    let (x, y) = ((page * PAGE).max(from), ((page + 1) * PAGE).min(to));
                    why.push((x, y, taken == 0));
                }
                if (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to {
                    *at = now;
                }
                all_fresh &= cold_skip::fresh(*at, write);
                if let Some((prev_ask, bits)) = sub
                    && taken != 0
                    && prev_ask <= taken
                    && bits != 0
                    && bits != u16::MAX
                {
                    if let Some(first) = run.take() {
                        push_contiguous_run(runs, (first * PAGE).max(from), (page * PAGE).min(to));
                    }
                    let mut k = 0usize;
                    while k < SUB_PAGES {
                        if bits & (1 << k) == 0 {
                            k += 1;
                            continue;
                        }
                        let k_start = k;
                        while k < SUB_PAGES && (bits & (1 << k)) != 0 {
                            k += 1;
                        }
                        let sub_from = (page * PAGE + k_start * KERNEL_PAGE).max(from);
                        let sub_to = (page * PAGE + k * KERNEL_PAGE).min(to);
                        push_contiguous_run(runs, sub_from, sub_to);
                    }
                } else {
                    run.get_or_insert(page);
                }
            } else {
                all_fresh &= cold_skip::fresh(*at, write);
                if let Some(first) = run.take() {
                    push_contiguous_run(runs, (first * PAGE).max(from), (page * PAGE).min(to));
                }
            }
        }
        if let Some(chunks) = chunks.as_mut() {
            chunks.walked(&span, all_fresh);
        }
    }
    if let Some(first) = run {
        push_contiguous_run(runs, (first * PAGE).max(from), ((last + 1) * PAGE).min(to));
    }
    (walked, passed)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn plan_stale_spans(
    start: usize,
    len: usize,
    copied: &mut [u64],
    verified: Option<&mut Vec<u64>>,
    from: usize,
    to: usize,
    now: u64,
    written: &[(usize, u64)],
    subs: &[(usize, u64, u64, u16)],
    marks: Option<&[(usize, u64)]>,
) -> StalePlan {
    let mut runs = Vec::new();
    #[cfg(feature = "diagnostics")]
    let mut why = Vec::new();
    let (walked, passed) = plan_stale_spans_into(
        start,
        len,
        copied,
        verified,
        from,
        to,
        now,
        written,
        subs,
        marks,
        &mut runs,
        #[cfg(feature = "diagnostics")]
        &mut why,
    );
    StalePlan {
        runs,
        #[cfg(feature = "diagnostics")]
        why,
        walked,
        passed,
    }
}

#[allow(clippy::too_many_arguments)]
fn plan_stale_piece_spans_into(
    start: usize,
    len: usize,
    copied: &mut [u64],
    pieces: &[(usize, usize)],
    span: (usize, usize),
    now: u64,
    written: &[(usize, u64)],
    subs: &[(usize, u64, u64, u16)],
    stale: &mut Vec<(PiecePage, bool)>,
    runs: &mut Vec<(usize, usize)>,
    #[cfg(feature = "diagnostics")] why: &mut Vec<(usize, usize, bool)>,
) {
    const KERNEL_PAGE: usize = 4096;
    const SUB_PAGES: usize = PAGE / KERNEL_PAGE;
    stale.clear();
    runs.clear();
    #[cfg(feature = "diagnostics")]
    why.clear();
    let base = start / PAGE;
    let end = start + len;
    let first = pieces[0].0 / PAGE;
    let last = (pieces[pieces.len() - 1].1 - 1) / PAGE;
    let mut writes = written.iter().skip_while(|&&(p, _)| p < first).peekable();
    let mut sub_iter = subs.iter().skip_while(|s| s.0 < first).peekable();
    let needed = last + 1 - first;
    if stale.capacity() < needed {
        stale.reserve(needed - stale.len());
    }
    for page in first..=last {
        let write = match writes.peek() {
            Some(&&(p, w)) if p == page => {
                writes.next();
                w
            }
            _ => 0,
        };
        while sub_iter.peek().is_some_and(|s| s.0 < page) {
            sub_iter.next();
        }
        let sub = sub_iter
            .peek()
            .filter(|s| s.0 == page && s.1 == write && write != 0)
            .map(|s| (s.2, s.3));
        let at = &mut copied[page - base];
        let taken = *at;
        if taken == 0 || write > taken {
            let entry = if let Some((prev_ask, bits)) = sub
                && taken != 0
                && prev_ask <= taken
                && bits != 0
                && bits != u16::MAX
            {
                PiecePage::Sub(bits)
            } else {
                PiecePage::Whole
            };
            stale.push((entry, taken == 0));
            if (page * PAGE).max(start) >= span.0 && ((page + 1) * PAGE).min(end) <= span.1 {
                *at = now;
            }
        } else {
            stale.push((PiecePage::Clean, false));
        }
    }
    for &(a, b) in pieces {
        let mut run: Option<usize> = None;
        let (lo, hi) = (a / PAGE, (b - 1) / PAGE);
        for page in lo..=hi {
            let (kind, first_copy) = stale[page - first];
            match kind {
                PiecePage::Clean => {
                    if let Some(r) = run.take() {
                        push_contiguous_run(runs, (r * PAGE).max(a), (page * PAGE).min(b));
                    }
                }
                PiecePage::Whole => {
                    #[cfg(feature = "diagnostics")]
                    {
                        let (x, y) = ((page * PAGE).max(a), ((page + 1) * PAGE).min(b));
                        if x < y {
                            why.push((x, y, first_copy));
                        }
                    }
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = first_copy;
                    run.get_or_insert(page);
                }
                PiecePage::Sub(bits) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        let (x, y) = ((page * PAGE).max(a), ((page + 1) * PAGE).min(b));
                        if x < y {
                            why.push((x, y, first_copy));
                        }
                    }
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = first_copy;
                    if let Some(r) = run.take() {
                        push_contiguous_run(runs, (r * PAGE).max(a), (page * PAGE).min(b));
                    }
                    let mut k = 0usize;
                    while k < SUB_PAGES {
                        if bits & (1 << k) == 0 {
                            k += 1;
                            continue;
                        }
                        let k_start = k;
                        while k < SUB_PAGES && (bits & (1 << k)) != 0 {
                            k += 1;
                        }
                        let sub_from = (page * PAGE + k_start * KERNEL_PAGE).max(a);
                        let sub_to = (page * PAGE + k * KERNEL_PAGE).min(b);
                        push_contiguous_run(runs, sub_from, sub_to);
                    }
                }
            }
        }
        if let Some(r) = run {
            push_contiguous_run(runs, (r * PAGE).max(a), ((hi + 1) * PAGE).min(b));
        }
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn plan_stale_piece_spans(
    start: usize,
    len: usize,
    copied: &mut [u64],
    pieces: &[(usize, usize)],
    span: (usize, usize),
    now: u64,
    written: &[(usize, u64)],
    subs: &[(usize, u64, u64, u16)],
) -> (Vec<(usize, usize)>, Vec<(usize, usize, bool)>) {
    let mut stale = Vec::new();
    let mut runs = Vec::new();
    #[cfg(feature = "diagnostics")]
    let mut why = Vec::new();
    plan_stale_piece_spans_into(
        start,
        len,
        copied,
        pieces,
        span,
        now,
        written,
        subs,
        &mut stale,
        &mut runs,
        #[cfg(feature = "diagnostics")]
        &mut why,
    );
    #[cfg(feature = "diagnostics")]
    {
        (runs, why)
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        (runs, Vec::new())
    }
}

// Fixed-size equality compiles to two SIMD comparisons on Windows x64.
// Only the first or last unequal chunk needs a byte-wise search.
const DIFF_CHUNK: usize = 32;

/// Where `a` and `b` first differ within their common length.
fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    let (offset, a, b) = match a_chunks.iter().zip(b_chunks).position(|(x, y)| x != y) {
        Some(i) => (i * DIFF_CHUNK, &a_chunks[i][..], &b_chunks[i][..]),
        None => (len - a_tail.len(), a_tail, b_tail),
    };
    a.iter().zip(b).position(|(x, y)| x != y).map(|i| offset + i)
}

/// Where `a` and `b` last differ within their common length.
fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    if let Some(i) = a_tail.iter().zip(b_tail).rposition(|(x, y)| x != y) {
        return Some(len - a_tail.len() + i);
    }
    let chunk = a_chunks.iter().zip(b_chunks).rposition(|(x, y)| x != y)?;
    a_chunks[chunk]
        .iter()
        .zip(&b_chunks[chunk])
        .rposition(|(x, y)| x != y)
        .map(|i| chunk * DIFF_CHUNK + i)
}

/// The unit shader writes are looked for and put back in.
const PIECE: usize = 64 << 10;

// The snapshots of a submission's shader-written ranges, and the compare
// that finds what the shaders wrote, run on several threads across ranges.
//
// Both ran range by range on the submitting thread, a range on several
// threads only if it was 16 MiB or more. The ranges left on the CPU's side
// since the big buffers went to the card are small and many: in one run,
// 7,024 declared ranges a frame, 375 MB of them compared after the card
// ran in 563 pieces of work, none of 16 MiB: 51 ms a frame of snapshots
// and 35 ms of comparing, one thread, bound by one core's memory speed.
//
// So a submission's snapshots are noted as it is prepared
// and taken together when its refreshes are done, just before it goes to
// the card ([`take_snapshots`]), and the compares of everything declared
// run together after the card ([`find_all`]), both cut into pieces of
// work of about 1 MiB for a few threads that are kept ([`wide`]). The
// bytes taken and the bytes compared are the same ones: a range's bytes
// cannot change between the moment it is declared and the end of the
// preparing (a declared range is left alone by every refresh, the title's
// own copies write title memory and not the copy, and the card runs the
// lists only afterwards).

type Job = Box<dyn FnOnce() + Send>;

/// Threads kept for [`wide`]: what they are to do, a batch to each call
/// of it, and the word that there is something.
struct Workers {
    jobs: Mutex<Vec<WideBatch>>,
    more: std::sync::Condvar,
}

/// The jobs of one call of [`wide`] not yet taken: the call's number and
/// the jobs.
struct WideBatch {
    id: u64,
    jobs: std::collections::VecDeque<Job>,
}

thread_local! {
    /// This thread's calls of [`wide`] are counted apart ([`wide_behind`]).
    static WIDE_BEHIND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The calling thread's calls of [`wide`] are counted apart from the
/// submitting side's ([`WIDE_POOL`]: the thread that lands flights).
pub(crate) fn wide_behind() {
    WIDE_BEHIND.with(|b| b.set(true));
}

/// Since the last frame-rate line, of [`wide`] calls of more than one job:
/// calls of the submitting side and their wall time (microseconds), the
/// time those callers waited for the kept threads after their own jobs;
/// the same for calls from behind ([`wide_behind`]); jobs of another call
/// run by a caller.
static WIDE_POOL: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// [`WIDE_POOL`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn wide_stats() -> [u64; 7] {
    std::array::from_fn(|i| WIDE_POOL[i].swap(0, Ordering::Relaxed))
}

/// The next job: the first batch's; empty batches are let go.
fn next_job(batches: &mut Vec<WideBatch>) -> Option<Job> {
    let pick = batches.iter().position(|b| !b.jobs.is_empty())?;
    let job = batches[pick].jobs.pop_front();
    batches.retain(|b| !b.jobs.is_empty());
    job
}

fn workers() -> &'static Workers {
    static WORKERS: std::sync::OnceLock<Workers> = std::sync::OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let workers = WORKERS.get_or_init(|| Workers {
        jobs: Mutex::new(Vec::new()),
        more: std::sync::Condvar::new(),
    });
    STARTED.call_once(|| {
        let n = crate::cpus::threads(crate::cpus::Pool::Wide);
        for i in 0..n {
            let _ = std::thread::Builder::new().name(format!("larp-wide-{i}")).spawn(move || {
                crate::host::frame_thread();
                let workers = WORKERS.get().expect("made above");
                loop {
                    let job = {
                        let mut jobs = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
                        let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
                        loop {
                            if let Some(job) = next_job(&mut jobs) {
                                break job;
                            }
                            jobs = workers.more.wait(jobs).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    let _zone = larp_tracy::zone!("refresh job");
                    job();
                }
            });
        }
    });
    workers
}

pub(super) fn wide_threads() -> usize {
    crate::cpus::threads(crate::cpus::Pool::Wide)
}

/// Runs `jobs` on the kept threads and on this one, and returns when all
/// of them are done. The jobs copy and compare memory; they do not panic.
fn wide(jobs: Vec<Job>) {
    let n = jobs.len();
    wide_with(wide_small::on(), wide_small::Work::refreshes(n, n.saturating_mul(4 << 10)), jobs);
}

fn wide_priced(work: wide_small::Work, jobs: Vec<Job>) {
    wide_with(wide_small::on(), work, jobs);
}

pub(super) fn wide_with(small: bool, work: wide_small::Work, jobs: Vec<Job>) {
    let _zone = larp_tracy::zone!("refreshes spread over threads");
    let helpers = wide_threads();
    let wake = match wide_small::plan(small, work, jobs.len(), helpers) {
        wide_small::Plan::Here => {
            for job in jobs {
                job();
            }
            return;
        }
        wide_small::Plan::Wake(n) => n,
    };
    static CALLS: AtomicU64 = AtomicU64::new(0);
    let id = CALLS.fetch_add(1, Ordering::Relaxed);
    let behind = WIDE_BEHIND.with(|b| b.get());
    let started = std::time::Instant::now();
    let workers = workers();
    let left = Arc::new((Mutex::new(jobs.len()), std::sync::Condvar::new()));
    {
        let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        let jobs = jobs
            .into_iter()
            .map(|job| {
                let left = left.clone();
                Box::new(move || {
                    job();
                    let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
                    *n -= 1;
                    if *n == 0 {
                        left.1.notify_all();
                    }
                }) as Job
            })
            .collect();
        queue.push(WideBatch { id, jobs });
    }
    if wake >= helpers {
        workers.more.notify_all();
    } else {
        for _ in 0..wake {
            workers.more.notify_one();
        }
    }
    loop {
        let job = {
            let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
            // Whatever is at the head of the line.
            let foreign = queue.iter().position(|b| !b.jobs.is_empty()).is_some_and(|i| queue[i].id != id);
            let job = next_job(&mut queue);
            if foreign && job.is_some() {
                WIDE_POOL[6].fetch_add(1, Ordering::Relaxed);
            }
            job
        };
        match job {
            Some(job) => {
                let _zone = larp_tracy::zone!("refresh job");
                job()
            }
            None => break,
        }
    }
    let ran = started.elapsed();
    let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
    let _noted = crate::stall::doing(crate::stall::Doing::WideWait, *n as u64);
    while *n > 0 {
        n = left.1.wait(n).unwrap_or_else(|e| e.into_inner());
    }
    drop(n);
    let at = if behind { 3 } else { 0 };
    WIDE_POOL[at].fetch_add(1, Ordering::Relaxed);
    WIDE_POOL[at + 1].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    WIDE_POOL[at + 2].fetch_add(started.elapsed().saturating_sub(ran).as_micros() as u64, Ordering::Relaxed);
}

/// [`wide`], for the host's own work on host copies (a submission's
/// refreshes, the merge of what shaders wrote to card copies).
#[allow(dead_code)]
pub(crate) fn wide_run(jobs: Vec<Box<dyn FnOnce() + Send>>) {
    wide(jobs);
}

#[allow(dead_code)]
pub(crate) fn wide_run_priced(work: wide_small::Work, jobs: Vec<Box<dyn FnOnce() + Send>>) {
    wide_priced(work, jobs);
}

/// About this many bytes to a piece of work for [`wide`].
const WIDE_JOB: usize = 1 << 20;

/// The snapshots noted while a submission is prepared
/// (from, to, bytes), taken by [`take_snapshots`].
static SNAPS: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

/// When a submission's refreshes are done and before its lists go to the
/// card: takes the snapshots [`Shadow::writing`] noted.
pub(crate) fn take_snapshots() {
    let _zone = larp_tracy::zone!("snapshots of ranges shaders may write");
    let snaps = std::mem::take(&mut *SNAPS.lock().unwrap_or_else(|e| e.into_inner()));
    if snaps.is_empty() {
        return;
    }
    RACE[6].fetch_add(snaps.len() as u64, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    let _timed = Timed(std::time::Instant::now(), 9);
    #[cfg(feature = "diagnostics")]
    SNAP_STATS[8].fetch_add(1, Ordering::Relaxed);
    let snap_count = snaps.len();
    let snap_bytes: usize = snaps.iter().map(|&(_, _, len)| len).sum();
    wide_priced(wide_small::Work::bytes(snap_count, snap_bytes), copy_jobs(snaps));
}

/// Diagnostics, since the last frame-rate line: refreshes around declared
/// ranges ([`Shadow::update`]) and the gaps they refreshed.
#[cfg(feature = "diagnostics")]
static GAPS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// [`GAPS`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn gaps_stats() -> [u64; 2] {
    std::array::from_fn(|i| GAPS[i].swap(0, Ordering::Relaxed))
}

/// Diagnostics, since the last frame-rate line, of [`Shadow::writing`]:
/// calls (0), declared ranges they found in the copy (1), microseconds
/// waiting for the lock of `pending` (2), of the flights' counts (3), of
/// `before` (4), (5 unused); snapshot buffers made (6) and
/// the microseconds that took (7); [`take_snapshots`] calls (8) and their
/// microseconds (9); bytes noted for snapshots (10); flights' counted
/// ranges the calls found (11); calls that found the snapshot's memory
/// without `before`'s lock (12).
#[cfg(feature = "diagnostics")]
static SNAP_STATS: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];

/// [`SNAP_STATS`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn snap_stats() -> [u64; 13] {
    std::array::from_fn(|i| SNAP_STATS[i].swap(0, Ordering::Relaxed))
}

/// Diagnostics: adds the microseconds since its start to [`SNAP_STATS`]'s
/// slot when dropped.
#[cfg(feature = "diagnostics")]
struct Timed(std::time::Instant, usize);

#[cfg(feature = "diagnostics")]
impl Drop for Timed {
    fn drop(&mut self) {
        SNAP_STATS[self.1].fetch_add(self.0.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// `m` locked; with diagnostics, the time spent waiting for it (only when
/// it was held) counted in [`SNAP_STATS`]'s slot `slot`.
fn locked<T>(m: &Mutex<T>, slot: usize) -> std::sync::MutexGuard<'_, T> {
    match m.try_lock() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            #[cfg(feature = "diagnostics")]
            let waiting = std::time::Instant::now();
            let g = m.lock().unwrap_or_else(|e| e.into_inner());
            #[cfg(feature = "diagnostics")]
            SNAP_STATS[slot].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            #[cfg(not(feature = "diagnostics"))]
            let _ = slot;
            g
        }
    }
}

/// `copies` (from, to, bytes) as pieces of work of about [`WIDE_JOB`]
/// bytes each: long ones cut, short ones together.
fn copy_jobs(copies: Vec<(usize, usize, usize)>) -> Vec<Job> {
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<(usize, usize, usize)> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<(usize, usize, usize)>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if !group.is_empty() {
            jobs.push(Box::new(move || {
                for (src, dst, len) in group {
                    // SAFETY: the caller's ranges: a host copy's mapping and
                    // its snapshot, which do not overlap.
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
                }
            }));
        }
    };
    for (src, dst, len) in copies {
        let mut at = 0;
        while at < len {
            let n = (WIDE_JOB - bytes).min(len - at);
            group.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    jobs
}

/// For each of `work` (a copy not in the card's memory
/// and a range `[address, end)` its shaders may have written, declared and
/// not yet done), the 64 KiB pieces that differ from the snapshot, as
/// [`Shadow::copy_back_with`] takes them; found on several threads.
pub(crate) fn find_all(work: &[(Arc<Shadow>, usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    let _zone = larp_tracy::zone!("what shaders wrote: find changed pieces");
    let scans = work
        .iter()
        .map(|(shadow, address, end)| {
            let (from, to) = shadow.inside(*address, end.saturating_sub(*address));
            if shadow.mapped {
                mapped_read(1, to.saturating_sub(from));
            }
            // The snapshot's memory stays until the range is done with
            // (`copy_back_done`), which comes after this.
            match shadow.before.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                Some(before) => (shadow.data as usize, before.as_ptr() as usize, shadow.start as usize, from, to),
                None => {
                    if from < to {
                        let id = shadow.id;
                        race(4, || format!("copy {id}: compare of {address:#x}..{end:#x} found no snapshot"));
                    }
                    (0, 0, 0, 0, 0)
                }
            }
        })
        .collect();
    find_pieces(scans)
}

/// For each of `scans` (where a copy's bytes are, where its snapshot's
/// are, the title address the copy starts at, offsets from and to): the
/// 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
/// [`Shadow::differing`] cuts them) of `[from, to)` whose bytes differ, as
/// (offset, bytes) in order. On several threads ([`wide`]), in pieces of
/// work of about [`WIDE_JOB`] bytes that hold whole pieces.
fn find_pieces(scans: Vec<(usize, usize, usize, usize, usize)>) -> Vec<Vec<(usize, usize)>> {
    // What a job finds: (which scan, its place among that scan's jobs, the
    // pieces).
    type Found = Vec<(usize, usize, Vec<(usize, usize)>)>;
    // A job's part of a scan: the scan, then which and place.
    type Part = (usize, usize, usize, usize, usize, usize, usize);
    let found: Arc<Mutex<Found>> = Arc::default();
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<Part> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<Part>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if group.is_empty() {
            return;
        }
        let found = found.clone();
        jobs.push(Box::new(move || {
            let mut mine: Found = Vec::with_capacity(group.len());
            for (data, before, start, from, to, which, place) in group {
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    // SAFETY: inside the copy's mapping and its snapshot
                    // (which holds the copy's bytes at the copy's offsets);
                    // nothing writes either while a submission's results
                    // are compared.
                    let (now, old) = unsafe {
                        (
                            std::slice::from_raw_parts((data + at) as *const u8, n),
                            std::slice::from_raw_parts((before + at) as *const u8, n),
                        )
                    };
                    if now != old {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                mine.push((which, place, pieces));
            }
            found.lock().unwrap_or_else(|e| e.into_inner()).extend(mine);
        }));
    };
    let count = scans.len();
    let total_scan_bytes: usize = scans.iter().map(|&(_, _, _, from, to)| to.saturating_sub(from)).sum();
    for (which, (data, before, start, from, to)) in scans.into_iter().enumerate() {
        let (mut at, mut place) = (from, 0);
        while at < to {
            // Cut where pieces end, so that every job sees whole pieces.
            let room = (WIDE_JOB - bytes).max(PIECE);
            let mut next = (at + room).min(to);
            if next < to {
                next -= (start + next) % PIECE;
                if next <= at {
                    next = (at + PIECE - (start + at) % PIECE).min(to);
                }
            }
            group.push((data, before, start, at, next, which, place));
            bytes += next - at;
            place += 1;
            at = next;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    wide_priced(wide_small::Work::bytes(count, total_scan_bytes), jobs);
    let mut found = std::mem::take(&mut *found.lock().unwrap_or_else(|e| e.into_inner()));
    found.sort_unstable_by_key(|f| (f.0, f.1));
    let mut out = vec![Vec::new(); count];
    for (which, _, pieces) in found {
        out[which].extend(pieces);
    }
    out
}

/// Since the last frame-rate line, of the shader-written ranges looked for
/// on the CPU (copies not in the card's memory): bytes snapshotted in
/// windows outside buffers and in title buffers' copies; bytes compared in
/// windows, in buffers' copies, and of those in copies of 1 MiB or more;
/// ranges compared in windows and in buffers' copies.
static BACK_CLASS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Periodic always-on Stage 0 `FN2-MEM.6` readback/diff summary logged at `INFO`
/// level (not gated on `RUST_LOG=debug`) once every 5 s in gameplay (`host.rs`).
pub(crate) fn mem6_periodic_log() {
    ensure_mem6_shutdown_log();
    static LAST_MEM6_TICK: AtomicU64 = AtomicU64::new(0);
    let now_s = crate::host::now_ms() / 1000;
    let prev_s = LAST_MEM6_TICK.load(Ordering::Relaxed);
    if now_s < prev_s.saturating_add(5) {
        return;
    }
    if LAST_MEM6_TICK
        .compare_exchange(prev_s, now_s, Ordering::Relaxed, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    static LAST_MEM6: Mutex<Option<Mem6Counters>> = Mutex::new(None);
    static LAST_NS3_24: Mutex<Option<(u64, u64, u64, u64)>> = Mutex::new(None);
    let now = mem6_counters();
    let (rb_skipped, rb_direct) = crate::copyback::readbacks::stage0_counters();
    let mem_faults = crate::memory::faults_seen();
    let wc_saved = crate::wcheap::shadow_bytes_saved();
    let ns3_now = (rb_skipped, rb_direct, mem_faults, wc_saved);
    let prev = {
        let mut last = LAST_MEM6.lock().unwrap_or_else(|e| e.into_inner());
        let prev = *last;
        *last = Some(now);
        prev
    };
    let ns3_changed = {
        let mut last = LAST_NS3_24.lock().unwrap_or_else(|e| e.into_inner());
        let changed = *last != Some(ns3_now);
        *last = Some(ns3_now);
        changed
    };
    let changed = prev.is_none_or(|p| p != now) || ns3_changed;
    if changed {
        let p = prev.unwrap_or(Mem6Counters {
            merge_piece_bytes: 0,
            merge_piece_calls: 0,
            store_runs_bytes: 0,
            store_runs_calls: 0,
            declared_writes_total: 0,
            readback_ring_bytes: 0,
            gpu_internal_taken_skips: 0,
        });
        let ring = crate::copyback::readbacks::ring_totals();
        let (pr_calls, pr_bufs) = crate::copyback::post_read_barrier_totals();
        tracing::info!(
            d_merge_piece_bytes = now.merge_piece_bytes.saturating_sub(p.merge_piece_bytes),
            d_merge_piece_calls = now.merge_piece_calls.saturating_sub(p.merge_piece_calls),
            d_declared_writes = now.declared_writes_total.saturating_sub(p.declared_writes_total),
            d_readback_ring_bytes = now.readback_ring_bytes.saturating_sub(p.readback_ring_bytes),
            d_taken_skips = now.gpu_internal_taken_skips.saturating_sub(p.gpu_internal_taken_skips),
            shadow_merge_piece_bytes = now.merge_piece_bytes,
            shadow_merge_piece_calls = now.merge_piece_calls,
            shadow_store_runs_bytes = now.store_runs_bytes,
            shadow_store_runs_calls = now.store_runs_calls,
            shadow_declared_writes_total = now.declared_writes_total,
            shadow_readback_ring_bytes = now.readback_ring_bytes,
            shadow_gpu_internal_taken_skips = now.gpu_internal_taken_skips,
            ring_reused = ring.reused,
            ring_wraps = ring.wraps,
            ring_retired = ring.retired,
            ring_overflows = ring.overflows,
            ring_promoted_buffers = ring.promoted_buffers,
            ring_promoted_bytes = ring.promoted_bytes,
            ring_demoted_conflicts = ring.demoted_conflicts,
            post_read_barriers = pr_calls,
            post_read_sources = pr_bufs,
            readback_hash_scans_skipped = rb_skipped,
            readback_direct_landings = rb_direct,
            memory_faults_seen = mem_faults,
            wcheap_shadow_bytes_saved = wc_saved,
            "FN2-MEM.6 readback/diff counters"
        );
        if readback_audit_enabled() {
            let map = READBACK_AUDIT.lock().unwrap_or_else(|e| e.into_inner());
            if !map.is_empty() {
                tracing::info!(
                    offenders = %format_readback_audit_summary(&map),
                    "FN2-MEM.6 LARP_READBACK_AUDIT top offenders"
                );
            }
        }
    }
}

/// For the frame-rate line: where the CPU's search for shader writes goes
/// (per frame). A copy of a title buffer can go to the card's memory,
/// where the card does the search ([`CARD_LEAST`]); a
/// window outside buffers cannot as the code stands.
pub(crate) fn back_line(frames: f64) {
    mem6_periodic_log();
    let _ = frames;
    #[cfg(feature = "diagnostics")]
    cold_skip_log(frames);
    #[cfg(feature = "diagnostics")]
    {
        let s = STORED.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
        if s[0] > 0.0 {
            tracing::debug!(
                "what the card changed, stored into title memory per frame: {:.1} stores of {:.1} runs, {:.1} KB stored \
                 of {:.1} KB from each store's first run to its last",
                s[0],
                s[1],
                s[3] / 1024.0,
                s[2] / 1024.0,
            );
        }
    }
    let c: Vec<f64> = BACK_CLASS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if c.iter().all(|&v| v == 0.0) {
        return;
    }
    let mb = |v: f64| v / (1 << 20) as f64;
    tracing::debug!(
        "shader writes looked for on the CPU per frame: {:.1} MB compared in {:.0} ranges of windows outside buffers ({:.1} MB \
         snapshotted), {:.1} MB in {:.0} ranges of title buffers' copies ({:.1} MB snapshotted), of them {:.1} MB in copies \
         of 1 MiB or more (the card would look there)",
        mb(c[2]),
        c[5],
        mb(c[0]),
        mb(c[3]),
        c[6],
        mb(c[1]),
        mb(c[4]),
    );
}

/// What [`Shadow::copy_back_with`] does with a piece that differs from the
/// snapshot: `host` is the copy's bytes there, `old` the snapshot's. From
/// the first byte that differs to the last, title memory is read into
/// `title` (scratch, sized to that stretch) by `read` (the stretch's offset
/// in the piece, where to), the GPU's bytes are put in ([`merge_piece`])
/// and `host` takes the result. The stretch's offset in the piece, with
/// `runs` (scratch) holding the runs to store, as offsets in the stretch
/// (the bytes are `title`'s); none if nothing differs or title memory is
/// not there.
fn back_piece(
    host: &mut [u8],
    old: &[u8],
    title: &mut Vec<u8>,
    runs: &mut Vec<(usize, usize)>,
    read: impl FnOnce(usize, &mut [u8]) -> bool,
) -> Option<(usize, usize, bool)> {
    // From the first byte that differs to the last: title memory is read
    // there only (a shader that sets a few words of a piece cost a read, a
    // walk and a write of all 64 KiB of it).
    let first = first_difference(host, old)?;
    let last = last_difference(host, old).unwrap_or(first);
    let n = last + 1 - first;
    let (host, old) = (&mut host[first..=last], &old[first..=last]);
    if title.len() < n {
        title.resize(n, 0);
    }
    let title = &mut title[..n];
    if !read(first, title) {
        return None;
    }
    let conflict = has_concurrent_cpu_write(host, old, title);
    // Title memory with the GPU's bytes put in; the copy takes the title's
    // bytes in turn (a title write after the read marks its page written,
    // and the copy's next refresh takes it).
    runs.clear();
    let merged = merge_piece(host, old, title, 0, runs);
    host.copy_from_slice(title);
    (!runs.is_empty()).then_some((first, merged, conflict))
}

/// Since the last frame-rate line, of [`Shadow::merge_under_writes`]: pages
/// compared, changed runs put in, and their bytes.
static MERGED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// [`MERGED`], taken.
pub(crate) fn merged_stats() -> [u64; 3] {
    [0, 1, 2].map(|i| MERGED[i].swap(0, Ordering::Relaxed))
}

/// The runs of bytes where `now` differs from `was` (of one length), as
/// (offset, bytes) in order: every differing byte is in a run and no equal
/// byte is.
fn changed_runs_scalar(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    let n = now.len().min(was.len());
    let mut runs = Vec::new();
    let mut i = 0;
    while i < n {
        // Equal bytes, eight at a time while they last.
        while i + 8 <= n && now[i..i + 8] == was[i..i + 8] {
            i += 8;
        }
        while i < n && now[i] == was[i] {
            i += 1;
        }
        if i >= n {
            break;
        }
        let first = i;
        while i < n && now[i] != was[i] {
            i += 1;
        }
        runs.push((first, i - first));
    }
    runs
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn changed_runs_avx2(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    use std::arch::x86_64::{__m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8};

    let n = now.len().min(was.len());
    // Each set bit marks a byte that changed. XOR adjacent bits to find
    // boundaries, carrying the open run across vectors and into the tail, with
    // 128-byte 4-vector unrolled fast-forward across uniform stretches (`09-darner`).
    let mut runs = Vec::new();
    let mut start = None;
    let mut i = 0;
    while i + 32 <= n {
        while i % 128 == 0 && i + 128 <= n {
            // SAFETY: all four unaligned 32-byte loads per slice are within `n`.
            let uniform = unsafe {
                use std::arch::x86_64::{_mm256_and_si256, _mm256_or_si256};
                let eq = |offset| {
                    let a = _mm256_loadu_si256(now.as_ptr().add(i + offset).cast::<__m256i>());
                    let b = _mm256_loadu_si256(was.as_ptr().add(i + offset).cast::<__m256i>());
                    _mm256_cmpeq_epi8(a, b)
                };
                let (a, b, c, d) = (eq(0usize), eq(32), eq(64), eq(96));
                if start.is_none() {
                    _mm256_movemask_epi8(_mm256_and_si256(_mm256_and_si256(a, b), _mm256_and_si256(c, d))) == -1
                } else {
                    _mm256_movemask_epi8(_mm256_or_si256(_mm256_or_si256(a, b), _mm256_or_si256(c, d))) == 0
                }
            };
            if !uniform {
                break;
            }
            i += 128;
        }
        if i + 32 > n {
            break;
        }
        // SAFETY: both slices contain the complete unaligned 32-byte window.
        let diff = unsafe {
            let a = _mm256_loadu_si256(now.as_ptr().add(i).cast::<__m256i>());
            let b = _mm256_loadu_si256(was.as_ptr().add(i).cast::<__m256i>());
            !_mm256_movemask_epi8(_mm256_cmpeq_epi8(a, b)) as u32
        };
        let mut edges = diff ^ ((diff << 1) | u32::from(start.is_some()));
        while edges != 0 {
            let at = i + edges.trailing_zeros() as usize;
            if let Some(first) = start.take() {
                runs.push((first, at - first));
            } else {
                start = Some(at);
            }
            edges &= edges - 1;
        }
        i += 32;
    }
    for at in i..n {
        if now[at] != was[at] {
            start.get_or_insert(at);
        } else if let Some(first) = start.take() {
            runs.push((first, at - first));
        }
    }
    if let Some(first) = start {
        runs.push((first, n - first));
    }
    runs
}

fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    {
        if now.len().min(was.len()) >= 32 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime AVX2 feature check succeeded above.
            return unsafe { changed_runs_avx2(now, was) };
        }
    }
    changed_runs_scalar(now, was)
}

/// Host copies alive (also those only a list, a descriptor pass or a
/// snapshot still holds) and the bytes of title memory they copy.
pub(crate) static LIVE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Of them, copies of memory the GPU owns ([`Shadow::owned`]): how many,
/// their buffers' bytes in the card's memory, and how many are windows
/// outside buffers.
static OWNED_LIVE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// For the reservations' lines: [`OWNED_LIVE`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn owned_copies() -> [u64; 3] {
    std::array::from_fn(|i| OWNED_LIVE[i].load(Ordering::Relaxed))
}

/// For the alias pool's line (`crate::regions::log_pool`): the copies of
/// memory the GPU owns that start in `[from, to)` and are not taken
/// buffers' ([`Shadow::owned`]), each once: its title memory (start,
/// length) and whether it is a window outside buffers. Read only.
#[cfg(feature = "diagnostics")]
pub(crate) fn owned_in(from: u64, to: u64) -> Vec<(u64, u64, bool)> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    let mut add = |s: &Arc<Shadow>| {
        if s.is_owned_flag()
            && !s.is_taken_flag()
            && !s.is_fed()
            && !s.is_pieces_flag()
            && s.uploaded.is_none()
            && seen.insert(Arc::as_ptr(s) as usize)
        {
            out.push((s.start, s.len, s.is_window_flag()));
        }
    };
    for entry in buffers().range((from, 0)..(to, 0)) {
        if let Some(s) = &entry.1.shadow {
            add(s);
        }
    }
    for s in LOOSE.lock().unwrap_or_else(|e| e.into_inner()).range((from, 0)..(to, 0)) {
        add(s.1);
    }
    out
}

/// Of them, copies of taken buffers of the write-combined heap
/// ([`Shadow::taken`]): how many, and their buffers' bytes in the card's
/// memory.
static TAKEN_LIVE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the write-combined heap's lines: [`TAKEN_LIVE`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn taken_copies() -> [u64; 2] {
    std::array::from_fn(|i| TAKEN_LIVE[i].load(Ordering::Relaxed))
}

/// Copies of buffer objects of `crate::bufobj` ([`Shadow::uploaded_copy`]): how
/// many, and their buffers' bytes in the card's memory. Not among
/// [`OWNED_LIVE`].
static UPLOADED_LIVE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the buffer objects' lines: [`UPLOADED_LIVE`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn uploaded_copies() -> [u64; 2] {
    std::array::from_fn(|i| UPLOADED_LIVE[i].load(Ordering::Relaxed))
}

impl Drop for Shadow {
    fn drop(&mut self) {
        // Never counted (`Shadow::pieces`).
        if self.is_pieces_flag() {
            return;
        }
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(self.len, Ordering::Relaxed);
        let window = self.is_window_flag();
        if self.mapped {
            MAPPED[0].fetch_sub(self.len, Ordering::Relaxed);
        }
        let tracked_size = if self.slot_len != 0 {
            u64::from(self.slot_len)
        } else {
            self.len.next_multiple_of(1 << 16)
        };
        if self.uploaded.is_some() {
            UPLOADED_LIVE[0].fetch_sub(1, Ordering::Relaxed);
            UPLOADED_LIVE[1].fetch_sub(tracked_size, Ordering::Relaxed);
        } else if self.is_fed() {
            // Not among the copies of memory the GPU owns.
        } else if self.is_owned_flag() {
            OWNED_LIVE[0].fetch_sub(1, Ordering::Relaxed);
            OWNED_LIVE[1].fetch_sub(tracked_size, Ordering::Relaxed);
            if window {
                OWNED_LIVE[2].fetch_sub(1, Ordering::Relaxed);
            }
            if self.is_taken_flag() {
                TAKEN_LIVE[0].fetch_sub(1, Ordering::Relaxed);
                TAKEN_LIVE[1].fetch_sub(tracked_size, Ordering::Relaxed);
            }
        } else if self.card.is_none() && !window && !self.mapped && self.len.next_multiple_of(1 << 16) < CARD_LEAST {
            SMALL[0].fetch_sub(1, Ordering::Relaxed);
        }
        if let Some(lease) = self.slab.take() {
            let bytes = usize::try_from(self.len.next_multiple_of(64 << 10)).unwrap_or(usize::MAX);
            crate::host::retire_as_release(crate::host::Retiring::CopyHeap, bytes, lease);
        }
        if let Some(card) = &mut self.card {
            CARD_BYTES[0].fetch_sub(card.size, Ordering::Relaxed);
            if card.before.get_mut().unwrap_or_else(|e| e.into_inner()).is_some() {
                CARD_BYTES[1].fetch_sub(card_hash_bytes(card.size), Ordering::Relaxed);
            }
        }
    }
}

/// The 64 KiB pieces, cut at multiples of 64 KiB of title memory, that
/// hold offsets `[from, to)` of a copy of memory from `start` on
/// (`from < to`); piece 0 holds offset 0.
fn pieces_of(start: usize, from: usize, to: usize) -> std::ops::Range<usize> {
    let first = start / PIECE;
    (start + from) / PIECE - first..(start + to - 1) / PIECE - first + 1
}

/// The offsets that piece `piece` holds of a copy of `len` bytes of memory
/// from `start` on.
fn piece_at(start: usize, len: usize, piece: usize) -> (usize, usize) {
    let first = start / PIECE;
    let lo = ((first + piece) * PIECE).saturating_sub(start);
    let hi = ((first + piece + 1) * PIECE - start).min(len);
    (lo, hi)
}

/// Copies of windows outside buffers let go since the start, and their
/// bytes.
static LET_GO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the memory line: the windows let go since the start and their
/// bytes, and of the bytes of the windows alive, how many lie between the
/// lowest and the highest address ever asked for in each.
#[cfg(feature = "diagnostics")]
pub(crate) fn windows() -> [u64; 3] {
    let asked: u64 = {
        let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        loose
            .values()
            .map(|s| {
                let low = s.asked[0].load(Ordering::Relaxed);
                let high = s.asked[1].load(Ordering::Relaxed);
                high.saturating_sub(low)
            })
            .sum()
    };
    [LET_GO[0].load(Ordering::Relaxed), LET_GO[1].load(Ordering::Relaxed), asked]
}

/// For the memory line, of the windows alive: the bytes of their pages
/// ever copied from title memory (the rest of each window is memory the
/// host zeroed and nothing read: what a window made no bigger than what is
/// read would not hold); the windows a descriptor slot shows and their
/// bytes (they stay until the title writes the slot again); the windows a
/// list or a pass over the heap holds and their bytes; and the windows
/// asked for without a length (root views) and their bytes.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_use() -> [u64; 7] {
    let mut out = [0u64; 7];
    // Drop `LOOSE` before locking each `s.copied` so diagnostics never block
    // concurrent window lookups/allocations (`02-larpcity #6291`).
    let snapshot: Vec<Arc<Shadow>> = {
        let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        loose.values().cloned().collect()
    };
    for s in &snapshot {
        let copied = s.copied.lock().unwrap_or_else(|e| e.into_inner());
        let pages = copied.iter().filter(|&&at| at != 0).count() as u64;
        out[0] += (pages * PAGE as u64).min(s.len);
        if crate::host::references(&s.buffer) > 1 {
            out[1] += 1;
            out[2] += s.len;
        }
        // `snapshot` holds one extra clone beyond `LOOSE`, so `> 2` means a
        // list or heap pass also holds `s`.
        if Arc::strong_count(s) > 2 {
            out[3] += 1;
            out[4] += s.len;
        }
        if s.unsized_asks.load(Ordering::Relaxed) > 0 {
            out[5] += 1;
            out[6] += s.len;
        }
    }
    out
}

/// Lets go of the copies of windows outside buffers that nothing names any
/// more. They were never freed, and the world's streaming keeps asking for
/// new ones: 648 windows (2.8 GB) when the cutscene began, 974 (4.3 GB)
/// eight minutes later. A window goes when
/// - only the table of windows holds its copy: no list not yet reset reads
///   or writes it, no pass over the heap keeps its range, no submission is
///   comparing it;
/// - only the copy holds its host buffer: no descriptor slot views it (a
///   slot keeps the buffer it views, `HostHeap::kept`), so no draw can read
///   it through a slot made earlier;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next read of that memory makes a new copy and copies the window
/// again. Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    crate::cardmem::placeline::mover();
    if DIR_RETIRED_COUNT.load(Ordering::Acquire) != 0 {
        // Advance the EBR safe watermark strictly OUTSIDE `BUFFERS.write()` so
        // `FlushProcessWriteBuffers()` never stalls concurrent recording/submit
        // readers behind the global write lock!
        let safe = advance_dir_safe_epoch();
        let drained = match BUFFERS.try_write() {
            Ok(mut map) => map.reclaim_dir_retired_up_to(safe),
            Err(std::sync::TryLockError::WouldBlock) => Vec::new(),
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner().reclaim_dir_retired_up_to(safe),
        };
        reap_dir_retired(drained);
    }
    const IDLE_FRAMES: u64 = 4;
    const SLICE_BUDGET: std::time::Duration = std::time::Duration::from_millis(2);
    static SWEEP_START: AtomicU64 = AtomicU64::new(0);
    static SWEEP_LEN: AtomicU64 = AtomicU64::new(0);
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    if let Ok(mut views) = GATHERS.try_lock() {
        views.retain(|_, s| {
            // A descriptor may hold just the COM resource between making and
            // resolving it. Do not lose the corresponding source plan then.
            if Arc::strong_count(s) == 1 && crate::host::references(&s.buffer) == 1 {
                gone.push(s.clone());
                return false;
            }
            true
        });
    }
    const IDLE_SHADOW_BATCH_BYTES: usize = 16 * 1024 * 1024;
    if LOOSE_COUNT.load(Ordering::Acquire) != 0 {
        // Query RAM / VRAM pressure strictly OUTSIDE `LOOSE.try_lock()` so
        // system memory queries never inflate lock hold time (`#6291`).
        let mut idle_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
        let figures = crate::cardmem::figures();
        if crate::cardmem::over_target() {
            idle_ms = idle_ms.min(500);
        } else if crate::cardmem::low_vram()
            && figures.is_some_and(|f| f.used > f.budget * 3 / 4)
        {
            idle_ms = idle_ms.min(1_500);
        }
        // With the card's memory at its target, a window whose copy is in
        // it goes after the shortest wait, whatever the PC's memory says.
        let vram_tight = figures.is_some_and(|f| f.used + f.reserve() >= f.target());
        let vram_idle_ms = if vram_tight { idle_ms.min(2_000) } else { idle_ms };

        // Non-blocking try_lock: if a recording thread currently holds LOOSE,
        // skip this 1 s sweep tick instead of stalling the submit thread.
        // Held from the look to the removal: `loose` hands a copy out under
        // the same lock, so none is handed out in between.
        if let Ok(mut map) = LOOSE.try_lock() {
            if map.is_empty() {
                SWEEP_START.store(0, Ordering::Relaxed);
                SWEEP_LEN.store(0, Ordering::Relaxed);
            } else {
                let started = std::time::Instant::now();
                let cursor = (SWEEP_START.load(Ordering::Relaxed), SWEEP_LEN.load(Ordering::Relaxed));
                let mut idle: Vec<(u64, u64)> = Vec::new();
                let mut next_cursor: Option<(u64, u64)> = None;
                let range_start = if cursor == (0, 0) {
                    std::ops::Bound::Unbounded
                } else {
                    std::ops::Bound::Excluded(cursor)
                };
                for (i, (&key, s)) in map.range((range_start, std::ops::Bound::Unbounded)).enumerate() {
                    // Bound each sweep tick to 2 ms so a large LOOSE map never hitches
                    // the submit thread; resume from `key` on the next tick.
                    if i & 63 == 63 && started.elapsed() >= SLICE_BUDGET {
                        next_cursor = Some(key);
                        break;
                    }
                    // A window of memory the GPU owns holds its bytes alone: kept.
                    let limit_ms = if s.mapped || s.card.is_some() { vram_idle_ms } else { idle_ms };
                    if !s.is_owned_flag()
                        && Arc::strong_count(s) == 1
                        && crate::host::long_ago(s.used.load(Ordering::Relaxed), limit_ms, IDLE_FRAMES)
                        && crate::host::references(&s.buffer) == 1
                    {
                        idle.push(key);
                    }
                }
                let (ns, nl) = next_cursor.unwrap_or((0, 0));
                SWEEP_START.store(ns, Ordering::Relaxed);
                SWEEP_LEN.store(nl, Ordering::Relaxed);
                let removed: Vec<Arc<Shadow>> = idle
                    .into_iter()
                    .filter_map(|key| {
                        let shadow = map.remove(&key)?;
                        // Notify `descriptor::stage` while holding `LOOSE` (matching
                        // line ~12329) so weak `CopyMemo` caches selectively invalidate
                        // evicted ranges (`89-larp-antigravity 8b56263`, GPL-3.0-or-later).
                        crate::descriptor::stage::changed(key.0, key.0.saturating_add(key.1));
                        Some(shadow)
                    })
                    .collect();
                LOOSE_COUNT.store(map.len(), Ordering::Release);
                if !removed.is_empty() {
                    CACHE_EPOCHS.loose_gen.fetch_add(1, Ordering::Release);
                    gone.extend(removed);
                }
            }
        }
    } else {
        SWEEP_START.store(0, Ordering::Relaxed);
        SWEEP_LEN.store(0, Ordering::Relaxed);
    }
    if let Ok(mut carded) = CARDED.try_lock() {
        carded.retain(|w| w.strong_count() > 0);
    }
    if !gone.is_empty() {
        let (went, bytes) = (gone.len(), gone.iter().map(|s| s.len).sum::<u64>());
        crate::host::trail(|| {
            format!("sweep: {went} host copies of windows of title memory let go ({} KiB), held by no list and no slot", bytes >> 10)
        });
        LET_GO[0].fetch_add(went as u64, Ordering::Relaxed);
        LET_GO[1].fetch_add(bytes, Ordering::Relaxed);
        // Batch retired shadows into ~16 MiB chunks (`#6291`) so `larp-reaper`
        // processes one boxed Vec per chunk instead of locking per shadow.
        batch_shadow_chunks(
            gone,
            IDLE_SHADOW_BATCH_BYTES,
            |s| s.len as usize,
            |chunk_bytes, batch| crate::host::retire_release_many(batch.len(), chunk_bytes, batch),
        );
    }
}

/// Groups retired shadows into chunks of at most `max_bytes` (always emitting
/// at least one item per chunk if an item exceeds `max_bytes`, `#6291`).
fn batch_shadow_chunks<T>(
    items: Vec<T>,
    max_bytes: usize,
    mut bytes_of: impl FnMut(&T) -> usize,
    mut emit: impl FnMut(usize, Vec<T>),
) {
    let mut batch: Vec<T> = Vec::new();
    let mut batch_bytes: usize = 0;
    for item in items {
        let b = bytes_of(&item);
        if !batch.is_empty() && batch_bytes.saturating_add(b) > max_bytes {
            emit(batch_bytes, std::mem::take(&mut batch));
            batch_bytes = 0;
        }
        batch_bytes = batch_bytes.saturating_add(b);
        batch.push(item);
    }
    if !batch.is_empty() {
        emit(batch_bytes, batch);
    }
}

/// Of windows outside buffers, each given as its copy (the `Arc`'s
/// address), its bytes, the holders of the `Arc` and the references on its
/// host buffer, each copy once: how many there are and their bytes; those
/// something holds beside their table (a list not yet reset, a pass over
/// the heap, a numbering of `crate::memory`) and their bytes; those a view
/// slot shows (a slot keeps the buffer it views) and their bytes. The last
/// two are what [`let_go_idle`] leaves however long nothing asked for them.
fn windows_held(windows: impl Iterator<Item = (usize, u64, usize, u32)>) -> [u64; 6] {
    let mut seen = std::collections::HashSet::new();
    let mut out = [0u64; 6];
    for (copy, bytes, holders, references) in windows {
        if !seen.insert(copy) {
            continue;
        }
        out[0] += 1;
        out[1] += bytes;
        if holders > 1 {
            out[2] += 1;
            out[3] += bytes;
        }
        if references > 1 {
            out[4] += 1;
            out[5] += bytes;
        }
    }
    out
}

/// Every build's memory line, once a minute and at the first report: the
/// process's memory beside what of the layer's grows with the time played
/// and what keeps it (a run whose memory grows for hours says here which of
/// these grew with it).
pub(crate) fn memory_line() {
    const EVERY_MS: u64 = 60_000;
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let next = NEXT.load(Ordering::Relaxed);
    if now < next || NEXT.compare_exchange(next, now + EVERY_MS, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let windows = {
        let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        windows_held(loose.values().map(|s| {
            (Arc::as_ptr(s) as usize, s.len, Arc::strong_count(s), crate::host::references(&s.buffer))
        }))
    };
    let kept: u64 = POOL.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|v| v.capacity() as u64).sum();
    let numbered = crate::memory::held();
    let (started, finished) = crate::host::submissions();
    let waiting = crate::host::retired_waiting();
    crate::host::retire_buckets_line();
    tracing::info!(
        "memory: process {} MB private and resident; host copies of title memory {} alive {} MB; placed textures kept \
         {}; snapshot buffers kept {} MB; submissions started and not finished {}; objects waiting for one to finish {}",
        crate::host::private_resident() >> 20,
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed) >> 20,
        crate::resource::placed_textures(),
        kept >> 20,
        started.saturating_sub(finished),
        waiting,
    );
    tracing::info!(
        "  windows of title memory outside buffers {} alive {} MB ({} MB mapped in the card's memory), {} of them {} MB \
         held beside their table, {} of them {} MB shown by a view slot, {} let go so far {} MB",
        windows[0],
        windows[1] >> 20,
        MAPPED[0].load(Ordering::Relaxed) >> 20,
        windows[2],
        windows[3] >> 20,
        windows[4],
        windows[5] >> 20,
        LET_GO[0].load(Ordering::Relaxed),
        LET_GO[1].load(Ordering::Relaxed) >> 20,
    );
    tracing::info!(
        "  copies numbered for shaders that read title memory by address {} alive {} MB, {} of them {} MB named by \
         none lately, {} held by nothing else let go so far {} MB",
        numbered[0],
        numbered[1] >> 20,
        numbered[2],
        numbered[3] >> 20,
        numbered[4],
        numbered[5] >> 20,
    );
}

/// For the memory line: host copies alive and their bytes, of them the
/// windows of memory outside buffers and their bytes, and the snapshot
/// buffers kept for reuse and the bytes they reserve.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 6] {
    let (windows, window_bytes) = {
        let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        // Each copy once: a window may stand under several keys.
        let mut seen = std::collections::HashSet::new();
        let bytes: u64 = loose
            .values()
            .filter(|s| seen.insert(Arc::as_ptr(s) as usize))
            .map(|s| s.len)
            .sum();
        (seen.len() as u64, bytes)
    };
    let (kept, kept_bytes) = {
        let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        (pool.len() as u64, pool.iter().map(|v| v.capacity() as u64).sum::<u64>())
    };
    [
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
        windows,
        window_bytes,
        kept,
        kept_bytes,
    ]
}

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

/// Whether making a buffer view can succeed later on the same copy
/// (`W9A-6` / `02-larpcity #6873`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BufferFailure {
    /// The requested view is incompatible with this copy.
    Refused,
    /// The host could not create a required resource this time.
    Retry,
}

/// Offset in a logical buffer, excluding any padding of its host allocation
/// (`W9A-6` / `02-larpcity #6873`).
#[inline]
pub(crate) fn logical_offset((start, len): (u64, u64), address: u64) -> Option<u64> {
    address.checked_sub(start).filter(|&at| at < len)
}

/// Classification of an in-flight GPU submission's potential read of a [`Shadow`]
/// when `LARP_FRAME_AHEAD` is outstanding (`V4-B4b`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum InflightRead {
    /// No in-flight tracked submission (and no bindless descriptor heap) may read this shadow.
    None,
    /// Exact highest `[GRAPHICS, COMPUTE]` fence values of tracked readers not yet
    /// completed (`> completed[q]`).
    Fences([u64; 2]),
    /// Conservative fail-closed: untracked shadow kind, bindless `HeapPassSpans`
    /// member, or submission without a finalized per-queue fence -> wait on full
    /// frame-ahead copy barrier.
    Ahead,
}

/// Reason a [`Shadow`] returned [`InflightRead::Ahead`] (diagnostics only).
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum AheadReason {
    Untracked,
    InHeapSpans,
    Unfenced,
    Other,
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn classify_inflight_read(
    tracked: bool,
    in_heap_spans: bool,
    submitted_sub: u64,
    unfenced_sub: u64,
    last_fence_sub: u64,
    last_fence: [u64; 2],
    finished: u64,
    completed: [u64; 2],
) -> InflightRead {
    if !tracked || in_heap_spans {
        return InflightRead::Ahead;
    }
    if submitted_sub <= finished {
        return InflightRead::None;
    }
    if unfenced_sub > finished || last_fence_sub < submitted_sub {
        return InflightRead::Ahead;
    }
    let need = [
        if last_fence[0] > completed[0] { last_fence[0] } else { 0 },
        if last_fence[1] > completed[1] { last_fence[1] } else { 0 },
    ];
    if need == [0, 0] {
        InflightRead::None
    } else {
        InflightRead::Fences(need)
    }
}

impl Shadow {
    #[inline(always)]
    fn flag(&self, mask: u8) -> bool {
        (self.hot_flags & mask) != 0
    }

    #[inline(always)]
    fn is_fed(&self) -> bool {
        self.flag(FLAG_FED)
    }

    #[inline(always)]
    fn is_owned_flag(&self) -> bool {
        self.flag(FLAG_OWNED)
    }

    #[inline(always)]
    fn is_taken_flag(&self) -> bool {
        self.flag(FLAG_TAKEN)
    }

    #[inline(always)]
    fn is_pieces_flag(&self) -> bool {
        self.flag(FLAG_PIECES)
    }

    #[inline(always)]
    fn is_window_flag(&self) -> bool {
        self.flag(FLAG_WINDOW)
    }

    #[inline(always)]
    fn is_has_gather(&self) -> bool {
        self.flag(FLAG_HAS_GATHER)
    }

    #[allow(clippy::too_many_arguments)]
    fn recompute_hot_flags(
        &mut self,
        fed: bool,
        owned: bool,
        taken: bool,
        pieces: bool,
        window: bool,
        has_gather: bool,
    ) {
        self.hot_flags = pack_hot_flags(
            fed,
            owned,
            taken,
            pieces,
            window,
            has_gather,
            !self.direct.is_null(),
            self.uploaded.is_some(),
        );
    }

    fn set_gather_flag(&mut self, has_gather: bool) {
        self.recompute_hot_flags(
            self.is_fed(),
            self.is_owned_flag(),
            self.is_taken_flag(),
            self.is_pieces_flag(),
            self.is_window_flag(),
            has_gather,
        );
    }

    /// The host GPU address of a title address inside the buffer.
    #[inline(always)]
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// Cached base GPU virtual address of `self.buffer` (`0` offset in the
    /// underlying `ID3D12Resource`), avoiding per-draw `GetGPUVirtualAddress()`.
    #[inline(always)]
    pub(crate) fn buffer_gpu(&self) -> u64 {
        self.gpu.wrapping_sub(u64::from(self.base))
    }

    /// Prefetches `Shadow`'s read-mostly CL0 (`0..64 B`) into L1D ahead of
    /// batched lookups or retirement loops.
    #[inline(always)]
    pub(crate) fn prefetch_cl0(&self) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `self` is a valid live `Shadow` and `prefetcht0` is a non-faulting hint.
        unsafe {
            std::arch::x86_64::_mm_prefetch(
                std::ptr::from_ref(self).cast::<i8>(),
                std::arch::x86_64::_MM_HINT_T0,
            );
        }
    }

    /// Prefetches `Shadow`'s dedicated `held_lists` cache line (CL2) with write
    /// intent (`prefetchw`) ahead of `note_held` / `note_unheld` (`LOCK XADD`),
    /// avoiding a Shared -> Modified RFO upgrade stall on cross-core lines.
    #[inline(always)]
    pub(crate) fn prefetch_held(&self) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `self.held_lists` is inside a live `Shadow`; `prefetchw` is a
        // non-faulting architectural cache-hint (NOP on CPUs without 3DNowPrefetch).
        unsafe {
            std::arch::asm!(
                "prefetchw [{0}]",
                in(reg) std::ptr::from_ref(&self.held_lists),
                options(nostack, preserves_flags, readonly),
            );
        }
    }

    /// Prefetches `Shadow`'s CL0 (`tracks_inflight`) and CL3 (`last_sub` /
    /// `last_fence`) ahead of batched submission stamping.
    #[inline(always)]
    pub(crate) fn prefetch_submit(&self) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `self` and `self.last_sub` are inside a live `Shadow`.
        unsafe {
            std::arch::x86_64::_mm_prefetch(
                std::ptr::from_ref(self).cast::<i8>(),
                std::arch::x86_64::_MM_HINT_T0,
            );
            std::arch::x86_64::_mm_prefetch(
                std::ptr::from_ref(&self.last_sub).cast::<i8>(),
                std::arch::x86_64::_MM_HINT_T0,
            );
        }
    }

    /// The title memory the copy is of: its start and length.
    #[inline(always)]
    pub(crate) fn span(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// Whether this `bufobj` shadow has a direct ReBAR `GPU_UPLOAD` CPU mapping.
    #[inline(always)]
    pub(crate) fn has_direct(&self) -> bool {
        !self.direct.is_null()
    }

    /// Whether this shadow participates in per-submission GPU reader tracking
    /// (`last_sub` / `last_fence` / `in_heap_spans`). Covers all `direct`
    /// shadows plus non-direct `uploaded`/`taken` shadows (excluding `fed`,
    /// `pieces`, and `gather` views), i.e. the shadows that enter `OWNED_SENDS`.
    /// Immutable after construction; precomputed in CL0 `hot_flags`.
    #[inline(always)]
    pub(crate) fn tracks_inflight(&self) -> bool {
        debug_assert_eq!(self.is_has_gather(), !self.gather.is_empty());
        debug_assert_eq!(
            self.flag(FLAG_TRACKS_INFLIGHT),
            !self.direct.is_null()
                || ((self.uploaded.is_some() || self.is_taken_flag())
                    && !self.is_fed()
                    && !self.is_pieces_flag()
                    && !self.is_has_gather())
        );
        self.flag(FLAG_TRACKS_INFLIGHT)
    }

    /// Blocks until `lookup()` finishes the initial `Upload::First` direct write
    /// and local-core `_mm_sfence()` on this `direct` shadow.
    #[cold]
    fn wait_direct_ready(&self) {
        if !self.direct_ready.load(Ordering::Acquire) {
            let _g = self.direct_lock.lock().unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Notes that a `HostList` recorded a reference to this `direct` shadow
    /// (`Deferred::copies_held`), blocking in-place direct CPU overwrites until
    /// that list retires and clears.
    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn note_held(&self) {
        if !self.direct.is_null() {
            self.held_lists.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// Fast variant of [`Self::note_held`] when the caller already checked
    /// [`Self::has_direct`]. Preserves `SeqCst` for Dekker ordering against
    /// `can_direct_bufobj_write`.
    #[inline(always)]
    pub(crate) fn note_held_direct(&self) {
        debug_assert!(!self.direct.is_null());
        self.held_lists.fetch_add(1, Ordering::SeqCst);
    }

    /// Releases a `HostList`'s recorded hold on this `direct` shadow after GPU
    /// retirement (called from `Deferred::clear` / `Drop`).
    #[inline(always)]
    pub(crate) fn note_unheld(&self) {
        if !self.direct.is_null() {
            let prev = self.held_lists.fetch_sub(1, Ordering::Release);
            debug_assert!(prev > 0, "direct shadow held_lists underflow");
        }
    }

    /// Stamps the latest submission number that references this tracked shadow
    /// during preparation so concurrent direct CPU writes fall back to queued
    /// copies while it is being prepared or in flight. Does not advance
    /// [`Shadow::submitted_sub`] until the submission actually enters a host
    /// GPU queue ([`Shadow::note_read_fence`] / [`Shadow::note_unfenced_submitted`]).
    #[inline(always)]
    pub(crate) fn note_submitted(&self, number: u64) {
        if self.tracks_inflight() && self.last_sub.load(Ordering::Relaxed) < number {
            self.last_sub.fetch_max(number, Ordering::Release);
        }
    }

    /// Marks submission `number` as submitted to a host GPU queue without an
    /// exact per-queue host fence (unwaited async `rt::buildq` launches or
    /// slab/readback `PreBatch` uploads). Keeps [`Shadow::inflight_read`]
    /// fail-closed (`Ahead`) until `finished >= number`.
    #[inline]
    pub(crate) fn note_unfenced_submitted(&self, number: u64) {
        if self.tracks_inflight() {
            if self.unfenced_sub.load(Ordering::Relaxed) < number {
                self.unfenced_sub.fetch_max(number, Ordering::Release);
            }
            if self.submitted_sub.load(Ordering::Relaxed) < number {
                self.submitted_sub.fetch_max(number, Ordering::Release);
            }
            if self.last_sub.load(Ordering::Relaxed) < number {
                self.last_sub.fetch_max(number, Ordering::Release);
            }
        }
    }

    /// Records the exact host fence `fence` signalled behind submission `number`
    /// on host queue `queue` (`0` = `GRAPHICS`, `1` = `COMPUTE`) and publishes
    /// [`Shadow::submitted_sub`] after the fence fields.
    #[inline]
    pub(crate) fn note_read_fence(&self, number: u64, queue: usize, fence: u64) {
        if !self.tracks_inflight() {
            return;
        }
        if fence == 0 || queue >= 2 {
            self.note_unfenced_submitted(number);
            return;
        }
        if self.last_fence[queue].load(Ordering::Relaxed) < fence {
            self.last_fence[queue].fetch_max(fence, Ordering::Release);
        }
        if self.last_fence_sub.load(Ordering::Relaxed) < number {
            self.last_fence_sub.fetch_max(number, Ordering::Release);
        }
        if self.submitted_sub.load(Ordering::Relaxed) < number {
            self.submitted_sub.fetch_max(number, Ordering::Release);
        }
        if self.last_sub.load(Ordering::Relaxed) < number {
            self.last_sub.fetch_max(number, Ordering::Release);
        }
    }

    /// Marks this shadow as present in at least one descriptor-heap
    /// `HeapPassSpans` snapshot (`SeqCst` paired with `HEAP_PASS_UNSUBMITTED`
    /// and bindless heap submission).
    #[inline]
    pub(crate) fn mark_in_heap_spans(&self) {
        if !self.in_heap_spans.load(Ordering::Relaxed) {
            self.in_heap_spans.store(true, Ordering::SeqCst);
        }
    }

    #[inline]
    pub(crate) fn is_in_heap_spans(&self) -> bool {
        self.in_heap_spans.load(Ordering::Acquire)
    }

    /// Checks whether any already-submitted GPU work may still be reading this
    /// shadow buffer (`V4-B4b`). Does not check `held_lists` or prepare-only
    /// [`Shadow::last_sub`] because unsubmitted lists (including the current
    /// submission) are ordered behind the copy queue by `Host::behind_copies`,
    /// while every already-submitted list has published `submitted_sub` (with
    /// `last_fence` or `unfenced_sub`) under `Host::submitted`.
    #[inline]
    pub(crate) fn inflight_read(&self, finished: u64, completed: [u64; 2]) -> InflightRead {
        if !self.tracks_inflight() || self.is_in_heap_spans() {
            return InflightRead::Ahead;
        }
        let submitted_sub = self.submitted_sub.load(Ordering::Acquire);
        if submitted_sub <= finished {
            return InflightRead::None;
        }
        let unfenced_sub = self.unfenced_sub.load(Ordering::Acquire);
        let last_fence_sub = self.last_fence_sub.load(Ordering::Acquire);
        let last_fence = [
            self.last_fence[0].load(Ordering::Acquire),
            self.last_fence[1].load(Ordering::Acquire),
        ];
        classify_inflight_read(true, false, submitted_sub, unfenced_sub, last_fence_sub, last_fence, finished, completed)
    }

    /// Diagnostics attribution for why [`Shadow::inflight_read`] returned
    /// [`InflightRead::Ahead`].
    #[cfg(feature = "diagnostics")]
    pub(crate) fn ahead_reason(&self, finished: u64) -> AheadReason {
        if !self.tracks_inflight() {
            AheadReason::Untracked
        } else if self.is_in_heap_spans() {
            AheadReason::InHeapSpans
        } else {
            let submitted_sub = self.submitted_sub.load(Ordering::Acquire);
            if self.unfenced_sub.load(Ordering::Acquire) > finished
                || self.last_fence_sub.load(Ordering::Acquire) < submitted_sub
            {
                AheadReason::Unfenced
            } else {
                AheadReason::Other
            }
        }
    }

    /// True if an in-flight frame-ahead submission (`> finished`) could still be
    /// reading this shadow buffer on the GPU, requiring a copy-queue GPU wait
    /// before a copy-queue write into it (Wave D.1 / `V4-B4b`).
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn may_be_read_by_inflight(&self, finished: u64) -> bool {
        !matches!(self.inflight_read(finished, [0; 2]), InflightRead::None)
    }

    /// Records the copy-queue fence value signaled behind a standalone copy-queue
    /// upload of this `direct` shadow so direct writes resume once DMA finishes.
    #[inline]
    pub(crate) fn note_copy_fence(&self, fence_val: u64) {
        if !self.direct.is_null() {
            self.last_copy_fence.store(fence_val, Ordering::Release);
        }
    }

    #[inline]
    fn copy_dma_idle(&self) -> bool {
        let target = self.last_copy_fence.load(Ordering::Acquire);
        if target == 0 {
            return true;
        }
        if target == u64::MAX {
            return false;
        }
        if crate::host::copy_completed_at_least(target) {
            let _ = self
                .last_copy_fence
                .compare_exchange(target, 0, Ordering::Release, Ordering::Relaxed);
            return true;
        }
        false
    }

    /// Base byte offset of this shadow inside `self.buffer` (`0` for standalone
    /// buffers, `1536`-byte aligned for slab sub-allocations).
    #[inline(always)]
    pub(crate) fn base(&self) -> u64 {
        u64::from(self.base)
    }

    /// Whether this shadow is sub-allocated inside a shared small-buffer slab.
    #[inline(always)]
    pub(crate) fn is_slab(&self) -> bool {
        self.slot_len != 0
    }

    /// The offset of a title address in the host `buffer`, if it lies in the copy.
    #[inline(always)]
    pub(crate) fn offset_in(&self, address: u64) -> Option<u64> {
        logical_offset(self.span(), address).map(|at| u64::from(self.base) + at)
    }

    /// Bytes from a title address to the buffer's end.
    #[inline(always)]
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// Bytes from a title address to the end of the host buffer: a copy in
    /// the card's memory is made on 64 KiB ([`Shadow::owned_copy`],
    /// [`Shadow::uploaded_copy`]) or on `1536` B inside a small-buffer slab,
    /// so a view the host wants on 256 bytes has room past the title's last byte.
    #[inline(always)]
    pub(crate) fn room(&self, address: u64) -> u64 {
        let width = if self.slot_len != 0 {
            u64::from(self.slot_len)
        } else if self.is_owned_flag() {
            self.len.next_multiple_of(1 << 16)
        } else {
            self.len
        };
        (self.start + width).saturating_sub(address)
    }

    /// Whether the memory behind the copy turned out not to be write-watched:
    /// every refresh then copies its whole range.
    pub(crate) fn unwatched(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == NOT_WATCHED
    }

    /// The copy's own monotonic number.
    #[inline(always)]
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// An answer of [`find`] the bind path kept (`crate::draw`) is used again: a window's use is noted
    /// as [`loose`] notes each ask, so that [`let_go_idle`] lets it go only
    /// after the idle time from its last use.
    #[inline(always)]
    pub(crate) fn used_again(&self) {
        if self.is_window_flag() {
            crate::host::note_used(&self.used);
        }
    }

    /// Whether this copy is backed by a title buffer object whose write locks
    /// require tracking in `used_by`.
    #[inline(always)]
    pub(crate) fn has_uploaded(&self) -> bool {
        self.uploaded.is_some()
    }

    /// Whether an unwatched copy is due for its once-per-frame whole refresh
    /// on `frame` (atomic per-shadow gate replacing global `WHOLE` mutex map).
    #[inline]
    pub(crate) fn whole_due(&self, frame: u64) -> bool {
        let stamp = frame.saturating_add(1);
        self.whole_at.fetch_max(stamp, Ordering::Relaxed) < stamp
    }

    /// A use by `list` of `len` bytes at `address` of a copy it asked for
    /// already ([`Shadow::refresh`]) with nothing emptied since
    /// (`HostList::refresh_key`): the list holds the copy and brings it up
    /// to date, so what is left of the ask is the window's use noted
    /// ([`Shadow::used_again`]) and, for a buffer object's copy, the list's
    /// use of it while a write lock on it is open (a lock may open between
    /// two uses).
    #[inline]
    pub(crate) fn used_by(self: &Arc<Self>, list: &HostList, address: u64, len: u64, ask: crate::askwhy::Ask) {
        self.used_again();
        if let Some(object) = &self.uploaded
            && crate::bufobj::any_open_lock()
            && object.lock_open()
            && list.note_open_use(object)
        {
            #[cfg(feature = "diagnostics")]
            crate::bufobj::rings::used(object, address, len, len.min(self.start + self.len - address), ask.who_words());
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = (address, len, ask);
    }

    /// Whether the copy is a window of memory in no known buffer.
    #[inline(always)]
    pub(crate) fn window(&self) -> bool {
        self.is_window_flag()
    }

    /// Offset of a title address in the host `buffer`.
    #[inline(always)]
    pub(crate) fn offset(&self, address: u64) -> u64 {
        u64::from(self.base) + (address - self.start)
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset. `ask`: who asks,
    /// and what the title declared (diagnostics, `crate::askwhy`).
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64, ask: crate::askwhy::Ask) {
        let _zone = larp_tracy::zone_fine!("mirror: refresh asked");
        let Some(logical) = logical_offset(self.span(), address) else {
            return;
        };
        if self.gathered() {
            self.gather_into(list);
            return;
        }
        self.place.asked();
        // The layer's card buffer: only held.
        if self.is_owned_flag() {
            self.owned_use(list, address, len, ask);
            return;
        }
        let len = len.min(self.len - logical);
        list.defer_refresh(self, address as usize, len as usize, ask);
    }

    /// Diagnostics (the bind path's repeat check, `crate::draw`): whether
    /// [`Shadow::refresh`] of `len` bytes at `address` in `list` would push
    /// nothing now: the list asked it since its refreshes were last emptied,
    /// or holds this copy whose card buffer is the layer's.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn refresh_asked(self: &Arc<Self>, list: &HostList, address: u64, len: u64) -> bool {
        let Some(logical) = logical_offset(self.span(), address) else {
            return false;
        };
        if self.is_owned_flag() {
            return list.holds_copy(self);
        }
        let len = len.min(self.len - logical);
        list.refresh_asked(self, address as usize, len as usize)
    }

    /// Whether the copy's card buffer is the layer's own (memory the GPU
    /// owns, a buffer of pieces, and unlike [`Shadow::owned`] also a buffer
    /// object's copy and the fed heap): what a list needs of it is only
    /// that the list holds it ([`Shadow::owned_use`]).
    #[inline(always)]
    pub(crate) fn only_held(&self) -> bool {
        debug_assert_eq!(self.flag(FLAG_ONLY_HELD), self.is_owned_flag() && !self.gathered());
        self.flag(FLAG_ONLY_HELD)
    }

    /// Whether this shadow is a mixed GPU/CPU read-only gather view
    /// (`W9C-6` / `50-larp-nerr 8952554`).
    #[inline(always)]
    pub(crate) fn gathered(&self) -> bool {
        debug_assert_eq!(self.is_has_gather(), !self.gather.is_empty());
        self.is_has_gather()
    }

    /// Record at the use, not in a submission prelude: an earlier dispatch
    /// on this very list may have written a source. CPU bytes go through
    /// list-private scratch, never through a mapping of the destination.
    fn gather_into(self: &Arc<Self>, list: &HostList) {
        list.materialize_pod_prefix(crate::host::frame_compiler::PodFallbackReason::CopyClear);
        list.hold_copy(self);
        for source in &self.gather {
            list.hold_copy(source);
        }
        crate::barriers::wait(list, crate::barriers::Wait::BufferCopyBefore);
        let bounds = self.gather.iter().map(|s| (s.start, s.start + s.len));
        gather_parts(self.start, self.start + self.len, bounds, |at, bytes, owner| {
            let dst = self.offset(at);
            if let Some(index) = owner {
                let source = &self.gather[index];
                // SAFETY: clipped intersection of two live buffers, held until landing.
                unsafe {
                    list.list.CopyBufferRegion(&self.buffer, dst, &source.buffer, source.offset(at), bytes);
                }
            } else {
                let Some((scratch, offset, _, data)) = list.scratch_view(bytes) else {
                    crate::host::fail(format_args!(
                        "no scratch for {bytes} title bytes of a mixed buffer view"
                    ));
                };
                list.defer_fill(data, at as *const u8, bytes as usize, crate::host::StepFrom::FillGather);
                // SAFETY: the list owns this scratch range through execution.
                unsafe {
                    list.list.CopyBufferRegion(&self.buffer, dst, &*scratch, offset, bytes);
                }
            }
        });
        crate::barriers::wait(list, crate::barriers::Wait::BufferCopyAfter);
        list.mark_gpu_work();
    }

    #[inline(always)]
    pub(crate) fn uploaded_object(&self) -> Option<&Arc<crate::bufobj::Object>> {
        self.uploaded.as_ref()
    }

    /// Soundness guard (`37-legend 69404f4`, GPL-3.0-or-later): shaders can reach
    /// this copy by title address through `crate::memory`'s directory from now on.
    /// Any store through the directory is counted but not declared, so leaving out
    /// unchanged pages on later uploads could leave the shader's bytes standing.
    /// Transitions this copy to permanent whole uploads under `self.sent`'s lock
    /// (waiting for any in-flight page-diff read to finish and queue ahead of the
    /// shader store). Coordinator follow-up: invoke from `memory.rs:444` right when
    /// assigning a copy number in the directory.
    #[allow(dead_code)]
    pub(crate) fn reached_by_address(&self) {
        *self.sent.lock().unwrap_or_else(|e| e.into_inner()) = SentPages::Whole;
    }

    /// An ask of `list` for `asked` bytes at `address` (by `ask`) of a copy
    /// whose card buffer is the layer's ([`Shadow::only_held`]): nothing to
    /// bring up to date; the copy, and with it its buffer, lives until the
    /// list is reset, and the submission's plan counts it as read by the
    /// list (`HostList::hold_copy`, once per list). Whether this was the
    /// list's first hold of it. A buffer object's copy also notes the use
    /// if a write lock on the object is open now: a list's read of it under
    /// an open lock is asked here, or follows an ask in the same list made
    /// while that lock was open (`crate::bufobj::opened`).
    #[inline]
    pub(crate) fn owned_use(self: &Arc<Self>, list: &HostList, address: u64, asked: u64, ask: crate::askwhy::Ask) -> bool {
        let len = asked.min(self.left(address));
        let first = list.hold_copy_range(self, address, len, false);
        // A buffer object's copy: its truth is title memory, which is not
        // the GPU's. Gate the cold `Arc<bufobj::Object>` dereference behind
        // `bufobj::any_open_lock()` (co-located with `bufobj::OPENED` in L1D)
        // so closed locks never chase heap pointers on every bind.
        if let Some(object) = &self.uploaded {
            if crate::bufobj::any_open_lock() && object.lock_open() && list.note_open_use(object) {
                #[cfg(feature = "diagnostics")]
                {
                    crate::bufobj::rings::used(object, address, asked, len, ask.who_words());
                }
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = (address, asked, ask);
            return first;
        }
        #[cfg(feature = "diagnostics")]
        {
            // The fed heap: its truth is title memory, not the GPU's. With the
            // feed's check the list notes the read, for its submission.
            if self.is_fed() {
                if crate::heapfeed::check_on() {
                    list.fed_read(address, len, ask);
                }
                return first;
            }
            crate::regions::kept(address as usize, len as usize);
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = (address, asked, ask);
        first
    }

    /// Brings exactly `len` bytes at `address` up to date when `list` is
    /// submitted, copied whole from title memory with nothing asked of the
    /// guards or the write watch ([`Shadow::take_exact`]): a root view read
    /// by the engine's size (`crate::rootsize`). Keeps the copy alive until
    /// the list is reset.
    pub(crate) fn refresh_exact(self: &Arc<Self>, list: &HostList, address: u64, len: u64, ask: crate::askwhy::Ask) {
        let _zone = larp_tracy::zone_fine!("mirror: exact refresh asked");
        if self.is_owned_flag() {
            self.owned_use(list, address, len, ask);
            return;
        }
        let len = len.min(self.start + self.len - address);
        list.defer_exact(self, address as usize, len as usize, ask);
    }

    /// The host buffer's bytes and its creation flags: what every buffer
    /// view made on it is bounded and typed by. Asked of the host once, a
    /// call into it otherwise at every view.
    pub(crate) fn host_shape(&self) -> (u64, windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS) {
        *self.host_shape.get_or_init(|| {
            // SAFETY: a live buffer.
            let d = unsafe { self.buffer.GetDesc() };
            let width = if self.slot_len != 0 {
                u64::from(self.base) + u64::from(self.slot_len)
            } else {
                d.Width
            };
            (width, d.Flags)
        })
    }

    fn new(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64) -> Shadow {
        let pages = (start + len).div_ceil(PAGE as u64) - start / PAGE as u64;
        let chunks = (pages as usize).div_ceil(cold_skip::CHUNK_PAGES);
        LIVE[0].fetch_add(1, Ordering::Relaxed);
        LIVE[1].fetch_add(len, Ordering::Relaxed);
        Shadow {
            buffer,
            gpu,
            start,
            len,
            direct: std::ptr::null_mut(),
            uploaded: None,
            base: 0,
            slot_len: 0,
            hot_flags: 0,
            mapped: false,
            skip_taken: false,
            wb_l0: false,
            needs_zero: false,
            unzeroed: false,
            direct_ready: AtomicBool::new(true),
            _cl0_pad: 0,
            data,
            fed_direct: std::ptr::null_mut(),
            readback: None,
            host_shape: std::sync::OnceLock::new(),
            watched: AtomicU8::new(0),
            _cl_held: Align64,
            held_lists: AtomicU32::new(0),
            _cl_submit: Align64,
            last_sub: AtomicU64::new(0),
            submitted_sub: AtomicU64::new(0),
            last_fence_sub: AtomicU64::new(0),
            unfenced_sub: AtomicU64::new(0),
            last_fence: [const { AtomicU64::new(0) }; 2],
            in_heap_spans: AtomicBool::new(false),
            _cl_direct: Align64,
            direct_lock: Mutex::new(()),
            last_copy_sub: AtomicU64::new(0),
            last_copy_fence: AtomicU64::new(0),
            watch_since: AtomicU64::new(0),
            queued_copies: AtomicU32::new(0),
            tail_zeroed: AtomicBool::new(false),
            _cl_counters: Align64,
            used: AtomicU64::new(crate::host::moment()),
            whole_at: AtomicU64::new(0),
            seen: AtomicU64::new(u64::MAX),
            unsized_asks: AtomicU64::new(0),
            asked: [AtomicU64::new(u64::MAX), AtomicU64::new(0)],
            _cl_cold_ro: Align64,
            id: {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                NEXT.fetch_add(1, Ordering::Relaxed)
            },
            place: crate::cardmem::placeline::Mark::new(),
            gather: Box::default(),
            slab: None,
            _owned_slab: None,
            card: None,
            lines: None,
            l0_heap: None,
            _cl_mutexes: Align64,
            copied: Mutex::new(vec![0; pages as usize]),
            sent: Mutex::new(SentPages::Empty),
            verified: Mutex::new(vec![0; chunks]),
            clean_spans: Mutex::default(),
            pending: Mutex::default(),
            flights: Mutex::default(),
            before: Mutex::default(),
            held: Default::default(),
            has_pending: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// The host copy object of a buffer of pieces (`crate::pieces`):
    /// `buffer` holds the pieces at addresses `[start, start + len)` (`start`
    /// on 64 KiB), and the copy is memory the GPU owns, as
    /// [`Shadow::owned_copy`]'s, with no page of it noted and not counted
    /// with the copies.
    pub(crate) fn pieces(buffer: ID3D12Resource, start: u64, len: u64) -> Shadow {
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), gpu, start, 0);
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        shadow.len = len;
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.recompute_hot_flags(false, true, false, true, false, false);
        shadow
    }

    /// Whether this is a buffer of pieces (`crate::pieces`).
    #[inline(always)]
    pub(crate) fn pieces_buffer(&self) -> bool {
        self.is_pieces_flag()
    }

    /// The host copy of `[start, start + len)`, memory the GPU owns
    /// (`crate::regions::owned`): a buffer in the card's memory of the
    /// copy's size on 64 KiB, made zeroed, that no CPU maps. Shaped as a
    /// copy so that everything that binds, views or keeps one works on it
    /// unchanged; what copies does nothing ([`Shadow::refresh`],
    /// [`Shadow::gpu_writes`], [`Shadow::update`]).
    ///
    /// A buffer of the title's alias pool is placed in the pool's heap
    /// where its host copies share memory (`crate::poolheap`): its bytes
    /// are then another resource's outside its own passes, as on the
    /// console, and it is not zeroed.
    /// Whether `wcheap` taken ring buffers (only ~27 buffers / ~6.6 MB VRAM,
    /// `9.0` lock closes / `4.6 MB` per frame) use ReBAR `GPU_UPLOAD` direct
    /// backing (`LARP_TAKEN_DIRECT`, default ON; `0`/`false`/`off` disables).
    fn taken_direct_enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            !matches!(
                std::env::var("LARP_TAKEN_DIRECT").ok().as_deref().map(str::trim),
                Some("0" | "false" | "off")
            )
        })
    }

    /// Opt-in gate (`LARP_SMALL_UPLOAD_SLAB=1`, default `0` for safe A/B) routing
    /// small (`<= 48 KiB`) `Taken` ring `GPU_UPLOAD` allocations through the
    /// zeroed 8 MiB `shadow::slab::alloc_direct()` pool (`V6-C2`).
    fn small_upload_slab_enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            Self::small_upload_slab_for(std::env::var("LARP_SMALL_UPLOAD_SLAB").ok().as_deref())
        })
    }

    #[inline]
    fn small_upload_slab_for(raw: Option<&str>) -> bool {
        matches!(raw.map(str::trim), Some("1" | "true" | "TRUE" | "on" | "ON"))
    }

    fn owned_copy(start: u64, len: u64, window: bool, taken_ring: bool, initial_data: bool) -> Option<Shadow> {
        let size = len.next_multiple_of(1 << 16);
        let taken = !window && crate::regions::in_taken(start as usize, len as usize);
        let single_backing = crate::wcheap::should_route_single_backing(
            crate::wcheap::contract_all_enabled(),
            taken,
            taken_ring,
            initial_data,
            len,
        );
        let readback = if taken {
            crate::copyback::readbacks::of(start as usize, len as usize)
        } else {
            None
        };
        let pooled = if window { None } else { crate::poolheap::buffer(start as usize, size) }.and_then(|(heap, offset)| {
            let buffer = host()?.owned_title_buffer(size, Some((&heap, offset))).filter(|buffer| crate::poolheap::hold(buffer, &heap));
            if buffer.is_none() {
                crate::poolheap::refused();
            }
            buffer
        });
        let direct_taken_slab = if single_backing
            && pooled.is_none()
            && !window
            && readback.is_none()
            && Self::taken_direct_enabled()
            && Self::small_upload_slab_enabled()
            && len > 0
            && len <= slab::SMALL_UPLOAD_MAX_LEN
            && slab::enabled()
        {
            slab::alloc_direct_zeroed(len)
        } else {
            None
        };
        let direct_taken = if direct_taken_slab.is_none()
            && single_backing
            && pooled.is_none()
            && !window
            && readback.is_none()
            && Self::taken_direct_enabled()
        {
            host()?.placed_uav_buffer_direct_tracked(crate::hostmem::Pool::Copies, size)
        } else {
            None
        };
        let sub = if direct_taken_slab.is_none()
            && direct_taken.is_none()
            && pooled.is_none()
            && !window
            && readback.is_none()
            && len > 0
            && len <= slab::MAX_LEN
            && slab::enabled()
        {
            slab::alloc(len, true).and_then(|(buf, gpu, lease, virgin)| {
                if !virgin && slab::zero_buf().is_none() {
                    drop(lease);
                    None
                } else {
                    Some((buf, gpu, lease, virgin))
                }
            })
        } else {
            None
        };
        let (mut shadow, tracked_size) = if let Some((buffer, direct, gpu, lease)) = direct_taken_slab {
            let slot_len = lease.len;
            let base = lease.base;
            debug_assert!(base <= u32::MAX as u64 && slot_len <= u32::MAX as u64);
            let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), gpu, start, len);
            shadow.base = base as u32;
            shadow.slot_len = slot_len as u32;
            shadow.slab = Some(lease);
            shadow.direct = direct;
            shadow.unzeroed = false;
            *shadow.direct_ready.get_mut() = false;
            (shadow, slot_len)
        } else if let Some((buffer, direct, zeroed)) = direct_taken {
            crate::host::name(&buffer, || {
                let kind = if taken_ring { "taken ring" } else { "wcheap write-once" };
                format!("title memory {start:#x}+{len:#x}, {kind} (GPU_UPLOAD direct)")
            });
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), gpu, start, len);
            shadow.direct = direct;
            shadow.unzeroed = !zeroed;
            *shadow.direct_ready.get_mut() = false;
            (shadow, size)
        } else if let Some((buffer, gpu, lease, virgin)) = sub {
            let slot_len = lease.len;
            let base = lease.base;
            debug_assert!(base <= u32::MAX as u64 && slot_len <= u32::MAX as u64);
            let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), gpu, start, len);
            shadow.base = base as u32;
            shadow.slot_len = slot_len as u32;
            shadow.slab = Some(lease);
            shadow.needs_zero = !virgin;
            (shadow, slot_len)
        } else {
            let (buffer, owned_slab) = match pooled {
                Some(buffer) => (buffer, None),
                None => {
                    let h = host()?;
                    if let Some(buf) =
                        crate::copyheaps::buffer(size, |heap, offset| h.owned_title_buffer(size, Some((heap, offset))))
                    {
                        (buf, None)
                    } else if let Some((buf, placed)) = if window {
                        crate::ownedslab::place_window(size).and_then(|(heap, offset, placed)| {
                            let buf = h
                                .owned_title_buffer(size, Some((&heap, offset)))
                                .filter(|b| crate::poolheap::hold(b, &heap))?;
                            Some((buf, placed))
                        })
                    } else {
                        crate::ownedslab::owned_buffer(size)
                    } {
                        (buf, Some(placed))
                    } else {
                        (h.owned_title_buffer(size, None)?, None)
                    }
                }
            };
            crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}, the GPU's"));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), gpu, start, len);
            shadow._owned_slab = owned_slab;
            (shadow, size)
        };
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.recompute_hot_flags(false, true, taken, false, window, false);
        OWNED_LIVE[0].fetch_add(1, Ordering::Relaxed);
        OWNED_LIVE[1].fetch_add(tracked_size, Ordering::Relaxed);
        if window {
            OWNED_LIVE[2].fetch_add(1, Ordering::Relaxed);
        }
        if taken {
            TAKEN_LIVE[0].fetch_add(1, Ordering::Relaxed);
            TAKEN_LIVE[1].fetch_add(tracked_size, Ordering::Relaxed);
            shadow.readback = readback;
        }
        tracing::trace!(
            start = format_args!("{start:#x}"),
            len,
            window,
            "host copy: of memory the GPU owns, made in the card's memory"
        );
        Some(shadow)
    }

    /// Whether the memory is the GPU's (`crate::regions::owned`): the
    /// copy is the only holder of its bytes, in the card's memory. Not a
    /// buffer object's copy ([`Shadow::uploaded_copy`]) nor the fed heap
    /// ([`Shadow::fed_copy`]): they have that shape, but title memory holds
    /// their bytes too, and the layer's readers read them there.
    #[inline(always)]
    pub(crate) fn owned(&self) -> bool {
        self.is_owned_flag() && self.uploaded.is_none() && !self.is_fed()
    }

    /// The title's graphics heap fed (`crate::heapfeed`): a buffer in the
    /// card's memory of the heap's title buffer's size on 64 KiB, made
    /// zeroed, that no CPU maps, placed over a host heap of its own
    /// ([`Shadow::on_element`] places more in it). Shaped as [`Shadow::owned_copy`]'s, so that
    /// everything that binds, views or keeps a copy works on it unchanged:
    /// nothing refreshes it, guards it, compares it or copies it back
    /// ([`Shadow::refresh`], [`Shadow::gpu_writes`], [`Shadow::update`]);
    /// its bytes go up from title memory through the feed. Not counted with
    /// the copies of memory the GPU owns.
    pub(crate) fn fed_direct_ptr(&self) -> *mut u8 {
        if self.is_fed() { self.fed_direct } else { std::ptr::null_mut() }
    }

    fn fed_copy(start: u64, len: u64) -> Option<Shadow> {
        /// 128 KiB front padding (`2 * 64 KiB` lines) so `Shadow::on_element`
        /// can shift any 12-byte `R32G32B32` offset (even `< 128 KiB`) onto an
        /// element boundary when `LARP_BYTE_VIEWS=0` or on vkd3d-proton.
        const PAD: u64 = 2 << 16;
        let size = len.next_multiple_of(1 << 16);
        let host = host()?;
        if !crate::heapfeed::check_on()
            && crate::heapfeed::space::contiguous_gfx_heap_enabled()
            && let Some(win) = crate::heapfeed::space::ContiguousWindow::create(host, start, len)
        {
            let win = Arc::new(win);
            let (buffer, fed_direct, gpu) = win.shadow_view();
            crate::heapfeed::register_contiguous_window(win);
            let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), gpu, start, len);
            *shadow.watched.get_mut() = NOT_WATCHED;
            shadow.fed_direct = fed_direct;
            shadow.lines = None;
            shadow.recompute_hot_flags(true, true, false, false, false, false);
            return Some(shadow);
        }
        let (buffer, heap, fed_direct) = if !crate::heapfeed::check_on()
            && crate::heapfeed::direct_graphics_heap_enabled()
            && let Some((b, h, d)) = host.uav_buffer_in_heap_direct_at(crate::hostmem::Pool::FedHeap, size, PAD)
        {
            (b, h, d)
        } else {
            let (b, h) = host.uav_buffer_in_heap_at(crate::hostmem::Pool::FedHeap, size, PAD)?;
            (b, h, std::ptr::null_mut())
        };
        crate::host::name(&buffer, || format!("the title's graphics heap {start:#x}+{len:#x}, fed in the card's memory"));
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), gpu, start, len);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.fed_direct = fed_direct;
        shadow.lines = Some(Lines { heap, origin: PAD, bytes: size + PAD, made: Mutex::new(Vec::new()) });
        shadow.recompute_hot_flags(true, true, false, false, false, false);
        Some(shadow)
    }

    /// Wraps a zero-copy `L0` (`OpenExistingHeapFromAddress*`) placed buffer
    /// as a non-watched fed [`Shadow`] (`writes_stay() == true`, `tracks_inflight() == false`).
    /// `buffer` sits in CL0 so D3D12 always releases it strictly before `l0_heap` (CL6+).
    pub(crate) fn from_existing_l0(existing: ExistingL0Heap) -> Shadow {
        let mut shadow = Shadow::new(
            existing.buffer,
            std::ptr::null_mut(),
            existing.gpu,
            existing.base as u64,
            0,
        );
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        shadow.len = existing.size;
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.l0_heap = Some(existing.heap);
        shadow.recompute_hot_flags(true, true, false, false, false, false);
        shadow
    }

    /// Whether this `Shadow` wraps a zero-copy `L0` (`OpenExistingHeapFromAddress*`)
    /// CPU-written read-only heap (`allow_uav = false`).
    #[inline(always)]
    pub(crate) fn is_l0(&self) -> bool {
        self.l0_heap.is_some()
    }

    /// Whether the copy's bytes can be had in a buffer on another element
    /// grid ([`Shadow::on_element`]): the fed heap.
    pub(crate) fn has_grids(&self) -> bool {
        self.lines.is_some()
    }

    /// A host buffer showing the copy's bytes in which title address
    /// `address` lies a whole number of `element`s from the buffer's first
    /// byte: the buffer, the offset of `address` in it, and its bytes.
    /// `None` if the copy has no such buffer.
    ///
    /// A host typed buffer view begins a whole number of elements into its
    /// buffer (`FirstElement`); the console's begins at any address on 4
    /// bytes. The title's views of 12-byte elements (R32G32B32: the entity
    /// boxes `CS_ShadowTileClassify` reads, which the title puts on a
    /// transient page on 16 bytes each frame) are so on an element of the
    /// copy's buffer one time in three, and the other two the view read
    /// nothing. A buffer placed in the same host heap 64 KiB further moves
    /// the grid by 65,536 mod 12 = 4 bytes, so a buffer from the heap's 0th,
    /// 1st or 2nd line has such a view on an element.
    ///
    /// The fed heap's copy is placed over a heap of the layer's for this
    /// ([`Shadow::fed_copy`]): the buffers from its later lines take no
    /// memory and show the copy's bytes, which
    /// reach the card through the copy's own buffer alone (the feed's
    /// copies, in submissions of their own ahead of the lists'; shaders'
    /// writes). No aliasing barrier is recorded between a list's write
    /// through the copy's buffer and its read of the same bytes through
    /// one of these, which D3D12 asks for of overlapping placed resources
    /// within one submission: the host is taken to read a buffer's bytes
    /// where they lie.
    ///
    /// A view in the heap's first line (or its first two, where its bytes
    /// lie 8 past an element) has no line below it to start from, and is
    /// left null. Every other copy is a buffer of its own with no heap to
    /// place in: its views off its elements are left null. Unordered views
    /// off an element are not made here at all (`crate::descriptor::host`
    /// `buffer_uav`).
    pub(crate) fn on_element(&self, address: u64, element: u64) -> Result<(ID3D12Resource, u64, u64), BufferFailure> {
        let lines = self.lines.as_ref().ok_or(BufferFailure::Refused)?;
        let offset = address.checked_sub(self.start).ok_or(BufferFailure::Refused)?;
        let (from, view_offset, bytes) =
            select_element_grid(lines.origin, lines.bytes, offset, element).ok_or(BufferFailure::Refused)?;
        let mut made = lines.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(buffer) = made.iter().find(|m| m.0 == from) {
            return Ok((buffer.1.clone(), view_offset, bytes));
        }
        let buffer = host()
            .and_then(|h| h.uav_buffer_from(&lines.heap, from, bytes))
            .ok_or(BufferFailure::Retry)?;
        crate::host::name(&buffer, || {
            format!("the title's graphics heap fed in the card's memory from {from:#x}, for typed views on an element")
        });
        tracing::debug!(
            "fed graphics heap: a buffer of {} MB placed at {from:#x} of its host heap of {} MB for typed buffer views of \
             {element}-byte elements on its element grid",
            bytes >> 20,
            lines.bytes >> 20
        );
        made.push((from, buffer.clone()));
        Ok((buffer, view_offset, bytes))
    }

    /// Whether this is the fed heap ([`Shadow::fed_copy`]).
    #[inline(always)]
    pub(crate) fn fed(&self) -> bool {
        self.is_fed()
    }

    /// Whether what shaders write stays in the host buffer with nothing to
    /// declare, compare or copy back: the fed heap (its card buffer holds
    /// the card's writes alone).
    #[inline(always)]
    pub(crate) fn writes_stay(&self) -> bool {
        self.is_fed()
    }

    /// The readback object this is the copy of (`crate::copyback`).
    pub(crate) fn readback(&self) -> Option<&Arc<crate::copyback::readbacks::Readback>> {
        self.readback.as_ref()
    }

    /// Whether this is the copy of a buffer object of `crate::bufobj`'s
    /// class ([`Shadow::uploaded_copy`]).
    #[inline(always)]
    pub(crate) fn uploaded(&self) -> bool {
        self.uploaded.is_some()
    }

    /// Diagnostics (the bind path's repeat check, `crate::draw`): the buffer
    /// object this is the copy of.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn object(&self) -> Option<&Arc<crate::bufobj::Object>> {
        self.uploaded.as_ref()
    }

    /// The copy of the buffer object `object` (`crate::bufobj`): as
    /// [`Shadow::owned_copy`]'s, a buffer in the card's memory of the
    /// object's size on 64 KiB, made zeroed, that no CPU maps; counted
    /// apart from the copies of memory the GPU owns. When ReBAR `GPU_UPLOAD`
    /// is available (`LARP_BUFOBJ_DIRECT`, default ON), backs the buffer in
    /// CPU-visible VRAM so non-in-flight uploads write directly without
    /// staging copies or copy-queue waits.
    /// When `zeroed` is `true` (OOM upload fallback, `#5119`), forces a committed
    /// zero-initialized buffer so an unfilled placed copy is never published.
    fn uploaded_copy(object: Arc<crate::bufobj::Object>, zeroed: bool) -> Option<Shadow> {
        let (start, len) = (object.start as u64, object.len as u64);
        let size = len.next_multiple_of(1 << 16);
        let wb_l0_target = !zeroed && len > 0 && len <= 512 << 10 && crate::host::wb_uploads();
        let direct_sub = if !zeroed
            && !wb_l0_target
            && len > 0
            && len <= slab::MAX_LEN
            && slab::enabled()
        {
            slab::alloc_direct(len)
        } else {
            None
        };
        let (mut shadow, tracked_size, made_zeroed) = if wb_l0_target
            && let Some(h) = host()
            && let Some((buffer, direct)) = h.uav_buffer_wb_l0(crate::hostmem::Pool::Copies, size)
        {
            crate::host::name(&buffer, || format!("buffer object {start:#x}+{len:#x}, uploaded (UMA WB L0)"));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), gpu, start, len);
            shadow.direct = direct;
            shadow.wb_l0 = true;
            *shadow.direct_ready.get_mut() = false;
            (shadow, size, true)
        } else if let Some((buffer, direct, gpu, lease, virgin)) = direct_sub {
            let slot_len = lease.len;
            let base = lease.base;
            debug_assert!(base <= u32::MAX as u64 && slot_len <= u32::MAX as u64);
            let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), gpu, start, len);
            shadow.base = base as u32;
            shadow.slot_len = slot_len as u32;
            shadow.slab = Some(lease);
            shadow.direct = direct;
            *shadow.direct_ready.get_mut() = false;
            (shadow, slot_len, virgin)
        } else if !zeroed
            && len > 0
            && len <= slab::MAX_LEN
            && slab::enabled()
            && let Some((buffer, gpu, lease, virgin)) = slab::alloc(len, false)
        {
            let slot_len = lease.len;
            let base = lease.base;
            debug_assert!(base <= u32::MAX as u64 && slot_len <= u32::MAX as u64);
            let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), gpu, start, len);
            shadow.base = base as u32;
            shadow.slot_len = slot_len as u32;
            shadow.slab = Some(lease);
            (shadow, slot_len, virgin)
        } else {
            let size = len.next_multiple_of(1 << 16);
            if zeroed {
                let h = host()?;
                let buffer = h.uav_buffer(crate::hostmem::Pool::Copies, size)?;
                crate::host::name(&buffer, || format!("buffer object {start:#x}+{len:#x}, uploaded (zeroed)"));
                // SAFETY: a live buffer.
                let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                (Shadow::new(buffer, std::ptr::null_mut(), gpu, start, len), size, true)
            } else if let Some((buffer, direct, committed)) =
                host()?.placed_uav_buffer_direct_tracked(crate::hostmem::Pool::Copies, size)
            {
                crate::host::name(&buffer, || format!("buffer object {start:#x}+{len:#x}, uploaded (GPU_UPLOAD direct)"));
                // SAFETY: a live buffer.
                let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), gpu, start, len);
                shadow.direct = direct;
                *shadow.direct_ready.get_mut() = false;
                (shadow, size, committed)
            } else {
                let h = host()?;
                let (buffer, committed) = crate::copyheaps::buffer(size, |heap, offset| h.uav_buffer_from(heap, offset, size))
                    .map(|b| (b, false))
                    .or_else(|| h.placed_uav_buffer_tracked(crate::hostmem::Pool::Copies, size))?;
                crate::host::name(&buffer, || format!("buffer object {start:#x}+{len:#x}, uploaded"));
                // SAFETY: a live buffer.
                let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                (Shadow::new(buffer, std::ptr::null_mut(), gpu, start, len), size, committed)
            }
        };
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.unzeroed = !made_zeroed;
        shadow.uploaded = Some(object);
        shadow.recompute_hot_flags(false, true, false, false, false, false);
        UPLOADED_LIVE[0].fetch_add(1, Ordering::Relaxed);
        UPLOADED_LIVE[1].fetch_add(tracked_size, Ordering::Relaxed);
        Some(shadow)
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (a copy per declared range and submission);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    #[track_caller]
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let _zone = larp_tracy::zone_fine!("mirror: shader writes declared");
        self.place.wrote();
        let len = len.min(self.left(address));
        // Conservative whole-copy directory scans from `crate::memory` pass
        // `explicit_len = 0` so whole-heap directory binds do not serialize
        // unrelated cross-queue reads of the fed graphics heap (`W11A++-4`).
        let explicit_len = if std::panic::Location::caller().file().ends_with("memory.rs") {
            0
        } else {
            len
        };
        // The fed heap: what shaders write stays in its card buffer, and
        // nothing comes back (the title's CPU reads none of it). The list
        // holds it and notes explicit write ranges when async compute is active.
        if self.is_fed() {
            list.hold_copy_range(self, address, explicit_len, true);
            return;
        }
        // A buffer object's copy: shaders writing it is a fault of the
        // class's rule. The object leaves the class (mirrored from its next
        // lookup); what these shaders write stays in this copy.
        if let Some(object) = &self.uploaded {
            object.leave(crate::bufobj::Leave::ShaderWrites);
            list.hold_copy_range(self, address, explicit_len, true);
            return;
        }
        // Memory the GPU owns: what shaders write stays in the copy; of a
        // readback object it is copied back behind the submission.
        if self.is_owned_flag() {
            if self.is_pieces_flag() {
                crate::pieces::gpu_written(address, len);
            }
            list.hold_copy_range(self, address, explicit_len, true);
            if self.readback.is_some() {
                list.note_readback(self, address as usize, len as usize);
            } else {
                note_gpu_internal_taken_skip();
            }
            #[cfg(feature = "diagnostics")]
            crate::regions::unbacked(address as usize, len as usize);
            return;
        }
        // Promote recurring non-window feedback buffers onto explicit
        // fence-tagged `READBACK` rings (retiring `merge_piece`/`store_runs`).
        if explicit_len > 0
            && !self.is_window_flag()
            && self.card.is_none()
            && self.base == 0
            && crate::copyback::readbacks::try_promote_ring_write(self, len as usize)
        {
            list.hold_copy_range(self, address, explicit_len, true);
            list.note_readback(self, address as usize, len as usize);
            return;
        }
        list.defer_gpu_write(self, address as usize, len as usize);
    }

    /// Variant of [`Shadow::gpu_writes`] when the caller already held `self` on
    /// `list` via [`Shadow::owned_use`] or [`Shadow::refresh`], skipping the
    /// redundant `list.hold_copy(self)` check on owned/fed/uploaded copies.
    #[inline]
    #[track_caller]
    pub(crate) fn gpu_writes_held(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let _zone = larp_tracy::zone_fine!("mirror: shader writes declared");
        self.place.wrote();
        let len = len.min(self.left(address));
        if self.is_fed() {
            list.note_held_range(self, address, len, true);
            return;
        }
        if let Some(object) = &self.uploaded {
            object.leave(crate::bufobj::Leave::ShaderWrites);
            list.note_held_range(self, address, len, true);
            return;
        }
        if self.is_owned_flag() {
            if self.is_pieces_flag() {
                crate::pieces::gpu_written(address, len);
            }
            list.note_held_range(self, address, len, true);
            if self.readback.is_some() {
                list.note_readback(self, address as usize, len as usize);
            } else {
                note_gpu_internal_taken_skip();
            }
            #[cfg(feature = "diagnostics")]
            crate::regions::unbacked(address as usize, len as usize);
            return;
        }
        if len > 0
            && !self.is_window_flag()
            && self.card.is_none()
            && self.base == 0
            && crate::copyback::readbacks::try_promote_ring_write(self, len as usize)
        {
            list.note_held_range(self, address, len, true);
            list.note_readback(self, address as usize, len as usize);
            return;
        }
        list.defer_gpu_write(self, address as usize, len as usize);
    }

    /// At submission: a card copy of a flight writes `[address, address +
    /// len)` of this copy from another copy's bytes (`crate::host`'s
    /// refreshes done on the card, its `Closed` ranges). As [`Shadow::writing`]
    /// for refreshes (they leave the range alone until the flight lands)
    /// and for the flights' counts, but with no snapshot: nothing of such a
    /// range is put back into title memory, and the title's bytes are not
    /// put in beside it either ([`Shadow::merge_under_writes`]: the card
    /// copy would write over them).
    ///
    /// Five runs: these ranges were declared with `writing`, and in
    /// windows mapped in the card's memory ([`WINDOW_MAPPED_MOST`]) its
    /// snapshot read them over the bus, write-combined:
    /// under 1 MB a frame took the snapshots from 2.3 ms (a run that had no
    /// such ranges) to 26-120 ms, 62% of the submitting thread (a run's
    /// profile: `copy_jobs` in `take_snapshots`, the loads of the copy).
    pub(crate) fn closing(&self, address: usize, len: usize) {
        if self.is_owned_flag() {
            return;
        }
        let range = (address, address.saturating_add(len));
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        publish_pending_write(&self.has_pending, &mut pending, |pending| {
            self.flights.lock().unwrap_or_else(|e| e.into_inner()).declare(range, PREPARED.load(Ordering::Relaxed));
            pending.insert_closed(range);
        });
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// one snapshot per copy and submission, each byte taken once, when the
    /// first range holding it is declared (the world declares overlapping
    /// views of its 174 MB heap dozens of times, from different offsets: a
    /// snapshot grown to cover each was copied whole every time), in reused
    /// memory (fresh snapshots cost ~2.3 million page faults per world
    /// frame).
    pub(crate) fn writing(&self, address: usize, len: usize) {
        self.writing_many(&[(address, len)]);
    }

    /// Batched variant of [`Shadow::writing`]: declares all `(address, len)`
    /// ranges for this copy in one `pending` / `flights` lock acquisition and
    /// one `SNAPS.extend` (`W11C-7h`, `02-larpcity 97b769c1`).
    pub(crate) fn writing_many(&self, ranges: &[(usize, usize)]) {
        if ranges.is_empty() || self.is_owned_flag() {
            return;
        }
        if self.mapped {
            MAPPED[3].fetch_add(ranges.len() as u64, Ordering::Relaxed);
        }
        let prepared = PREPARED.load(Ordering::Relaxed);
        let mut pending = locked(&self.pending, 2);
        #[cfg(feature = "diagnostics")]
        {
            SNAP_STATS[0].fetch_add(ranges.len() as u64, Ordering::Relaxed);
            SNAP_STATS[1].fetch_add(pending.len() as u64, Ordering::Relaxed);
        }
        // Counted for this submission (once), whether or not an earlier one
        // still holds the range (the copy-back runs on its own thread).
        let mut flights = locked(&self.flights, 3);
        #[cfg(feature = "diagnostics")]
        SNAP_STATS[11].fetch_add(flights.0.len() as u64, Ordering::Relaxed);
        // In the card's memory: no snapshot. What shaders wrote is found on
        // the card (`Host::card_before` reads the declared ranges from the
        // lists).
        if self.card.is_some() {
            publish_pending_write(&self.has_pending, &mut pending, |pending| {
                for &(address, len) in ranges {
                    let range = (address, address.saturating_add(len));
                    flights.declare(range, prepared);
                    pending.insert_open(range);
                }
            });
            drop(flights);
            return;
        }
        let start = self.start as usize;
        let mut parts = Vec::new();
        publish_pending_write(&self.has_pending, &mut pending, |pending| {
            for &(address, len) in ranges {
                let range = (address, address.saturating_add(len));
                flights.declare(range, prepared);
                let (off_from, off_to) = self.inside(address, len);
                pending.insert_open_carving(
                    range,
                    start.saturating_add(off_from),
                    start.saturating_add(off_to),
                    start,
                    &mut parts,
                );
            }
        });
        drop(flights);
        if parts.is_empty() {
            return;
        }
        let taken: usize = parts.iter().map(|&(from, to)| to.saturating_sub(from)).sum();
        BACK_CLASS[usize::from(!self.is_window_flag())].fetch_add(taken as u64, Ordering::Relaxed);
        if self.mapped {
            mapped_read(0, taken);
        }
        let total = self.len as usize;
        let mut before = locked(&self.before, 4);
        #[cfg(feature = "diagnostics")]
        let made = std::time::Instant::now();
        let snapshot = before.get_or_insert_with(|| {
            #[cfg(feature = "diagnostics")]
            SNAP_STATS[6].fetch_add(1, Ordering::Relaxed);
            pooled(total)
        });
        #[cfg(feature = "diagnostics")]
        SNAP_STATS[7].fetch_add(made.elapsed().as_micros() as u64, Ordering::Relaxed);
        let at = snapshot.as_mut_ptr() as usize;
        // Noted, and taken with the submission's other snapshots when its
        // refreshes are done (`take_snapshots`): the range is declared from
        // here on, so nothing changes its bytes before then. The snapshot's
        // memory stays where it is until the range is done with
        // (`copy_back_done`).
        #[cfg(feature = "diagnostics")]
        SNAP_STATS[10].fetch_add(taken as u64, Ordering::Relaxed);
        let mut snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
        let data = self.data as usize;
        snaps.extend(parts.into_iter().filter(|&(from, to)| from < to).map(|(from, to)| (data + from, at + from, to - from)));
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (a fence list read as -1, title+0x4e9b54a). So not the
    /// title's bytes either, as they were read a moment before: only the
    /// runs of bytes the GPU changed are stored ([`merge_piece`],
    /// [`store_runs`]). Returns the bytes
    /// written. The range must lie in ranges declared with
    /// [`Shadow::writing`] and not yet done: `Host::execute` passes the
    /// union of a submission's ranges, each byte once, then calls
    /// [`Shadow::copy_back_done`]. `found` is the pieces of the range that
    /// differ from the snapshot, found beforehand ([`find_all`]).
    pub(crate) fn copy_back_with(&self, address: usize, len: usize, found: Vec<(usize, usize)>) -> usize {
        let _zone = larp_tracy::zone!("what shaders wrote: copy back");
        // (Memory the GPU owns has no declared ranges to put back.)
        if self.is_owned_flag() {
            return 0;
        }
        let snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let mut written = 0;
        let (from, to) = self.inside(address, len);
        let start = self.start as usize;
        self.compared(from, to);
        if let Some(before) = &*snapshot
            && from < to
        {
            // SAFETY: `writing` set the snapshot's bytes of every declared
            // range, at the copy's offsets.
            let before = unsafe { std::slice::from_raw_parts(before.as_ptr().add(from), to - from) };
            // By 64 KiB piece: title memory read only where the GPU wrote.
            let differing = found;
            #[cfg(feature = "diagnostics")]
            let syncing = {
                use crate::copystat::{C, add};
                add(C::BackDiffer, differing.len() as u64);
                std::time::Instant::now()
            };
            // The pieces' guards opened together.
            self.opening(differing.iter().copied());
            // Sized to each stretch read (`back_piece`): a zeroed 64 KiB per
            // range, most of whose ranges differ nowhere, was most of the
            // work for small ranges.
            let (mut title, mut runs) = (Vec::new(), Vec::new());
            for (at, n) in differing {
                // SAFETY: inside the mapping; only the submitting thread
                // writes it.
                let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                let old = &before[at - from..at - from + n];
                let read = |first: usize, title: &mut [u8]| crate::host::read_into((start + at + first) as *const u8, title);
                let Some((first, merged, conflict)) = back_piece(host, old, &mut title, &mut runs, read) else {
                    continue;
                };
                if conflict
                    && !self.is_window_flag()
                    && self.len <= crate::copyback::readbacks::PROMOTE_MAX_BYTES as u64
                    && crate::copyback::readbacks::explicit_rings_enabled()
                {
                    crate::copyback::readbacks::mark_cpu_conflict(self.id);
                }
                audit_merge_piece(self, merged);
                // Only the runs the GPU changed ([`merge_piece`]). The last
                // landing of the range: a run not stored stays in the copy alone.
                written += store_runs(start + at + first, &title, &runs, &mut Vec::new());
            }
            // Our write shows as a title write at the copy's next refresh,
            // which copies those pages once more (some dozens of MB a
            // frame). Asking about the whole range here, to note them
            // current, cost more: 19-31 askings a frame over 110-174 MB of
            // view memory, each a walk of its guards.
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::BackSyncUs, syncing.elapsed().as_micros() as u64);
        }
        written
    }

    /// Offsets `[from, to)` of the copy are compared with the snapshot: for
    /// the frame line's counts.
    fn compared(&self, from: usize, to: usize) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackCompared, (to - from) as u64);
        let (bytes, ranges) = if self.is_window_flag() { (2, 5) } else { (3, 6) };
        BACK_CLASS[bytes].fetch_add((to - from) as u64, Ordering::Relaxed);
        BACK_CLASS[ranges].fetch_add(1, Ordering::Relaxed);
        if !self.is_window_flag() && self.len >= 1 << 20 {
            BACK_CLASS[4].fetch_add((to - from) as u64, Ordering::Relaxed);
        }
    }

    /// The relay: the declared range `[address, address + len)` of a copy
    /// in the PC's memory is about to be looked through
    /// (`crate::shadow::find_all`) by the thread that settles: counted as
    /// [`Shadow::copy_back_with`] counts it.
    pub(crate) fn relay_compared(&self, address: usize, len: usize) {
        let (from, to) = self.inside(address, len);
        self.compared(from, to);
    }

    /// The relay, for a copy in the PC's memory: offsets `[at, at + n)`
    /// are a 64 KiB piece of a declared range that differed from the
    /// snapshot when it was looked through. What the card wrote there
    /// since the snapshot was last brought up goes into title memory, those
    /// bytes only ([`merge_piece`]), and the stretch from the first to the
    /// last of them into the snapshot, so that the next flight's merge
    /// finds only what the card writes from now on.
    /// The copy is read once and never written: a later flight's shaders
    /// may be writing it at this moment. Under the snapshot's lock, which
    /// [`Shadow::merge_under_writes`] holds while it reads title memory
    /// and puts the title's bytes into the copy and the snapshot: the two
    /// never see each other half done. `now` and `title` are scratch
    /// memory. Returns the bytes written to title memory.
    pub(crate) fn relay_merge(&self, at: usize, n: usize, now: &mut Vec<u8>, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_some() || self.is_owned_flag() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let mut snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let Some(before) = snapshot.as_mut() else {
            let (id, start) = (self.id, self.start as usize);
            race(4, || format!("copy {id}: merge of {:#x}+{n:#x} found no snapshot", start + at));
            return 0;
        };
        if self.mapped {
            mapped_read(3, n);
        }
        now.clear();
        now.reserve(n);
        // SAFETY: inside the copy's mapping (checked above), read into
        // room just reserved; the card may write the mapping meanwhile, and
        // each byte read is one it held at some moment.
        unsafe {
            std::ptr::copy_nonoverlapping(self.data.add(at), now.as_mut_ptr(), n);
            now.set_len(n);
        }
        // SAFETY: the snapshot's allocation holds the copy's length
        // (`writing`), and these offsets are in a range declared and not
        // done with, whose bytes it holds; nothing else touches them
        // without the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(before.as_mut_ptr().add(at), n) };
        let Some(first) = first_difference(now, held) else {
            return 0;
        };
        let last = last_difference(now, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (now, held) = (&now[first..=last], &mut held[first..=last]);
        if title.len() < n {
            title.resize(n, 0);
        }
        let title = &mut title[..n];
        // Title memory not there: looked at again when the next flight
        // that declared the range lands (the snapshot stays as it is).
        if !crate::host::read_into((start + at) as *const u8, title) {
            let id = self.id;
            race(5, || format!("copy {id}: merge of {:#x}+{n:#x} left, title memory not there", start + at));
            return 0;
        }
        mem6_candidate_conflict_check(self, now, held, title);
        let mut runs = Vec::new();
        let merged = merge_piece(now, held, title, 0, &mut runs);
        audit_merge_piece(self, merged);
        let mut failed = Vec::new();
        let stored = store_runs(start + at, title, &runs, &mut failed);
        take_stored(held, now, 0, &failed);
        stored
    }

    /// After [`Shadow::copy_back_with`] of a submission's ranges: every submitted
    /// step that declared one of `ranges` (`(address, end)`, as declared) is
    /// done with it (one submission runs at a time), and the snapshot with
    /// the last range.
    ///
    /// Several submissions may hold a range: `ranges` are
    /// those of one of them (each once), and a range is done with when the
    /// last submission that declared it is ([`Flights`]).
    pub(crate) fn copy_back_done(&self, ranges: &[(usize, usize)]) {
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        let free = self.flights.lock().unwrap_or_else(|e| e.into_inner()).done(ranges);
        if !free.is_empty() {
            pending.remove_many(&free);
        }
        if !clear_pending_if_empty(&self.has_pending, &pending) || self.card.is_some() {
            return;
        }
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(bytes) = before.take() {
            drop(before);
            // Parts noted for the snapshot and not yet taken: none, if
            // nothing declared is released early (the lock order is
            // `pending`, `before`, `SNAPS`, as in `writing`).
            {
                let (lo, hi) = (bytes.as_ptr() as usize, bytes.as_ptr() as usize + bytes.capacity());
                let snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
                let noted = snaps.iter().filter(|&&(_, to, _)| to >= lo && to < hi).count();
                if noted > 0 {
                    let (id, start) = (self.id, self.start);
                    race(2, || format!("copy {id} at {start:#x}: snapshot given back with {noted} parts noted, {} ranges released now", ranges.len()));
                }
            }
            give_back(bytes);
        }
    }

    /// Whether `range` (address, end) is among the ranges shaders may be
    /// writing ([`Shadow::writing`], [`Shadow::closing`]) not yet done.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn holds(&self, range: (usize, usize)) -> bool {
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).contains(&range)
    }

    /// Whether shaders of a submission not yet copied back may be writing
    /// the copy.
    pub(crate) fn writes_pending(&self) -> bool {
        self.has_pending.load(Ordering::Acquire)
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would leave
    /// title bytes behind, and why: a range shaders may be writing holds a
    /// page the title wrote since the copy last took it. The answer comes
    /// from the write-watch journal alone, as the submission's one asking
    /// left it (`crate::watch::asked`); where the journal cannot say it is
    /// yes. A page the copy never took whole counts as written if the title
    /// ever wrote it. Why: 0 the memory
    /// is not write-watched, 1 the submission's asking did not cover the
    /// range (view memory that is guarded and not write-watched), 2 the
    /// journal has a page there that the title wrote since the copy took
    /// it (whole 64 KiB pages: the title may have written other bytes of
    /// the page than the declared ones).
    pub(crate) fn stale_why(&self, address: usize, len: usize) -> Option<usize> {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), address.saturating_add(len).min(end));
        if from >= to || !self.has_pending.load(Ordering::Acquire) {
            return None;
        }
        let busy = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .overlaps_clamped(from, to);
        if busy.is_empty() {
            return None;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return Some(0);
        }
        let base = start / PAGE;
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        busy.into_iter().find_map(|(a, e)| match crate::watch::asked(a, e) {
            Some((_, written)) => written
                .into_iter()
                .any(|(page, write)| page >= base && copied.get(page - base).is_none_or(|&at| at == 0 || write > at))
                .then_some(2),
            None => Some(1),
        })
    }

    /// Where [`Shadow::stale_why`] says yes: puts the bytes the
    /// title changed into the copy, in the ranges shaders may be writing,
    /// and only those bytes, so that what the shaders write beside them
    /// stays (`crate::host::late`). For each page of such a range
    /// that the title wrote since the copy last took it, title memory as
    /// it is now is compared with what the copy held when the range was
    /// given to the shaders: the copy's CPU side for a copy in the card's
    /// memory (the changed runs go up before the next submission, each a
    /// copy of its own bytes, `runs_left` of them at most), the snapshot
    /// for the others (the changed bytes go into the copy and into the
    /// snapshot, so the compare after the card ran takes them for the
    /// title's and not the shaders').
    ///
    /// Whether the caller must still settle the flights: the journal
    /// cannot say what was written, a snapshot is missing, or `runs_left`
    /// ran out. Pages done before that stay done.
    pub(crate) fn merge_under_writes(&self, address: usize, len: usize, runs_left: &mut usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), address.saturating_add(len).min(end));
        // Memory the GPU owns: the title's bytes are never put in.
        if from >= to || self.is_owned_flag() || !self.has_pending.load(Ordering::Acquire) {
            return false;
        }
        // Not the closed ranges ([`Shadow::closing`]): a card copy of a
        // flight writes them over whatever is put in now, and the step
        // that reads them is itself done on the card behind it.
        let busy = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .overlaps_open_clamped(from, to);
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            MERGE_SETTLES[0].fetch_add(1, Ordering::Relaxed);
            return true;
        }
        let base = start / PAGE;
        let mut title = vec![0u8; PAGE];
        for (a, e) in busy {
            // As the refresh itself asks (`update_free`): the journal if
            // the submission's asking covered the range, else the kernel,
            // else the guards. The journal alone said nothing for copies
            // of view memory, which is guarded and not write-watched, and
            // those were all of one run's cases: the flights were settled
            // 4-5 times a frame for "0 pages looked at".
            let Some((now, written)) = crate::watch::writes(a, e) else {
                MERGE_SETTLES[1].fetch_add(1, Ordering::Relaxed);
                return true;
            };
            let stale: Vec<usize> = {
                let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                written
                    .into_iter()
                    .filter(|&(page, write)| page >= base && copied.get(page - base).is_none_or(|&at| at == 0 || write > at))
                    .map(|(page, _)| page)
                    .collect()
            };
            for page in stale {
                let (lo, hi) = ((page * PAGE).max(a), ((page + 1) * PAGE).min(e));
                if lo >= hi {
                    continue;
                }
                let n = hi - lo;
                let title = &mut title[..n];
                // The lock of the copy's reference (the snapshot, or the
                // CPU's side of a copy in the card's memory), from before
                // title memory is read until the title's bytes are in: with
                // the copy-back on its own thread (the module's notes) that thread
                // puts what the card wrote into title memory and into the
                // reference under the same lock, and a page read before
                // such a merge and compared after it would take the card's
                // bytes for the title's.
                let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
                // A page that is not there is left as it is, and looked at
                // again next time.
                if !crate::host::read_into(lo as *const u8, title) {
                    continue;
                }
                MERGED[0].fetch_add(1, Ordering::Relaxed);
                let at = lo - start;
                if self.card.is_some() {
                    // SAFETY: inside the mapping of the copy's CPU side,
                    // which only the submitting thread writes.
                    let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                    let runs = changed_runs(title, held);
                    if runs.len() > *runs_left {
                        MERGE_SETTLES[3].fetch_add(1, Ordering::Relaxed);
                        return true;
                    }
                    *runs_left -= runs.len();
                    for (r, m) in runs {
                        held[r..r + m].copy_from_slice(&title[r..r + m]);
                        self.card_changed(at + r, at + r + m);
                        MERGED[1].fetch_add(1, Ordering::Relaxed);
                        MERGED[2].fetch_add(m as u64, Ordering::Relaxed);
                    }
                } else {
                    let Some(snapshot) = before.as_mut() else {
                        MERGE_SETTLES[2].fetch_add(1, Ordering::Relaxed);
                        return true;
                    };
                    // SAFETY: the snapshot's allocation holds the copy's
                    // bytes at the copy's offsets (`writing`), and these
                    // are in a declared range.
                    let held = unsafe { std::slice::from_raw_parts_mut(snapshot.as_mut_ptr().add(at), n) };
                    // SAFETY: `self.data.add(at)` is inside the copy's mapping
                    // for `n` bytes; legacy `LARP_SHADOW_HOST_SETTLE=0` path
                    // only writes changed runs when `host_settle` is false.
                    let (must_settle, runs, bytes) =
                        unsafe { apply_host_merge_page(title, held, self.data.add(at), host_settle_enabled()) };
                    if must_settle {
                        let hits = HOST_MERGE_SETTLES.fetch_add(1, Ordering::Relaxed) + 1;
                        if hits == 1 {
                            tracing::info!(
                                id = self.id,
                                addr = lo,
                                bytes = n,
                                "shadow: !carded copy modified under in-flight GPU writes; forcing WHY_STALE settle (LARP_SHADOW_HOST_SETTLE)"
                            );
                        }
                        return true;
                    }
                    if runs > 0 {
                        MERGED[1].fetch_add(runs, Ordering::Relaxed);
                        MERGED[2].fetch_add(bytes, Ordering::Relaxed);
                    }
                }
                drop(before);
                // Taken, if the range holds all of the page that is in the
                // copy; else the rest of it is the refresh's, which notes
                // only whole pages, and the page is looked at again.
                if (page * PAGE).max(start) >= a && ((page + 1) * PAGE).min(end) <= e {
                    let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(at) = copied.get_mut(page - base) {
                        *at = now;
                    }
                }
            }
        }
        false
    }

    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        let _zone = larp_tracy::zone_fine!("mirror: bring a range up to date");
        // Memory the GPU owns: the copy holds its bytes.
        if self.is_owned_flag() {
            return 0;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), address.saturating_add(len).min(end));
        if from >= to {
            return 0;
        }
        let mut busy = if self.has_pending.load(Ordering::Acquire) {
            self.pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .overlaps_clamped(from, to)
        } else {
            Vec::new()
        };
        // Diagnostics: the bytes left alone under shader writes
        // (`crate::askwhy`).
        #[cfg(feature = "diagnostics")]
        if !busy.is_empty() && crate::askwhy::on() {
            let left: usize = outside(from, to, busy.clone()).iter().map(|r| r.1 - r.0).sum();
            crate::askwhy::busy(to - from - left);
        }
        // A merged refresh can span a taken buffer even when no view reads it.
        // Split before final-range and write-watch accounting so a page with a
        // taken hole is never marked fully copied (`W12A-10`).
        skip_taken(from, to, &mut busy);
        // Diagnostics: the write-combined heap's bytes asked about, by
        // class (`crate::wcheap`).
        #[cfg(feature = "diagnostics")]
        if crate::regions::meets_wc_heap(from, to - from) {
            crate::wcheap::refresh(&self.held, &outside(from, to, busy.clone()));
        }
        // Final ranges there (`crate::finals`): taken once per generation,
        // never asked about; the rest as below.
        if crate::finals::touches(from, to) {
            if let Some(bytes) = self.update_final(&outside(from, to, busy.clone())) {
                return bytes;
            }
        }
        if !busy.is_empty() {
            // Around ranges shaders are writing or taken buffers own: the gaps,
            // each as below (in the world most submissions have such ranges;
            // copying the gaps whole cost ~1 s per frame).
            let gaps = outside(from, to, busy);
            #[cfg(feature = "diagnostics")]
            {
                GAPS[0].fetch_add(1, Ordering::Relaxed);
                GAPS[1].fetch_add(gaps.len() as u64, Ordering::Relaxed);
            }
            return gaps.into_iter().map(|(a, e)| self.update_free(a, e)).sum();
        }
        self.update_free(from, to)
    }

    /// [`Shadow::update`] of `gaps` (in order, apart; where no shader
    /// writes) when final ranges lie there (`crate::finals::refresh`):
    /// their parts the copy does not hold at their generation are copied,
    /// the others left alone with nothing asked, and the rest of each gap
    /// is brought up to date as
    /// [`Shadow::update_free`] does ([`Shadow::update_pieces`]). `None`
    /// (nothing done) if no final range meets a gap.
    fn update_final(&self, gaps: &[(usize, usize)]) -> Option<usize> {
        let mut any = false;
        let mut bytes = 0;
        // The parts outside final ranges, each with its gap.
        let mut pieces: Vec<(usize, usize, (usize, usize))> = Vec::new();
        for &(from, to) in gaps {
            let once = |a: usize, b: usize| {
                #[cfg(feature = "diagnostics")]
                crate::regions::why(a, b, crate::regions::Why::Final);
                self.copy(a, b)
            };
            match crate::finals::refresh(&self.held, from, to, crate::finals::Path::Refresh, once) {
                Some((plain, copied)) => {
                    any = true;
                    bytes += copied;
                    pieces.extend(plain.into_iter().map(|(a, b)| (a, b, (from, to))));
                }
                None => pieces.push((from, to, (from, to))),
            }
        }
        if !any {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        if crate::askwhy::on() {
            let all: usize = gaps.iter().map(|g| g.1 - g.0).sum();
            let plain: usize = pieces.iter().map(|p| p.1 - p.0).sum();
            crate::askwhy::finals(all - plain);
        }
        Some(bytes + self.update_pieces(&pieces))
    }

    /// Brings `pieces` (in order, apart; each with the gap of
    /// [`Shadow::update`] it lies in) up to date as [`Shadow::update_free`]
    /// does, where the rest of their gaps is final ranges just brought up
    /// to date. The pieces of a gap whose pages meet are one asking of the
    /// write watch or the guards; a final range that covers a whole page
    /// between two pieces splits them, and its pages are not asked about. A
    /// page is noted copied if its gap holds all of it that is in the copy:
    /// the bytes of it outside the pieces are final and in the copy.
    fn update_pieces(&self, pieces: &[(usize, usize, (usize, usize))]) -> usize {
        let mut group = Scratch::take(&GROUP_SCRATCH);
        let mut bytes = 0;
        let mut i = 0;
        while i < pieces.len() {
            let span = pieces[i].2;
            let mut k = i + 1;
            while k < pieces.len() && pieces[k].2 == span && pieces[k].0 / PAGE <= (pieces[k - 1].1 - 1) / PAGE + 1 {
                k += 1;
            }
            group.clear();
            group.extend(pieces[i..k].iter().map(|&(a, b, _)| (a, b)));
            i = k;
            let (first, last) = (group[0].0, group[group.len() - 1].1);
            if self.watched.load(Ordering::Relaxed) != NOT_WATCHED {
                #[cfg(feature = "diagnostics")]
                let asking = std::time::Instant::now();
                if let Some((now, written)) = crate::watch::writes_marked(first, last, true, None) {
                    if self.watched.load(Ordering::Relaxed) == 0 {
                        let _ = self.watched.compare_exchange(
                            0,
                            1,
                            Ordering::Relaxed,
                            Ordering::Relaxed,
                        );
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        crate::watch::observe(first, last);
                        let us = asking.elapsed().as_micros() as u64;
                        crate::regions::asked(first, us);
                        crate::askwhy::asked(first, last, us);
                    }
                    let subs = if written.is_empty() {
                        Vec::new()
                    } else {
                        crate::watch::subpages(first, last)
                    };
                    let copied = self.copy_stale_pieces(&group, span, now, &written, &subs);
                    #[cfg(feature = "diagnostics")]
                    {
                        use crate::copystat::{C, add};
                        let asked: usize = group.iter().map(|r| r.1 - r.0).sum();
                        add(C::Checked, asked as u64);
                        add(C::Unchanged, asked.saturating_sub(copied) as u64);
                    }
                    bytes += copied;
                    continue;
                }
                self.watched.store(NOT_WATCHED, Ordering::Relaxed);
            }
            // Not watched (or nothing asked): copied whole.
            bytes += group.iter().map(|&(a, b)| self.update_free(a, b)).sum::<usize>();
        }
        bytes
    }

    /// [`Shadow::copy_stale`] of the pieces of one asking (in order, apart,
    /// in the gap `span`): which pages are stale is decided for all of
    /// them before any page is noted, so a page two pieces share is copied
    /// in both; a page is noted copied at `now` if `span` holds all of it
    /// that is in the copy, or only contiguous dirty 4 KiB sub-pages when
    /// `subs` applies.
    fn copy_stale_pieces(
        &self,
        pieces: &[(usize, usize)],
        span: (usize, usize),
        now: u64,
        written: &[(usize, u64)],
        subs: &[(usize, u64, u64, u16)],
    ) -> usize {
        let mut stale = Scratch::take(&STALE_PIECE_SCRATCH);
        let mut runs = Scratch::take(&RUNS_SCRATCH);
        #[cfg(feature = "diagnostics")]
        let mut why = Scratch::take(&WHY_SCRATCH);
        {
            let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            plan_stale_piece_spans_into(
                self.start as usize,
                self.len as usize,
                &mut copied,
                pieces,
                span,
                now,
                written,
                subs,
                &mut stale,
                &mut runs,
                #[cfg(feature = "diagnostics")]
                &mut why,
            );
        }
        drop(stale);
        #[cfg(feature = "diagnostics")]
        for (x, y, never) in why.iter().copied() {
            crate::regions::why(
                x,
                y,
                if never { crate::regions::Why::First } else { crate::regions::Why::Written },
            );
            crate::askwhy::said(y - x);
        }
        let mut bytes = 0;
        for (i, &(a, b)) in runs.iter().enumerate() {
            if let Some(&(na, nb)) = runs.get(i + 1) {
                let nlen = nb.saturating_sub(na);
                if nlen >= 16384 {
                    crate::safecopy::prefetch_read_nta(na as *const u8, nlen);
                } else {
                    crate::safecopy::prefetch_read_t0(na as *const u8, nlen);
                }
            }
            bytes += self.copy(a, b);
        }
        bytes
    }

    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where no
    /// shader writes.
    fn update_free(&self, from: usize, to: usize) -> usize {
        let mode = self.watched.load(Ordering::Relaxed);
        if mode != NOT_WATCHED {
            let cached = {
                let spans = self.clean_spans.lock().unwrap_or_else(|e| e.into_inner());
                spans.get(&(from, to)).copied()
            };
            if let Some((is_guarded, last_asked, prev_ep)) = cached {
                let still_clean = if is_guarded && mode == WATCHED_GUARDED {
                    crate::watch::clean_guarded_or_journal(from, to, last_asked, Some(prev_ep))
                } else if !is_guarded && mode == 1 {
                    crate::watch::clean_ahead_or_journal(from, to, last_asked, Some(prev_ep))
                } else {
                    None
                };
                if let Some(new_ep) = still_clean {
                    if new_ep != prev_ep {
                        let mut spans = self.clean_spans.lock().unwrap_or_else(|e| e.into_inner());
                        spans.insert((from, to), (is_guarded, last_asked, new_ep));
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        use crate::copystat::{C, add};
                        let n = (to - from) as u64;
                        add(C::Checked, n);
                        add(C::Unchanged, n);
                    }
                    return 0;
                }
            }

            let skip = cold_skip();
            let mut marks = Scratch::take(&MARKS_SCRATCH);
            #[cfg(feature = "diagnostics")]
            let asking = std::time::Instant::now();

            // Known guarded view spans go straight to guards without touching GetWriteWatch.
            if mode == WATCHED_GUARDED {
                if let Some((now, written)) =
                    crate::watch::writes_guarded_marked(from, to, skip.then_some(&mut *marks))
                {
                    #[cfg(feature = "diagnostics")]
                    {
                        let us = asking.elapsed().as_micros() as u64;
                        crate::regions::asked(from, us);
                        crate::askwhy::asked(from, to, us);
                    }
                    let copied =
                        self.copy_stale(from, to, now, &written, &[], skip.then_some(marks.as_slice()));
                    if let Some(ep) = crate::watch::clean_guarded_or_journal(from, to, now, None) {
                        let mut spans = self.clean_spans.lock().unwrap_or_else(|e| e.into_inner());
                        if spans.len() >= 8192 {
                            spans.clear();
                        }
                        spans.insert((from, to), (true, now, ep));
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        use crate::copystat::{C, add};
                        add(C::Checked, (to - from) as u64);
                        add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                    }
                    return copied;
                }
                marks.clear();
            }

            if let Some((now, written)) =
                crate::watch::writes_marked(from, to, false, skip.then_some(&mut *marks))
            {
                self.watched.store(1, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                {
                    crate::watch::observe(from, to);
                    let us = asking.elapsed().as_micros() as u64;
                    crate::regions::asked(from, us);
                    crate::askwhy::asked(from, to, us);
                }
                let subs = if written.is_empty() {
                    Vec::new()
                } else {
                    crate::watch::subpages(from, to)
                };
                let copied = self.copy_stale(
                    from,
                    to,
                    now,
                    &written,
                    &subs,
                    skip.then_some(marks.as_slice()),
                );
                if let Some(ep) = crate::watch::clean_ahead_or_journal(from, to, now, None) {
                    let mut spans = self.clean_spans.lock().unwrap_or_else(|e| e.into_inner());
                    if spans.len() >= 8192 {
                        spans.clear();
                    }
                    spans.insert((from, to), (false, now, ep));
                }
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
                return copied;
            }

            marks.clear();
            if let Some((now, written)) =
                crate::watch::writes_guarded_marked(from, to, skip.then_some(&mut *marks))
            {
                self.watched.store(WATCHED_GUARDED, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                {
                    let us = asking.elapsed().as_micros() as u64;
                    crate::regions::asked(from, us);
                    crate::askwhy::asked(from, to, us);
                }
                let copied =
                    self.copy_stale(from, to, now, &written, &[], skip.then_some(marks.as_slice()));
                if let Some(ep) = crate::watch::clean_guarded_or_journal(from, to, now, None) {
                    let mut spans = self.clean_spans.lock().unwrap_or_else(|e| e.into_inner());
                    if spans.len() >= 8192 {
                        spans.clear();
                    }
                    spans.insert((from, to), (true, now, ep));
                }
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
                return copied;
            }
            self.watched.store(NOT_WATCHED, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WholeBytes, (to - from) as u64);
        #[cfg(feature = "diagnostics")]
        crate::askwhy::whole(to - from);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::regions::why(from, to, crate::regions::Why::Unwatched);
        self.copy(from, to);
        #[cfg(feature = "diagnostics")]
        crate::copystat::whole(from, to - from, started.elapsed().as_micros() as u64);
        to - from
    }

    /// Copies the pages of `[from, to)` written after their last copy
    /// (`written`: last writes by page, in page order; `now`: this
    /// asking), whole pages within the buffer, or only contiguous dirty 4 KiB
    /// runs from `subs` (`LARP_DIRTY_4K`) while skipping unchanged 2 MiB chunks
    /// via `marks` (`LARP_COLD_SKIP`).
    fn copy_stale(
        &self,
        from: usize,
        to: usize,
        now: u64,
        written: &[(usize, u64)],
        subs: &[(usize, u64, u64, u16)],
        marks: Option<&[(usize, u64)]>,
    ) -> usize {
        let mut runs = Scratch::take(&RUNS_SCRATCH);
        #[cfg(feature = "diagnostics")]
        let mut why = Scratch::take(&WHY_SCRATCH);
        let (walked, passed) = {
            let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            let mut verified = marks
                .is_some()
                .then(|| self.verified.lock().unwrap_or_else(|e| e.into_inner()));
            plan_stale_spans_into(
                self.start as usize,
                self.len as usize,
                &mut copied,
                verified.as_deref_mut(),
                from,
                to,
                now,
                written,
                subs,
                marks,
                &mut runs,
                #[cfg(feature = "diagnostics")]
                &mut why,
            )
        };
        #[cfg(feature = "diagnostics")]
        for (x, y, first_copy) in why.iter().copied() {
            crate::regions::why(
                x,
                y,
                if first_copy { crate::regions::Why::First } else { crate::regions::Why::Written },
            );
            crate::askwhy::said(y - x);
        }
        let mut bytes = 0;
        for (i, &(a, b)) in runs.iter().enumerate() {
            if let Some(&(na, nb)) = runs.get(i + 1) {
                let nlen = nb.saturating_sub(na);
                if nlen >= 16384 {
                    crate::safecopy::prefetch_read_nta(na as *const u8, nlen);
                } else {
                    crate::safecopy::prefetch_read_t0(na as *const u8, nlen);
                }
            }
            bytes += self.copy(a, b);
        }
        if marks.is_some() {
            COLD_SKIP[0].fetch_add(walked as u64, Ordering::Relaxed);
            COLD_SKIP[1].fetch_add(passed as u64, Ordering::Relaxed);
        }
        bytes
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy.
    fn copy(&self, from: usize, to: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return 0;
        }
        // One read of the region map both decides and drives the copy: a
        // buffer taken or let go after it is seen at the next copy, never
        // half in this one (`taken_in` is empty, without allocating, when
        // nothing is taken). Windows only: a title buffer's copy mirrors its
        // own range as before.
        let mut taken = if self.is_window_flag() && !self.is_owned_flag() && self.skip_taken {
            crate::regions::taken_in(from, to)
        } else {
            Vec::new()
        };
        if !taken.is_empty() && reclaim_orphaned_taken(from, to - from) > 0 {
            taken = crate::regions::taken_in(from, to);
        }
        if !taken.is_empty() {
            let mut copied = 0;
            let spans = outside(from, to, taken);
            for (i, &(lo, hi)) in spans.iter().enumerate() {
                if let Some(&(nlo, nhi)) = spans.get(i + 1) {
                    let nlen = nhi.saturating_sub(nlo);
                    if nlen >= 16384 {
                        crate::safecopy::prefetch_read_nta(nlo as *const u8, nlen);
                    } else {
                        crate::safecopy::prefetch_read_t0(nlo as *const u8, nlen);
                    }
                }
                #[cfg(feature = "diagnostics")]
                crate::regions::read(lo, hi);
                // SAFETY: inside the mapping (`lo` and `hi` are within `[from, to)` <= `[start, end)`).
                let at = unsafe { self.data.add(lo - start) };
                crate::host::copy_mapped(at, lo as *const u8, hi - lo, false);
                self.card_changed(lo - start, hi - start);
                copied += hi - lo;
            }
            return copied;
        }
        #[cfg(feature = "diagnostics")]
        crate::regions::read(from, to);
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { self.data.add(from - start) };
        crate::host::copy_mapped(at, from as *const u8, to - from, false);
        self.card_changed(from - start, to - start);
        to - from
    }

    /// At submission, the ranges of title memory a submission's lists read
    /// through views of the engine's size (`crate::rootsize`), in any
    /// order: each is copied whole ([`Shadow::take_exact`]) but where
    /// shaders of a submission not yet copied back may be writing (those
    /// parts are left as [`Shadow::update`] leaves them), and where final
    /// ranges the copy holds lie (`crate::finals`).
    /// Returns the ranges after joining, the bytes copied and the bytes
    /// left alone under shader writes.
    pub(crate) fn take_exact(&self, ranges: &[(usize, usize)]) -> (usize, usize, usize) {
        if self.is_owned_flag() {
            return (0, 0, 0);
        }
        let ranges = self.cut(ranges);
        let (Some(&(from, _)), Some(&(_, to))) = (ranges.first(), ranges.last()) else {
            return (0, 0, 0);
        };
        let busy = self.busy(from, to);
        let mut free = outside_ranges(&ranges, busy);
        // Taken bytes are excluded from refreshes without being counted as
        // pending shader writes in the exact-view tally (`W12A-10`).
        let free_bytes: usize = free.iter().map(|r| r.1 - r.0).sum();
        let mut taken = Vec::new();
        skip_taken(from, to, &mut taken);
        if !taken.is_empty() {
            free = outside_ranges(&free, taken);
        }
        let mut copied = 0;
        for &(lo, hi) in &free {
            // Final ranges there (`crate::finals`): taken once per
            // generation, then left alone.
            let once = |a: usize, b: usize| {
                crate::regions::why(a, b, crate::regions::Why::Final);
                self.copy(a, b)
            };
            let plain = match crate::finals::refresh(&self.held, lo, hi, crate::finals::Path::BySize, once) {
                Some((plain, bytes)) => {
                    copied += bytes;
                    plain
                }
                None => vec![(lo, hi)],
            };
            for (i, &(a, b)) in plain.iter().enumerate() {
                if let Some(&(na, nb)) = plain.get(i + 1) {
                    let nlen = nb.saturating_sub(na);
                    if nlen >= 16384 {
                        crate::safecopy::prefetch_read_nta(na as *const u8, nlen);
                    } else {
                        crate::safecopy::prefetch_read_t0(na as *const u8, nlen);
                    }
                }
                crate::regions::why(a, b, crate::regions::Why::BySize);
                copied += self.copy(a, b);
            }
        }
        let asked: usize = ranges.iter().map(|r| r.1 - r.0).sum();
        (ranges.len(), copied, asked - free_bytes)
    }

    /// `ranges` of title memory cut to the buffer, in order, those that
    /// overlap or touch as one.
    fn cut(&self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        joined(ranges.iter().map(|&(a, b)| (a.max(start), b.min(end))).filter(|r| r.0 < r.1).collect())
    }

    /// The ranges shaders of a submission not yet copied back may be
    /// writing, cut to title memory `[from, to)`: what a refresh leaves
    /// alone, as [`Shadow::update`] does.
    fn busy(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        if !self.has_pending.load(Ordering::Acquire) {
            return Vec::new();
        }
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .overlaps_clamped(from, to)
    }

    /// Whether shaders read and write this copy in the card's own memory
    /// ([`cards`]).
    pub(crate) fn carded(&self) -> bool {
        self.card.is_some()
    }

    /// The CPU side's bytes at offsets `[from, to)` changed: they go to the
    /// card's side before the next submission.
    fn card_changed(&self, from: usize, to: usize) {
        let Some(card) = &self.card else {
            return;
        };
        if from >= to {
            return;
        }
        let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        match dirty.last_mut() {
            Some(last) if from <= last.1 && to >= last.0 => *last = (last.0.min(from), last.1.max(to)),
            _ => dirty.push((from, to)),
        }
        CARD_ANY_DIRTY.store(true, Ordering::Release);
    }

    /// Of a copy in the card's memory: the CPU's side (PC memory), the
    /// card side's bytes from before if made yet, and their size.
    pub(crate) fn card_sides(&self) -> Option<(&ID3D12Resource, Option<ID3D12Resource>, u64)> {
        let card = self.card.as_ref()?;
        let before = card.before.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Some((&card.staging, before, card.size))
    }

    /// Shader writes are declared for a copy in the card's memory: makes
    /// its "before" twin with `make` (bytes to buffer) if it has none.
    /// Whether one was made now: the caller fills it, whole, from the
    /// card's side before the submission's lists run. Without one (no
    /// memory) every piece of a declared range is fetched.
    pub(crate) fn card_make_before(&self, make: impl FnOnce(u64) -> Option<ID3D12Resource>) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        let mut before = card.before.lock().unwrap_or_else(|e| e.into_inner());
        if before.is_some() {
            return false;
        }
        *before = make(card.size);
        if before.is_some() {
            CARD_BYTES[1].fetch_add(card_hash_bytes(card.size), Ordering::Relaxed);
        }
        before.is_some()
    }

    /// The declared range `[address, end)` as the compare on the card
    /// takes it; `None` if none of it lies in the copy.
    pub(crate) fn card_span(&self, address: usize, end: usize) -> Option<CardSpan> {
        let (from, to) = self.inside(address, end.saturating_sub(address));
        (from < to).then(|| card_span_of(self.start as usize, from, to))
    }

    /// The pieces that hold offsets `[from, to)` of the copy (cut to it),
    /// as the card's hashing takes them.
    pub(crate) fn card_run(&self, from: usize, to: usize) -> CardSpan {
        let to = to.min(self.len as usize);
        card_span_of(self.start as usize, from.min(to.saturating_sub(1)), to)
    }

    /// The offsets of piece `i` of `span` that lie in the span.
    pub(crate) fn card_piece(&self, span: &CardSpan, i: u32) -> (usize, usize) {
        card_piece_of(self.start as usize, self.len as usize, span, i)
    }

    /// Before a copy-back puts `pieces` (offset in the copy, bytes) into
    /// title memory: their guards opened together
    /// (`crate::watch::opening`).
    pub(crate) fn opening(&self, pieces: impl Iterator<Item = (usize, usize)>) {
        let start = self.start as usize;
        crate::watch::opening(pieces.map(|(at, n)| (start + at, n)));
    }

    /// After a submission, for a copy in the card's memory: `gpu` is what
    /// the card's side holds at offset `at` on, in a piece the compare
    /// found differing. The bytes shaders wrote (those that differ from the
    /// CPU's side, which is what the card's side held when they started)
    /// go into title memory, those bytes only, as
    /// [`Shadow::copy_back_with`] puts them; the CPU's side takes the
    /// stretch from the first to the last of them merged (the title's
    /// bytes as read between them) and sends it up before the next
    /// submission. `title` is scratch memory.
    /// Returns the bytes written to title memory.
    pub(crate) fn card_merge(&self, at: usize, gpu: &[u8], title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_none() || at + gpu.len() > self.len as usize {
            return 0;
        }
        // SAFETY: inside the mapping (checked above); only the submitting
        // thread writes it.
        let old = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, old) else {
            return 0;
        };
        let last = last_difference(gpu, old).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, old) = (&gpu[first..=last], &mut old[first..=last]);
        if title.len() < n {
            title.resize(n, 0);
        }
        let title = &mut title[..n];
        let mut written = 0;
        if crate::host::read_into((start + at) as *const u8, title) {
            // As in `copy_back_with`: the card's byte where it is not what
            // it was before the submission, else the title's as read; the
            // CPU's side takes that, and only the card's runs are stored.
            mem6_candidate_conflict_check(self, gpu, old, title);
            let mut runs = Vec::new();
            let merged = merge_piece(gpu, old, title, 0, &mut runs);
            audit_merge_piece(self, merged);
            old.copy_from_slice(title);
            // The last landing: a run not stored stays in the copy alone.
            written = store_runs(start + at, title, &runs, &mut Vec::new());
        } else {
            // Title memory is not mapped there: the copy keeps what the
            // card wrote, as before.
            old.copy_from_slice(gpu);
        }
        // The card's side and its "before" take the result.
        self.card_changed(at, at + n);
        written
    }

    /// The relay, for a copy in the card's memory: `gpu` is what the
    /// card's side held at offset `at` on when a fetch sent after send
    /// `fetched_after` (`crate::host`'s order of the queue) ran, in a piece
    /// the compare found differing. The bytes that differ from the CPU's
    /// side are what shaders wrote; they go into title memory, those bytes
    /// only ([`merge_piece`]), and into the CPU's side. Nothing is sent
    /// up afterwards (the card holds these bytes or newer ones: sending
    /// them up could undo a later flight's write), and the title's other
    /// bytes are left to the refresh.
    ///
    /// Left out: bytes of the CPU's side that hold title bytes the card
    /// had not received when the fetch ran, those still to go up and those
    /// that went up with a later send. There the card's side is the older
    /// one, and taking it for a shader's write would put it over what the
    /// title wrote. Under the CPU side's lock (the snapshot's, which such
    /// a copy has no other use for), as [`Shadow::merge_under_writes`].
    /// `title` is scratch memory. Returns the bytes written to title
    /// memory.
    pub(crate) fn card_merge_relay(&self, at: usize, gpu: &[u8], fetched_after: u64, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        let Some(card) = &self.card else {
            return 0;
        };
        if at + gpu.len() > self.len as usize {
            return 0;
        }
        let _side = self.before.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: inside the mapping (checked above). The offsets are in a
        // range declared and not done with, which no refresh writes; what
        // does write it (the title's bytes put in under shader writes)
        // holds the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, held) else {
            return 0;
        };
        let last = last_difference(gpu, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, held) = (&gpu[first..=last], &mut held[first..=last]);
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            dirty
                .iter()
                .copied()
                .chain(sent.iter().filter(|s| s.2 > fetched_after).map(|s| (s.0, s.1)))
                .filter(|&(a, b)| a < at + n && b > at)
                .collect()
        };
        if title.len() < n {
            title.resize(n, 0);
        }
        let title = &mut title[..n];
        let mapped = crate::host::read_into((start + at) as *const u8, title);
        let mut runs = Vec::new();
        let mut merged = 0usize;
        let parts = outside(at, at + n, skip);
        for &(a, b) in &parts {
            let (a, b) = (a - at, b - at);
            mem6_candidate_conflict_check(self, &gpu[a..b], &held[a..b], &title[a..b]);
            merged += merge_piece(&gpu[a..b], &held[a..b], &mut title[a..b], a, &mut runs);
        }
        audit_merge_piece(self, merged);
        if !mapped {
            // Title memory that is not mapped: the CPU's side keeps what
            // the card wrote, as before; `title` is scratch then.
            for &(a, b) in &parts {
                held[a - at..b - at].copy_from_slice(&gpu[a - at..b - at]);
            }
            if !runs.is_empty() {
                let id = self.id;
                race(5, || format!("copy {id} (card): merge of {:#x}+{n:#x} into its CPU side only, title memory not there", start + at));
            }
            return 0;
        }
        let mut failed = Vec::new();
        let stored = store_runs(start + at, title, &runs, &mut failed);
        for &(a, b) in &parts {
            let (a, b) = (a - at, b - at);
            take_stored(&mut held[a..b], &gpu[a..b], a, &failed);
        }
        stored
    }
}

/// Diagnostics. Nothing here changes a copy or counts as a use of it.
#[cfg(feature = "diagnostics")]
impl Shadow {
    /// Where shaders find the copy: "card" (a card side), "mapped" (the
    /// card's memory the CPU maps), "fed" (the graphics heap fed in the
    /// card's memory),
    /// "pcw" and "pcb" (a window, a title buffer's copy, in the PC's
    /// memory).
    pub(crate) fn placement(&self) -> &'static str {
        if self.is_pieces_flag() {
            "pieces"
        } else if self.uploaded.is_some() {
            "uploaded"
        } else if self.is_fed() {
            "fed"
        } else if self.is_owned_flag() {
            "owned"
        } else if self.card.is_some() {
            "card"
        } else if self.mapped {
            "mapped"
        } else if self.is_window_flag() {
            "pcw"
        } else {
            "pcb"
        }
    }
}

struct Entry<S = Arc<Shadow>> {
    end: u64,
    shadow: Option<S>,
    /// A buffer of the write-combined heap the GPU owns (`crate::wcheap`):
    /// its copy is made in the card's memory, never from title memory.
    taken: bool,
    /// A taken ring member (`crate::wcheap::taken_rings_making`) written by the
    /// CPU under lock before GPU use; eligible for `GPU_UPLOAD` direct backing.
    taken_ring: bool,
    /// Of such a buffer: title memory holds bytes the CPU wrote (initial
    /// data, a write lock closed) that go up to the copy once it is made.
    upload: bool,
    /// A buffer object of `crate::bufobj`, in its class or not: while in
    /// the class its copy is [`Shadow::uploaded_copy`], made at its first
    /// use; once it has left the class, a mirrored copy.
    object: Option<Arc<crate::bufobj::Object>>,
    /// Position of this entry in [`SHADOW_RADIX`] (`Unindexed` for non-global
    /// test tables, zero-length entries, or `>= 1 TiB` addresses).
    radix: radix::RadixHandle,
}

trait ShadowLike: Clone + 'static {
    fn as_shadow(&self) -> Option<&Arc<Shadow>> {
        None
    }
}

impl ShadowLike for Arc<Shadow> {
    #[inline(always)]
    fn as_shadow(&self) -> Option<&Arc<Shadow>> {
        Some(self)
    }
}

#[cfg(test)]
impl ShadowLike for u32 {}

/// Title buffers spanning more than `WIDE_THRESHOLD` bytes are mirrored in a
/// compact sorted side-index with running `prefix_max_end` and inline entry
/// metadata (`WideEntry`) so reverse B-tree lookups (`holding`, `holding_span`,
/// `collect_overlapping_table`) stop in 1–3 steps once `key.0 + WIDE_THRESHOLD <= cutoff`
/// and never re-probe `table.map` for wide buffers.
const WIDE_THRESHOLD: u64 = 32 << 10;

struct WideEntry<S = Arc<Shadow>> {
    start: u64,
    resource: usize,
    end: u64,
    shadow: Option<S>,
    object: Option<Arc<crate::bufobj::Object>>,
    taken: bool,
    taken_ring: bool,
}

enum HoldingEntry<'a, S = Arc<Shadow>> {
    Map(&'a Entry<S>),
    Wide(&'a WideEntry<S>),
}

impl<'a, S> Clone for HoldingEntry<'a, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, S> Copy for HoldingEntry<'a, S> {}

impl<'a, S> HoldingEntry<'a, S> {
    #[inline(always)]
    fn end(self) -> u64 {
        match self {
            Self::Map(e) => e.end,
            Self::Wide(w) => w.end,
        }
    }

    #[inline(always)]
    fn shadow(self) -> &'a Option<S> {
        match self {
            Self::Map(e) => &e.shadow,
            Self::Wide(w) => &w.shadow,
        }
    }

    #[inline(always)]
    fn object(self) -> &'a Option<Arc<crate::bufobj::Object>> {
        match self {
            Self::Map(e) => &e.object,
            Self::Wide(w) => &w.object,
        }
    }

    #[inline(always)]
    fn taken(self) -> bool {
        match self {
            Self::Map(e) => e.taken,
            Self::Wide(w) => w.taken,
        }
    }

    #[inline(always)]
    fn taken_ring(self) -> bool {
        match self {
            Self::Map(e) => e.taken_ring,
            Self::Wide(w) => w.taken_ring,
        }
    }

    #[inline(always)]
    fn upload(self) -> bool {
        match self {
            Self::Map(e) => e.upload,
            Self::Wide(_) => false,
        }
    }
}

/// Lock-free 64-entry ring of recent pure-insert / shadow-fill `OPENED` deltas
/// (seqlock-guarded by `seq`) paired with `OPENED_REMOVED` so
/// `BARRIER_COPY_CACHE` and `KEPT_ANSWERS` selectively validate cached slots on
/// non-overlapping buffer registrations instead of wiping all entries on every
/// `OPENED` bump.
const OPENED_DELTA_CAP: usize = 64;

struct OpenedDelta {
    seq: AtomicU64,
    start: AtomicU64,
    end: AtomicU64,
}

impl OpenedDelta {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            start: AtomicU64::new(0),
            end: AtomicU64::new(0),
        }
    }
}

static OPENED_RING: [OpenedDelta; OPENED_DELTA_CAP] = [const { OpenedDelta::new() }; OPENED_DELTA_CAP];
/// Read-mostly generation counters gating `BARRIER_COPY_CACHE` and `KEPT_ANSWERS`,
/// packed onto a single 64-byte cache line so hot lookup/validation loads hit 1
/// line instead of 3-4 distinct lines.
#[repr(C, align(64))]
struct CacheEpochs {
    /// How often the table of title buffers was opened for a change.
    opened: AtomicU64,
    /// Monotonic count of removals/replacements in `BUFFERS` (forces full TLS drop).
    opened_removed: AtomicU64,
    /// Monotonic generation bumped on every [`LOOSE`] insert or removal so
    /// `BARRIER_COPY_CACHE` stays active even when loose windows exist.
    loose_gen: AtomicU64,
    /// Generation bumped only when a `BUFFERS` change overlaps the fed graphics heap
    /// (or before the fed heap is created), keeping `KeptCache::fed` warm across
    /// unrelated buffer registrations/releases.
    fed_opened: AtomicU64,
}

static CACHE_EPOCHS: CacheEpochs = CacheEpochs {
    opened: AtomicU64::new(0),
    opened_removed: AtomicU64::new(0),
    loose_gen: AtomicU64::new(0),
    fed_opened: AtomicU64::new(0),
};

#[inline(always)]
fn cache_epochs() -> (u64, u64, u64) {
    (
        CACHE_EPOCHS.opened.load(Ordering::Acquire),
        CACHE_EPOCHS.opened_removed.load(Ordering::Acquire),
        CACHE_EPOCHS.loose_gen.load(Ordering::Acquire),
    )
}

#[inline(always)]
fn cache_epochs_match(o: u64, rem: u64, lg: u64) -> bool {
    CACHE_EPOCHS.opened.load(Ordering::Acquire) == o
        && CACHE_EPOCHS.opened_removed.load(Ordering::Acquire) == rem
        && CACHE_EPOCHS.loose_gen.load(Ordering::Acquire) == lg
}

#[inline]
fn overlaps_fed(start: u64, end: u64) -> bool {
    match crate::heapfeed::range() {
        Some((fs, fe)) => start < fe && end > fs,
        None => true,
    }
}

/// Returns `true` if every `OPENED` delta in `(verified_opened, opened]` is
/// still present in `OPENED_RING` and disjoint from `[address, end)`.
#[inline]
fn opened_deltas_disjoint(verified_opened: u64, opened: u64, address: u64, end: u64) -> bool {
    let diff = opened.wrapping_sub(verified_opened);
    if diff == 0 {
        return true;
    }
    if diff > OPENED_DELTA_CAP as u64 {
        return false;
    }
    let mut seq = verified_opened.wrapping_add(1);
    for _ in 0..diff {
        let slot = &OPENED_RING[(seq as usize) & (OPENED_DELTA_CAP - 1)];
        let s1 = slot.seq.load(Ordering::Acquire);
        if s1 != seq {
            return false;
        }
        let ds = slot.start.load(Ordering::Relaxed);
        let de = slot.end.load(Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::Acquire);
        if slot.seq.load(Ordering::Relaxed) != seq {
            return false;
        }
        if ds < end && address < de {
            return false;
        }
        seq = seq.wrapping_add(1);
    }
    true
}

/// Lock-free 16,384-bit (2 KiB) 2-hash bloom filter of base addresses for
/// registered buffers with `(end - start) % 16 != 0`. Sized for thousands of
/// simultaneously live unaligned buffers (<2% saturation instead of 512-bit's
/// ~100% saturation), eliminating >99% of `view_extent_slow` `KEPT_ANSWERS`
/// scans and `BUFFERS.read()` locks with zero false negatives (`unaligned_counts`
/// under `BUFFERS.write()` keeps bit removal exact).
const UNALIGNED_BLOOM_BITS: usize = 16_384;
const UNALIGNED_BLOOM_WORDS: usize = UNALIGNED_BLOOM_BITS / 64;
static UNALIGNED_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static UNALIGNED_BLOOM: [AtomicU64; UNALIGNED_BLOOM_WORDS] = [const { AtomicU64::new(0) }; UNALIGNED_BLOOM_WORDS];

#[inline(always)]
fn unaligned_bloom_bits(base: u64) -> (usize, usize) {
    let h1 = base.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 50;
    let h2 = base.wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 50;
    (h1 as usize, h2 as usize)
}

#[cfg(not(feature = "diagnostics"))]
#[inline(always)]
fn unaligned_bloom_may_contain(base: u64) -> bool {
    if UNALIGNED_COUNT.load(Ordering::Acquire) == 0 {
        return false;
    }
    let (b1, b2) = unaligned_bloom_bits(base);
    let w1 = UNALIGNED_BLOOM[b1 >> 6].load(Ordering::Acquire);
    if (w1 & (1u64 << (b1 & 63))) == 0 {
        return false;
    }
    let w2 = UNALIGNED_BLOOM[b2 >> 6].load(Ordering::Acquire);
    (w2 & (1u64 << (b2 & 63))) != 0
}

/// Fast `AtomicU8`-cached gate for `LARP_SHADOW_RADIX` (`0=uninit, 1=off, 2=on`).
/// Default ON (`0`/`false`/`off`/`no` disables and falls back to `BUFFERS.read()`).
static SHADOW_RADIX_CACHE: AtomicU8 = AtomicU8::new(0);

fn parse_shadow_radix(val: Option<&str>) -> bool {
    !val.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no")
    })
}

#[cold]
#[inline(never)]
fn init_shadow_radix_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| {
        let on = true;
        tracing::info!(
            on,
            "shadow: lock-free 48-bit ShadowDir radix page directory + CPU EBR (LARP_SHADOW_RADIX)"
        );
        on
    });
    SHADOW_RADIX_CACHE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

#[inline(always)]
fn shadow_radix_enabled() -> bool {
    match SHADOW_RADIX_CACHE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_shadow_radix_enabled(),
    }
}

/// Zero-`LOCK` CPU Epoch-Based Reclamation (`DirEpoch`, asymmetric barriers paired
/// with `FlushProcessWriteBuffers()` on the rare batch reclamation path).
/// Always `>= 1` (`0` in a reader slot means unpinned).
static DIR_EPOCH: AtomicU64 = AtomicU64::new(1);

const MAX_DIR_READERS: usize = 128;

#[repr(align(64))]
struct DirReaderSlot {
    epoch: AtomicU64,
    alive: AtomicBool,
}

static DIR_READER_SLOTS: [DirReaderSlot; MAX_DIR_READERS] = [const {
    DirReaderSlot {
        epoch: AtomicU64::new(0),
        alive: AtomicBool::new(false),
    }
}; MAX_DIR_READERS];

static DIR_SLOT_HIGH_WATER: AtomicUsize = AtomicUsize::new(0);

const DIR_SLOT_UNINIT: usize = 0;
const DIR_SLOT_NONE: usize = 1;

struct DirReaderGuard {
    slot: Option<usize>,
}

impl DirReaderGuard {
    #[cold]
    #[inline(never)]
    fn acquire() -> Self {
        for (idx, slot) in DIR_READER_SLOTS.iter().enumerate() {
            if !slot.alive.load(Ordering::Relaxed)
                && slot
                    .alive
                    .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
            {
                DIR_SLOT_HIGH_WATER.fetch_max(idx + 1, Ordering::Release);
                return Self { slot: Some(idx) };
            }
        }
        Self { slot: None }
    }
}

impl Drop for DirReaderGuard {
    fn drop(&mut self) {
        // Poison the destructor-free `const`-TLS cache BEFORE publishing `alive = false`
        // so any subsequent TLS destructor on this thread skips EBR pinning.
        DIR_READER_SLOT_CACHE.set(DIR_SLOT_NONE);
        DIR_READER_DEPTH.set(0);
        if let Some(idx) = self.slot {
            DIR_READER_SLOTS[idx].epoch.store(0, Ordering::Release);
            DIR_READER_SLOTS[idx].alive.store(false, Ordering::Release);
        }
    }
}

thread_local! {
    /// Destructor-free `const`-TLS cache (`0` = uninit, `1` = destroyed/overflow,
    /// `>= 2` = `idx + 2`) avoiding lazy `LocalKey::try_with` checks on every pin/drop.
    static DIR_READER_SLOT_CACHE: std::cell::Cell<usize> = const { std::cell::Cell::new(DIR_SLOT_UNINIT) };
    static DIR_READER_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static DIR_READER: DirReaderGuard = DirReaderGuard::acquire();
}

#[cold]
#[inline(never)]
fn dir_reader_slot_slow(cached: usize) -> Option<usize> {
    if cached == DIR_SLOT_NONE {
        return None;
    }
    let slot = DIR_READER.try_with(|r| r.slot).ok().flatten();
    DIR_READER_SLOT_CACHE.set(match slot {
        Some(idx) => idx + 2,
        None => DIR_SLOT_NONE,
    });
    slot
}

/// Stack-bound RAII EBR reader pin (re-entrant via TLS `depth`, batching nested
/// `ShadowDir` lookups across `bind_inner` / `encode_chunk` / `read_into` into
/// a single `XCHG`!).
pub(crate) struct DirPin {
    slot: &'static DirReaderSlot,
    _not_send: std::marker::PhantomData<*mut ()>,
}

#[inline(always)]
pub(crate) fn dir_pin() -> Option<DirPin> {
    let cached = DIR_READER_SLOT_CACHE.get();
    let idx = if cached >= 2 { cached - 2 } else { dir_reader_slot_slow(cached)? };
    let slot = &DIR_READER_SLOTS[idx];
    let d = DIR_READER_DEPTH.get();
    if d == 0 {
        let e = DIR_EPOCH.load(Ordering::Acquire);
        // Wave B.5 (Wall V2-20): symmetric `SeqCst` pin (`XCHG` on x86-64)
        // orders this slot publication strictly before any subsequent
        // `ShadowDir` pointer load, eliminating OS-wide
        // `FlushProcessWriteBuffers()` kernel IPIs on reclamation!
        slot.epoch.swap(e, Ordering::SeqCst);
    }
    DIR_READER_DEPTH.set(d + 1);
    Some(DirPin { slot, _not_send: std::marker::PhantomData })
}

impl Drop for DirPin {
    #[inline(always)]
    fn drop(&mut self) {
        let d = DIR_READER_DEPTH.get();
        if d <= 1 {
            DIR_READER_DEPTH.set(0);
            if DIR_READER_SLOT_CACHE.get() >= 2 {
                self.slot.epoch.store(0, Ordering::Release);
            }
        } else {
            DIR_READER_DEPTH.set(d - 1);
        }
    }
}

#[inline]
fn flush_process_write_buffers() {
    // Wave B.5 (Wall V2-20): paired with `slot.epoch.swap(e, Ordering::SeqCst)`
    // in `dir_pin()`, a single local `SeqCst` hardware fence provides full
    // Dekker/Peterson visibility across all reader slots with ZERO Windows
    // kernel IPIs!
    std::sync::atomic::fence(Ordering::SeqCst);
}

#[inline]
fn min_active_dir_epoch() -> u64 {
    let high = DIR_SLOT_HIGH_WATER.load(Ordering::Acquire).min(MAX_DIR_READERS);
    DIR_READER_SLOTS[..high]
        .iter()
        .map(|s| s.epoch.load(Ordering::Acquire))
        .filter(|&e| e != 0)
        .min()
        .unwrap_or(u64::MAX)
}

/// 64 KiB radix page granularity for [`ShadowDir`].
const DIR_PAGE_SHIFT: u32 = 16;
const DIR_PAGE_SIZE: u64 = 1u64 << DIR_PAGE_SHIFT;
const DIR_PAGE_MASK: u64 = !(DIR_PAGE_SIZE - 1);
/// Maximum title address indexed by the 48-bit hybrid radix directory (`256 TiB`).
const DIR_MAX_ADDR: u64 = 1u64 << 48;
/// Highest retired `ShadowDir` epoch guaranteed safe to reclaim by a completed
/// out-of-lock `FlushProcessWriteBuffers()` + `min_active_dir_epoch()` sweep.
static DIR_SAFE_EPOCH: AtomicU64 = AtomicU64::new(0);
/// Re-entrancy guard ensuring at most one thread runs an overflow EBR sweep at a time.
static DIR_FLUSH_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Advances [`DIR_SAFE_EPOCH`] strictly OUTSIDE `BUFFERS.write()`.
///
/// Soundness: any reader pinning after `flush_process_write_buffers()` observes
/// `DIR_EPOCH >= snap_epoch` and therefore only sees `ShadowDir` pointers live
/// at or after `snap_epoch` (never any object retired with `retire_epoch < snap_epoch`).
/// Any reader already pinned before `flush_process_write_buffers()` has its
/// `slot.epoch` visible in `min_active_dir_epoch()`. Thus every object with
/// `retire_epoch < min_active_dir_epoch().min(snap_epoch)` has zero live readers.
#[inline]
fn advance_dir_safe_epoch() -> u64 {
    let snap_epoch = DIR_EPOCH.load(Ordering::Acquire);
    flush_process_write_buffers();
    let safe = min_active_dir_epoch().min(snap_epoch);
    DIR_SAFE_EPOCH.fetch_max(safe, Ordering::AcqRel).max(safe)
}

/// Entries spanning more than `512 KiB` live in [`WideSnapshot`] instead of page
/// buckets (bounding per-mutation page bucket updates to `<= 9` instead of 65).
const DIR_WIDE_LIMIT: u64 = 512 << 10;
const DIR_L2_LEN: usize = 4096;
const DIR_L1_LEN: usize = 4096;
const DIR_L0_LEN: usize = 256;
const DIR_RETIRE_BATCH: usize = 512;
const DIR_RETIRE_OVERFLOW: usize = 4096;

/// Lock-free count of objects awaiting EBR reclamation on the global `BUFFERS`
/// table (checked by [`let_go_idle`] before trying `BUFFERS.try_write()`).
static DIR_RETIRED_COUNT: AtomicUsize = AtomicUsize::new(0);

#[inline(always)]
fn is_dir_wide(start: u64, end: u64) -> bool {
    end.saturating_sub(start) > DIR_WIDE_LIMIT || end > DIR_MAX_ADDR || start >= DIR_MAX_ADDR
}

#[inline(always)]
fn dir_page_range(start: u64, end: u64) -> (u64, u64) {
    let first = start >> DIR_PAGE_SHIFT;
    let last = end.saturating_sub(1).max(start) >> DIR_PAGE_SHIFT;
    (first, last)
}

#[derive(Clone)]
struct DirEntry<S = Arc<Shadow>> {
    start: u64,
    resource: usize,
    end: u64,
    shadow: Option<S>,
    object: Option<Arc<crate::bufobj::Object>>,
    taken: bool,
    #[allow(dead_code)]
    taken_ring: bool,
}

fn dir_entry_from<S: Clone>(key: (u64, usize), entry: &Entry<S>) -> DirEntry<S> {
    DirEntry {
        start: key.0,
        resource: key.1,
        end: entry.end,
        shadow: entry.shadow.clone(),
        object: entry.object.clone(),
        taken: entry.taken,
        taken_ring: entry.taken_ring,
    }
}

struct DirBucket<S = Arc<Shadow>> {
    /// Non-wide entries intersecting this 64 KiB page, sorted ascending by `(start, resource)`.
    entries: Box<[DirEntry<S>]>,
}

struct WideSnapshot<S = Arc<Shadow>> {
    /// Entries with `len > DIR_WIDE_LIMIT` (or `>= DIR_MAX_ADDR`), sorted ascending by `(start, resource)`.
    entries: Box<[DirEntry<S>]>,
    /// Running prefix maximum of `entries[..=i].end`.
    max_end: Box<[u64]>,
}

type DirL2<S = Arc<Shadow>> = [AtomicPtr<DirBucket<S>>; DIR_L2_LEN];
type DirL1<S = Arc<Shadow>> = [AtomicPtr<DirL2<S>>; DIR_L1_LEN];

fn alloc_dir_l2<S>() -> *mut DirL2<S> {
    let mut v = Vec::with_capacity(DIR_L2_LEN);
    v.resize_with(DIR_L2_LEN, || AtomicPtr::new(std::ptr::null_mut()));
    let boxed: Box<DirL2<S>> = v.into_boxed_slice().try_into().unwrap_or_else(|_| unreachable!());
    Box::into_raw(boxed)
}

fn alloc_dir_l1<S>() -> *mut DirL1<S> {
    let mut v = Vec::with_capacity(DIR_L1_LEN);
    v.resize_with(DIR_L1_LEN, || AtomicPtr::new(std::ptr::null_mut()));
    let boxed: Box<DirL1<S>> = v.into_boxed_slice().try_into().unwrap_or_else(|_| unreachable!());
    Box::into_raw(boxed)
}

fn build_wide_snapshot<S>(entries: Vec<DirEntry<S>>) -> *mut WideSnapshot<S> {
    if entries.is_empty() {
        return std::ptr::null_mut();
    }
    let mut max_end = Vec::with_capacity(entries.len());
    let mut cur = 0u64;
    for e in &entries {
        cur = cur.max(e.end);
        max_end.push(cur);
    }
    Box::into_raw(Box::new(WideSnapshot {
        entries: entries.into_boxed_slice(),
        max_end: max_end.into_boxed_slice(),
    }))
}

/// Retired `ShadowDir` leaf object held as a raw pointer until EBR guarantees
/// zero pinned readers remain, avoiding `Box` `noalias` aliasing while readers
/// still traverse the old allocation.
enum RetiredDirObj<S = Arc<Shadow>> {
    Bucket(*mut DirBucket<S>),
    Wide(*mut WideSnapshot<S>),
}

// SAFETY: Ownership of the retired allocation transfers uniquely once EBR clears;
// shared references to `RetiredDirObj` never dereference the raw pointers.
unsafe impl<S: Send> Send for RetiredDirObj<S> {}
unsafe impl<S: Send + Sync> Sync for RetiredDirObj<S> {}

impl<S> Drop for RetiredDirObj<S> {
    fn drop(&mut self) {
        match *self {
            Self::Bucket(ptr) => {
                // SAFETY: EBR (`FlushProcessWriteBuffers` + `retire_epoch < min_active`)
                // or exclusive test teardown guarantees zero live readers.
                drop(unsafe { Box::from_raw(ptr) });
            }
            Self::Wide(ptr) => {
                // SAFETY: same as above.
                drop(unsafe { Box::from_raw(ptr) });
            }
        }
    }
}

#[inline]
fn reap_dir_retired(drained: Vec<RetiredDirObj>) {
    if !drained.is_empty() {
        crate::host::reap_now(0, drained);
    }
    // Bounded burst safety valve strictly OUTSIDE `BUFFERS.write()`: if a huge
    // streaming spike queues >= DIR_RETIRE_OVERFLOW retired `ShadowDir` objects
    // before the next frame-end `let_go_idle()`, one thread advances the EBR
    // safe epoch lock-free and drains via non-blocking `try_write()`.
    if DIR_RETIRED_COUNT.load(Ordering::Relaxed) >= DIR_RETIRE_OVERFLOW
        && DIR_FLUSH_ACTIVE
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
    {
        let safe = advance_dir_safe_epoch();
        let extra = match BUFFERS.try_write() {
            Ok(mut map) => map.reclaim_dir_retired_up_to(safe),
            Err(std::sync::TryLockError::WouldBlock) => Vec::new(),
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner().reclaim_dir_retired_up_to(safe),
        };
        DIR_FLUSH_ACTIVE.store(false, Ordering::Release);
        if !extra.is_empty() {
            crate::host::reap_now(0, extra);
        }
    }
}

/// Hybrid 2-level (`< 1 TiB`) + 3-level (`1..256 TiB`, 48-bit) lock-free radix
/// page directory mirroring [`BUFFERS`]. `L1`/`L2` node arrays are append-only;
/// leaf [`DirBucket`] and [`WideSnapshot`] objects are copy-on-write and
/// reclaimed via CPU EBR ([`DIR_EPOCH`]).
struct ShadowDir<S = Arc<Shadow>> {
    /// Seqlock counter (even = quiescent, odd = writer mutating `ShadowDir` + `OPENED`).
    seq: AtomicU64,
    /// Snapshot of entries with `len > DIR_WIDE_LIMIT` (or `>= DIR_MAX_ADDR`).
    wide: AtomicPtr<WideSnapshot<S>>,
    /// Fast 2-level path for `< 1 TiB` (`i0 == 0`): `l1_low[i1]` -> `l2[i2]`.
    l1_low: [AtomicPtr<DirL2<S>>; DIR_L1_LEN],
    /// 3-level extension for `1..256 TiB` (`1 <= i0 < 256`): `l0_high[i0]` -> `l1[i1]` -> `l2[i2]`.
    l0_high: [AtomicPtr<DirL1<S>>; DIR_L0_LEN],
}

impl ShadowDir<Arc<Shadow>> {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            wide: AtomicPtr::new(std::ptr::null_mut()),
            l1_low: [const { AtomicPtr::new(std::ptr::null_mut()) }; DIR_L1_LEN],
            l0_high: [const { AtomicPtr::new(std::ptr::null_mut()) }; DIR_L0_LEN],
        }
    }
}

#[cfg(test)]
impl<S> ShadowDir<S> {
    fn new_boxed() -> Box<Self> {
        Box::new(Self {
            seq: AtomicU64::new(0),
            wide: AtomicPtr::new(std::ptr::null_mut()),
            l1_low: std::array::from_fn(|_| AtomicPtr::new(std::ptr::null_mut())),
            l0_high: std::array::from_fn(|_| AtomicPtr::new(std::ptr::null_mut())),
        })
    }
}

impl<S> Drop for ShadowDir<S> {
    fn drop(&mut self) {
        let wide = *self.wide.get_mut();
        if !wide.is_null() {
            // SAFETY: exclusive `&mut self`; `wide` was allocated via `Box::into_raw`.
            drop(unsafe { Box::from_raw(wide) });
        }
        unsafe fn drop_l2<S>(l2_ptr: *mut DirL2<S>) {
            if l2_ptr.is_null() {
                return;
            }
            // SAFETY: exclusive ownership of `l2_ptr` allocated via `Box::into_raw`.
            let mut l2 = unsafe { Box::from_raw(l2_ptr) };
            for slot in l2.iter_mut() {
                let b = *slot.get_mut();
                if !b.is_null() {
                    // SAFETY: `b` was allocated via `Box::into_raw` and is still installed here.
                    drop(unsafe { Box::from_raw(b) });
                }
            }
        }
        for l2_slot in self.l1_low.iter_mut() {
            let l2_ptr = *l2_slot.get_mut();
            // SAFETY: exclusive `&mut self`.
            unsafe { drop_l2(l2_ptr) };
        }
        for l1_slot in self.l0_high.iter_mut() {
            let l1_ptr = *l1_slot.get_mut();
            if !l1_ptr.is_null() {
                // SAFETY: exclusive `&mut self`; `l1_ptr` was allocated via `Box::into_raw`.
                let mut l1 = unsafe { Box::from_raw(l1_ptr) };
                for l2_slot in l1.iter_mut() {
                    let l2_ptr = *l2_slot.get_mut();
                    // SAFETY: exclusive ownership of `l1`.
                    unsafe { drop_l2(l2_ptr) };
                }
            }
        }
    }
}

impl<S> ShadowDir<S> {
    #[inline(always)]
    fn begin_write(&self) {
        self.seq.fetch_add(1, Ordering::AcqRel);
    }

    #[inline(always)]
    fn end_write(&self) {
        self.seq.fetch_add(1, Ordering::Release);
    }

    #[inline(always)]
    fn get_page<'a>(&'a self, _pin: &'a DirPin, page: u64) -> Option<&'a DirBucket<S>> {
        let i0 = (page >> 24) as usize;
        let i1 = ((page >> 12) & 0xFFF) as usize;
        let i2 = (page & 0xFFF) as usize;
        let l2_ptr = if i0 == 0 {
            self.l1_low[i1].load(Ordering::Acquire)
        } else if i0 < DIR_L0_LEN {
            let l1_ptr = self.l0_high[i0].load(Ordering::Acquire);
            if l1_ptr.is_null() {
                return None;
            }
            // SAFETY: append-only `DirL1` published with `Release`, never freed while live.
            unsafe { (*l1_ptr)[i1].load(Ordering::Acquire) }
        } else {
            return None;
        };
        if l2_ptr.is_null() {
            return None;
        }
        // SAFETY: append-only `DirL2` published with `Release`, never freed while live.
        let bucket_ptr = unsafe { (*l2_ptr)[i2].load(Ordering::Acquire) };
        if bucket_ptr.is_null() {
            None
        } else {
            // SAFETY: `DirBucket` published with `Release` and EBR-protected by `_pin`.
            Some(unsafe { &*bucket_ptr })
        }
    }

    #[inline(always)]
    fn get_wide<'a>(&'a self, _pin: &'a DirPin) -> Option<&'a WideSnapshot<S>> {
        let ptr = self.wide.load(Ordering::Acquire);
        if ptr.is_null() {
            None
        } else {
            // SAFETY: `WideSnapshot` published with `Release` and EBR-protected by `_pin`.
            Some(unsafe { &*ptr })
        }
    }

    fn ensure_l2(&self, page: u64) -> &DirL2<S> {
        let i0 = (page >> 24) as usize;
        let i1 = ((page >> 12) & 0xFFF) as usize;
        debug_assert!(i0 < DIR_L0_LEN);
        let l1_slot: &AtomicPtr<DirL2<S>> = if i0 == 0 {
            &self.l1_low[i1]
        } else {
            let mut l1_ptr = self.l0_high[i0].load(Ordering::Relaxed);
            if l1_ptr.is_null() {
                l1_ptr = alloc_dir_l1();
                self.l0_high[i0].store(l1_ptr, Ordering::Release);
            }
            // SAFETY: writer holds `BUFFERS.write()`; `l1_ptr` is non-null and append-only.
            unsafe { &(*l1_ptr)[i1] }
        };
        let mut l2_ptr = l1_slot.load(Ordering::Relaxed);
        if l2_ptr.is_null() {
            l2_ptr = alloc_dir_l2();
            l1_slot.store(l2_ptr, Ordering::Release);
        }
        // SAFETY: writer holds `BUFFERS.write()`; `l2_ptr` is non-null and append-only.
        unsafe { &*l2_ptr }
    }

    fn get_l2_existing(&self, page: u64) -> Option<&DirL2<S>> {
        let i0 = (page >> 24) as usize;
        let i1 = ((page >> 12) & 0xFFF) as usize;
        if i0 >= DIR_L0_LEN {
            return None;
        }
        let l2_ptr = if i0 == 0 {
            self.l1_low[i1].load(Ordering::Relaxed)
        } else {
            let l1_ptr = self.l0_high[i0].load(Ordering::Relaxed);
            if l1_ptr.is_null() {
                return None;
            }
            // SAFETY: writer holds `BUFFERS.write()`.
            unsafe { (*l1_ptr)[i1].load(Ordering::Relaxed) }
        };
        if l2_ptr.is_null() {
            None
        } else {
            // SAFETY: writer holds `BUFFERS.write()`.
            Some(unsafe { &*l2_ptr })
        }
    }
}

impl<S: Clone> ShadowDir<S> {
    fn upsert_page_bucket(&self, page: u64, entry: DirEntry<S>, replaced: &mut Vec<RetiredDirObj<S>>) {
        let l2 = self.ensure_l2(page);
        let i2 = (page & 0xFFF) as usize;
        let old_ptr = l2[i2].load(Ordering::Relaxed);
        let key = (entry.start, entry.resource);
        let new_entries: Vec<DirEntry<S>> = if old_ptr.is_null() {
            vec![entry]
        } else {
            // SAFETY: writer holds `BUFFERS.write()`; `old_ptr` stays valid until retired.
            let old = unsafe { &*old_ptr };
            let pos = old.entries.partition_point(|e| (e.start, e.resource) < key);
            if pos < old.entries.len() && (old.entries[pos].start, old.entries[pos].resource) == key {
                let mut v = old.entries.to_vec();
                v[pos] = entry;
                v
            } else {
                let mut v = Vec::with_capacity(old.entries.len() + 1);
                v.extend_from_slice(&old.entries[..pos]);
                v.push(entry);
                v.extend_from_slice(&old.entries[pos..]);
                v
            }
        };
        let new_ptr = Box::into_raw(Box::new(DirBucket {
            entries: new_entries.into_boxed_slice(),
        }));
        l2[i2].store(new_ptr, Ordering::Release);
        if !old_ptr.is_null() {
            replaced.push(RetiredDirObj::Bucket(old_ptr));
        }
    }

    fn remove_page_bucket(&self, page: u64, key: (u64, usize), replaced: &mut Vec<RetiredDirObj<S>>) {
        let Some(l2) = self.get_l2_existing(page) else {
            return;
        };
        let i2 = (page & 0xFFF) as usize;
        let old_ptr = l2[i2].load(Ordering::Relaxed);
        if old_ptr.is_null() {
            return;
        }
        // SAFETY: writer holds `BUFFERS.write()`; `old_ptr` stays valid until retired.
        let old = unsafe { &*old_ptr };
        let pos = old.entries.partition_point(|e| (e.start, e.resource) < key);
        if pos >= old.entries.len() || (old.entries[pos].start, old.entries[pos].resource) != key {
            return;
        }
        let new_ptr = if old.entries.len() == 1 {
            std::ptr::null_mut()
        } else {
            let mut v = Vec::with_capacity(old.entries.len() - 1);
            v.extend_from_slice(&old.entries[..pos]);
            v.extend_from_slice(&old.entries[pos + 1..]);
            Box::into_raw(Box::new(DirBucket {
                entries: v.into_boxed_slice(),
            }))
        };
        l2[i2].store(new_ptr, Ordering::Release);
        replaced.push(RetiredDirObj::Bucket(old_ptr));
    }

    fn set_shadow_page_bucket(
        &self,
        page: u64,
        key: (u64, usize),
        shadow: Option<S>,
        replaced: &mut Vec<RetiredDirObj<S>>,
    ) {
        let Some(l2) = self.get_l2_existing(page) else {
            return;
        };
        let i2 = (page & 0xFFF) as usize;
        let old_ptr = l2[i2].load(Ordering::Relaxed);
        if old_ptr.is_null() {
            return;
        }
        // SAFETY: writer holds `BUFFERS.write()`; `old_ptr` stays valid until retired.
        let old = unsafe { &*old_ptr };
        let pos = old.entries.partition_point(|e| (e.start, e.resource) < key);
        if pos >= old.entries.len() || (old.entries[pos].start, old.entries[pos].resource) != key {
            return;
        }
        let mut v = old.entries.to_vec();
        v[pos].shadow = shadow;
        let new_ptr = Box::into_raw(Box::new(DirBucket {
            entries: v.into_boxed_slice(),
        }));
        l2[i2].store(new_ptr, Ordering::Release);
        replaced.push(RetiredDirObj::Bucket(old_ptr));
    }

    fn upsert_wide(&self, entry: DirEntry<S>, replaced: &mut Vec<RetiredDirObj<S>>) {
        let old_ptr = self.wide.load(Ordering::Relaxed);
        let key = (entry.start, entry.resource);
        let new_entries: Vec<DirEntry<S>> = if old_ptr.is_null() {
            vec![entry]
        } else {
            // SAFETY: writer holds `BUFFERS.write()`; `old_ptr` stays valid until retired.
            let old = unsafe { &*old_ptr };
            let pos = old.entries.partition_point(|e| (e.start, e.resource) < key);
            if pos < old.entries.len() && (old.entries[pos].start, old.entries[pos].resource) == key {
                let mut v = old.entries.to_vec();
                v[pos] = entry;
                v
            } else {
                let mut v = Vec::with_capacity(old.entries.len() + 1);
                v.extend_from_slice(&old.entries[..pos]);
                v.push(entry);
                v.extend_from_slice(&old.entries[pos..]);
                v
            }
        };
        let new_ptr = build_wide_snapshot(new_entries);
        self.wide.store(new_ptr, Ordering::Release);
        if !old_ptr.is_null() {
            replaced.push(RetiredDirObj::Wide(old_ptr));
        }
    }

    fn remove_wide(&self, key: (u64, usize), replaced: &mut Vec<RetiredDirObj<S>>) {
        let old_ptr = self.wide.load(Ordering::Relaxed);
        if old_ptr.is_null() {
            return;
        }
        // SAFETY: writer holds `BUFFERS.write()`; `old_ptr` stays valid until retired.
        let old = unsafe { &*old_ptr };
        let pos = old.entries.partition_point(|e| (e.start, e.resource) < key);
        if pos >= old.entries.len() || (old.entries[pos].start, old.entries[pos].resource) != key {
            return;
        }
        let mut v = Vec::with_capacity(old.entries.len() - 1);
        v.extend_from_slice(&old.entries[..pos]);
        v.extend_from_slice(&old.entries[pos + 1..]);
        let new_ptr = build_wide_snapshot(v);
        self.wide.store(new_ptr, Ordering::Release);
        replaced.push(RetiredDirObj::Wide(old_ptr));
    }

    fn set_shadow_wide(
        &self,
        key: (u64, usize),
        shadow: Option<S>,
        replaced: &mut Vec<RetiredDirObj<S>>,
    ) {
        let old_ptr = self.wide.load(Ordering::Relaxed);
        if old_ptr.is_null() {
            return;
        }
        // SAFETY: writer holds `BUFFERS.write()`; `old_ptr` stays valid until retired.
        let old = unsafe { &*old_ptr };
        let pos = old.entries.partition_point(|e| (e.start, e.resource) < key);
        if pos >= old.entries.len() || (old.entries[pos].start, old.entries[pos].resource) != key {
            return;
        }
        let mut v = old.entries.to_vec();
        v[pos].shadow = shadow;
        let new_ptr = Box::into_raw(Box::new(WideSnapshot {
            entries: v.into_boxed_slice(),
            max_end: old.max_end.clone(),
        }));
        self.wide.store(new_ptr, Ordering::Release);
        replaced.push(RetiredDirObj::Wide(old_ptr));
    }
}

static SHADOW_DIR: ShadowDir = ShadowDir::new();
static SHADOW_RADIX: radix::BufferRadix<Shadow> = radix::BufferRadix::new();

thread_local! {
    static RADIX_TLS: std::cell::RefCell<radix::TlsCache<Shadow>> =
        const { std::cell::RefCell::new(radix::TlsCache::new()) };
}

#[inline]
fn radix_lookup(address: u64, end: u64) -> Option<radix::FastLookup<Shadow>> {
    if !shadow_radix_enabled() || address >= radix::APERTURE_END {
        return None;
    }
    let epoch = SHADOW_RADIX.epoch();
    if epoch & 1 != 0 {
        return None;
    }
    RADIX_TLS
        .try_with(|cell| {
            let mut tls = cell.try_borrow_mut().ok()?;
            Some(SHADOW_RADIX.lookup_with_tls(&mut tls, epoch, address, end))
        })
        .ok()
        .flatten()
}

#[inline]
fn radix_check_held(base: u64, end: u64) -> Option<radix::FastViewExtent> {
    if !shadow_radix_enabled() || base >= radix::APERTURE_END {
        return None;
    }
    let epoch = SHADOW_RADIX.epoch();
    if epoch & 1 != 0 {
        return None;
    }
    RADIX_TLS
        .try_with(|cell| {
            let mut tls = cell.try_borrow_mut().ok()?;
            Some(SHADOW_RADIX.check_held_with_tls(&mut tls, epoch, base, end))
        })
        .ok()
        .flatten()
}

enum DirOwner<S: 'static = Arc<Shadow>> {
    Static(&'static ShadowDir<S>),
    #[cfg(test)]
    Owned(Box<ShadowDir<S>>),
}

impl<S: 'static> DirOwner<S> {
    #[inline(always)]
    fn as_ref(&self) -> &ShadowDir<S> {
        match self {
            Self::Static(d) => d,
            #[cfg(test)]
            Self::Owned(d) => d,
        }
    }
}

struct BuffersTable<S: 'static = Arc<Shadow>> {
    map: Buffers<S>,
    /// All entries with `end - start > WIDE_THRESHOLD`, kept sorted by
    /// `(start, resource)` with inline shadow/object metadata so wide lookups
    /// never re-probe `self.map`.
    wide: Vec<WideEntry<S>>,
    /// Running prefix maximum of `wide[..=i].end` for O(1) early-stop backwards scans.
    wide_max_end: Vec<u64>,
    /// Per-bit refcounts for [`UNALIGNED_BLOOM`] (maintained under `BUFFERS.write()`).
    /// Values reaching `u16::MAX` stay pinned (still zero false negatives).
    unaligned_counts: [u16; UNALIGNED_BLOOM_BITS],
    /// Synchronized lock-free 48-bit radix page directory.
    dir: DirOwner<S>,
    /// Writer-side slot/split allocator for [`SHADOW_RADIX`] (global table only).
    radix_writer: radix::RadixWriter,
    /// Replaced [`DirBucket`] / [`WideSnapshot`] objects waiting for CPU EBR reclamation.
    dir_retired: VecDeque<(u64, RetiredDirObj<S>)>,
    /// True for the process-global [`BUFFERS`] table (updates global bloom / `OPENED`).
    global: bool,
}

impl BuffersTable<Arc<Shadow>> {
    const fn new() -> Self {
        Self {
            map: BTreeMap::new(),
            wide: Vec::new(),
            wide_max_end: Vec::new(),
            unaligned_counts: [0; UNALIGNED_BLOOM_BITS],
            dir: DirOwner::Static(&SHADOW_DIR),
            radix_writer: radix::RadixWriter::new(),
            dir_retired: VecDeque::new(),
            global: true,
        }
    }
}

#[cfg(test)]
impl<S: 'static> BuffersTable<S> {
    fn new_test() -> Self {
        Self {
            map: BTreeMap::new(),
            wide: Vec::new(),
            wide_max_end: Vec::new(),
            unaligned_counts: [0; UNALIGNED_BLOOM_BITS],
            dir: DirOwner::Owned(ShadowDir::new_boxed()),
            radix_writer: radix::RadixWriter::new(),
            dir_retired: VecDeque::new(),
            global: false,
        }
    }
}

impl<S: 'static> BuffersTable<S> {
    #[inline(always)]
    fn dir_active(&self) -> bool {
        match &self.dir {
            DirOwner::Static(_) => shadow_radix_enabled(),
            #[cfg(test)]
            DirOwner::Owned(_) => true,
        }
    }

    #[inline(always)]
    fn dir_ref(&self) -> &ShadowDir<S> {
        self.dir.as_ref()
    }

    fn note_unaligned_add(&mut self, base: u64) {
        let (b1, b2) = unaligned_bloom_bits(base);
        for b in [b1, b2] {
            let prev = self.unaligned_counts[b];
            self.unaligned_counts[b] = prev.saturating_add(1);
            if prev == 0 {
                UNALIGNED_BLOOM[b >> 6].fetch_or(1u64 << (b & 63), Ordering::Release);
            }
        }
        UNALIGNED_COUNT.fetch_add(1, Ordering::Release);
    }

    fn note_unaligned_sub(&mut self, base: u64) {
        UNALIGNED_COUNT.fetch_sub(1, Ordering::Release);
        let (b1, b2) = unaligned_bloom_bits(base);
        for b in [b1, b2] {
            let prev = self.unaligned_counts[b];
            if prev == u16::MAX {
                continue;
            }
            let next = prev.saturating_sub(1);
            self.unaligned_counts[b] = next;
            if next == 0 {
                UNALIGNED_BLOOM[b >> 6].fetch_and(!(1u64 << (b & 63)), Ordering::Release);
            }
        }
    }

    #[inline]
    fn mark_opened_range(&self, start: u64, end: u64, removed: bool) {
        if overlaps_fed(start, end) {
            CACHE_EPOCHS.fed_opened.fetch_add(1, Ordering::Release);
        }
        let next = CACHE_EPOCHS.opened.load(Ordering::Relaxed).wrapping_add(1);
        if removed {
            CACHE_EPOCHS.opened_removed.fetch_add(1, Ordering::Release);
            CACHE_EPOCHS.opened.store(next, Ordering::Release);
        } else {
            let slot = &OPENED_RING[(next as usize) & (OPENED_DELTA_CAP - 1)];
            slot.seq.store(0, Ordering::Release);
            slot.start.store(start, Ordering::Relaxed);
            slot.end.store(end, Ordering::Relaxed);
            slot.seq.store(next, Ordering::Release);
            CACHE_EPOCHS.opened.store(next, Ordering::Release);
        }
    }

    fn recompute_wide_max_from(&mut self, from: usize) {
        let mut cur = if from == 0 { 0 } else { self.wide_max_end[from - 1] };
        for i in from..self.wide.len() {
            cur = cur.max(self.wide[i].end);
            self.wide_max_end[i] = cur;
        }
    }

    fn wide_remove(&mut self, key: (u64, usize)) {
        let pos = self.wide.partition_point(|w| (w.start, w.resource) < key);
        if pos < self.wide.len() && (self.wide[pos].start, self.wide[pos].resource) == key {
            self.wide.remove(pos);
            self.wide_max_end.remove(pos);
            self.recompute_wide_max_from(pos);
        }
    }

    fn finish_dir_retire(&mut self, replaced: Vec<RetiredDirObj<S>>) {
        if !replaced.is_empty() {
            let retire_epoch = DIR_EPOCH.fetch_add(1, Ordering::AcqRel);
            for obj in replaced {
                self.dir_retired.push_back((retire_epoch, obj));
            }
            if self.global {
                DIR_RETIRED_COUNT.store(self.dir_retired.len(), Ordering::Release);
            }
        }
    }

    /// Pops retired `ShadowDir` buckets/snapshots with `retire_epoch < safe_epoch`
    /// without issuing any IPI (`FlushProcessWriteBuffers`). Caller MUST drop the
    /// returned `Vec` (or hand it to `reap_dir_retired`) AFTER releasing `BUFFERS.write()`.
    fn reclaim_dir_retired_up_to(&mut self, safe_epoch: u64) -> Vec<RetiredDirObj<S>> {
        if self.dir_retired.is_empty() || safe_epoch == 0 {
            return Vec::new();
        }
        let mut drained = Vec::new();
        while let Some(&(retire_epoch, _)) = self.dir_retired.front() {
            if retire_epoch >= safe_epoch {
                break;
            }
            if let Some((_, obj)) = self.dir_retired.pop_front() {
                drained.push(obj);
            }
        }
        if self.global {
            DIR_RETIRED_COUNT.store(self.dir_retired.len(), Ordering::Release);
        }
        drained
    }

    /// Reclaims retired `ShadowDir` buckets/snapshots.
    /// - When `force == false` (all hot call sites inside `BUFFERS.write()`):
    ///   NEVER calls `FlushProcessWriteBuffers()`! Only drains entries already
    ///   strictly below the lock-free [`DIR_SAFE_EPOCH`] watermark once
    ///   `dir_retired.len() >= DIR_RETIRE_BATCH`.
    /// - When `force == true` (standalone tests / explicit synchronous flush):
    ///   flushes process write buffers and drains below `min_active_dir_epoch()`.
    fn reclaim_dir_retired(&mut self, force: bool) -> Vec<RetiredDirObj<S>> {
        if self.dir_retired.is_empty() {
            return Vec::new();
        }
        if !force {
            if self.dir_retired.len() < DIR_RETIRE_BATCH {
                return Vec::new();
            }
            let safe = DIR_SAFE_EPOCH.load(Ordering::Acquire);
            return self.reclaim_dir_retired_up_to(safe);
        }
        flush_process_write_buffers();
        let min_active = min_active_dir_epoch();
        self.reclaim_dir_retired_up_to(min_active)
    }

    /// Exact check whether any registered buffer overlaps `[start, end)`: stops
    /// reverse B-tree scan at `WIDE_THRESHOLD` and checks `self.wide` via `wide_max_end`.
    fn meets_registered_range(&self, start: u64, end: u64) -> bool {
        let mut stopped_key: Option<(u64, usize)> = None;
        for (k, e) in self.map.range(..(end, 0)).rev() {
            if k.0.saturating_add(WIDE_THRESHOLD) <= start {
                stopped_key = Some(*k);
                break;
            }
            if e.end > start {
                return true;
            }
        }
        if let Some(stop_k) = stopped_key {
            let i = self.wide.partition_point(|w| (w.start, w.resource) <= stop_k);
            if i > 0 && self.wide_max_end[i - 1] > start {
                return true;
            }
        }
        false
    }

    /// Exact check whether any in-class `bufobj` entry overlaps `[start, end)`.
    fn overlaps_in_class_bufobj(&self, start: u64, end: u64) -> bool {
        let mut stopped_key: Option<(u64, usize)> = None;
        for (k, e) in self.map.range(..(end, 0)).rev() {
            if k.0.saturating_add(WIDE_THRESHOLD) <= start {
                stopped_key = Some(*k);
                break;
            }
            if e.end > start && e.object.as_ref().is_some_and(|o| o.in_class()) {
                return true;
            }
        }
        if let Some(stop_k) = stopped_key {
            let mut i = self.wide.partition_point(|w| (w.start, w.resource) <= stop_k);
            while i > 0 && self.wide_max_end[i - 1] > start {
                i -= 1;
                let w = &self.wide[i];
                if w.end > start && w.object.as_ref().is_some_and(|o| o.in_class()) {
                    return true;
                }
            }
        }
        false
    }

    /// Collects all entry keys overlapping `[start, end)` whose resource differs
    /// from `resource` (or all overlapping keys when `uploaded` is true).
    fn collect_over_keys(&self, start: u64, end: u64, resource: usize, uploaded: bool) -> Vec<(u64, usize)> {
        let mut over = Vec::new();
        let mut stopped_key: Option<(u64, usize)> = None;
        for (k, e) in self.map.range(..(end, 0)).rev() {
            if k.0.saturating_add(WIDE_THRESHOLD) <= start {
                stopped_key = Some(*k);
                break;
            }
            if e.end > start && (k.1 != resource || uploaded) {
                over.push(*k);
            }
        }
        if let Some(stop_k) = stopped_key {
            let mut i = self.wide.partition_point(|w| (w.start, w.resource) <= stop_k);
            while i > 0 && self.wide_max_end[i - 1] > start {
                i -= 1;
                let w = &self.wide[i];
                if w.end > start && (w.resource != resource || uploaded) {
                    over.push((w.start, w.resource));
                }
            }
        }
        over
    }
}

impl<S: ShadowLike> BuffersTable<S> {
    fn wide_set_shadow(&mut self, key: (u64, usize), end: u64, shadow: Option<S>) {
        if end.saturating_sub(key.0) <= WIDE_THRESHOLD {
            return;
        }
        let pos = self.wide.partition_point(|w| (w.start, w.resource) < key);
        if pos < self.wide.len() && (self.wide[pos].start, self.wide[pos].resource) == key {
            self.wide[pos].shadow = shadow;
        }
    }

    fn set_entry_shadow(&mut self, key: (u64, usize), end: u64, shadow: Option<S>, removed: bool) {
        let dir_active = self.dir_active();
        let global_radix = self.global && dir_active;
        if dir_active {
            self.dir_ref().begin_write();
        }
        if global_radix {
            SHADOW_RADIX.begin_write();
        }
        if let Some(entry) = self.map.get_mut(&key) {
            if global_radix {
                match shadow.as_ref().and_then(ShadowLike::as_shadow) {
                    Some(s) => {
                        let fed_kept = entry.object.is_none() && s.is_fed();
                        let _ = self.radix_writer.set_shadow(
                            &SHADOW_RADIX,
                            &mut entry.radix,
                            Arc::clone(s),
                            fed_kept,
                        );
                    }
                    None => {
                        let _ = self.radix_writer.clear_shadow(&SHADOW_RADIX, &mut entry.radix);
                    }
                }
            }
            entry.shadow = shadow.clone();
        }
        self.wide_set_shadow(key, end, shadow.clone());
        if dir_active {
            let mut replaced = Vec::new();
            let dir = self.dir_ref();
            if is_dir_wide(key.0, end) {
                dir.set_shadow_wide(key, shadow, &mut replaced);
            } else {
                let (p0, p1) = dir_page_range(key.0, end);
                for p in p0..=p1 {
                    dir.set_shadow_page_bucket(p, key, shadow.clone(), &mut replaced);
                }
            }
            self.finish_dir_retire(replaced);
        }
        if self.global {
            self.mark_opened_range(key.0, end, removed);
        }
        if global_radix {
            SHADOW_RADIX.end_write();
        }
        if dir_active {
            self.dir_ref().end_write();
        }
    }

    fn insert(&mut self, key: (u64, usize), entry: Entry<S>) -> Option<Entry<S>> {
        let dir_active = self.dir_active();
        let global_radix = self.global && dir_active;
        if dir_active {
            self.dir_ref().begin_write();
        }
        if global_radix {
            SHADOW_RADIX.begin_write();
        }
        let new_end = entry.end;
        let new_unaligned = new_end.saturating_sub(key.0) & 15 != 0;
        let dir_entry = if dir_active { Some(dir_entry_from(key, &entry)) } else { None };
        let wide_snapshot = if new_end.saturating_sub(key.0) > WIDE_THRESHOLD {
            Some(WideEntry {
                start: key.0,
                resource: key.1,
                end: entry.end,
                shadow: entry.shadow.clone(),
                object: entry.object.clone(),
                taken: entry.taken,
                taken_ring: entry.taken_ring,
            })
        } else {
            None
        };
        let old = self.map.insert(key, entry);
        if global_radix {
            if let Some(ref prev) = old {
                let _ = self.radix_writer.remove(&SHADOW_RADIX, prev.radix);
            }
            if let Some(new_entry) = self.map.get_mut(&key) {
                let shadow_arc = new_entry.shadow.as_ref().and_then(ShadowLike::as_shadow).map(Arc::clone);
                let fed_kept = new_entry.object.is_none() && shadow_arc.as_ref().is_some_and(|s| s.is_fed());
                new_entry.radix = self.radix_writer.insert(
                    &SHADOW_RADIX,
                    key.0,
                    new_entry.end,
                    key.1,
                    new_entry.object.is_some(),
                    shadow_arc,
                    fed_kept,
                );
            }
        }
        if let Some(ref prev) = old
            && let Some(obj) = &prev.object
        {
            obj.invalidate_cached_shadow();
        }
        if self.global {
            let old_unaligned = old.as_ref().is_some_and(|prev| prev.end.saturating_sub(key.0) & 15 != 0);
            if new_unaligned && !old_unaligned {
                self.note_unaligned_add(key.0);
            } else if old_unaligned && !new_unaligned {
                self.note_unaligned_sub(key.0);
            }
        }
        if let Some(ref prev) = old
            && prev.end.saturating_sub(key.0) > WIDE_THRESHOLD
            && new_end.saturating_sub(key.0) <= WIDE_THRESHOLD
        {
            self.wide_remove(key);
        }
        if let Some(wide) = wide_snapshot {
            let pos = self.wide.partition_point(|w| (w.start, w.resource) < key);
            if pos < self.wide.len() && (self.wide[pos].start, self.wide[pos].resource) == key {
                self.wide[pos] = wide;
            } else {
                self.wide.insert(pos, wide);
                self.wide_max_end.insert(pos, 0);
            }
            self.recompute_wide_max_from(pos);
        }
        if let Some(dir_entry) = dir_entry {
            let mut replaced = Vec::new();
            let dir = self.dir_ref();
            let new_wide = is_dir_wide(key.0, new_end);
            if let Some(ref prev) = old {
                let prev_end = prev.end;
                let old_wide = is_dir_wide(key.0, prev_end);
                match (old_wide, new_wide) {
                    (true, true) => {
                        dir.upsert_wide(dir_entry, &mut replaced);
                    }
                    (true, false) => {
                        dir.remove_wide(key, &mut replaced);
                        let (p0, p1) = dir_page_range(key.0, new_end);
                        for p in p0..=p1 {
                            dir.upsert_page_bucket(p, dir_entry.clone(), &mut replaced);
                        }
                    }
                    (false, true) => {
                        let (op0, op1) = dir_page_range(key.0, prev_end);
                        for p in op0..=op1 {
                            dir.remove_page_bucket(p, key, &mut replaced);
                        }
                        dir.upsert_wide(dir_entry, &mut replaced);
                    }
                    (false, false) => {
                        let (op0, op1) = dir_page_range(key.0, prev_end);
                        let (np0, np1) = dir_page_range(key.0, new_end);
                        debug_assert_eq!(op0, np0);
                        if op1 > np1 {
                            for p in (np1 + 1)..=op1 {
                                dir.remove_page_bucket(p, key, &mut replaced);
                            }
                        }
                        for p in np0..=np1 {
                            dir.upsert_page_bucket(p, dir_entry.clone(), &mut replaced);
                        }
                    }
                }
            } else if new_wide {
                dir.upsert_wide(dir_entry, &mut replaced);
            } else {
                let (p0, p1) = dir_page_range(key.0, new_end);
                for p in p0..=p1 {
                    dir.upsert_page_bucket(p, dir_entry.clone(), &mut replaced);
                }
            }
            self.finish_dir_retire(replaced);
        }
        if self.global {
            let span_end = old.as_ref().map_or(new_end, |p| new_end.max(p.end));
            self.mark_opened_range(key.0, span_end, old.is_some());
        }
        if global_radix {
            SHADOW_RADIX.end_write();
        }
        if dir_active {
            self.dir_ref().end_write();
        }
        old
    }

    fn remove(&mut self, key: &(u64, usize)) -> Option<Entry<S>> {
        let old = self.map.remove(key)?;
        let dir_active = self.dir_active();
        let global_radix = self.global && dir_active;
        if dir_active {
            self.dir_ref().begin_write();
        }
        if global_radix {
            SHADOW_RADIX.begin_write();
            let _ = self.radix_writer.remove(&SHADOW_RADIX, old.radix);
        }
        if let Some(obj) = &old.object {
            obj.invalidate_cached_shadow();
        }
        if self.global && old.end.saturating_sub(key.0) & 15 != 0 {
            self.note_unaligned_sub(key.0);
        }
        if old.end.saturating_sub(key.0) > WIDE_THRESHOLD {
            self.wide_remove(*key);
        }
        if dir_active {
            let mut replaced = Vec::new();
            let dir = self.dir_ref();
            if is_dir_wide(key.0, old.end) {
                dir.remove_wide(*key, &mut replaced);
            } else {
                let (p0, p1) = dir_page_range(key.0, old.end);
                for p in p0..=p1 {
                    dir.remove_page_bucket(p, *key, &mut replaced);
                }
            }
            self.finish_dir_retire(replaced);
        }
        if self.global {
            self.mark_opened_range(key.0, old.end, true);
        }
        if global_radix {
            SHADOW_RADIX.end_write();
        }
        if dir_active {
            self.dir_ref().end_write();
        }
        Some(old)
    }
}

impl<S: 'static> std::ops::Deref for BuffersTable<S> {
    type Target = Buffers<S>;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.map
    }
}

/// Pure lock-free equivalent of [`holding_span`] over a pinned [`DirBucket`] and
/// [`WideSnapshot`], returning the exact highest-key winner holding `[address, end)`
/// and the exact `[from, until)` validity span clamped inside `address`'s 64 KiB page.
fn dir_holding_span<'a, S>(
    bucket: Option<&'a DirBucket<S>>,
    wide: Option<&'a WideSnapshot<S>>,
    address: u64,
    end: u64,
) -> Option<(&'a DirEntry<S>, u64, u64)> {
    let page_start = address & DIR_PAGE_MASK;
    let page_end = page_start + DIR_PAGE_SIZE;

    let b_entries = bucket.map_or(&[][..], |b| &b.entries);
    let w_entries = wide.map_or(&[][..], |w| &w.entries);

    let b_split = b_entries.partition_point(|e| e.start <= address);
    let w_split = w_entries.partition_point(|w| w.start <= address);

    let mut b_win: Option<usize> = None;
    for i in (0..b_split).rev() {
        if b_entries[i].end >= end {
            b_win = Some(i);
            break;
        }
    }

    let mut w_win: Option<usize> = None;
    if let Some(w_snap) = wide {
        let mut i = w_split;
        while i > 0 && w_snap.max_end[i - 1] >= end {
            i -= 1;
            if w_snap.entries[i].end >= end {
                w_win = Some(i);
                break;
            }
        }
    }

    let (winner, b_passed_start, w_passed_start) = match (b_win, w_win) {
        (None, None) => return None,
        (Some(bi), None) => {
            let e = &b_entries[bi];
            let wk = (e.start, e.resource);
            let wp = w_entries[..w_split].partition_point(|w| (w.start, w.resource) <= wk);
            (e, bi + 1, wp)
        }
        (None, Some(wi)) => {
            let w = &w_entries[wi];
            let wk = (w.start, w.resource);
            let bp = b_entries[..b_split].partition_point(|e| (e.start, e.resource) <= wk);
            (w, bp, wi + 1)
        }
        (Some(bi), Some(wi)) => {
            let be = &b_entries[bi];
            let we = &w_entries[wi];
            let bk = (be.start, be.resource);
            let wk = (we.start, we.resource);
            if bk > wk {
                let wp = w_entries[..w_split].partition_point(|w| (w.start, w.resource) <= bk);
                (be, bi + 1, wp)
            } else {
                let bp = b_entries[..b_split].partition_point(|e| (e.start, e.resource) <= wk);
                (we, bp, wi + 1)
            }
        }
    };

    let b_prev_start = if b_split > 0 { b_entries[b_split - 1].start } else { 0 };
    let w_prev_start = if w_split > 0 { w_entries[w_split - 1].start } else { 0 };
    let mut from = page_start.max(b_prev_start).max(w_prev_start);

    for e in &b_entries[b_passed_start..b_split] {
        from = from.max(e.end);
    }
    for w in &w_entries[w_passed_start..w_split] {
        from = from.max(w.end);
    }

    let b_next = b_entries.get(b_split).map_or(u64::MAX, |e| e.start);
    let w_next = w_entries.get(w_split).map_or(u64::MAX, |w| w.start);
    let until = b_next.min(w_next).min(page_end);

    Some((winner, from, until))
}

/// Lock-free fast lookup over [`ShadowDir`] on a `KEPT_ANSWERS` miss.
/// Returns `None` on unindexed addresses (`> 256 TiB`), missing shadow, stale
/// out-of-class uploaded shadow, >128 concurrent reader threads, or concurrent
/// writer race (caller falls through to [`lookup_impl`]).
#[inline]
fn lookup_fast<const NEED_BOUNDED: bool>(dir: &ShadowDir, address: u64, end: u64) -> Option<Bounded> {
    if end > DIR_MAX_ADDR {
        return None;
    }
    if let Some(radix::FastLookup::Miss { empty_granule: true }) = radix_lookup(address, end) {
        return None;
    }
    let seq = dir.seq.load(Ordering::Acquire);
    if seq & 1 != 0 {
        return None;
    }
    let o = CACHE_EPOCHS.opened.load(Ordering::Acquire);
    let rem = CACHE_EPOCHS.opened_removed.load(Ordering::Acquire);
    let fo = CACHE_EPOCHS.fed_opened.load(Ordering::Acquire);
    let pin = dir_pin()?;
    let bucket = dir.get_page(&pin, address >> DIR_PAGE_SHIFT);
    let wide = dir.get_wide(&pin);
    let (winner, from, until) = dir_holding_span(bucket, wide, address, end)?;
    let shadow_ref = winner.shadow.as_ref()?;
    let entry_end = winner.end;
    let obj_opt = match &winner.object {
        Some(object) if object.in_class() => Some(Arc::clone(object)),
        Some(_) if shadow_ref.uploaded.is_some() => return None,
        _ => None,
    };
    let is_fed = winner.object.is_none() && shadow_ref.is_fed();
    let shadow = Arc::clone(shadow_ref);
    std::sync::atomic::fence(Ordering::Acquire);
    let raced = dir.seq.load(Ordering::Relaxed) != seq;
    drop(pin);
    if raced {
        return None;
    }
    if shadow.has_direct() && !shadow.direct_ready.load(Ordering::Acquire) {
        shadow.wait_direct_ready();
        return Some(Bounded {
            from: address,
            until: address.saturating_add(1),
            end,
            opened: CACHE_EPOCHS.opened.load(Ordering::Acquire),
            object: None,
            copy: shadow,
        });
    }
    let valid_span = CACHE_EPOCHS.opened.load(Ordering::Acquire) == o && CACHE_EPOCHS.opened_removed.load(Ordering::Acquire) == rem;
    if let Some(object) = obj_opt {
        if valid_span {
            let bounded_obj = if NEED_BOUNDED { Some(Arc::clone(&object)) } else { None };
            keep(
                o,
                rem,
                fo,
                false,
                Kept {
                    from,
                    until,
                    end: entry_end,
                    object: Some(object),
                    copy: std::rc::Rc::new(Arc::clone(&shadow)),
                },
            );
            return Some(Bounded {
                from,
                until,
                end: entry_end,
                opened: o,
                object: bounded_obj,
                copy: shadow,
            });
        }
        return Some(Bounded {
            from: address,
            until: address.saturating_add(1),
            end,
            opened: CACHE_EPOCHS.opened.load(Ordering::Acquire),
            object: None,
            copy: shadow,
        });
    }
    #[cfg(feature = "diagnostics")]
    if is_fed {
        KEPT_ASKS[1].fetch_add(1, Ordering::Relaxed);
    }
    if valid_span {
        keep(
            o,
            rem,
            fo,
            is_fed,
            Kept {
                from,
                until,
                end: entry_end,
                object: None,
                copy: std::rc::Rc::new(Arc::clone(&shadow)),
            },
        );
    }
    note_small(&shadow);
    if valid_span {
        Some(Bounded {
            from,
            until: if is_fed { until.min(entry_end) } else { until },
            end: entry_end,
            opened: o,
            object: None,
            copy: shadow,
        })
    } else {
        Some(Bounded {
            from: address,
            until: address.saturating_add(1),
            end,
            opened: CACHE_EPOCHS.opened.load(Ordering::Acquire),
            object: None,
            copy: shadow,
        })
    }
}

enum DirOverlap {
    Done(Option<bool>),
    Retry,
}

/// Pure lock-free overlap scan over a pinned [`ShadowDir`], matching
/// [`collect_overlapping_table`]'s exact dedup, out-of-class, cap, and `enclosed` semantics.
fn collect_overlapping_dir_pinned<S: Clone>(
    dir: &ShadowDir<S>,
    pin: &DirPin,
    address: u64,
    end: u64,
    max: usize,
    same_res: impl Fn(&S, &S) -> bool,
    out: &mut Vec<S>,
) -> Option<bool> {
    let first_page = address >> DIR_PAGE_SHIFT;
    let last_page = (end - 1) >> DIR_PAGE_SHIFT;
    let mut enclosed = false;
    let mut push = |s: &S| -> bool {
        if out.iter().any(|existing| same_res(existing, s)) {
            return true;
        }
        if out.len() >= max {
            return false;
        }
        out.push(s.clone());
        true
    };
    if let Some(wide) = dir.get_wide(pin) {
        let mut i = wide.entries.partition_point(|w| w.start < end);
        while i > 0 && wide.max_end[i - 1] > address {
            i -= 1;
            let w = &wide.entries[i];
            if w.end <= address {
                continue;
            }
            if w.object.as_ref().is_some_and(|o| !o.in_class()) {
                out.clear();
                return None;
            }
            if let Some(s) = &w.shadow
                && !push(s)
            {
                out.clear();
                return None;
            }
            if w.start <= address && w.end >= end {
                enclosed = true;
            }
        }
    }
    for page in first_page..=last_page {
        let Some(bucket) = dir.get_page(pin, page) else {
            continue;
        };
        let page_start = page << DIR_PAGE_SHIFT;
        for e in bucket.entries.iter() {
            if e.start >= end {
                break;
            }
            if e.end <= address {
                continue;
            }
            if page > first_page && e.start < page_start {
                continue;
            }
            if e.object.as_ref().is_some_and(|o| !o.in_class()) {
                out.clear();
                return None;
            }
            if let Some(s) = &e.shadow
                && !push(s)
            {
                out.clear();
                return None;
            }
            if e.start <= address && e.end >= end {
                enclosed = true;
            }
        }
    }
    Some(enclosed)
}

fn collect_overlapping_fast(
    dir: &ShadowDir,
    address: u64,
    end: u64,
    max: usize,
    same_res: impl Fn(&Arc<Shadow>, &Arc<Shadow>) -> bool,
    out: &mut Vec<Arc<Shadow>>,
) -> DirOverlap {
    if end > DIR_MAX_ADDR {
        return DirOverlap::Retry;
    }
    let first_page = address >> DIR_PAGE_SHIFT;
    let last_page = (end - 1) >> DIR_PAGE_SHIFT;
    if last_page - first_page > 64 {
        return DirOverlap::Retry;
    }
    let seq = dir.seq.load(Ordering::Acquire);
    if seq & 1 != 0 {
        return DirOverlap::Retry;
    }
    let o_before = CACHE_EPOCHS.opened.load(Ordering::Acquire);
    let Some(pin) = dir_pin() else {
        return DirOverlap::Retry;
    };
    let res = collect_overlapping_dir_pinned(dir, &pin, address, end, max, same_res, out);
    std::sync::atomic::fence(Ordering::Acquire);
    let raced = dir.seq.load(Ordering::Relaxed) != seq
        || (first_page < last_page && CACHE_EPOCHS.opened.load(Ordering::Acquire) != o_before);
    drop(pin);
    if raced {
        out.clear();
        return DirOverlap::Retry;
    }
    DirOverlap::Done(res)
}

enum DirTakenProbe {
    Shadow(Arc<Shadow>),
    NoShadow,
    Absent,
    Retry,
}

fn dir_probe_taken_at(dir: &ShadowDir, start: u64, want: impl Fn(&Shadow) -> bool) -> DirTakenProbe {
    if start >= DIR_MAX_ADDR {
        return DirTakenProbe::Retry;
    }
    let seq = dir.seq.load(Ordering::Acquire);
    if seq & 1 != 0 {
        return DirTakenProbe::Retry;
    }
    let Some(pin) = dir_pin() else {
        return DirTakenProbe::Retry;
    };
    let b_hit = dir.get_page(&pin, start >> DIR_PAGE_SHIFT).and_then(|bucket| {
        let pos = bucket.entries.partition_point(|e| e.start < start);
        bucket.entries[pos..]
            .iter()
            .take_while(|e| e.start == start)
            .find(|e| e.taken)
    });
    let w_hit = dir.get_wide(&pin).and_then(|wide| {
        let pos = wide.entries.partition_point(|w| w.start < start);
        wide.entries[pos..]
            .iter()
            .take_while(|w| w.start == start)
            .find(|w| w.taken)
    });
    let hit = match (b_hit, w_hit) {
        (Some(b), Some(w)) => {
            if b.resource <= w.resource {
                Some(b)
            } else {
                Some(w)
            }
        }
        (Some(b), None) => Some(b),
        (None, Some(w)) => Some(w),
        (None, None) => None,
    };
    let probe = match hit {
        None => DirTakenProbe::Absent,
        Some(e) => match &e.shadow {
            Some(s) if want(s) => DirTakenProbe::Shadow(Arc::clone(s)),
            _ => DirTakenProbe::NoShadow,
        },
    };
    std::sync::atomic::fence(Ordering::Acquire);
    let raced = dir.seq.load(Ordering::Relaxed) != seq;
    drop(pin);
    if raced {
        return DirTakenProbe::Retry;
    }
    probe
}

/// Title buffers by (start address, resource), with their copy once made.
/// Read by every lookup ([`find`]) of every recording thread; written where
/// an entry is registered, removed or reclassed, or its copy is made or let
/// go.
static BUFFERS: RwLock<BuffersTable> = RwLock::new(BuffersTable::new());

type Buffers<S = Arc<Shadow>> = BTreeMap<(u64, usize), Entry<S>>;

fn buffers() -> std::sync::RwLockReadGuard<'static, BuffersTable> {
    BUFFERS.read().unwrap_or_else(|e| e.into_inner())
}

/// Opens `BUFFERS` for writing WITHOUT preemptively bumping [`OPENED`]; callers
/// mutate through [`BuffersTable::insert`]/[`BuffersTable::remove`] or call
/// [`BuffersTable::mark_opened`] only when an entry or shadow actually changes.
fn buffers_write() -> std::sync::RwLockWriteGuard<'static, BuffersTable> {
    BUFFERS.write().unwrap_or_else(|e| e.into_inner())
}

// `opened` lives inside `CACHE_EPOCHS` (packed onto one 64-byte line with
// `opened_removed`, `loose_gen`, and `fed_opened`).

/// An answer of [`lookup`] a thread keeps: while the table is as it was
/// (`opened`), every ask `[address, end)` with `from <= address < until` and
/// `end <= self.end` finds the same buffer, whose copy is `copy`, the fed
/// heap's.
///
/// The answer holds the copy (`copy`, counted on this thread alone): an ask
/// it answers takes a count of the thread's and writes nothing another
/// thread reads ([`Found`]). A copy the table has let go stays with the
/// thread until its next ask no answer meets ([`found`]): at most [`KEPT`]
/// copies, with a thread that asks no more.
///
/// Why the span answers alike ([`holding_span`]): the buffer that holds an
/// ask is the first, going down from the ask's address among the buffers
/// that start at or below it, that ends at or past the ask's end. From
/// `from` to `until` the buffers that start at or below the address are the
/// same ones in the same order, and those passed over before the holder end
/// at or below `from`, so they hold no ask that begins there.
struct Kept {
    from: u64,
    until: u64,
    end: u64,
    object: Option<Arc<crate::bufobj::Object>>,
    copy: std::rc::Rc<Arc<Shadow>>,
}

/// Per-thread answer cache for [`found`] and [`find_bounded`].
/// `fed` is guarded by its own `FED_OPENED` generation so non-fed buffer traffic
/// never evicts it; `other` stores compact `(from, until, end)` spans in a
/// contiguous SoA array with MRU promotion on hits and selective `OPENED_RING`
/// validation across pure-insert `OPENED` bumps, accessed via `UnsafeCell`
/// (zero `RefCell` borrow-flag overhead).
struct KeptCache {
    fed_opened: u64,
    fed: Option<Kept>,
    opened: u64,
    opened_removed: u64,
    len: usize,
    next: usize,
    spans: [(u64, u64, u64); KEPT],
    verified_opened: [u64; KEPT],
    other: [Option<Kept>; KEPT],
}

impl KeptCache {
    const fn new() -> Self {
        Self {
            fed_opened: u64::MAX,
            fed: None,
            opened: u64::MAX,
            opened_removed: u64::MAX,
            len: 0,
            next: 0,
            spans: [(0, 0, 0); KEPT],
            verified_opened: [0; KEPT],
            other: [const { None }; KEPT],
        }
    }

    #[inline]
    fn reset_other(&mut self, opened: u64, opened_removed: u64) {
        for slot in &mut self.other[..self.len] {
            *slot = None;
        }
        self.len = 0;
        self.next = 0;
        self.opened = opened;
        self.opened_removed = opened_removed;
    }

    /// Synchronizes `other` against `opened` without wiping entries when only
    /// `<= OPENED_DELTA_CAP` pure inserts/shadow-fills occurred (`OPENED_REMOVED`
    /// unchanged); individual matching slots are then validated against
    /// `OPENED_RING` via `verified_opened[i]`.
    #[inline]
    fn sync_other(&mut self, opened: u64) -> bool {
        if self.opened == opened {
            return true;
        }
        let removed = CACHE_EPOCHS.opened_removed.load(Ordering::Acquire);
        if removed != self.opened_removed || opened.wrapping_sub(self.opened) > OPENED_DELTA_CAP as u64 {
            self.reset_other(opened, removed);
            return false;
        }
        self.opened = opened;
        true
    }

    #[inline]
    fn swap_to_front(&mut self, i: usize) {
        if i > 0 {
            self.spans.swap(0, i);
            self.verified_opened.swap(0, i);
            self.other.swap(0, i);
        }
    }

    #[inline]
    fn remove_at(&mut self, i: usize) {
        let last = self.len - 1;
        if i != last {
            self.spans[i] = self.spans[last];
            self.verified_opened[i] = self.verified_opened[last];
            self.other[i] = self.other[last].take();
        } else {
            self.other[i] = None;
        }
        self.len = last;
    }
}

/// A copy [`found`] gives. One a thread's kept answer gives ([`Kept`]) is
/// counted on that thread alone: taking it and letting it go write nothing
/// the other recording threads read, where a count on the copy itself is
/// one line of memory all of them write at every view made and every
/// address looked up. [`Found::shared`] takes the copy's own count, for
/// what outlives the ask or leaves the thread.
pub(crate) enum Found {
    Kept(std::rc::Rc<Arc<Shadow>>),
    Shared(Arc<Shadow>),
    Static(&'static Arc<Shadow>),
}

impl std::ops::Deref for Found {
    type Target = Arc<Shadow>;

    fn deref(&self) -> &Arc<Shadow> {
        match self {
            Found::Kept(copy) => copy,
            Found::Shared(copy) => copy,
            Found::Static(copy) => copy,
        }
    }
}

impl Found {
    /// The copy, counted on itself.
    pub(crate) fn shared(self) -> Arc<Shadow> {
        match self {
            Found::Kept(copy) => Arc::clone(&copy),
            Found::Shared(copy) => copy,
            Found::Static(copy) => Arc::clone(copy),
        }
    }
}

/// Answers a thread keeps at a time.
const KEPT: usize = 32;

/// Sentinel address written into destructor-free `const`-TLS pointer caches once
/// the owning TLS slot begins dropping on thread exit.
const TLS_CACHE_DESTROYED_ADDR: usize = 1;

struct KeptCacheSlot(std::cell::UnsafeCell<KeptCache>);

impl Drop for KeptCacheSlot {
    fn drop(&mut self) {
        KEPT_ANSWERS_PTR.set(std::ptr::without_provenance_mut(TLS_CACHE_DESTROYED_ADDR));
    }
}

thread_local! {
    /// Destructor-free `const`-TLS pointer to this thread's [`KeptCache`]
    /// (null = uninit, addr 1 = destroyed), eliminating Windows `const`+`Drop`
    /// `LocalKey::with` / `constant$0` checks on hot lookups.
    static KEPT_ANSWERS_PTR: std::cell::Cell<*mut KeptCache> = const { std::cell::Cell::new(std::ptr::null_mut()) };
    /// The thread's kept answers (dedicated fed-heap slot + SoA MRU non-fed slots).
    static KEPT_ANSWERS: KeptCacheSlot = const { KeptCacheSlot(std::cell::UnsafeCell::new(KeptCache::new())) };
}

#[cold]
#[inline(never)]
fn kept_answers_ptr_slow(cached: *mut KeptCache) -> Option<*mut KeptCache> {
    if cached.addr() == TLS_CACHE_DESTROYED_ADDR {
        return None;
    }
    let ptr = KEPT_ANSWERS.try_with(|slot| slot.0.get()).ok()?;
    KEPT_ANSWERS_PTR.set(ptr);
    Some(ptr)
}

#[inline(always)]
fn kept_answers_ptr() -> Option<*mut KeptCache> {
    let cached = KEPT_ANSWERS_PTR.get();
    if cached.addr() > TLS_CACHE_DESTROYED_ADDR {
        Some(cached)
    } else {
        kept_answers_ptr_slow(cached)
    }
}

/// Asks for the fed heap answered by a kept answer, and by the table
/// (diagnostics builds).
#[cfg(feature = "diagnostics")]
static KEPT_ASKS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// [`OPENED`] at the last report.
#[cfg(feature = "diagnostics")]
static OPENED_SEEN: AtomicU64 = AtomicU64::new(0);

/// The diagnostics report's line of [`KEPT_ASKS`] and [`LOST`].
#[cfg(feature = "diagnostics")]
pub(crate) fn kept_report(frames: f64) {
    let n = |k: usize| KEPT_ASKS[k].swap(0, Ordering::Relaxed) as f64 / frames;
    let opened = CACHE_EPOCHS.opened.load(Ordering::Relaxed);
    tracing::debug!(
        "the fed heap's copy found by address per frame: {:.0} by an answer the thread kept, {:.0} by the table \
         of title buffers; the table opened for a change {:.1} times a frame; copies made and let go, another \
         thread's stored first or the buffer changed, {:.2} a frame",
        n(0),
        n(1),
        opened.abs_diff(OPENED_SEEN.swap(opened, Ordering::Relaxed)) as f64 / frames,
        LOST.swap(0, Ordering::Relaxed) as f64 / frames
    );
    let d = |k: usize| DIRECT_STATS[k].swap(0, Ordering::Relaxed) as f64 / frames;
    let dmb = |k: usize| DIRECT_STATS[k].swap(0, Ordering::Relaxed) as f64 / 1e6 / frames;
    tracing::debug!(
        "  direct GPU_UPLOAD writes per frame: bufobj {:.1} ({:.2} MB), taken ring {:.1} ({:.2} MB); \
         copy-queue fallbacks by first blocker: queued_copies {:.1}, copy_dma_busy {:.1}, last_copy_sub {:.1}, \
         held_lists {:.1}, heap_or_ahead {:.1}, last_sub {:.1}",
        d(0),
        dmb(1),
        d(2),
        dmb(3),
        d(4),
        d(5),
        d(6),
        d(7),
        d(8),
        d(9),
    );
}

/// Monotonic generation bumped whenever the shadow buffer table opens for mutation.
#[inline]
pub(crate) fn opened() -> u64 {
    CACHE_EPOCHS.opened.load(Ordering::Acquire)
}

/// Shadow lookup result paired with its non-overlapping validity span `[from, until)`
/// and backing buffer `end`, allowing `draw::Memo` to hit across sequential offsets
/// inside the same buffer (e.g., 256+ indirect draws per frame) without re-querying
/// `shadow::find` or cloning `Arc<Shadow>`.
pub(crate) struct Bounded {
    pub(crate) from: u64,
    pub(crate) until: u64,
    pub(crate) end: u64,
    pub(crate) opened: u64,
    pub(crate) object: Option<Arc<crate::bufobj::Object>>,
    pub(crate) copy: Arc<Shadow>,
}

/// Lightweight TLS lookup for [`existing_copies_with`] / [`existing_single_copy`]
/// returning a thread-local `Rc<Arc<Shadow>>` (non-atomic refcount, zero
/// cross-core bounce) after releasing the TLS borrow.
#[inline]
fn kept_single_copy_rc(address: u64, end: u64) -> Option<std::rc::Rc<Arc<Shadow>>> {
    // SAFETY: leaf TLS access; pointer is live on this thread and never re-entered.
    let cache = unsafe { &mut *kept_answers_ptr()? };
    let fed_o = CACHE_EPOCHS.fed_opened.load(Ordering::Acquire);
    if cache.fed_opened == fed_o {
        if let Some(k) = &cache.fed
            && k.from <= address
            && end <= k.until
            && end <= k.end
        {
            return Some(std::rc::Rc::clone(&k.copy));
        }
    } else {
        cache.fed = None;
        cache.fed_opened = fed_o;
    }
    let opened = CACHE_EPOCHS.opened.load(Ordering::Acquire);
    if !cache.sync_other(opened) {
        return None;
    }
    let mut i = 0;
    while i < cache.len {
        let (from, until, kend) = cache.spans[i];
        if from <= address && end <= until && end <= kend {
            if cache.verified_opened[i] != opened {
                if opened_deltas_disjoint(cache.verified_opened[i], opened, from, until.max(kend)) {
                    cache.verified_opened[i] = opened;
                } else {
                    cache.remove_at(i);
                    continue;
                }
            }
            let k = cache.other[i].as_ref().unwrap();
            if k.object.as_ref().is_none_or(|o| o.in_class()) {
                if k.object.is_none() {
                    note_small(&k.copy);
                }
                cache.swap_to_front(i);
                return Some(std::rc::Rc::clone(&cache.other[0].as_ref().unwrap().copy));
            }
            cache.remove_at(i);
            return None;
        }
        i += 1;
    }
    None
}

/// Lightweight TLS lookup for [`existing_single_copy`] that checks the
/// exact `[from, until)` non-overlapping span without cloning `k.object`.
#[inline]
fn kept_single_copy(address: u64, end: u64) -> Option<Arc<Shadow>> {
    kept_single_copy_rc(address, end).map(|rc| Arc::clone(&rc))
}

#[inline]
fn kept_bounded(address: u64, end: u64) -> Option<Bounded> {
    // SAFETY: leaf TLS access, no re-entrant calls.
    let cache = unsafe { &mut *kept_answers_ptr()? };
    let fed_o = CACHE_EPOCHS.fed_opened.load(Ordering::Acquire);
    if cache.fed_opened == fed_o {
        if let Some(k) = &cache.fed
            && k.from <= address
            && address < k.until
            && end <= k.end
        {
            return Some(Bounded {
                from: k.from,
                until: k.until,
                end: k.end,
                opened: CACHE_EPOCHS.opened.load(Ordering::Acquire),
                object: k.object.clone(),
                copy: Arc::clone(&k.copy),
            });
        }
    } else {
        cache.fed = None;
        cache.fed_opened = fed_o;
    }
    let opened = CACHE_EPOCHS.opened.load(Ordering::Acquire);
    if !cache.sync_other(opened) {
        return None;
    }
    let mut i = 0;
    while i < cache.len {
        let (from, until, kend) = cache.spans[i];
        if from <= address && address < until && end <= kend {
            if cache.verified_opened[i] != opened {
                if opened_deltas_disjoint(cache.verified_opened[i], opened, from, until.max(kend)) {
                    cache.verified_opened[i] = opened;
                } else {
                    cache.remove_at(i);
                    continue;
                }
            }
            let k = cache.other[i].as_ref().unwrap();
            if k.object.as_ref().is_none_or(|o| o.in_class()) {
                if k.object.is_none() {
                    note_small(&k.copy);
                }
                cache.swap_to_front(i);
                let mru = cache.other[0].as_ref().unwrap();
                return Some(Bounded {
                    from: mru.from,
                    until: mru.until,
                    end: mru.end,
                    opened,
                    object: mru.object.clone(),
                    copy: Arc::clone(&mru.copy),
                });
            }
            cache.remove_at(i);
            return None;
        }
        i += 1;
    }
    None
}

/// `f` of the copy a kept answer of the calling thread gives for `[address,
/// end)`, if one does.
#[inline]
fn kept<R>(address: u64, end: u64, f: impl FnOnce(&std::rc::Rc<Arc<Shadow>>) -> R) -> Option<R> {
    let hit = kept_rc(address, end);
    hit.as_ref().map(f)
}

#[inline]
fn kept_rc(address: u64, end: u64) -> Option<std::rc::Rc<Arc<Shadow>>> {
    // SAFETY: leaf TLS access; caller invokes its closure only after this returns.
    let cache = unsafe { &mut *kept_answers_ptr()? };
    let fed_o = CACHE_EPOCHS.fed_opened.load(Ordering::Acquire);
    if cache.fed_opened == fed_o {
        if let Some(k) = &cache.fed
            && k.from <= address
            && address < k.until
            && end <= k.end
        {
            return Some(std::rc::Rc::clone(&k.copy));
        }
    } else {
        cache.fed = None;
        cache.fed_opened = fed_o;
    }
    let opened = CACHE_EPOCHS.opened.load(Ordering::Acquire);
    if !cache.sync_other(opened) {
        return None;
    }
    let mut i = 0;
    while i < cache.len {
        let (from, until, kend) = cache.spans[i];
        if from <= address && address < until && end <= kend {
            if cache.verified_opened[i] != opened {
                if opened_deltas_disjoint(cache.verified_opened[i], opened, from, until.max(kend)) {
                    cache.verified_opened[i] = opened;
                } else {
                    cache.remove_at(i);
                    continue;
                }
            }
            let k = cache.other[i].as_ref().unwrap();
            if k.object.as_ref().is_none_or(|o| o.in_class()) {
                if k.object.is_none() {
                    note_small(&k.copy);
                }
                cache.swap_to_front(i);
                return Some(std::rc::Rc::clone(&cache.other[0].as_ref().unwrap().copy));
            }
            cache.remove_at(i);
            return None;
        }
        i += 1;
    }
    None
}

/// The calling thread keeps `answer`, and lets go the answers the table's
/// change has ended, with their copies; the fed heap has its own slot guarded
/// by `CACHE_EPOCHS.fed_opened`, and non-fed misses preserve slot 0 (MRU).
fn keep(opened: u64, opened_removed: u64, fed_opened: u64, fed: bool, mut answer: Kept) {
    let Some(ptr) = kept_answers_ptr() else {
        return;
    };
    // SAFETY: leaf TLS access, no re-entrant calls.
    let cache = unsafe { &mut *ptr };
    if fed {
        // Clamp `until` inside the fed buffer's own `end` so mutations
        // outside the fed heap cannot narrow `[from, until)`.
        answer.until = answer.until.min(answer.end);
        cache.fed_opened = fed_opened;
        cache.fed = Some(answer);
        return;
    }
    if cache.opened_removed != opened_removed || opened.wrapping_sub(cache.opened) > OPENED_DELTA_CAP as u64 {
        cache.reset_other(opened, opened_removed);
    } else if cache.opened != opened {
        cache.opened = opened;
    }
    let span = (answer.from, answer.until, answer.end);
    for i in 0..cache.len {
        if cache.spans[i] == span {
            cache.verified_opened[i] = opened;
            cache.other[i] = Some(answer);
            return;
        }
    }
    if cache.len < KEPT {
        let idx = cache.len;
        cache.spans[idx] = span;
        cache.verified_opened[idx] = opened;
        cache.other[idx] = Some(answer);
        cache.len = idx + 1;
    } else {
        let slot = 1 + (cache.next % (KEPT - 1));
        cache.spans[slot] = span;
        cache.verified_opened[slot] = opened;
        cache.other[slot] = Some(answer);
        cache.next = cache.next.wrapping_add(1);
    }
}

/// How the layer registers a title buffer (`crate::wcheap::registering`).
pub(crate) enum Registered {
    /// Mirrored, as any title memory.
    Mirrored,
    /// A buffer of the write-combined heap the GPU owns (`crate::wcheap`):
    /// with whether it has bytes the CPU wrote (initial data) and whether it
    /// belongs to one of the CPU-written taken rings.
    Taken { initial_data: bool, ring: bool },
    /// A buffer object of `crate::bufobj`.
    Uploaded(Arc<crate::bufobj::Object>),
}

/// A title buffer exists at `start` (`len` bytes). Inside the title's
/// creation of a buffer the write-combined heap gives to the GPU
/// (`crate::wcheap::registering`), it is taken here, before anything can
/// ask for its copy: a copy of another title buffer still registered over
/// its bytes (the buffer that had the address before, kept past its
/// release) is let go first, and windows outside buffers already over it
/// are counted (`crate::regions::Refused::WindowBefore`). Inside the
/// creation of a buffer object of `crate::bufobj` this registration is the
/// object's, and other title buffers still registered over its bytes are
/// let go the same way.
/// Serializes rare orphaned-`Owner::Taken` reclamation (write lock, acquired only
/// when a candidate is absent from `BUFFERS`) against in-flight [`register`] calls
/// (read lock) so a freshly-taken range cannot be untaken between `regions::take`
/// and its `BUFFERS` insert.
static TAKEN_REG_LOCK: RwLock<()> = RwLock::new(());

pub(crate) fn register(resource: usize, start: u64, len: u64) {
    let _reg = TAKEN_REG_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let class = crate::wcheap::registering(start as usize, len as usize);
    insert(resource, start, len, class);
}

/// The buffer object `object` (`crate::bufobj`), which no resource of the
/// API registered inside its creation, at the creation's return: with
/// count x stride, under no resource (key 0).
pub(crate) fn register_object(object: Arc<crate::bufobj::Object>) {
    let (start, len) = (object.start as u64, object.len as u64);
    insert(0, start, len, Registered::Uploaded(object));
}

/// Whether a registered title buffer shares a byte with `[start, start +
/// len)`.
pub(crate) fn meets_registered(start: usize, len: usize) -> bool {
    let (start, end) = (start as u64, (start + len.max(1)) as u64);
    buffers().meets_registered_range(start, end)
}

fn insert(resource: usize, start: u64, len: u64, class: Registered) {
    let end = start + len;
    let take = match class {
        Registered::Taken { initial_data, .. } => Some(initial_data),
        _ => None,
    };
    let uploaded = matches!(class, Registered::Uploaded(_));
    let mut stale: Vec<Arc<Shadow>> = Vec::new();
    // The end of an entry this one replaces under the same key, if longer:
    // its range is told changed too.
    let mut told = end;
    let drained = {
        let mut map = buffers_write();
        // Another buffer registered over a buffer object in its class: its
        // entry is not the object's (counted, must be 0).
        if !uploaded && crate::bufobj::any() && map.overlaps_in_class_bufobj(start, end) {
            crate::bufobj::registered_over(start as usize, len as usize);
        }
        if take.is_some() || uploaded {
            let over = map.collect_over_keys(start, end, resource, uploaded);
            for key in over {
                let gone = map.remove(&key);
                if let Some(entry) = &gone {
                    crate::descriptor::stage::changed(key.0, entry.end);
                }
                let gone = gone.and_then(|e| e.shadow);
                if let Some(rb) = gone.as_ref().and_then(|s| s.readback()) {
                    rb.invalidate_copy();
                }
                if take.is_some() {
                    crate::wcheap::stale_entry(gone.is_some());
                }
                stale.extend(gone);
            }
        }
        let (taken, taken_ring, upload, object) = match class {
            Registered::Mirrored => (false, false, false, None),
            Registered::Taken { initial_data, ring } => (true, ring, initial_data, None),
            Registered::Uploaded(object) => (false, false, false, Some(object)),
        };
        if let Some(old) = map.insert(
            (start, resource),
            Entry {
                end,
                shadow: None,
                taken,
                taken_ring,
                upload,
                object,
                radix: radix::RadixHandle::Unindexed,
            },
        ) {
            told = told.max(old.end);
            if let Some(rb) = old.shadow.as_ref().and_then(|s| s.readback()) {
                rb.invalidate_copy();
            }
            stale.extend(old.shadow);
        }
        // The buffer answers for its range from now on (and the one it
        // replaced no more for its own). Told under the lock, as every
        // other change is: no find sees the new map with the old count.
        // Only a take changes `clamp_outside_taken` for adjacent views (`#6873`).
        if taken {
            crate::descriptor::stage::taken_changed(start, told);
        } else {
            crate::descriptor::stage::changed(start, told);
        }
        map.reclaim_dir_retired(false)
    };
    reap_dir_retired(drained);
    for shadow in stale {
        retire_copy(shadow);
    }
    if take.is_some() {
        let lookback = loose_range_lookback();
        let windows = {
            let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
            loose.range((start.saturating_sub(lookback), 0)..(end, 0)).filter(|(k, _)| k.0 + k.1 > start).count()
        };
        for _ in 0..windows {
            crate::regions::refused(crate::regions::Refused::WindowBefore, start as usize, len as usize);
        }
    }
}

/// The buffer object `object` (`crate::bufobj`) is released, or another
/// creation took its memory: its entries go, however they were registered,
/// with their copies, which the lists and uploads that hold them keep
/// alive.
pub(crate) fn let_go_object(object: &Arc<crate::bufobj::Object>) {
    object.invalidate_cached_shadow();
    let start = object.start as u64;
    let (gone, drained): (Vec<Arc<Shadow>>, Vec<RetiredDirObj>) = {
        let mut map = buffers_write();
        let keys: Vec<(u64, usize)> = map
            .range((start, 0)..=(start, usize::MAX))
            .filter(|(_, e)| e.object.as_ref().is_some_and(|o| Arc::ptr_eq(o, object)))
            .map(|(k, _)| *k)
            .collect();
        let gone = keys
            .into_iter()
            .filter_map(|k| map.remove(&k))
            .filter_map(|e| {
                crate::descriptor::stage::changed(start, e.end);
                e.shadow
            })
            .collect();
        let drained = map.reclaim_dir_retired(false);
        (gone, drained)
    };
    reap_dir_retired(drained);
    for shadow in gone {
        retire_copy(shadow);
    }
}

/// A write lock on the buffer object `object` (`crate::bufobj`) closed:
/// the whole object goes up from title memory to its copy, ordered before
/// the next submission ([`owned_sends`]); before its first use nothing
/// does (that use reads title memory).
pub(crate) fn object_written(object: &Arc<crate::bufobj::Object>) -> crate::bufobj::Closed {
    if object.in_class() {
        match object.cached_shadow_fast() {
            crate::bufobj::CachedShadow::BeforeUse => return crate::bufobj::Closed::BeforeUse,
            crate::bufobj::CachedShadow::Hit(shadow) => {
                owned_upload(&shadow, Upload::Written);
                return crate::bufobj::Closed::Sent;
            }
            crate::bufobj::CachedShadow::Lookup => {}
        }
    }
    let start = object.start as u64;
    let shadow = {
        let map = buffers();
        map.range((start, 0)..=(start, usize::MAX))
            .find(|(_, e)| e.object.as_ref().is_some_and(|o| Arc::ptr_eq(o, object)))
            .and_then(|(_, e)| e.shadow.clone())
            .filter(|s| s.uploaded.is_some())
    };
    match shadow {
        Some(shadow) => {
            owned_upload(&shadow, Upload::Written);
            crate::bufobj::Closed::Sent
        }
        None => crate::bufobj::Closed::BeforeUse,
    }
}

/// Submission-time upload of a buffer object used under an open write lock
/// (`Host::submit` `open_uses`): marks `note_unfenced_submitted(this_submission)`
/// immediately. Prefer [`object_written_at_submit_deferred`] when the caller
/// finalizes the exact queue fence right after `send_groups`.
#[allow(dead_code)]
pub(crate) fn object_written_at_submit(
    object: &Arc<crate::bufobj::Object>,
    this_submission: u64,
) -> crate::bufobj::Closed {
    let (closed, shadow) = object_written_at_submit_deferred(object, this_submission);
    if let Some(shadow) = shadow {
        shadow.note_unfenced_submitted(this_submission);
    }
    closed
}

/// Submission-time upload of a buffer object used under an open write lock
/// (`Host::submit` `open_uses`): queues the copy and stamps prepare-only
/// [`Shadow::note_submitted`] (blocking concurrent direct CPU writes without
/// poisoning `small_and_heap_send(this_submission)` into `InflightRead::Ahead`),
/// returning the `Shadow` so `Host::submit` can finalize its exact reader fence
/// (or `note_unfenced_submitted` on an unwaited RT launch) after `send_groups`.
pub(crate) fn object_written_at_submit_deferred(
    object: &Arc<crate::bufobj::Object>,
    this_submission: u64,
) -> (crate::bufobj::Closed, Option<Arc<Shadow>>) {
    if object.in_class() {
        match object.cached_shadow_fast() {
            crate::bufobj::CachedShadow::BeforeUse => return (crate::bufobj::Closed::BeforeUse, None),
            crate::bufobj::CachedShadow::Hit(shadow) => {
                owned_upload(&shadow, Upload::Written);
                shadow.note_submitted(this_submission);
                return (crate::bufobj::Closed::Sent, Some(shadow));
            }
            crate::bufobj::CachedShadow::Lookup => {}
        }
    }
    let start = object.start as u64;
    let shadow = {
        let map = buffers();
        map.range((start, 0)..=(start, usize::MAX))
            .find(|(_, e)| e.object.as_ref().is_some_and(|o| Arc::ptr_eq(o, object)))
            .and_then(|(_, e)| e.shadow.clone())
            .filter(|s| s.uploaded.is_some())
    };
    match shadow {
        Some(shadow) => {
            owned_upload(&shadow, Upload::Written);
            shadow.note_submitted(this_submission);
            (crate::bufobj::Closed::Sent, Some(shadow))
        }
        None => (crate::bufobj::Closed::BeforeUse, None),
    }
}

/// The taken buffer at `start` (`crate::wcheap`) closed a write lock: the
/// whole buffer goes up from title memory to its copy, ordered before the
/// next submission ([`owned_sends`]), or when the copy is made if it is not
/// yet. Some(true) if it went up now, Some(false) if it waits for the copy,
/// None if no taken buffer is registered there.
pub(crate) fn taken_written(start: u64) -> Option<bool> {
    if shadow_radix_enabled() {
        match dir_probe_taken_at(&SHADOW_DIR, start, |s| s.is_taken_flag()) {
            DirTakenProbe::Shadow(shadow) => {
                owned_upload(&shadow, Upload::Written);
                return Some(true);
            }
            DirTakenProbe::Absent => return None,
            DirTakenProbe::NoShadow => {}
            DirTakenProbe::Retry => {
                let made = buffers()
                    .range((start, 0)..=(start, usize::MAX))
                    .map(|(_, e)| e)
                    .find(|e| e.taken)
                    .and_then(|e| e.shadow.clone().filter(|s| s.is_taken_flag()));
                if let Some(shadow) = made {
                    owned_upload(&shadow, Upload::Written);
                    return Some(true);
                }
            }
        }
    } else {
        // Its copy made, as at most closes: found with the table left as it is.
        let made = buffers()
            .range((start, 0)..=(start, usize::MAX))
            .map(|(_, e)| e)
            .find(|e| e.taken)
            .and_then(|e| e.shadow.clone().filter(|s| s.is_taken_flag()));
        if let Some(shadow) = made {
            owned_upload(&shadow, Upload::Written);
            return Some(true);
        }
    }
    let shadow = {
        let mut map = buffers_write();
        let entry = map.map.range_mut((start, 0)..=(start, usize::MAX)).map(|(_, e)| e).find(|e| e.taken)?;
        match &entry.shadow {
            Some(shadow) if shadow.is_taken_flag() => shadow.clone(),
            _ => {
                entry.upload = true;
                return Some(false);
            }
        }
    };
    owned_upload(&shadow, Upload::Written);
    Some(true)
}

/// The readback object at `start` (`crate::copyback`) holds a CPU write
/// found at a lock's close: the whole object goes up from title memory to
/// its copy ahead of the next submission, or when the copy is made if it is
/// not yet. True if it went up now.
pub(crate) fn readback_written(start: u64) -> bool {
    if shadow_radix_enabled() {
        match dir_probe_taken_at(&SHADOW_DIR, start, |s| s.readback.is_some()) {
            DirTakenProbe::Shadow(shadow) => {
                owned_upload(&shadow, Upload::Readback);
                return true;
            }
            DirTakenProbe::Absent => return false,
            DirTakenProbe::NoShadow => {}
            DirTakenProbe::Retry => {
                let made = buffers()
                    .range((start, 0)..=(start, usize::MAX))
                    .map(|(_, e)| e)
                    .find(|e| e.taken)
                    .and_then(|e| e.shadow.clone().filter(|s| s.readback.is_some()));
                if let Some(shadow) = made {
                    owned_upload(&shadow, Upload::Readback);
                    return true;
                }
            }
        }
    } else {
        // Fast read-lock path matching `taken_written`: avoid write lock & `OPENED` invalidation
        // when the readback's shadow already exists.
        let made = buffers()
            .range((start, 0)..=(start, usize::MAX))
            .map(|(_, e)| e)
            .find(|e| e.taken)
            .and_then(|e| e.shadow.clone().filter(|s| s.readback.is_some()));
        if let Some(shadow) = made {
            owned_upload(&shadow, Upload::Readback);
            return true;
        }
    }
    let shadow = {
        let mut map = buffers_write();
        let Some(entry) = map.map.range_mut((start, 0)..=(start, usize::MAX)).map(|(_, e)| e).find(|e| e.taken) else {
            return false;
        };
        match &entry.shadow {
            Some(shadow) if shadow.readback.is_some() => shadow.clone(),
            _ => {
                entry.upload = true;
                return false;
            }
        }
    };
    owned_upload(&shadow, Upload::Readback);
    true
}

/// Uploads a readback object's title memory directly to its cached `Shadow`
/// without probing `BUFFERS` or `ShadowDir` (`crate::copyback::readbacks::closing`).
pub(crate) fn readback_written_shadow(shadow: &Arc<Shadow>) {
    owned_upload(shadow, Upload::Readback);
}

/// Whether `BUFFERS` currently holds a live GPU-owned (`taken`) entry at `start`.
pub(crate) fn is_taken_live(start: u64) -> bool {
    buffers()
        .range((start, 0)..=(start, usize::MAX))
        .any(|(_, e)| e.taken)
}

fn reclaim_orphaned_starts(starts: Vec<usize>) -> usize {
    let candidates: Vec<usize> = starts.into_iter().filter(|&s| !is_taken_live(s as u64)).collect();
    if candidates.is_empty() {
        return 0;
    }
    let _reg = TAKEN_REG_LOCK.write().unwrap_or_else(|e| e.into_inner());
    let mut reclaimed = 0usize;
    for start in candidates {
        if is_taken_live(start as u64) {
            continue;
        }
        if let Some(end) = crate::regions::untake(start) {
            crate::copyback::readbacks::released(start);
            let_go_taken(start as u64, Some(end));
            reclaimed += 1;
        }
    }
    reclaimed
}

/// Untakes any `Owner::Taken` entries overlapping `[at, at + len)` whose buffer
/// is no longer live in `BUFFERS` (e.g. freed during a live upscaler or
/// render-graph context reset without passing through `gbuf_release_parts`).
///
/// Must be called without holding `LOOSE` or `BUFFERS`.
pub(crate) fn reclaim_orphaned_taken(at: usize, len: usize) -> usize {
    if len == 0 || !crate::regions::touches_taken(at, len) {
        return 0;
    }
    reclaim_orphaned_starts(crate::regions::taken_meeting(at, len))
}

/// Sweeps every `Owner::Taken` entry across the address space and untakes any
/// whose buffer is no longer registered in `BUFFERS` (called on live upscaler /
/// render-graph context resets; `L5-thanos-doomsday` `8f378041`).
///
/// Must be called without holding `LOOSE` or `BUFFERS`.
pub(crate) fn sweep_orphaned_taken() -> usize {
    if crate::regions::taken_now()[0] == 0 {
        return 0;
    }
    reclaim_orphaned_starts(crate::regions::taken_meeting(0, usize::MAX))
}

/// Drains idle shadow windows and finished upload arenas on a live upscaler /
/// render-graph context reset (`L5-thanos-doomsday` `8f378041`).
pub(crate) fn drain_for_context_reset() {
    let_go_idle();
    trim_uploads(crate::host::finished(), crate::host::now_ms());
}

/// Removes the taken copy and tells the heap pass which addresses can be mirrored
/// again (`#5071`). The ownership range can outlive the shadow table entry.
pub(crate) fn let_go_taken(start: u64, released_end: Option<usize>) {
    let (gone, drained): (Vec<Arc<Shadow>>, Vec<RetiredDirObj>) = {
        let mut map = buffers_write();
        let keys: Vec<(u64, usize)> =
            map.range((start, 0)..=(start, usize::MAX)).filter(|(_, e)| e.taken).map(|(k, _)| *k).collect();
        let mut end = released_end.map_or(start, |end| end as u64);
        let mut gone = Vec::new();
        for key in keys {
            if let Some(entry) = map.remove(&key) {
                end = end.max(entry.end);
                if let Some(rb) = entry.shadow.as_ref().and_then(|s| s.readback()) {
                    rb.invalidate_copy();
                }
                gone.extend(entry.shadow);
            }
        }
        crate::descriptor::stage::taken_changed(start, end);
        let drained = map.reclaim_dir_retired(false);
        (gone, drained)
    };
    reap_dir_retired(drained);
    for shadow in gone {
        retire_copy(shadow);
    }
}

/// Why a taken buffer's or a buffer object's bytes go up from title
/// memory.
#[derive(Clone, Copy)]
pub(crate) enum Upload {
    /// Its initial data, or a write lock closed before its copy was made
    /// (a buffer object: its first use).
    First,
    /// A write lock closed.
    Written,
    /// A readback object's CPU write, found at a lock's close
    /// (`crate::copyback`, which counts it).
    Readback,
}

/// An upload of title memory to a copy in the card's memory, waiting for
/// the next submission ([`owned_sends`]): the caller copies `len` bytes
/// from `offset` in `upload` to the start of `copy` ahead of the
/// submission's lists.
pub(crate) struct OwnedSend {
    pub(crate) copy: Arc<Shadow>,
    pub(crate) upload: ID3D12Resource,
    pub(crate) offset: u64,
    /// Byte offset inside `copy` (added to `copy.base()` on copy emission;
    /// non-zero for partial page uploads via `LARP_OBJECT_PAGES`).
    pub(crate) at: u64,
    pub(crate) len: u64,
    /// Bytes of `copy` past `len` to zero-fill from `Host::zeros()` in the same
    /// submission (`#5119`): covers the 64 KiB-rounded tail of a placed unzeroed
    /// copy on its first upload; 0 otherwise.
    pub(crate) tail: u64,
    /// The upload arena it was cut from (`crate::staging::Piece`); none for
    /// a buffer of its own, which the caller retires once it is on the queue.
    arena: Option<usize>,
    /// True when `upload` is the shared static all-zeros buffer (`slab::zero_buf`),
    /// which must never be retired/dropped.
    zero_buf: bool,
}

impl OwnedSend {
    /// Whether `upload` is a buffer of its own (retired by the caller).
    pub(crate) fn own_buffer(&self) -> bool {
        self.arena.is_none() && !self.zero_buf
    }
}

/// The uploads waiting, and the upload memory they are cut from.
struct Sends {
    sends: Vec<OwnedSend>,
    staging: crate::staging::Staging,
    /// Double-buffered epoch (`0` or `1`) flipped by [`owned_sends`] under
    /// `OWNED_SENDS` so new unlocked writers increment the opposite epoch and
    /// can never starve `larp-submit` while it drains the previous batch.
    epoch: usize,
}

static OWNED_SENDS: Mutex<Sends> = Mutex::new(Sends {
    sends: Vec::new(),
    staging: crate::staging::Staging::new("upload memory of buffer objects and taken buffers", crate::bufobj::upload_memory),
    epoch: 0,
});

/// Number of unlocked `OWNED_SENDS` staging writers currently filling slices
/// reserved in each double-buffered epoch (`0` or `1`).
static OWNED_IN_FLIGHT: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];
/// Number of `owned_sends()` callers currently sleeping on [`OWNED_DONE`].
static OWNED_WAITERS: AtomicUsize = AtomicUsize::new(0);
static OWNED_DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

struct OwnedFlightGuard(usize);

impl Drop for OwnedFlightGuard {
    #[inline(always)]
    fn drop(&mut self) {
        let prev = OWNED_IN_FLIGHT[self.0].fetch_sub(1, Ordering::SeqCst);
        if prev == 1 && OWNED_WAITERS.load(Ordering::SeqCst) != 0 {
            let _g = OWNED_DONE.0.lock().unwrap_or_else(|e| e.into_inner());
            OWNED_DONE.1.notify_all();
        }
    }
}

fn wait_owned_epoch(epoch: usize) {
    for _ in 0..64 {
        if OWNED_IN_FLIGHT[epoch].load(Ordering::Acquire) == 0 {
            return;
        }
        std::hint::spin_loop();
    }
    OWNED_WAITERS.fetch_add(1, Ordering::SeqCst);
    let mut g = OWNED_DONE.0.lock().unwrap_or_else(|e| e.into_inner());
    while OWNED_IN_FLIGHT[epoch].load(Ordering::SeqCst) != 0 {
        g = OWNED_DONE.1.wait(g).unwrap_or_else(|e| e.into_inner());
    }
    drop(g);
    OWNED_WAITERS.fetch_sub(1, Ordering::Relaxed);
}

pub(crate) fn trim_uploads(finished: u64, now: u64) {
    let released = match OWNED_SENDS.try_lock() {
        Ok(mut sends) => sends.staging.trim(finished, now),
        Err(_) => return,
    };
    if !released.is_empty() {
        tracing::debug!(arenas = released.len(), "buffer objects: released idle upload arenas");
    }
}

/// Whether [`OWNED_SENDS`] may hold any (asked at every submission).
static OWNED_WAITING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Uploads of taken buffers' bytes since the start, by [`Upload`]: count
/// and bytes each, then those that found no upload buffer.
pub(crate) static OWNED_UPLOADS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// [`OWNED_SENDS`] taken for a copy's first upload ([`Upload::First`]) by
/// [`lookup`], with the piece of upload memory cut for it: under the table's
/// write lock, before the copy is stored in the table and before that lock
/// is let go. The caller stores the copy, lets the table go and queues the
/// upload ([`owned_upload_held`]). Another thread finds the copy only once
/// the table is let go, so its next submission ([`owned_sends`]) waits for
/// this lock and takes the upload, and a close's upload of the copy
/// ([`object_written`], [`taken_written`], [`readback_written`]) queues
/// behind it, with later bytes. A submission asks first whether any upload
/// waits ([`owned_sends_waiting`]): told so here, before the table is let
/// go.
///
/// The piece is cut here, before anything is stored: `Err` where upload
/// memory must be made first. The caller then stores nothing, lets both
/// locks go, makes it ([`crate::staging::Want::make`]) and tries the store
/// again with it (`made`), so that the copy is never in the table while its
/// first upload is not queued and [`OWNED_SENDS`] is free. What of `made`
/// is not used stays in it, for the caller to drop with no lock held.
///
/// The one place the two locks nest, in this order. Nothing done under
/// [`OWNED_SENDS`] takes the table's lock, waits for a thread that holds
/// it, or makes memory on the host: the cut from upload memory made
/// already, the store of the copy with what goes with it (the buffer
/// object's first use, the readback's note of its copy, the staged views'
/// change: locks of their own, under which nothing else is taken), the
/// read of title memory (it does not wait for a change of the mapping,
/// `crate::safecopy::read`), and the counts' and checks' own locks. Its
/// cost: the table's write lock, which every recording thread's
/// find waits for, is held while this waits for an upload under way on
/// another thread (a cut and a read of title memory), at a copy's first use
/// only; this copy's own bytes are read with the table let go.
fn first_sends(
    shadow: &Arc<Shadow>,
    len: u64,
    made: &mut Option<crate::staging::Made>,
) -> Result<(usize, *mut u8, u64), crate::staging::Want> {
    let mut sends = OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner());
    let piece = sends.staging.cut_from(len, made)?;
    let reserved = reserve_owned_upload(&mut sends, piece, shadow, len);
    drop(sends);
    Ok(reserved)
}

/// The bytes of title memory under the copy `shadow` (a taken buffer's, a
/// buffer object's), now, into upload memory that goes to the copy on the
/// card ahead of the next submission's lists ([`owned_sends`];
/// `Host::small_send`). The piece is cut, the bytes read and the upload
/// queued in one section of [`OWNED_SENDS`]: a later upload holds later
/// bytes, whichever threads make them. Upload memory is made with the lock
/// let go (`crate::staging`): the submitting thread waits for this lock.
/// Count of recorded `HostList`s holding a `HeapPassSpans` with non-empty
/// `direct_bufobjs` that have not yet stamped `note_submitted(this_submission)`
/// in `Host::submit`. Prevents direct `bufobj` CPU writes during the
/// recording-to-submission window for dynamically indexed heap buffer objects.
static HEAP_PASS_UNSUBMITTED: AtomicU32 = AtomicU32::new(0);

#[inline]
pub(crate) fn note_heap_pass_recorded() {
    HEAP_PASS_UNSUBMITTED.fetch_add(1, Ordering::SeqCst);
}

#[inline]
pub(crate) fn note_heap_pass_submitted() {
    let prev = HEAP_PASS_UNSUBMITTED.fetch_sub(1, Ordering::Release);
    debug_assert!(prev > 0, "HEAP_PASS_UNSUBMITTED underflow");
}

/// Set whenever a direct ReBAR `GPU_UPLOAD` write updates a `bufobj` shadow;
/// flushed as a safety net ahead of `ExecuteCommandLists` (each direct write
/// also executes `_mm_sfence()` on the writing core before returning).
static BUFOBJ_DIRECT_WRITTEN: AtomicBool = AtomicBool::new(false);

/// Flushes CPU write-combining buffers after direct `bufobj` ReBAR uploads.
#[inline]
pub(crate) fn flush_direct_bufobj_wc() {
    if BUFOBJ_DIRECT_WRITTEN.load(Ordering::Relaxed)
        && BUFOBJ_DIRECT_WRITTEN.swap(false, Ordering::AcqRel)
    {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: architectural WC store fence before GPU submit.
        unsafe {
            std::arch::x86_64::_mm_sfence();
        }
    }
}

/// Diagnostics counters for direct `GPU_UPLOAD` writes vs copy-queue fallbacks:
/// [0]=bufobj_direct_n, [1]=bufobj_direct_bytes, [2]=taken_direct_n, [3]=taken_direct_bytes,
/// [4]=fb_queued_copies, [5]=fb_copy_dma_busy, [6]=fb_last_copy_sub,
/// [7]=fb_held_lists, [8]=fb_heap_pass_unsubmitted, [9]=fb_last_sub.
#[cfg(feature = "diagnostics")]
static DIRECT_STATS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// `LARP_DIRECT_HEAP_TRUST` (default ON; `0`/`false`/`off` disables):
/// For `direct` `GPU_UPLOAD` shadows that only appear passively in the global
/// bindless descriptor heap (`HeapPassSpans::direct_bufobjs`, not explicitly
/// bound via `copies_held`), trust the title's own GPU ring synchronization
/// whenever `!ahead::is_outstanding()` (identical to `heapfeed.rs`) instead
/// of blocking on the global `HEAP_PASS_UNSUBMITTED` counter and stamping
/// `last_sub` across all ~2,600 idle heap descriptors every submission.
#[inline]
pub(crate) fn direct_heap_trust() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_DIRECT_HEAP_TRUST").ok().as_deref().map(str::trim),
            Some("0" | "false" | "off")
        )
    })
}

/// Pure predicate deciding whether a `direct` ReBAR `bufobj` / taken-ring shadow
/// is safe to update in-place from the CPU without racing any recorded list,
/// in-flight GPU read, pending copy-queue upload, or in-flight copy-queue DMA.
#[inline]
#[allow(clippy::too_many_arguments)]
fn can_direct_bufobj_write(
    queued_copies: u32,
    copy_dma_idle: bool,
    last_copy_sub: u64,
    held_lists: u32,
    heap_blocked: bool,
    last_sub: u64,
    completed_sub: u64,
) -> bool {
    queued_copies == 0
        && copy_dma_idle
        && last_copy_sub <= completed_sub
        && held_lists == 0
        && !heap_blocked
        && last_sub <= completed_sub
}

/// Zero-initializes a freshly allocated `direct` ReBAR `taken_ring` shadow that
/// has no initial CPU bytes (`!first`) before publishing `direct_ready = true`.
fn direct_zero_init(shadow: &Arc<Shadow>) {
    let total = if shadow.slot_len != 0 {
        shadow.slot_len as usize
    } else {
        shadow.host_shape().0 as usize
    };
    // SAFETY: `shadow.direct` is a persistent `GPU_UPLOAD` mapping of `total` bytes.
    unsafe {
        std::ptr::write_bytes(shadow.direct, 0, total);
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: flush WC buffers after zero-init before GPU submit.
    unsafe {
        std::arch::x86_64::_mm_sfence();
    }
    shadow.tail_zeroed.store(true, Ordering::Relaxed);
    BUFOBJ_DIRECT_WRITTEN.store(true, Ordering::Release);
}

/// Diff-copy into CPU-cached `CUSTOM WRITE_BACK L0` memory (`shadow.wb_l0`),
/// writing only cache lines/words that changed so clean lines stay un-dirtied
/// on AMD APU unified memory (`17-revive` `1e63a6f`, GPL-3.0).
///
/// NEVER call on `GPU_UPLOAD` write-combined VRAM mappings (reading WC is slow).
/// Returns the number of bytes written.
unsafe fn diff_copy_wb(dst: *mut u8, src: &[u8]) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        if src.len() >= 64 && std::is_x86_feature_detected!("avx512bw") {
            // SAFETY: CPU supports AVX-512BW; `dst` is valid for `src.len()` readable+writable bytes.
            return unsafe { diff_copy_wb_avx512(dst, src) };
        }
        if src.len() >= 32 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU supports AVX2; `dst` is valid for `src.len()` readable+writable bytes.
            return unsafe { diff_copy_wb_avx2(dst, src) };
        }
    }
    // SAFETY: `dst` is valid for `src.len()` readable+writable bytes.
    unsafe { diff_copy_wb_scalar(dst, src) }
}

unsafe fn diff_copy_wb_scalar(dst: *mut u8, src: &[u8]) -> usize {
    let mut written = 0usize;
    let mut i = 0usize;
    let n = src.len();
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`, `dst` and `src` cover `n` bytes.
        unsafe {
            let s = src.as_ptr().add(i).cast::<u64>().read_unaligned();
            let d = dst.add(i).cast::<u64>().read_unaligned();
            if s != d {
                dst.add(i).cast::<u64>().write_unaligned(s);
                written += 8;
            }
        }
        i += 8;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe {
            let s = *src.get_unchecked(i);
            let dp = dst.add(i);
            if *dp != s {
                *dp = s;
                written += 1;
            }
        }
        i += 1;
    }
    written
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn diff_copy_wb_avx2(dst: *mut u8, src: &[u8]) -> usize {
    use std::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_storeu_si256,
    };
    let mut written = 0usize;
    let mut i = 0usize;
    let n = src.len();
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n`, unaligned AVX2 loads/stores within valid slice bounds.
        unsafe {
            let sv = _mm256_loadu_si256(src.as_ptr().add(i).cast::<__m256i>());
            let dv = _mm256_loadu_si256(dst.add(i).cast::<__m256i>());
            let eq = _mm256_cmpeq_epi8(sv, dv);
            if _mm256_movemask_epi8(eq) != -1i32 {
                _mm256_storeu_si256(dst.add(i).cast::<__m256i>(), sv);
                written += 32;
            }
        }
        i += 32;
    }
    if i < n {
        // SAFETY: remaining tail within bounds.
        written += unsafe { diff_copy_wb_scalar(dst.add(i), &src[i..]) };
    }
    written
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
unsafe fn diff_copy_wb_avx512(dst: *mut u8, src: &[u8]) -> usize {
    use std::arch::x86_64::{
        __m512i, _mm512_cmpneq_epi8_mask, _mm512_loadu_si512, _mm512_storeu_si512,
    };
    let mut written = 0usize;
    let mut i = 0usize;
    let n = src.len();
    while i + 64 <= n {
        // SAFETY: `i + 64 <= n`, unaligned AVX-512BW loads/stores within valid slice bounds.
        unsafe {
            let sv = _mm512_loadu_si512(src.as_ptr().add(i).cast::<__m512i>());
            let dv = _mm512_loadu_si512(dst.add(i).cast::<__m512i>());
            if _mm512_cmpneq_epi8_mask(sv, dv) != 0 {
                _mm512_storeu_si512(dst.add(i).cast::<__m512i>(), sv);
                written += 64;
            }
        }
        i += 64;
    }
    if i < n {
        // SAFETY: remaining tail within bounds.
        written += unsafe { diff_copy_wb_scalar(dst.add(i), &src[i..]) };
    }
    written
}

/// Diff-copy `[start + off .. start + off + count)` from title memory into WB L0
/// `dst_base[off ..]` using a 4 KiB stack scratch buffer (SEH-safe, zero heap alloc).
fn diff_copy_title_range_wb(title_start: u64, dst_base: *mut u8, mut off: usize, end: usize) {
    let mut scratch = [0u8; SENT_PAGE];
    while off < end {
        let take = (end - off).min(SENT_PAGE);
        let chunk = &mut scratch[..take];
        if !crate::host::read_title((title_start + off as u64) as *const u8, chunk) {
            chunk.fill(0);
        }
        // SAFETY: `dst_base` points into a live `WB L0` mapping of at least `end` bytes.
        unsafe {
            diff_copy_wb(dst_base.add(off), chunk);
        }
        off += take;
    }
}

/// Minimum buffer size (`32 KiB`, 8 × 4 KiB kernel pages) for `watch::writes_fresh`
/// + `watch::subpages` (`LARP_DIRTY_4K`) dirty-page skipping in `direct_bufobj_upload`
/// and `owned_upload` copy-queue fallbacks (both `wb_l0` and discrete ReBAR
/// `GPU_UPLOAD` `bufobj`/`taken_ring` shadows). Full-rewrite rings (`>= 75%` dirty
/// bytes for 3 closes in a row) auto-latch `WATCH_UNAVAILABLE` so `GetWriteWatch`
/// is never probed again on streaming rings.
const DIRECT_WATCH_MIN_LEN: usize = 32 << 10;
/// Sentinel stored in `Shadow::watch_since` once `watch::writes_fresh` reports
/// the range is not write-watched (`None`) or a discrete `bufobj` proves to be
/// a full-rewrite ring (`>= 75%` dirty for `WATCH_FULL_STREAK_LIMIT` closes in a row).
const WATCH_UNAVAILABLE: u64 = u64::MAX;
const WATCH_SINCE_MASK: u64 = (1u64 << 62) - 1;
const WATCH_STREAK_SHIFT: u32 = 62;
const WATCH_FULL_STREAK_LIMIT: u64 = 3;

#[inline]
fn unpack_watch_since(raw: u64) -> Option<(u64, u64)> {
    if raw == WATCH_UNAVAILABLE {
        None
    } else {
        Some((raw & WATCH_SINCE_MASK, raw >> WATCH_STREAK_SHIFT))
    }
}

#[inline]
fn pack_watch_since(since: u64, full_streak: u64) -> u64 {
    if full_streak >= WATCH_FULL_STREAK_LIMIT {
        WATCH_UNAVAILABLE
    } else {
        (full_streak << WATCH_STREAK_SHIFT) | (since & WATCH_SINCE_MASK)
    }
}

#[cfg(any(not(feature = "diagnostics"), test))]
#[inline]
fn next_watch_streak(streak: u64, dirty: usize, total: usize) -> u64 {
    if dirty.saturating_mul(4) >= total.max(1).saturating_mul(3) {
        streak + 1
    } else {
        0
    }
}

/// Adaptive dirty-page write-watch copy into WC `GPU_UPLOAD` memory (`into`,
/// length `shadow.len`) for both `bufobj` and `taken_ring` direct shadows.
/// Uses 4 KiB sub-page masks (`watch::subpages`, `LARP_DIRTY_4K`) when proven
/// complete since `since`, failing closed to full 64 KiB pages otherwise.
/// Returns the number of bytes actually copied into WC memory.
#[cfg(not(feature = "diagnostics"))]
fn direct_write_watched_wc(shadow: &Shadow, why: Upload, into: &mut [u8]) -> usize {
    let len = into.len();
    if len >= DIRECT_WATCH_MIN_LEN && object_pages() && !matches!(why, Upload::Readback) {
        let start = shadow.start as usize;
        let end = start + len;
        if matches!(why, Upload::First) {
            let next = match crate::watch::writes_fresh(start, end) {
                Some((now, _, true)) => pack_watch_since(now, 0),
                Some((_, _, false)) => 0,
                None => WATCH_UNAVAILABLE,
            };
            shadow.watch_since.store(next, Ordering::Relaxed);
            if !crate::host::read_title(shadow.start as *const u8, into) {
                into.fill(0);
            }
            return len;
        }
        if let Some((since, streak)) = unpack_watch_since(shadow.watch_since.load(Ordering::Relaxed)) {
            match crate::watch::writes_fresh(start, end) {
                Some((now, pages, true)) if since != 0 => {
                    let (spans, dirty_bytes) = if pages.iter().any(|&(_, a)| a > since) {
                        let subs = crate::watch::subpages(start, end);
                        coalesce_dirty_spans_4k(start, end, since, &pages, &subs)
                    } else {
                        (Vec::new(), 0)
                    };
                    if let Some(&(lo0, hi0)) = spans.first() {
                        crate::safecopy::prefetch_read_nta((shadow.start + lo0 as u64) as *const u8, hi0 - lo0);
                    }
                    for (idx, &(lo, hi)) in spans.iter().enumerate() {
                        if let Some(&(nlo, nhi)) = spans.get(idx + 1) {
                            crate::safecopy::prefetch_read_nta((shadow.start + nlo as u64) as *const u8, nhi - nlo);
                        }
                        let dst = &mut into[lo..hi];
                        if !crate::host::read_title((shadow.start + lo as u64) as *const u8, dst) {
                            dst.fill(0);
                        }
                    }
                    let next_streak = next_watch_streak(streak, dirty_bytes, len);
                    shadow
                        .watch_since
                        .store(pack_watch_since(now, next_streak), Ordering::Relaxed);
                    return dirty_bytes;
                }
                Some((now, _, fresh)) => {
                    if !crate::host::read_title(shadow.start as *const u8, into) {
                        into.fill(0);
                    }
                    shadow
                        .watch_since
                        .store(if fresh { pack_watch_since(now, streak) } else { 0 }, Ordering::Relaxed);
                    return len;
                }
                None => {
                    if !crate::host::read_title(shadow.start as *const u8, into) {
                        into.fill(0);
                    }
                    shadow.watch_since.store(WATCH_UNAVAILABLE, Ordering::Relaxed);
                    return len;
                }
            }
        }
    }
    if !crate::host::read_title(shadow.start as *const u8, into) {
        into.fill(0);
    }
    len
}

/// Coalesces dirty pages (`asked > since`) clipped to `[start, end)` into
/// contiguous `(lo, hi)` byte offsets relative to `start`, refining any 64 KiB
/// page whose `SUB_JOURNALS` entry proves a complete 4 KiB bitmask since `since`
/// (`last_ask == asked && prev_ask <= since && mask != 0 && mask != u16::MAX`,
/// matching [`plan_stale_spans`]) and failing closed to the full 64 KiB page
/// otherwise. Returns `(spans, dirty_bytes)`.
fn coalesce_dirty_spans_4k(
    start: usize,
    end: usize,
    since: u64,
    pages: &[(usize, u64)],
    subs: &[(usize, u64, u64, u16)],
) -> (Vec<(usize, usize)>, usize) {
    const KERNEL_PAGE: usize = 4096;
    const SUB_PAGES: usize = PAGE / KERNEL_PAGE;
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut dirty_bytes = 0usize;
    let mut sub_iter = subs.iter().peekable();
    let mut push_span = |lo: usize, hi: usize| {
        if lo >= hi {
            return;
        }
        dirty_bytes += hi - lo;
        if let Some(last) = spans.last_mut()
            && last.1 == lo
        {
            last.1 = hi;
        } else {
            spans.push((lo, hi));
        }
    };
    for &(page, asked) in pages {
        if asked <= since {
            continue;
        }
        while sub_iter.peek().is_some_and(|s| s.0 < page) {
            sub_iter.next();
        }
        let p_start = page * PAGE;
        let p_end = p_start + PAGE;
        if p_end <= start || p_start >= end {
            continue;
        }
        let sub_mask = sub_iter
            .peek()
            .filter(|s| s.0 == page && s.1 == asked && s.2 <= since && s.3 != 0 && s.3 != u16::MAX)
            .map(|s| s.3);
        if let Some(bits) = sub_mask {
            let mut k = 0usize;
            while k < SUB_PAGES {
                if (bits & (1u16 << k)) == 0 {
                    k += 1;
                    continue;
                }
                let k_start = k;
                while k < SUB_PAGES && (bits & (1u16 << k)) != 0 {
                    k += 1;
                }
                let s_lo = (p_start + k_start * KERNEL_PAGE).max(start);
                let s_hi = (p_start + k * KERNEL_PAGE).min(end);
                if s_lo < s_hi {
                    push_span(s_lo - start, s_hi - start);
                }
            }
        } else {
            push_span(p_start.max(start) - start, p_end.min(end) - start);
        }
    }
    (spans, dirty_bytes)
}

#[cfg(test)]
/// Coalesces dirty 64 KiB pages (`asked > since`) clipped to `[start, end)` into
/// contiguous `(lo, hi)` byte offsets relative to `start`, returning `(spans, dirty_pages)`.
fn coalesce_dirty_spans(
    start: usize,
    end: usize,
    since: u64,
    pages: &[(usize, u64)],
) -> (Vec<(usize, usize)>, usize) {
    let (spans, _) = coalesce_dirty_spans_4k(start, end, since, pages, &[]);
    let dirty_pages = pages
        .iter()
        .filter(|&&(page, asked)| {
            asked > since && page * PAGE < end && (page + 1) * PAGE > start
        })
        .count();
    (spans, dirty_pages)
}

/// Direct ReBAR `GPU_UPLOAD` (or AMD APU UMA `WB L0`) write of a `bufobj` or
/// `taken_ring` shadow when no recorded list, in-flight GPU submission, or
/// copy-queue upload references it.
fn direct_bufobj_upload(shadow: &Arc<Shadow>, why: Upload) {
    let len = shadow.len as usize;
    let total = if matches!(why, Upload::First) {
        if shadow.slot_len != 0 {
            shadow.slot_len as usize
        } else if shadow.unzeroed && !shadow.tail_zeroed.swap(true, Ordering::Relaxed) {
            // Zero the entire 64 KiB-rounded placed buffer tail (`#5119`) because
            // descriptor views with VIEW_SLACK can read past `len.next_multiple_of(256)`.
            shadow.host_shape().0 as usize
        } else {
            len
        }
    } else {
        len
    };
    // SAFETY: `shadow.direct` is a persistent `GPU_UPLOAD` or `WB L0` mapping of
    // at least `slot_len` (slab) or `len.next_multiple_of(64 KiB)` (standalone) bytes.
    let full = unsafe { std::slice::from_raw_parts_mut(shadow.direct, total) };
    let (into, tail) = full.split_at_mut(len);
    if shadow.wb_l0 {
        let start = shadow.start as usize;
        let end = start + len;
        if matches!(why, Upload::First) {
            // Query write-watch BEFORE `read_title` so concurrent title writes
            // during the copy set fresh dirty bits for the next upload.
            if len >= DIRECT_WATCH_MIN_LEN {
                let next = match crate::watch::writes_fresh(start, end) {
                    Some((now, _, true)) => pack_watch_since(now, 0),
                    Some((_, _, false)) => 0,
                    None => WATCH_UNAVAILABLE,
                };
                shadow.watch_since.store(next, Ordering::Relaxed);
            }
            if !crate::host::read_title(shadow.start as *const u8, into) {
                into.fill(0);
            }
        } else if len >= DIRECT_WATCH_MIN_LEN
            && let Some((since, _)) = unpack_watch_since(shadow.watch_since.load(Ordering::Relaxed))
        {
            match crate::watch::writes_fresh(start, end) {
                Some((now, pages, true)) if since != 0 => {
                    if pages.iter().any(|&(_, a)| a > since) {
                        let subs = crate::watch::subpages(start, end);
                        let (spans, _) = coalesce_dirty_spans_4k(start, end, since, &pages, &subs);
                        for (lo, hi) in spans {
                            diff_copy_title_range_wb(shadow.start, into.as_mut_ptr(), lo, hi);
                        }
                    }
                    shadow.watch_since.store(pack_watch_since(now, 0), Ordering::Relaxed);
                }
                Some((now, _, fresh)) => {
                    diff_copy_title_range_wb(shadow.start, into.as_mut_ptr(), 0, len);
                    shadow
                        .watch_since
                        .store(if fresh { pack_watch_since(now, 0) } else { 0 }, Ordering::Relaxed);
                }
                None => {
                    diff_copy_title_range_wb(shadow.start, into.as_mut_ptr(), 0, len);
                    shadow.watch_since.store(WATCH_UNAVAILABLE, Ordering::Relaxed);
                }
            }
        } else {
            diff_copy_title_range_wb(shadow.start, into.as_mut_ptr(), 0, len);
        }
        if let Some(object) = &shadow.uploaded {
            let sent_why = match why {
                Upload::First => crate::bufobj::Sent::First,
                Upload::Written | Upload::Readback => crate::bufobj::Sent::Close,
            };
            crate::bufobj::sent(object, sent_why, into);
            #[cfg(feature = "diagnostics")]
            {
                DIRECT_STATS[0].fetch_add(1, Ordering::Relaxed);
                DIRECT_STATS[1].fetch_add(len as u64, Ordering::Relaxed);
            }
        }
        if !tail.is_empty() {
            tail.fill(0);
        }
        if shadow.unzeroed && !shadow.tail_zeroed.load(Ordering::Relaxed) {
            shadow.tail_zeroed.store(true, Ordering::Relaxed);
        }
        BUFOBJ_DIRECT_WRITTEN.store(true, Ordering::Release);
        return;
    }
    let mut wrote_wc = if let Some(object) = &shadow.uploaded {
        let sent_why = match why {
            Upload::First => crate::bufobj::Sent::First,
            Upload::Written | Upload::Readback => crate::bufobj::Sent::Close,
        };
        #[cfg(feature = "diagnostics")]
        {
            let mut beside = vec![0u8; len];
            if !crate::host::read_title(shadow.start as *const u8, &mut beside) {
                beside.fill(0);
            }
            into.copy_from_slice(&beside);
            crate::bufobj::sent(object, sent_why, &beside);
            DIRECT_STATS[0].fetch_add(1, Ordering::Relaxed);
            DIRECT_STATS[1].fetch_add(len as u64, Ordering::Relaxed);
            true
        }
        #[cfg(not(feature = "diagnostics"))]
        {
            let copied = direct_write_watched_wc(shadow, why, into);
            crate::bufobj::sent(object, sent_why, &into[..copied]);
            copied > 0
        }
    } else {
        let copied = {
            #[cfg(not(feature = "diagnostics"))]
            if shadow.readback.is_none() {
                direct_write_watched_wc(shadow, why, into)
            } else {
                if !crate::host::read_title(shadow.start as *const u8, into) {
                    into.fill(0);
                }
                len
            }
            #[cfg(feature = "diagnostics")]
            {
                if !crate::host::read_title(shadow.start as *const u8, into) {
                    into.fill(0);
                }
                len
            }
        };
        if !matches!(why, Upload::Readback) {
            let i = why as usize * 2;
            OWNED_UPLOADS[i].fetch_add(1, Ordering::Relaxed);
            OWNED_UPLOADS[i + 1].fetch_add(copied as u64, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        {
            DIRECT_STATS[2].fetch_add(1, Ordering::Relaxed);
            DIRECT_STATS[3].fetch_add(len as u64, Ordering::Relaxed);
        }
        copied > 0
    };
    if !tail.is_empty() {
        tail.fill(0);
        wrote_wc = true;
    }
    if wrote_wc {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: architectural WC store fence on the writing core so partial WC
        // line-fill buffers reach PCIe/VRAM before any other core submits GPU work.
        unsafe {
            std::arch::x86_64::_mm_sfence();
        }
        BUFOBJ_DIRECT_WRITTEN.store(true, Ordering::Release);
    }
    if shadow.unzeroed && !shadow.tail_zeroed.load(Ordering::Relaxed) {
        shadow.tail_zeroed.store(true, Ordering::Relaxed);
    }
}

/// Page granularity for non-direct buffer-object partial uploads (`LARP_OBJECT_PAGES` / `LARP_SHADOW_CRC_SKIP`).
const SENT_PAGE: usize = 4096;

/// Per-copy upload diff state protected by `Shadow::sent` (lock order: `shadow.sent` -> `OWNED_SENDS`).
enum SentPages {
    Empty,
    /// Legacy `LARP_OBJECT_PAGES` multiply-rotate fingerprints (`LARP_SHADOW_CRC_SKIP=0`).
    Fingerprints(Vec<[u64; 4]>),
    /// `W14C-1` (`37-legend 850a781`+`69404f4`): CRC-32 + 4x interleaved CRC-32C.
    Crc(changed_crc::Last),
    /// Permanent whole uploads after `Shadow::reached_by_address()` (`69404f4`).
    Whole,
}

impl Default for SentPages {
    fn default() -> Self {
        Self::Empty
    }
}

/// Whether `W14C-1` hardware-accelerated 4x interleaved CRC-32C + CRC-32 page-skip
/// is active for non-direct buffer-object uploads (`LARP_SHADOW_CRC_SKIP`, default ON;
/// `0|off|false|no` falls back to legacy `LARP_OBJECT_PAGES` fingerprints for A/B).
#[inline(always)]
const fn shadow_crc_skip() -> bool {
    true
}

/// Hardware-accelerated 4x interleaved CRC-32C (`_mm_crc32_u64` runtime SSE4.2,
/// scalar Castagnoli fallback) + CRC-32 (`zlib_rs`) 16 KiB-step page diffing.
/// Adapted from Legend[FAC] (`37-legend`, `fixafail`) commits `850a781` + `69404f4`
/// (GPL-3.0-or-later).
mod changed_crc {
    use std::cell::RefCell;

    const PAGE: usize = super::SENT_PAGE;
    /// Title memory read step keeping working slices hot in L1/L2 (4 pages = 16 KiB).
    pub(super) const STEP: usize = 4 * PAGE;

    /// CRC-32 (IEEE) + four interleaved CRC-32C (Castagnoli) lanes over 8-byte words.
    /// Any change within one 8-byte word is mathematically guaranteed detected
    /// (`gcd(CRC-32, CRC-32C) = 1`); other changes collide with probability ~`2^-64`.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(super) struct Sum(u32, [u32; 4]);

    /// Precomputed byte table for scalar CRC-32C (Castagnoli reversed poly `0x82F6_3B78`).
    const CRC32C_TABLE: [u32; 256] = {
        let mut table = [0u32; 256];
        let mut i = 0usize;
        while i < 256 {
            let mut crc = i as u32;
            let mut b = 0;
            while b < 8 {
                crc = if crc & 1 != 0 { (crc >> 1) ^ 0x82F6_3B78 } else { crc >> 1 };
                b += 1;
            }
            table[i] = crc;
            i += 1;
        }
        table
    };

    #[inline(always)]
    fn crc32c_u64_scalar(mut crc: u32, word: u64) -> u32 {
        let bytes = word.to_le_bytes();
        let mut i = 0;
        while i < 8 {
            crc = (crc >> 8) ^ CRC32C_TABLE[((crc ^ u32::from(bytes[i])) & 0xFF) as usize];
            i += 1;
        }
        crc
    }

    pub(super) fn lanes_scalar(page: &[u8]) -> [u32; 4] {
        let mut lanes = [!0u32; 4];
        let (rounds, rest) = page.as_chunks::<32>();
        for round in rounds {
            for (lane, word) in lanes.iter_mut().zip(round.as_chunks::<8>().0) {
                *lane = crc32c_u64_scalar(*lane, u64::from_le_bytes(*word));
            }
        }
        for (lane, part) in lanes.iter_mut().zip(rest.chunks(8)) {
            let mut word = [0u8; 8];
            word[..part.len()].copy_from_slice(part);
            *lane = crc32c_u64_scalar(*lane, u64::from_le_bytes(word));
        }
        lanes
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse4.2")]
    pub(super) unsafe fn lanes_sse42(page: &[u8]) -> [u32; 4] {
        use std::arch::x86_64::_mm_crc32_u64;
        let mut lanes = [u64::from(!0u32); 4];
        let (rounds, rest) = page.as_chunks::<32>();
        for round in rounds {
            for (lane, word) in lanes.iter_mut().zip(round.as_chunks::<8>().0) {
                *lane = _mm_crc32_u64(*lane, u64::from_le_bytes(*word));
            }
        }
        for (lane, part) in lanes.iter_mut().zip(rest.chunks(8)) {
            let mut word = [0u8; 8];
            word[..part.len()].copy_from_slice(part);
            *lane = _mm_crc32_u64(*lane, u64::from_le_bytes(word));
        }
        lanes.map(|lane| lane as u32)
    }

    #[inline(always)]
    fn has_sse42() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            static HAS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
            match HAS.load(std::sync::atomic::Ordering::Relaxed) {
                2 => true,
                1 => false,
                _ => {
                    let yes = std::arch::is_x86_feature_detected!("sse4.2");
                    HAS.store(if yes { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
                    yes
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    impl Sum {
        #[inline]
        pub(super) fn of(page: &[u8]) -> Sum {
            let crc32 = zlib_rs::crc32::crc32(0, page);
            #[cfg(target_arch = "x86_64")]
            let lanes = if has_sse42() {
                // SAFETY: runtime-verified SSE4.2 support.
                unsafe { lanes_sse42(page) }
            } else {
                lanes_scalar(page)
            };
            #[cfg(not(target_arch = "x86_64"))]
            let lanes = lanes_scalar(page);
            Sum(crc32, lanes)
        }
    }

    /// Per-buffer CRC-32 + 4x CRC-32C page sums kept from the second write on.
    #[derive(Default)]
    pub(super) struct Last {
        sums: Vec<Sum>,
    }

    pub(super) struct Diff {
        pub(super) runs: Vec<(u64, u64)>,
        pub(super) bytes: Vec<u8>,
        pub(super) prev_sums: Vec<Sum>,
        pub(super) next_sums: Vec<Sum>,
    }

    impl Last {
        /// Reads `[0, len)` in 16 KiB steps via `read` using a TLS scratch buffer
        /// and returns coalesced `(at, len)` changed runs plus their bytes.
        /// Leaves `self.sums` empty if `read` panics; caller commits `next_sums`
        /// only after copying into upload staging succeeds (restoring `prev_sums`
        /// on retry).
        pub(super) fn diff_chunks(&mut self, len: usize, mut read: impl FnMut(usize, &mut [u8])) -> Diff {
            let mut prev_sums = std::mem::take(&mut self.sums);
            if prev_sums.len() != len.div_ceil(PAGE) {
                prev_sums.clear();
            }
            let known = !prev_sums.is_empty();
            let mut next_sums = if known {
                prev_sums.clone()
            } else {
                Vec::with_capacity(len.div_ceil(PAGE))
            };
            let mut runs: Vec<(u64, u64)> = Vec::new();
            let mut bytes: Vec<u8> = Vec::new();
            thread_local! {
                static NOW: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
            }
            NOW.with_borrow_mut(|now| {
                now.resize(STEP, 0);
                for at in (0..len).step_by(STEP) {
                    let take = STEP.min(len - at);
                    let chunk = &mut now[..take];
                    read(at, chunk);
                    for (j, page) in chunk.chunks(PAGE).enumerate() {
                        let page_at = at + j * PAGE;
                        let page_idx = at / PAGE + j;
                        let sum = Sum::of(page);
                        if known && sum == prev_sums[page_idx] {
                            continue;
                        }
                        if known {
                            next_sums[page_idx] = sum;
                        } else {
                            next_sums.push(sum);
                        }
                        match runs.last_mut() {
                            Some((from, rlen)) if *from + *rlen == page_at as u64 => {
                                *rlen += page.len() as u64;
                            }
                            _ => runs.push((page_at as u64, page.len() as u64)),
                        }
                        bytes.extend_from_slice(page);
                    }
                }
            });
            Diff { runs, bytes, prev_sums, next_sums }
        }

        pub(super) fn commit(&mut self, next_sums: Vec<Sum>) {
            self.sums = next_sums;
        }

        pub(super) fn rollback(&mut self, prev_sums: Vec<Sum>) {
            self.sums = prev_sums;
        }
    }
}

/// Whether per-4KiB-page fingerprinting skips unchanged pages on non-direct
/// buffer-object close uploads (`LARP_OBJECT_PAGES`, default ON outside
/// diagnostics builds; `0|off|false|no` disables).
#[inline(always)]
fn object_pages() -> bool {
    if cfg!(feature = "diagnostics") {
        return false;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_OBJECT_PAGES").ok().as_deref().map(str::trim),
            Some("0" | "off" | "OFF" | "false" | "FALSE" | "no" | "NO")
        )
    })
}

/// Fast 256-bit 4-lane multiply-rotate fingerprint for one up-to-4KiB page
/// (`30-port-gellhorn` `44c001c` / `17-revive` `d64150f`, GPL-3.0).
fn fingerprint(bytes: &[u8]) -> [u64; 4] {
    const K: [u64; 4] = [
        0x9e37_79b9_7f4a_7c15,
        0xc2b2_ae3d_27d4_eb4f,
        0x1656_67b1_9e37_79f9,
        0xff51_afd7_ed55_8ccd,
    ];
    let mut h = [bytes.len() as u64, 0, 0, 0];
    let mut chunks = bytes.chunks_exact(32);
    for chunk in &mut chunks {
        for lane in 0..4 {
            let off = lane * 8;
            let w = u64::from_le_bytes(chunk[off..off + 8].try_into().unwrap());
            h[lane] = (h[lane] ^ w).wrapping_mul(K[lane]).rotate_left(29);
        }
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = [0u8; 32];
        tail[..rem.len()].copy_from_slice(rem);
        for lane in 0..4 {
            let off = lane * 8;
            let w = u64::from_le_bytes(tail[off..off + 8].try_into().unwrap());
            h[lane] = (h[lane] ^ w).wrapping_mul(K[lane]).rotate_left(29);
        }
    }
    h
}

/// Compares each `SENT_PAGE` chunk of `shadow`'s title bytes against `prints`,
/// returning coalesced `(at, len)` runs, the concatenated changed bytes, and
/// `(page_index, new_fingerprint)` updates.
fn changed_pages(
    shadow: &Shadow,
    prints: &[[u64; 4]],
) -> (Vec<(u64, u64)>, Vec<u8>, Vec<(usize, [u64; 4])>) {
    let mut runs: Vec<(u64, u64)> = Vec::new();
    let mut bytes: Vec<u8> = Vec::new();
    let mut updates: Vec<(usize, [u64; 4])> = Vec::new();
    let mut page = [0u8; SENT_PAGE];
    let len = shadow.len as usize;
    let mut offset = 0usize;
    let mut idx = 0usize;
    while offset < len {
        let take = (len - offset).min(SENT_PAGE);
        let slice = &mut page[..take];
        if !crate::host::read_title((shadow.start + offset as u64) as *const u8, slice) {
            slice.fill(0);
        }
        let fp = fingerprint(slice);
        if prints.get(idx).copied() != Some(fp) {
            let at = offset as u64;
            let n = take as u64;
            if let Some(last) = runs.last_mut()
                && last.0 + last.1 == at
            {
                last.1 += n;
            } else {
                runs.push((at, n));
            }
            bytes.extend_from_slice(slice);
            updates.push((idx, fp));
        }
        offset += take;
        idx += 1;
    }
    (runs, bytes, updates)
}

/// Copies `len` committed host bytes from `src` into write-combined staging
/// memory `dst` using `safecopy::copy_known` (aligned 64B WC bursts + bounded
/// `prefetchnta`), falling back to `copy_nonoverlapping` on non-x86_64 or an
/// unexpected VEH signal.
#[inline]
unsafe fn copy_to_wc(src: *const u8, dst: *mut u8, len: usize) {
    if len == 0 {
        return;
    }
    if !crate::safecopy::copy_known(src, dst, len) {
        // SAFETY: caller guarantees `src` and `dst` are valid, non-overlapping,
        // and span `len` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(src, dst, len);
        }
    }
}

fn owned_upload(shadow: &Arc<Shadow>, why: Upload) {
    let by_pages = matches!(why, Upload::Written)
        && shadow.uploaded.is_some()
        && !shadow.has_direct()
        && object_pages();
    let mut made: Option<crate::staging::Made> = None;
    loop {
        let direct_guard = shadow
            .has_direct()
            .then(|| shadow.direct_lock.lock().unwrap_or_else(|e| e.into_inner()));
        if direct_guard.is_some() {
            let done = crate::host::submissions().1;
            let queued = shadow.queued_copies.load(Ordering::Acquire);
            let dma_idle = shadow.copy_dma_idle();
            let last_copy = shadow.last_copy_sub.load(Ordering::Acquire);
            let held = shadow.held_lists.load(Ordering::Acquire);
            let in_heap = shadow.is_in_heap_spans();
            let heap_blocked = if in_heap {
                if direct_heap_trust() {
                    crate::queue::ahead::is_outstanding()
                } else {
                    HEAP_PASS_UNSUBMITTED.load(Ordering::Acquire) != 0
                }
            } else {
                false
            };
            let last_sub = shadow.last_sub.load(Ordering::Acquire);
            if matches!(why, Upload::First)
                || can_direct_bufobj_write(
                    queued, dma_idle, last_copy, held, heap_blocked, last_sub, done,
                )
            {
                direct_bufobj_upload(shadow, why);
                drop(direct_guard);
                drop(made);
                return;
            }
            #[cfg(feature = "diagnostics")]
            {
                let idx = if queued != 0 {
                    4
                } else if !dma_idle {
                    5
                } else if last_copy > done {
                    6
                } else if held != 0 {
                    7
                } else if heap_blocked {
                    8
                } else {
                    9
                };
                DIRECT_STATS[idx].fetch_add(1, Ordering::Relaxed);
            }
        }
        // Adaptive dirty-page watch skip on `has_direct()` copy-queue fallbacks
        // (e.g. `2.5 MiB` `bufobj`s held on open lists and `1-2 MiB` `taken_ring`
        // buffers): serialized under `direct_guard`, updating `watch_since` ONLY
        // after staging is reserved (or 0 dirty pages confirmed) so retries stay exact.
        #[cfg(not(feature = "diagnostics"))]
        let mut fallback_watch_update: Option<u64> = None;
        #[cfg(not(feature = "diagnostics"))]
        if direct_guard.is_some()
            && matches!(why, Upload::Written)
            && shadow.readback.is_none()
            && (shadow.len as usize) >= DIRECT_WATCH_MIN_LEN
            && object_pages()
            && let Some((since, streak)) = unpack_watch_since(shadow.watch_since.load(Ordering::Relaxed))
        {
            let start = shadow.start as usize;
            let len = shadow.len as usize;
            let end = start + len;
            match crate::watch::writes_fresh(start, end) {
                Some((now, pages, true)) if since != 0 => {
                    let (spans, dirty_bytes) = if pages.iter().any(|&(_, a)| a > since) {
                        let subs = crate::watch::subpages(start, end);
                        coalesce_dirty_spans_4k(start, end, since, &pages, &subs)
                    } else {
                        (Vec::new(), 0)
                    };
                    let next_watch = pack_watch_since(now, next_watch_streak(streak, dirty_bytes, len));
                    if dirty_bytes == 0 {
                        shadow.watch_since.store(next_watch, Ordering::Relaxed);
                        if let Some(object) = &shadow.uploaded {
                            crate::bufobj::sent(object, crate::bufobj::Sent::Close, &[]);
                        } else {
                            let i = why as usize * 2;
                            OWNED_UPLOADS[i].fetch_add(1, Ordering::Relaxed);
                        }
                        drop(direct_guard);
                        drop(made);
                        return;
                    }
                    if dirty_bytes < len {
                        let mut sends = OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner());
                        match sends.staging.cut_from(dirty_bytes as u64, &mut made) {
                            Ok(piece) => {
                                let crate::staging::Piece { buffer: upload, offset, data, arena } = piece;
                                let epoch = sends.epoch;
                                let mut from = 0u64;
                                for (i, &(lo, hi)) in spans.iter().enumerate() {
                                    if i > 0 {
                                        sends.staging.shared(arena);
                                    }
                                    let span_len = (hi - lo) as u64;
                                    sends.sends.push(OwnedSend {
                                        copy: shadow.clone(),
                                        upload: upload.clone(),
                                        offset: offset + from,
                                        at: lo as u64,
                                        len: span_len,
                                        tail: 0,
                                        arena,
                                        zero_buf: false,
                                    });
                                    from += span_len;
                                }
                                shadow.queued_copies.fetch_add(spans.len() as u32, Ordering::Release);
                                OWNED_IN_FLIGHT[epoch].fetch_add(1, Ordering::AcqRel);
                                OWNED_WAITING.store(true, Ordering::Release);
                                drop(sends);
                                let _flight = OwnedFlightGuard(epoch);
                                // SAFETY: `piece` holds `dirty_bytes` mapped WC bytes pinned by `_flight`.
                                let dst_all = unsafe { std::slice::from_raw_parts_mut(data, dirty_bytes) };
                                if let Some(&(lo0, hi0)) = spans.first() {
                                    crate::safecopy::prefetch_read_nta(
                                        (shadow.start + lo0 as u64) as *const u8,
                                        hi0 - lo0,
                                    );
                                }
                                let mut off = 0usize;
                                for (idx, &(lo, hi)) in spans.iter().enumerate() {
                                    if let Some(&(nlo, nhi)) = spans.get(idx + 1) {
                                        crate::safecopy::prefetch_read_nta(
                                            (shadow.start + nlo as u64) as *const u8,
                                            nhi - nlo,
                                        );
                                    }
                                    let n = hi - lo;
                                    let dst = &mut dst_all[off..off + n];
                                    if !crate::host::read_title((shadow.start + lo as u64) as *const u8, dst) {
                                        dst.fill(0);
                                    }
                                    off += n;
                                }
                                if let Some(object) = &shadow.uploaded {
                                    crate::bufobj::sent(object, crate::bufobj::Sent::Close, dst_all);
                                } else {
                                    let i = why as usize * 2;
                                    OWNED_UPLOADS[i].fetch_add(1, Ordering::Relaxed);
                                    OWNED_UPLOADS[i + 1].fetch_add(dirty_bytes as u64, Ordering::Relaxed);
                                }
                                drop(_flight);
                                shadow.watch_since.store(next_watch, Ordering::Relaxed);
                                drop(direct_guard);
                                drop(made);
                                return;
                            }
                            Err(want) => {
                                drop(sends);
                                drop(direct_guard);
                                drop(made.take());
                                match want.make() {
                                    Some(m) => made = Some(m),
                                    None => {
                                        no_upload(shadow);
                                        return;
                                    }
                                }
                                continue;
                            }
                        }
                    }
                    fallback_watch_update = Some(next_watch);
                }
                Some((now, _, fresh)) => {
                    fallback_watch_update = Some(if fresh { pack_watch_since(now, streak) } else { 0 });
                }
                None => {
                    fallback_watch_update = Some(WATCH_UNAVAILABLE);
                }
            }
        }
        // Strict lock order: `shadow.sent` before `OWNED_SENDS` (never nested with `direct_lock`).
        let mut sent_guard = by_pages.then(|| shadow.sent.lock().unwrap_or_else(|e| e.into_inner()));
        let use_crc = shadow_crc_skip();
        if let Some(ref mut guard) = sent_guard
            && !matches!(**guard, SentPages::Whole)
            && use_crc
        {
            if matches!(**guard, SentPages::Empty | SentPages::Fingerprints(_)) {
                **guard = SentPages::Crc(changed_crc::Last::default());
            }
            let SentPages::Crc(last) = &mut **guard else { unreachable!() };
            let diff = last.diff_chunks(shadow.len as usize, |at, dst| {
                if !crate::host::read_title((shadow.start + at as u64) as *const u8, dst) {
                    dst.fill(0);
                }
            });
            if diff.runs.is_empty() {
                last.commit(diff.next_sums);
                if let Some(object) = &shadow.uploaded {
                    crate::bufobj::sent(object, crate::bufobj::Sent::Close, &[]);
                }
                drop(sent_guard);
                drop(made);
                return;
            }
            let total = diff.bytes.len() as u64;
            let mut sends = OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner());
            match sends.staging.cut_from(total, &mut made) {
                Ok(piece) => {
                    let crate::staging::Piece { buffer: upload, offset, data, arena } = piece;
                    let epoch = sends.epoch;
                    let mut from = 0u64;
                    for (i, &(at, len)) in diff.runs.iter().enumerate() {
                        if i > 0 {
                            sends.staging.shared(arena);
                        }
                        sends.sends.push(OwnedSend {
                            copy: shadow.clone(),
                            upload: upload.clone(),
                            offset: offset + from,
                            at,
                            len,
                            tail: 0,
                            arena,
                            zero_buf: false,
                        });
                        from += len;
                    }
                    OWNED_IN_FLIGHT[epoch].fetch_add(1, Ordering::AcqRel);
                    OWNED_WAITING.store(true, Ordering::Release);
                    drop(sends);
                    let _flight = OwnedFlightGuard(epoch);
                    // SAFETY: `piece` holds `total == diff.bytes.len()` bytes of mapped upload memory;
                    // `OwnedFlightGuard` keeps `owned_sends()` from submitting until this copy finishes.
                    unsafe {
                        copy_to_wc(diff.bytes.as_ptr(), data, diff.bytes.len());
                    }
                    drop(_flight);
                    last.commit(diff.next_sums);
                    if let Some(object) = &shadow.uploaded {
                        crate::bufobj::sent(object, crate::bufobj::Sent::Close, &diff.bytes);
                    }
                    drop(sent_guard);
                    drop(made);
                    return;
                }
                Err(want) => {
                    last.rollback(diff.prev_sums);
                    drop(sends);
                    drop(sent_guard);
                    drop(made.take());
                    match want.make() {
                        Some(m) => made = Some(m),
                        None => {
                            no_upload(shadow);
                            return;
                        }
                    }
                }
            }
            continue;
        }
        if let Some(ref mut guard) = sent_guard
            && let SentPages::Fingerprints(prints) = &mut **guard
        {
            let (runs, bytes, updates) = changed_pages(shadow, prints);
            if runs.is_empty() {
                if let Some(object) = &shadow.uploaded {
                    crate::bufobj::sent(object, crate::bufobj::Sent::Close, &[]);
                }
                drop(sent_guard);
                drop(made);
                return;
            }
            let total = bytes.len() as u64;
            let mut sends = OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner());
            match sends.staging.cut_from(total, &mut made) {
                Ok(piece) => {
                    let crate::staging::Piece { buffer: upload, offset, data, arena } = piece;
                    let epoch = sends.epoch;
                    let mut from = 0u64;
                    for (i, &(at, len)) in runs.iter().enumerate() {
                        if i > 0 {
                            sends.staging.shared(arena);
                        }
                        sends.sends.push(OwnedSend {
                            copy: shadow.clone(),
                            upload: upload.clone(),
                            offset: offset + from,
                            at,
                            len,
                            tail: 0,
                            arena,
                            zero_buf: false,
                        });
                        from += len;
                    }
                    OWNED_IN_FLIGHT[epoch].fetch_add(1, Ordering::AcqRel);
                    OWNED_WAITING.store(true, Ordering::Release);
                    // Drop `OWNED_SENDS` BEFORE WC memcpy / fingerprint updates / `bufobj::sent`!
                    drop(sends);
                    let _flight = OwnedFlightGuard(epoch);
                    // SAFETY: `piece` holds `total == bytes.len()` bytes of mapped upload memory;
                    // `OwnedFlightGuard` keeps `owned_sends()` from submitting until this copy finishes.
                    unsafe {
                        copy_to_wc(bytes.as_ptr(), data, bytes.len());
                    }
                    drop(_flight);
                    for (idx, fp) in updates {
                        if idx < prints.len() {
                            prints[idx] = fp;
                        }
                    }
                    if let Some(object) = &shadow.uploaded {
                        crate::bufobj::sent(object, crate::bufobj::Sent::Close, &bytes);
                    }
                    drop(sent_guard);
                    drop(made);
                    return;
                }
                Err(want) => {
                    drop(sends);
                    drop(sent_guard);
                    drop(made.take());
                    match want.make() {
                        Some(m) => made = Some(m),
                        None => {
                            no_upload(shadow);
                            return;
                        }
                    }
                }
            }
            continue;
        }
        let mut sends = OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner());
        match sends.staging.cut_from(shadow.len, &mut made) {
            Ok(piece) => {
                if shadow.has_direct() {
                    shadow.queued_copies.fetch_add(1, Ordering::Release);
                }
                let (epoch, data, copy_len) = reserve_owned_upload(&mut sends, piece, shadow, shadow.len);
                // Drop `OWNED_SENDS` IMMEDIATELY after reserving the upload slot so `larp-submit`
                // and sibling uploaders never wait on `read_title` / WC memcpy / hashing!
                drop(sends);
                let legacy_seed = sent_guard
                    .as_deref_mut()
                    .filter(|s| !use_crc && !matches!(**s, SentPages::Whole));
                fill_owned_upload(epoch, data, shadow, why, copy_len, legacy_seed);
                #[cfg(not(feature = "diagnostics"))]
                if let Some(next_watch) = fallback_watch_update {
                    shadow.watch_since.store(next_watch, Ordering::Relaxed);
                }
                drop(sent_guard);
                drop(direct_guard);
                // (Made for another length: dropped unlocked.)
                drop(made);
                return;
            }
            Err(want) => {
                drop(sends);
                drop(sent_guard);
                drop(direct_guard);
                drop(made.take());
                match want.make() {
                    Some(m) => made = Some(m),
                    None => {
                        no_upload(shadow);
                        return;
                    }
                }
            }
        }
    }
}

/// No upload memory could be made for the copy `shadow`'s upload: its bytes
/// did not go up (counted; said once).
fn no_upload(shadow: &Shadow) {
    if shadow.uploaded.is_some() {
        crate::bufobj::no_upload();
    } else if OWNED_UPLOADS[4].fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::warn!(
            start = format_args!("{:#x}", shadow.start),
            len = shadow.len,
            "taken buffer: its bytes could not go up to its copy, no upload buffer"
        );
    }
}

/// What stands for an uploaded copy whose first upload cannot be made
/// (`lookup`, `#5119`). Committed/zeroed copies stand as-is; unzeroed placed
/// copies are released first and replaced with a guaranteed-zeroed committed
/// buffer (never publishing stale recycled card-heap bytes).
fn in_place_of_unfilled<T>(
    copy: T,
    unzeroed: bool,
    zeroed: impl FnOnce() -> Option<T>,
    let_go: impl FnOnce(T),
) -> Option<T> {
    if !unzeroed {
        return Some(copy);
    }
    let_go(copy);
    zeroed()
}

/// The bytes of a buffer of `width` bytes that an upload of `len` bytes to
/// its start leaves unwritten.
fn unfilled_tail(width: u64, len: u64) -> u64 {
    width.saturating_sub(len)
}

/// Enqueues `piece` in [`OWNED_SENDS`] and increments `OWNED_IN_FLIGHT[epoch]`
/// so the caller can drop `OWNED_SENDS` immediately and perform the title read,
/// WC memcpy, and hashing completely unlocked in [`fill_owned_upload`].
fn reserve_owned_upload(
    sends: &mut Sends,
    piece: crate::staging::Piece,
    shadow: &Arc<Shadow>,
    copy_len: u64,
) -> (usize, *mut u8, u64) {
    let copy_len = copy_len.max(shadow.len);
    let crate::staging::Piece { buffer: upload, offset, data, arena } = piece;
    // Once on first upload of a non-slab unzeroed placed copy, zero its full
    // 64 KiB-rounded tail via `Host::zeros()` (`#5119`).
    let first_tail = shadow.unzeroed && !shadow.is_slab() && !shadow.tail_zeroed.swap(true, Ordering::Relaxed);
    let tail = if first_tail { unfilled_tail(shadow.host_shape().0, copy_len) } else { 0 };
    let epoch = sends.epoch;
    sends.sends.push(OwnedSend { copy: shadow.clone(), upload, offset, at: 0, len: copy_len, tail, arena, zero_buf: false });
    OWNED_IN_FLIGHT[epoch].fetch_add(1, Ordering::AcqRel);
    OWNED_WAITING.store(true, Ordering::Release);
    (epoch, data, copy_len)
}

/// Fills a staging slice reserved by [`reserve_owned_upload`] completely OUTSIDE
/// [`OWNED_SENDS`]. `OwnedFlightGuard` guarantees `owned_sends()` waits for this
/// copy before handing the arena to `ExecuteCommandLists`.
fn fill_owned_upload(
    epoch: usize,
    data: *mut u8,
    shadow: &Arc<Shadow>,
    why: Upload,
    copy_len: u64,
    sent: Option<&mut SentPages>,
) {
    let _flight = OwnedFlightGuard(epoch);
    let len = shadow.len;
    // SAFETY: the upload memory's mapping, `copy_len` bytes at least; pinned
    // until `_flight` drops and `owned_sends()` finishes waiting on `epoch`.
    let full = unsafe { std::slice::from_raw_parts_mut(data, copy_len as usize) };
    let (into, tail) = full.split_at_mut(len as usize);
    if !tail.is_empty() {
        tail.fill(0);
    }
    match &shadow.uploaded {
        Some(object) => {
            let why = match why {
                Upload::First => crate::bufobj::Sent::First,
                Upload::Written | Upload::Readback => crate::bufobj::Sent::Close,
            };
            // Diagnostics builds' check hashes what goes up, and `LARP_OBJECT_PAGES`
            // seeds per-4KiB fingerprints: read beside so we never read back from
            // write-combined upload memory.
            #[cfg(feature = "diagnostics")]
            {
                let _ = sent;
                let mut beside = vec![0u8; len as usize];
                if !crate::host::read_title(shadow.start as *const u8, &mut beside) {
                    beside.fill(0);
                }
                // SAFETY: `beside` and `into` are distinct slices of identical length `len`.
                unsafe {
                    copy_to_wc(beside.as_ptr(), into.as_mut_ptr(), beside.len());
                }
                drop(_flight);
                crate::bufobj::sent(object, why, &beside);
            }
            #[cfg(not(feature = "diagnostics"))]
            if let Some(sent_slot) = sent {
                let mut beside = vec![0u8; len as usize];
                if !crate::host::read_title(shadow.start as *const u8, &mut beside) {
                    beside.fill(0);
                }
                // SAFETY: `beside` and `into` are distinct slices of identical length `len`.
                unsafe {
                    copy_to_wc(beside.as_ptr(), into.as_mut_ptr(), beside.len());
                }
                drop(_flight);
                *sent_slot = SentPages::Fingerprints(beside.chunks(SENT_PAGE).map(fingerprint).collect());
                crate::bufobj::sent(object, why, &beside);
            } else {
                if !crate::host::read_title(shadow.start as *const u8, into) {
                    into.fill(0);
                }
                crate::bufobj::sent(object, why, into);
            }
        }
        None => {
            // A readback object: what goes up is what the layer left on the
            // card, hashed beside (the upload memory is write-combined).
            if let Some(rb) = &shadow.readback {
                let mut beside = vec![0u8; len as usize];
                crate::copyback::readbacks::upload_snapshot(rb, &mut beside);
                // SAFETY: `beside` and `into` are distinct slices of identical length `len`.
                unsafe {
                    copy_to_wc(beside.as_ptr(), into.as_mut_ptr(), beside.len());
                }
                drop(_flight);
            } else if !crate::host::read_title(shadow.start as *const u8, into) {
                // A page not readable reads as zeros.
                into.fill(0);
            }
            if !matches!(why, Upload::Readback) {
                let i = why as usize * 2;
                OWNED_UPLOADS[i].fetch_add(1, Ordering::Relaxed);
                OWNED_UPLOADS[i + 1].fetch_add(len, Ordering::Relaxed);
            }
        }
    }
}

/// Whether uploads of taken buffers or buffer objects wait for a
/// submission ([`owned_sends`]).
pub(crate) fn owned_sends_waiting() -> bool {
    OWNED_WAITING.load(Ordering::Acquire)
}

/// The uploads waiting, in the order they were made, taken by submission
/// `number`: the caller copies each ahead of the submission's lists and
/// retires the upload buffers of their own once they are on the queue. The
/// arenas they were cut from are used again once that submission has
/// finished.
pub(crate) fn owned_sends(number: u64) -> Vec<OwnedSend> {
    let (sends, drain_epoch) = {
        let mut s = OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner());
        OWNED_WAITING.store(false, Ordering::Release);
        let drain_epoch = s.epoch;
        s.epoch ^= 1;
        let sends = std::mem::take(&mut s.sends);
        for send in &sends {
            s.staging.taken(send.arena, number);
            if send.copy.has_direct() {
                if send.copy.is_slab() || send.copy.readback().is_some() {
                    // Slab/readback fallback copies run on the graphics queue (`PreBatch`).
                    send.copy.last_copy_sub.fetch_max(number, Ordering::AcqRel);
                    send.copy.note_unfenced_submitted(number);
                } else {
                    // Standalone fallback copies run on `copy_queue`: block direct
                    // writes until `note_copy_fence` publishes the signaled copy
                    // fence value and `copy_completed_at_least` reports completion.
                    send.copy.last_copy_fence.store(u64::MAX, Ordering::SeqCst);
                }
                let prev = send.copy.queued_copies.fetch_sub(1, Ordering::AcqRel);
                debug_assert!(prev > 0, "direct shadow queued_copies underflow");
            }
        }
        (sends, drain_epoch)
    };
    wait_owned_epoch(drain_epoch);
    sends
}

#[cfg(test)]
fn insert_entry<S>(
    map: &mut BTreeMap<(u64, usize), Entry<S>>,
    key: (u64, usize),
    entry: Entry<S>,
    told: &mut u64,
    stale: &mut Vec<S>,
) {
    if let Some(old) = map.insert(key, entry) {
        *told = (*told).max(old.end);
        stale.extend(old.shadow);
    }
}

/// Lets go of a host copy via kind-aware retirement (`W12A-5a`, `47-clancy-larp 58d6dbf`):
/// when opted in (`LARP_RETIRE_HOLD_HEAPS=1` / `LARP_RETIRE_HOLD=1`), waits for every
/// live command list; default OFF on all vendors (straight to `retire_release` / `larp-reaper`).
pub(crate) fn retire_copy(shadow: Arc<Shadow>) {
    let bytes = if Arc::strong_count(&shadow) == 1 { shadow.len as usize } else { 0 };
    crate::host::retire_as_release(crate::host::Retiring::CopyHeap, bytes, shadow);
}

#[cfg(test)]
fn unregister_from<'a, S: 'a>(
    lock: impl FnOnce() -> std::sync::RwLockWriteGuard<'a, BTreeMap<(u64, usize), Entry<S>>>,
    resource: usize,
    start: u64,
    on_change: impl FnOnce(u64, u64),
    retire: impl FnOnce(S),
) {
    let gone = {
        let mut map = lock();
        // Another buffer or a window answers for its range from now on (told
        // under the lock).
        map.remove(&(start, resource)).and_then(|entry| {
            on_change(start, entry.end);
            entry.shadow
        })
    };
    if let Some(shadow) = gone {
        retire(shadow);
    }
}

/// Drops and retires the host copy of an orphaned old alias-pool buffer
/// (`03-gimzzy 70206f3`, `LARP_OLD_POOL`) without unregistering its title entry.
pub(crate) fn drop_host_copy(start: u64, resource: usize) -> bool {
    let (gone, drained) = {
        let mut map = buffers_write();
        let target = map.get(&(start, resource)).and_then(|entry| {
            if entry.taken || entry.object.is_some() {
                return None;
            }
            entry.shadow.as_ref().map(|s| (entry.end, s.clone()))
        });
        let gone = if let Some((end, shadow)) = target {
            map.set_entry_shadow((start, resource), end, None, true);
            crate::descriptor::stage::changed(start, end);
            if let Some(rb) = shadow.readback() {
                rb.invalidate_copy();
            }
            Some(shadow)
        } else {
            None
        };
        let drained = map.reclaim_dir_retired(false);
        (gone, drained)
    };
    reap_dir_retired(drained);
    if let Some(shadow) = gone {
        retire_copy(shadow);
        true
    } else {
        false
    }
}

/// The title released it; lists that still hold its copy keep it alive, and
/// any copy still stored in the table is retired outside `BUFFERS.write()`.
pub(crate) fn unregister(resource: usize, start: u64) {
    let (gone, drained) = {
        let mut map = buffers_write();
        let gone = map.remove(&(start, resource)).and_then(|entry| {
            crate::descriptor::stage::changed(start, entry.end);
            if let Some(rb) = entry.shadow.as_ref().and_then(|s| s.readback()) {
                rb.invalidate_copy();
            }
            entry.shadow
        });
        let drained = map.reclaim_dir_retired(false);
        (gone, drained)
    };
    reap_dir_retired(drained);
    if let Some(shadow) = gone {
        retire_copy(shadow);
    }
}

/// Whether `buffer` is the copy of a title buffer that holds `address`. Makes
/// none (`02-larpcity #6070`).
pub(crate) fn copies(address: u64, buffer: &ID3D12Resource) -> bool {
    buffers()
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .any(|(_, e)| e.end > address && e.shadow.as_ref().is_some_and(|s| s.buffer == *buffer))
}

/// The title buffer holding `address`, as (start, length), without making
/// its copy (diagnostics: which buffer a dropped program's root view names).
#[cfg(feature = "diagnostics")]
pub(crate) fn extent(address: u64) -> Option<(u64, u64)> {
    buffers()
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end > address)
        .map(|(k, e)| (k.0, e.end - k.0))
}

/// Outcome of [`existing_copies`] for scoped `D3D12_BUFFER_BARRIER` / UAV barrier emission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExistingCopies {
    /// Range resolved cleanly to `1..=8` existing host `Shadow`s pushed into `out`.
    Scoped(usize),
    /// Range is enclosed by a registered title buffer and has NO existing host GPU
    /// shadow/window backing any overlapping slice yet (no host barrier needed).
    NoneBacked,
    /// Range is unregistered, has an out-of-class buffer object, spans `> 8` host
    /// buffers, or touches arena memory not covered by a single piece: emit a global barrier.
    Fallback,
}

/// Safety ceiling for scoped multi-copy buffer barriers (`V3-4.4`): lifted from
/// the old 32-copy hard cap so large overlapping ranges spill cleanly into the
/// reusable TLS scratch `Vec` instead of degrading to `D3D12_GLOBAL_BARRIER`.
const MAX_SCOPED_BARRIER_COPIES: usize = 4096;
/// Cap on how many `Arc<Shadow>`s a single `BARRIER_COPY_CACHE` entry pins.
const MAX_CACHED_MULTI_COPIES: usize = 64;

static BARRIER_COPY_CACHE_ENABLED: AtomicU8 = AtomicU8::new(0);

#[cold]
#[inline(never)]
fn init_barrier_copy_cache_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| {
        let on = !std::env::var("LARP_BARRIER_COPY_CACHE")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"));
        tracing::info!(
            on,
            max_copies = MAX_SCOPED_BARRIER_COPIES,
            "shadow: TLS multi-copy barrier cache & 32-copy scoped cap (LARP_BARRIER_COPY_CACHE)"
        );
        on
    });
    BARRIER_COPY_CACHE_ENABLED.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// V2 Loop 1 (`LARP_BARRIER_COPY_CACHE`, default ON; `0`/`off`/`false` disables):
/// lock-free 1024×2-way TLS cache for `shadow::existing_copies`, validated by
/// `CACHE_EPOCHS` (`opened`, `opened_removed`, `loose_gen`) plus `OPENED_RING`.
#[inline(always)]
fn barrier_copy_cache_enabled() -> bool {
    match BARRIER_COPY_CACHE_ENABLED.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_barrier_copy_cache_enabled(),
    }
}

/// 1024 sets × 2 ways = 2048 entries (covers all distinct barriered
/// buffers per frame with 2-way conflict immunity and O(1) lookup).
const BARRIER_CACHE_SETS: usize = 1024;

#[derive(Default)]
enum CachedCopies<S = Arc<Shadow>> {
    #[default]
    Empty,
    Single(S),
    /// Boxed thin pointer keeps `CachedCopies<Arc<Shadow>>` at 16 B (down from 32 B)
    /// so both ways' tags, metadata, and way-0 payload fit inside CL0 (`0..64 B`) of
    /// [`BarrierCacheSet`].
    Multi(Box<Vec<S>>),
    NoneBacked,
    Fallback,
}

/// 64-byte-aligned SoA 2-way set (`128 B` = 2 cache lines exact):
/// - CL0 (`0..64 B`): `address[2]`, `len[2]`, `verified_lo[2]`, `epoch[2]`, `lru`,
///   `has_arcs`, and `copy0` (every way-0 hit and every miss touches 1 cache line!).
/// - CL1 (`64..128 B`): `copy1` (adjacent line for way-1 hits).
#[repr(C, align(64))]
struct BarrierCacheSet<S = Arc<Shadow>> {
    address: [u64; 2],
    len: [u64; 2],
    verified_lo: [u32; 2],
    epoch: [u16; 2],
    lru: u8,
    has_arcs: bool,
    _pad: [u8; 2],
    copy0: CachedCopies<S>,
    copy1: CachedCopies<S>,
}

impl<S> Default for BarrierCacheSet<S> {
    fn default() -> Self {
        Self {
            address: [0; 2],
            len: [0; 2],
            verified_lo: [0; 2],
            epoch: [0; 2],
            lru: 0,
            has_arcs: false,
            _pad: [0; 2],
            copy0: CachedCopies::Empty,
            copy1: CachedCopies::Empty,
        }
    }
}

impl<S> BarrierCacheSet<S> {
    #[cold]
    #[inline(never)]
    fn revalidate(&mut self, way: usize, opened: u64, address: u64, len: u64) -> bool {
        let verified_opened = (opened & !0xFFFF_FFFFu64) | u64::from(self.verified_lo[way]);
        if opened_deltas_disjoint(verified_opened, opened, address, address.saturating_add(len)) {
            self.verified_lo[way] = opened as u32;
            true
        } else {
            self.epoch[way] = 0;
            if way == 0 {
                self.copy0 = CachedCopies::Empty;
            } else {
                self.copy1 = CachedCopies::Empty;
            }
            false
        }
    }
}

struct BarrierCopyCache<S = Arc<Shadow>> {
    opened: u64,
    opened_removed: u64,
    loose_gen: u64,
    epoch: u16,
    sets: Option<Box<[BarrierCacheSet<S>]>>,
    /// Set indices currently holding at least one `Single`/`Multi` entry
    /// so `sync_slow()` drops stale `Arc`s promptly without scanning all 1024 sets.
    arc_sets: Vec<u16>,
}

impl<S> BarrierCopyCache<S> {
    const fn new() -> Self {
        Self {
            opened: u64::MAX,
            opened_removed: u64::MAX,
            loose_gen: u64::MAX,
            epoch: 0,
            sets: None,
            arc_sets: Vec::new(),
        }
    }

    #[inline(always)]
    fn set_idx(address: u64, len: u64) -> usize {
        let h = address
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ len.wrapping_mul(0xBF58_476D_1CE4_E5B9).rotate_left(27);
        ((h >> 54) as usize) & (BARRIER_CACHE_SETS - 1)
    }

    #[inline]
    fn sets_mut(&mut self) -> &mut [BarrierCacheSet<S>] {
        self.sets.get_or_insert_with(|| {
            std::iter::repeat_with(BarrierCacheSet::default)
                .take(BARRIER_CACHE_SETS)
                .collect::<Vec<_>>()
                .into_boxed_slice()
        })
    }

    #[inline(always)]
    fn sync(&mut self, opened: u64, opened_removed: u64, loose_gen: u64) {
        if ((self.opened ^ opened) | (self.opened_removed ^ opened_removed) | (self.loose_gen ^ loose_gen)) != 0 {
            self.sync_slow(opened, opened_removed, loose_gen);
        }
    }

    #[cold]
    #[inline(never)]
    fn sync_slow(&mut self, opened: u64, opened_removed: u64, loose_gen: u64) {
        if self.opened_removed != opened_removed
            || self.loose_gen != loose_gen
            || (opened >> 32) != (self.opened >> 32)
            || opened.wrapping_sub(self.opened) > OPENED_DELTA_CAP as u64
        {
            self.opened = opened;
            self.opened_removed = opened_removed;
            self.loose_gen = loose_gen;
            if let Some(sets) = self.sets.as_deref_mut() {
                for &idx in &self.arc_sets {
                    let s = &mut sets[usize::from(idx)];
                    s.copy0 = CachedCopies::Empty;
                    s.copy1 = CachedCopies::Empty;
                    s.has_arcs = false;
                }
            }
            self.arc_sets.clear();
            self.epoch = self.epoch.wrapping_add(1);
            if self.epoch == 0 {
                self.epoch = 1;
                if let Some(sets) = self.sets.as_deref_mut() {
                    for s in sets.iter_mut() {
                        s.epoch = [0, 0];
                    }
                }
            }
        } else if self.opened != opened {
            // Pure-insert / shadow-fill deltas <= OPENED_DELTA_CAP within the same
            // 32-bit `opened` high word: preserve cached slots and selectively
            // validate each accessed slot against `OPENED_RING`.
            self.opened = opened;
        }
    }

    #[inline(always)]
    fn lookup_with(
        &mut self,
        opened: u64,
        opened_removed: u64,
        loose_gen: u64,
        address: u64,
        len: u64,
        on_copy: &mut impl FnMut(&S),
    ) -> Option<ExistingCopies> {
        self.sync(opened, opened_removed, loose_gen);
        let sets = self.sets.as_deref_mut()?;
        let ep = self.epoch;
        let s = &mut sets[Self::set_idx(address, len)];
        let way = if s.epoch[0] == ep && s.address[0] == address && s.len[0] == len {
            0
        } else if s.epoch[1] == ep && s.address[1] == address && s.len[1] == len {
            1
        } else {
            return None;
        };
        if s.verified_lo[way] != opened as u32 && !s.revalidate(way, opened, address, len) {
            return None;
        }
        let next_lru = (way ^ 1) as u8;
        if s.lru != next_lru {
            s.lru = next_lru;
        }
        let copies = if way == 0 { &s.copy0 } else { &s.copy1 };
        Some(match copies {
            CachedCopies::Single(shadow) => {
                on_copy(shadow);
                ExistingCopies::Scoped(1)
            }
            CachedCopies::Multi(list) => {
                for shadow in list.as_slice() {
                    on_copy(shadow);
                }
                ExistingCopies::Scoped(list.len())
            }
            CachedCopies::NoneBacked => ExistingCopies::NoneBacked,
            CachedCopies::Fallback => ExistingCopies::Fallback,
            CachedCopies::Empty => return None,
        })
    }

    fn insert(
        &mut self,
        opened: u64,
        opened_removed: u64,
        loose_gen: u64,
        address: u64,
        len: u64,
        copies: CachedCopies<S>,
    ) {
        self.sync(opened, opened_removed, loose_gen);
        let holds_arc = matches!(copies, CachedCopies::Single(_) | CachedCopies::Multi(_));
        let ep = self.epoch;
        let set_i = Self::set_idx(address, len);
        let sets = self.sets_mut();
        let s = &mut sets[set_i];
        let way = if s.epoch[0] == ep && s.address[0] == address && s.len[0] == len {
            0
        } else if s.epoch[1] == ep && s.address[1] == address && s.len[1] == len {
            1
        } else if s.epoch[0] != ep {
            0
        } else if s.epoch[1] != ep {
            1
        } else {
            (s.lru & 1) as usize
        };
        s.address[way] = address;
        s.len[way] = len;
        s.verified_lo[way] = opened as u32;
        s.epoch[way] = ep;
        if way == 0 {
            s.copy0 = copies;
        } else {
            s.copy1 = copies;
        }
        s.lru = (way ^ 1) as u8;
        if holds_arc && !s.has_arcs {
            s.has_arcs = true;
            self.arc_sets.push(set_i as u16);
        }
    }
}

struct BarrierCopyCacheSlot(std::cell::UnsafeCell<BarrierCopyCache>);

impl Drop for BarrierCopyCacheSlot {
    fn drop(&mut self) {
        BARRIER_COPY_CACHE_PTR.set(std::ptr::without_provenance_mut(TLS_CACHE_DESTROYED_ADDR));
    }
}

thread_local! {
    /// Destructor-free `const`-TLS pointer to this thread's [`BarrierCopyCache`]
    /// (null = uninit, addr 1 = destroyed), eliminating out-of-line `LocalKey::with`
    /// closures and `constant$0` checks inside `existing_copies_with`.
    static BARRIER_COPY_CACHE_PTR: std::cell::Cell<*mut BarrierCopyCache> =
        const { std::cell::Cell::new(std::ptr::null_mut()) };
    static BARRIER_COPY_CACHE: BarrierCopyCacheSlot =
        const { BarrierCopyCacheSlot(std::cell::UnsafeCell::new(BarrierCopyCache::new())) };
}

#[cold]
#[inline(never)]
fn barrier_copy_cache_ptr_slow(cached: *mut BarrierCopyCache) -> Option<*mut BarrierCopyCache> {
    if cached.addr() == TLS_CACHE_DESTROYED_ADDR {
        return None;
    }
    let ptr = BARRIER_COPY_CACHE.try_with(|slot| slot.0.get()).ok()?;
    BARRIER_COPY_CACHE_PTR.set(ptr);
    Some(ptr)
}

#[inline(always)]
fn barrier_copy_cache_ptr() -> Option<*mut BarrierCopyCache> {
    let cached = BARRIER_COPY_CACHE_PTR.get();
    if cached.addr() > TLS_CACHE_DESTROYED_ADDR {
        Some(cached)
    } else {
        barrier_copy_cache_ptr_slow(cached)
    }
}

/// Non-generic insertion helper so `existing_copies_with` shares one cold
/// epoch-checked insert path instead of 5 monomorphized `LocalKey::with` closures.
///
/// # Safety
/// `ptr` must be the calling thread's live `BarrierCopyCache` with no active borrow.
#[cold]
#[inline(never)]
unsafe fn barrier_cache_insert(
    ptr: *mut BarrierCopyCache,
    o: u64,
    rem: u64,
    lg: u64,
    address: u64,
    len: u64,
    copies: CachedCopies,
) {
    if cache_epochs_match(o, rem, lg) {
        // SAFETY: upheld by caller.
        unsafe { &mut *ptr }.insert(o, rem, lg, address, len, copies);
    }
}

/// Pure B-tree overlap scan used by [`existing_copies`] (and unit-tested directly).
/// Returns `Some(enclosed)` when all overlapping entries are in-class and unique
/// shadows fit within `max`, or `None` when the caller must fall back to a global barrier.
#[cfg(test)]
fn collect_overlapping_entries<S: Clone>(
    map: &BTreeMap<(u64, usize), Entry<S>>,
    address: u64,
    end: u64,
    max: usize,
    same_res: impl Fn(&S, &S) -> bool,
    out: &mut Vec<S>,
) -> Option<bool> {
    let mut enclosed = false;
    let mut push = |s: &S| -> bool {
        if out.iter().any(|existing| same_res(existing, s)) {
            return true;
        }
        if out.len() >= max {
            return false;
        }
        out.push(s.clone());
        true
    };
    for (_, e) in map.range(..=(address, usize::MAX)).rev().take(64) {
        if e.end <= address {
            continue;
        }
        if e.object.as_ref().is_some_and(|o| !o.in_class()) {
            out.clear();
            return None;
        }
        if let Some(s) = &e.shadow
            && !push(s)
        {
            out.clear();
            return None;
        }
        if e.end >= end {
            enclosed = true;
        }
    }
    for (_, e) in map.range((
        std::ops::Bound::Excluded((address, usize::MAX)),
        std::ops::Bound::Excluded((end, 0)),
    )) {
        if e.object.as_ref().is_some_and(|o| !o.in_class()) {
            out.clear();
            return None;
        }
        if let Some(s) = &e.shadow
            && !push(s)
        {
            out.clear();
            return None;
        }
    }
    Some(enclosed)
}

/// Fast overlap scan over [`BuffersTable`]: stops the reverse B-tree walk once
/// `key.0 + WIDE_THRESHOLD <= address` (1–3 steps) and checks any wide entries
/// below that cutoff via `table.wide` + `wide_max_end`.
fn collect_overlapping_table<S: Clone + 'static>(
    table: &BuffersTable<S>,
    address: u64,
    end: u64,
    max: usize,
    same_res: impl Fn(&S, &S) -> bool,
    out: &mut Vec<S>,
) -> Option<bool> {
    let mut enclosed = false;
    let mut push = |s: &S| -> bool {
        if out.iter().any(|existing| same_res(existing, s)) {
            return true;
        }
        if out.len() >= max {
            return false;
        }
        out.push(s.clone());
        true
    };
    let mut stopped_key: Option<(u64, usize)> = None;
    for (k, e) in table.map.range(..=(address, usize::MAX)).rev() {
        if k.0.saturating_add(WIDE_THRESHOLD) <= address {
            stopped_key = Some(*k);
            break;
        }
        if e.end <= address {
            continue;
        }
        if e.object.as_ref().is_some_and(|o| !o.in_class()) {
            out.clear();
            return None;
        }
        if let Some(s) = &e.shadow
            && !push(s)
        {
            out.clear();
            return None;
        }
        if e.end >= end {
            enclosed = true;
        }
    }
    if let Some(stop_k) = stopped_key {
        let mut i = table.wide.partition_point(|w| (w.start, w.resource) <= stop_k);
        while i > 0 && table.wide_max_end[i - 1] > address {
            i -= 1;
            let w = &table.wide[i];
            if w.end <= address {
                continue;
            }
            if w.object.as_ref().is_some_and(|o| !o.in_class()) {
                out.clear();
                return None;
            }
            if let Some(s) = &w.shadow
                && !push(s)
            {
                out.clear();
                return None;
            }
            if w.end >= end {
                enclosed = true;
            }
        }
    }
    for (_, e) in table.map.range((
        std::ops::Bound::Excluded((address, usize::MAX)),
        std::ops::Bound::Excluded((end, 0)),
    )) {
        if e.object.as_ref().is_some_and(|o| !o.in_class()) {
            out.clear();
            return None;
        }
        if let Some(s) = &e.shadow
            && !push(s)
        {
            out.clear();
            return None;
        }
    }
    Some(enclosed)
}

/// Non-generic cold miss tail for [`existing_copies_with`], keeping every
/// monomorphized caller (`barriers.rs`, `list.rs`, `existing_copies`) compact
/// in L1I / OpCache while sharing one implementation of the radix/BTree/LOOSE scan.
#[cold]
#[inline(never)]
fn existing_copies_miss(
    address: u64,
    len: u64,
    end: u64,
    cache_key: Option<(*mut BarrierCopyCache, u64, u64, u64)>,
    scratch: &mut Vec<Arc<Shadow>>,
    on_copy: &mut dyn FnMut(&Arc<Shadow>),
) -> ExistingCopies {
    if let Some(rc) = kept_single_copy_rc(address, end) {
        if let Some((ptr, o, rem, lg)) = cache_key {
            // SAFETY: `ptr` is this thread's live `BarrierCopyCache` with no active borrow.
            unsafe { barrier_cache_insert(ptr, o, rem, lg, address, len, CachedCopies::Single(Arc::clone(&rc))) };
        }
        on_copy(&rc);
        return ExistingCopies::Scoped(1);
    }
    scratch.clear();
    let same_raw = |a: &Arc<Shadow>, b: &Arc<Shadow>| -> bool {
        use windows::core::Interface;
        a.buffer.as_raw() == b.buffer.as_raw()
    };
    let overlap_result = if shadow_radix_enabled() {
        match collect_overlapping_fast(
            &SHADOW_DIR,
            address,
            end,
            MAX_SCOPED_BARRIER_COPIES,
            same_raw,
            scratch,
        ) {
            DirOverlap::Done(res) => res,
            DirOverlap::Retry => {
                let map = buffers();
                collect_overlapping_table(&map, address, end, MAX_SCOPED_BARRIER_COPIES, same_raw, scratch)
            }
        }
    } else {
        let map = buffers();
        collect_overlapping_table(&map, address, end, MAX_SCOPED_BARRIER_COPIES, same_raw, scratch)
    };
    let Some(found_enclosing) = overlap_result else {
        if let Some((ptr, o, rem, lg)) = cache_key {
            // SAFETY: `ptr` is this thread's live `BarrierCopyCache` with no active borrow.
            unsafe { barrier_cache_insert(ptr, o, rem, lg, address, len, CachedCopies::Fallback) };
        }
        return ExistingCopies::Fallback;
    };
    // Check loose windows only when at least one window is alive (0 in steady-state gameplay).
    if LOOSE_COUNT.load(Ordering::Acquire) > 0 {
        let lookback = loose_range_lookback();
        let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        for (k, s) in loose.range((address.saturating_sub(lookback), 0)..(end, 0)) {
            if k.0 + k.1 <= address {
                continue;
            }
            if scratch.iter().any(|existing| same_raw(existing, s)) {
                continue;
            }
            if scratch.len() >= MAX_SCOPED_BARRIER_COPIES {
                scratch.clear();
                if let Some((ptr, o, rem, lg)) = cache_key {
                    // SAFETY: `ptr` is this thread's live `BarrierCopyCache` with no active borrow.
                    unsafe { barrier_cache_insert(ptr, o, rem, lg, address, len, CachedCopies::Fallback) };
                }
                return ExistingCopies::Fallback;
            }
            scratch.push(Arc::clone(s));
        }
    }
    if !scratch.is_empty() {
        let n = scratch.len();
        if n == 1 {
            let shadow = scratch.pop().unwrap();
            on_copy(&shadow);
            if let Some((ptr, o, rem, lg)) = cache_key {
                // SAFETY: `ptr` is this thread's live `BarrierCopyCache` with no active borrow.
                unsafe { barrier_cache_insert(ptr, o, rem, lg, address, len, CachedCopies::Single(shadow)) };
            }
            return ExistingCopies::Scoped(1);
        }
        if let Some((ptr, o, rem, lg)) = cache_key
            && n <= MAX_CACHED_MULTI_COPIES
            && cache_epochs_match(o, rem, lg)
        {
            // SAFETY: `ptr` is this thread's live `BarrierCopyCache` with no active borrow.
            unsafe { &mut *ptr }.insert(o, rem, lg, address, len, CachedCopies::Multi(Box::new(scratch.clone())));
        }
        for shadow in scratch.drain(..) {
            on_copy(&shadow);
        }
        ExistingCopies::Scoped(n)
    } else if found_enclosing && !crate::pager::in_arena(address as usize, len as usize) {
        if let Some((ptr, o, rem, lg)) = cache_key {
            // SAFETY: `ptr` is this thread's live `BarrierCopyCache` with no active borrow.
            unsafe { barrier_cache_insert(ptr, o, rem, lg, address, len, CachedCopies::NoneBacked) };
        }
        ExistingCopies::NoneBacked
    } else {
        if let Some((ptr, o, rem, lg)) = cache_key {
            // SAFETY: `ptr` is this thread's live `BarrierCopyCache` with no active borrow.
            unsafe { barrier_cache_insert(ptr, o, rem, lg, address, len, CachedCopies::Fallback) };
        }
        ExistingCopies::Fallback
    }
}

/// Resolves all existing backing host [`Shadow`]s overlapping `[address, address + len)`
/// WITHOUT creating new shadows or mutating tables, invoking `on_copy` directly by
/// borrow on all fast paths (fed heap, TLS `KEPT_ANSWERS`, TLS `BARRIER_COPY_CACHE`)
/// so hot barrier calls never bounce cross-core `Arc<Shadow>` refcounts.
pub(crate) fn existing_copies_with(
    address: u64,
    len: u64,
    scratch: &mut Vec<Arc<Shadow>>,
    mut on_copy: impl FnMut(&Arc<Shadow>),
) -> ExistingCopies {
    if len == 0 {
        return ExistingCopies::Fallback;
    }
    let Some(end) = address.checked_add(len) else {
        return ExistingCopies::Fallback;
    };
    // Lock-free zero-clone fast paths first (`L0` zero-copy sub-ranges, fed graphics heap, streamed pieces, TLS caches).
    if let Some(l0) = crate::heapfeed::l0_shadow_holding(address, len) {
        on_copy(&l0);
        return ExistingCopies::Scoped(1);
    }
    if let Some(fed) = crate::heapfeed::copy_holding(address, len) {
        on_copy(fed);
        return ExistingCopies::Scoped(1);
    }
    if crate::pieces::holds(address, len) {
        if let Some(s) = crate::pieces::answer_static(address) {
            on_copy(s);
            return ExistingCopies::Scoped(1);
        }
        return match crate::pieces::answer(address) {
            Some(s) => {
                on_copy(&s);
                ExistingCopies::Scoped(1)
            }
            None => ExistingCopies::Fallback,
        };
    }
    // Check O(1) 2-way 64B-SoA `BARRIER_COPY_CACHE` before scanning the 32-entry
    // `KEPT_ANSWERS.other` list, cutting linear TLS scans on repeated barrier targets.
    let cache_key = if barrier_copy_cache_enabled()
        && let Some(ptr) = barrier_copy_cache_ptr()
    {
        let (o, rem, lg) = cache_epochs();
        // SAFETY: `ptr` is this thread's live `BarrierCopyCache`; `on_copy` callers
        // (`barriers.rs`, `list.rs`, `existing_copies`) are leaf callbacks and never
        // re-enter `BARRIER_COPY_CACHE`.
        if let Some(hit) = unsafe { &mut *ptr }.lookup_with(o, rem, lg, address, len, &mut on_copy) {
            return hit;
        }
        Some((ptr, o, rem, lg))
    } else {
        None
    };
    existing_copies_miss(address, len, end, cache_key, scratch, &mut on_copy)
}

/// Resolves all existing backing host [`Shadow`]s overlapping `[address, address + len)`
/// WITHOUT creating new shadows or mutating tables, for scoped `D3D12_BUFFER_BARRIER`
/// emission (`crate::barriers`, `crate::list`).
#[allow(dead_code)]
pub(crate) fn existing_copies(address: u64, len: u64, out: &mut Vec<Arc<Shadow>>) -> ExistingCopies {
    out.clear();
    let mut scratch = Vec::new();
    existing_copies_with(address, len, &mut scratch, |s| out.push(Arc::clone(s)))
}

/// Resolves the single existing backing host [`Shadow`] covering the entire
/// `[address, address + len)` range WITHOUT creating a new shadow or mutating
/// tables, for scoped `D3D12_BUFFER_BARRIER` emission (`crate::barriers`).
/// Returns `None` if the range is untracked, spans multiple buffers, or may
/// alias another inner registered buffer (caller falls back to a global barrier).
pub(crate) fn existing_single_copy(address: u64, len: u64) -> Option<Arc<Shadow>> {
    if len == 0 {
        return None;
    }
    let end = address.checked_add(len)?;
    // Lock-free fast paths first (`L0` zero-copy sub-ranges, fed graphics heap and streamed pieces) so
    // hot BarrierX buffer lookups avoid taking `KEPT` or `BUFFERS` locks.
    if let Some(l0) = crate::heapfeed::l0_shadow_holding(address, len) {
        return Some(l0);
    }
    if let Some(fed) = crate::heapfeed::copy_holding(address, len) {
        return Some(Arc::clone(fed));
    }
    if crate::pieces::holds(address, len) {
        return crate::pieces::answer(address);
    }
    if let Some(copy) = kept_single_copy(address, end) {
        return Some(copy);
    }
    if let Some(res) = radix_lookup(address, end) {
        match res {
            radix::FastLookup::Hit { copy, has_object: false, is_direct: true }
                if (address >> radix::GRANULE_LOG2) == ((end - 1) >> radix::GRANULE_LOG2) =>
            {
                return Some(copy);
            }
            radix::FastLookup::Miss { .. } => return None,
            _ => {}
        }
    }
    let map = buffers();
    let (_key, entry, from, until) = holding_span(&map, address, end)?;
    if from > address || end > until {
        return None;
    }
    let shadow = entry.shadow().as_ref()?;
    if entry.object().as_ref().is_some_and(|o| !o.in_class()) {
        return None;
    }
    Some(Arc::clone(shadow))
}

/// Invalidates per-thread `draw::Memo`, `KEPT`, and `BARRIER_COPY_CACHE`
/// entries whenever `heapfeed` publishes or evicts an `L0` zero-copy sub-range
/// so no thread retains a stale whole-heap `FED.buffer` `Bounded` span.
pub(crate) fn invalidate_l0_caches() {
    CACHE_EPOCHS.fed_opened.fetch_add(1, Ordering::Release);
    CACHE_EPOCHS.opened_removed.fetch_add(1, Ordering::Release);
    CACHE_EPOCHS.opened.fetch_add(1, Ordering::Release);
}

/// Like [`find`], returning the non-overlapping validity span `[from, until)`
/// and buffer `end` when backed by a registered buffer entry so `draw::Memo`
/// can hit across differing offsets inside the same buffer.
#[track_caller]
pub(crate) fn find_bounded(address: u64, len: u64) -> Option<Bounded> {
    let end = address.checked_add(len.max(1))?;
    if crate::pieces::meets_reservation(address, end) {
        let copy = crate::pieces::answer(address)
            .filter(|copy| copy.left(address) >= end - address)?;
        return Some(Bounded {
            from: address,
            until: address.saturating_add(1),
            end,
            opened: CACHE_EPOCHS.opened.load(Ordering::Acquire),
            object: None,
            copy,
        });
    }
    if let Some(l0) = crate::heapfeed::l0_shadow_holding(address, len.max(1)) {
        #[cfg(feature = "diagnostics")]
        KEPT_ASKS[0].fetch_add(1, Ordering::Relaxed);
        let (from, l0_end) = {
            let (s, l) = l0.span();
            (s, s.saturating_add(l))
        };
        return Some(Bounded {
            from,
            until: l0_end,
            end: l0_end,
            opened: CACHE_EPOCHS.opened.load(Ordering::Acquire),
            object: None,
            copy: l0,
        });
    }
    if let Some(fed) = crate::heapfeed::copy_holding(address, len.max(1)) {
        #[cfg(feature = "diagnostics")]
        KEPT_ASKS[0].fetch_add(1, Ordering::Relaxed);
        let (heap_from, fed_end) = crate::heapfeed::range().unwrap_or_else(|| {
            let (s, l) = fed.span();
            (s, s.saturating_add(l))
        });
        let (from, until) = crate::heapfeed::fed_non_l0_gap(address, len.max(1), heap_from, fed_end);
        return Some(Bounded {
            from,
            until,
            end: fed_end,
            opened: CACHE_EPOCHS.opened.load(Ordering::Acquire),
            object: None,
            copy: Arc::clone(fed),
        });
    }
    #[cfg(feature = "diagnostics")]
    if crate::pager::in_arena(address as usize, 1) {
        crate::pieces::arena_asked(address, std::panic::Location::caller());
    }
    if let Some(b) = kept_bounded(address, end) {
        #[cfg(feature = "diagnostics")]
        KEPT_ASKS[0].fetch_add(1, Ordering::Relaxed);
        return Some(b);
    }
    if shadow_radix_enabled()
        && let Some(b) = lookup_fast::<true>(&SHADOW_DIR, address, end)
    {
        return Some(b);
    }
    lookup_bounded(address, len, end)
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use. A `len` of 0 or 1 is an ask without a length
/// (a root view: the caller reads on to the copy's end).
#[track_caller]
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    found(address, len).map(Found::shared)
}

/// Keep the ordinary mirror path for any watch touching the pieces reservation
/// or covered by a registered buffer (`#5071`). Does not resolve a view or open a window.
pub(crate) fn keep_mirror(address: u64, len: u64) -> bool {
    let Some(end) = address.checked_add(len.max(1)) else {
        return false;
    };
    if crate::pieces::meets_reservation(address, end) {
        return true;
    }
    if let Some(res) = radix_check_held(address, end) {
        match res {
            radix::FastViewExtent::Held => return true,
            radix::FastViewExtent::EmptyGranule => return false,
            radix::FastViewExtent::SlowPath => {}
        }
    }
    let map = buffers();
    holding_span(&map, address, end).is_some()
}

/// [`find`], with the copy as the calling thread has it ([`Found`]): for an
/// ask that uses the copy and lets it go.
#[track_caller]
pub(crate) fn found(address: u64, len: u64) -> Option<Found> {
    let end = address.checked_add(len.max(1))?;
    // Raw pages and rounded views can extend past a suballocation, but never
    // past its backing buffer. Synthetic bytes cannot use a loose CPU window (`#5071`).
    if crate::pieces::meets_reservation(address, end) {
        if let Some(copy) = crate::pieces::answer_static(address) {
            return (copy.left(address) >= end - address).then_some(Found::Static(copy));
        }
        return crate::pieces::answer(address)
            .filter(|copy| copy.left(address) >= end - address)
            .map(Found::Shared);
    }
    // Zero-copy `L0` sub-range (checked before `FED` so routed dynamic constants bind directly).
    if let Some(l0) = crate::heapfeed::l0_shadow_holding(address, len.max(1)) {
        #[cfg(feature = "diagnostics")]
        KEPT_ASKS[0].fetch_add(1, Ordering::Relaxed);
        return Some(Found::Shared(l0));
    }
    // Fed graphics heap: zero TLS, zero lock, zero Arc refcount churn.
    if let Some(fed) = crate::heapfeed::copy_holding(address, len.max(1)) {
        #[cfg(feature = "diagnostics")]
        KEPT_ASKS[0].fetch_add(1, Ordering::Relaxed);
        return Some(Found::Static(fed));
    }
    // An address of the streaming allocator's arena reaching the card with
    // no piece: answered as any title memory, and counted with its asker.
    #[cfg(feature = "diagnostics")]
    if crate::pager::in_arena(address as usize, 1) {
        crate::pieces::arena_asked(address, std::panic::Location::caller());
    }
    // Answered from this thread's cache while the table is unchanged: no lock taken.
    // (`kept` already clears stale entries on an `OPENED` bump or class change.)
    if let Some(copy) = kept(address, end, std::rc::Rc::clone) {
        #[cfg(feature = "diagnostics")]
        KEPT_ASKS[0].fetch_add(1, Ordering::Relaxed);
        return Some(Found::Kept(copy));
    }
    if shadow_radix_enabled()
        && let Some(b) = lookup_fast::<false>(&SHADOW_DIR, address, end)
    {
        return Some(Found::Shared(b.copy));
    }
    lookup(address, len, end).map(Found::Shared)
}

/// The first 64 KiB of the address space: never mapped on Windows (nor
/// under Wine), and no title memory on the console.
///
/// An ask for title memory there outside any buffer gets no copy, nor an
/// ask outside buffers whose window would begin there (`loose`): the caller
/// then does what it does for memory with no copy (a view is left null, a
/// vertex buffer unbound, an indexed draw dropped), and a root constant
/// buffer or shader resource view there is bound to a buffer of zeros
/// (`crate::draw`, [`zeros`]): what a null view reads. Such an ask would
/// otherwise make the 4 MiB window at 0, whose bytes are whatever the host
/// has from 0x10000 on (on Wine a thread's stack, read through its guard
/// page).
///
/// One run: the window at 0 refreshed 0.4-3.1 times a frame, each time all
/// 4 MiB from 0 (1.6-13 MB a frame, 1-45 ms): only a root shader
/// resource view brings a copy up to date from its address to the copy's
/// end (`crate::draw`'s `root_view`), so that is a root view at address 0.
/// The asks the diagnostics named were at 0 (lengths 0, 1, 32, 80, 96 and
/// 480), at 2 (480) and at 7 (48).
const NULL_PAGE: u64 = 0x1_0000;

/// Asks for a copy of memory in the first 64 KiB outside any buffer since
/// the start.
pub(crate) static NULL_ASKS: AtomicU64 = AtomicU64::new(0);

/// Whether `address` lies in the first 64 KiB, where nothing is mapped.
pub(crate) fn in_null_page(address: u64) -> bool {
    address < NULL_PAGE
}

/// A buffer of zeros of 64 KiB, made once, that nothing writes: what a
/// root view at a null address reads ([`NULL_PAGE`]). Its GPU address,
/// or `None` if it could not be made.
/// Keeps `make()`'s `Some` value once in `cell`, without poisoning `cell` on a
/// transient allocation failure: a failed allocation is retried at most once
/// per title `frame` (`failed` stores `frame + 1`, `#6367`/`#6324`).
pub(crate) fn kept_once<'a, T>(
    cell: &'a std::sync::OnceLock<T>,
    failed: &std::sync::atomic::AtomicU64,
    frame: u64,
    make: impl FnOnce() -> Option<T>,
) -> Option<&'a T> {
    if let Some(v) = cell.get() {
        return Some(v);
    }
    let mark = frame.wrapping_add(1).max(1);
    if failed.load(Ordering::Relaxed) == mark {
        return None;
    }
    let Some(made) = make() else {
        failed.store(mark, Ordering::Relaxed);
        return None;
    };
    let _ = cell.set(made);
    cell.get()
}

/// A committed buffer of `bytes` zeros in `pool`, named `what`: what nothing
/// writes and a shader reads in place of a view the title did not give.
fn zeros_of(
    bytes: u64,
    pool: crate::hostmem::Pool,
    what: &'static str,
) -> Option<(ID3D12Resource, u64)> {
    // A committed resource starts zeroed.
    let (buffer, _) = host()?.shared_buffer(pool, bytes)?;
    crate::host::name(&buffer, || what.into());
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    Some((buffer, gpu))
}

/// The committed buffer of zeros a null root view reads (`NULL_PAGE`).
/// Retries once per frame on transient OOM instead of permanently poisoning.
fn zeros_pair() -> Option<&'static (ID3D12Resource, u64)> {
    static ZEROS: std::sync::OnceLock<(ID3D12Resource, u64)> = std::sync::OnceLock::new();
    static FAILED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    kept_once(&ZEROS, &FAILED, crate::frame::current(), || {
        zeros_of(
            NULL_PAGE,
            crate::hostmem::Pool::Copies,
            "zeros for views at a null address",
        )
    })
}

pub(crate) fn zeros() -> Option<u64> {
    zeros_pair().map(|z| z.1)
}

/// The underlying 64 KiB read-only zero buffer backing [`zeros`], used by
/// `HostList::card_srv_padded` / `HostList::card_constants_padded` to zero-pad
/// direct root views past a view's end (`Mangrove` `ROOT-VIEWS-FIX-1`, `W14D-2`).
pub(crate) fn zeros_buffer() -> Option<ID3D12Resource> {
    zeros_pair().map(|z| z.0.clone())
}

/// Whether `LARP_PROMOTED_CBV_BOUNDS` (`W14D-2`, `20-tequila abfdbaa`) is active
/// (default ON; `=0`/`off`/`false`/`no` disables 256 B tail zero-padding for A/B).
pub(crate) fn promoted_cbv_bounds() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !matches!(
            std::env::var("LARP_PROMOTED_CBV_BOUNDS")
                .ok()
                .as_deref()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "off" | "false" | "no")
        );
        if !on {
            tracing::info!("shadow: 256 B root CBV tail zero-pad disabled via LARP_PROMOTED_CBV_BOUNDS=0");
        }
        on
    })
}

/// Aligns a non-zero root-CBV byte length up to D3D12's 256-byte hardware bound.
#[inline]
pub(crate) const fn cbv_padded_bytes(len: u64) -> u64 {
    if len == 0 {
        0
    } else {
        len.next_multiple_of(256)
    }
}

/// Pure tail-padding plan for `HostList::card_srv_padded`:
/// returns `(copy_len, zero_tail, room_256)`.
///
/// With `bounds_on == true` (`LARP_PROMOTED_CBV_BOUNDS`, default ON), zero-fills
/// through the full 256-byte aligned `room` so uninitialized slab bytes in
/// `[end .. end.next_multiple_of(256)]` can never leak into out-of-range root CBV reads.
#[inline]
pub(crate) const fn card_srv_padded_plan_with(
    len: u64,
    end: u64,
    bounds_on: bool,
) -> Option<(u64, u64, u64)> {
    if len == 0 {
        return None;
    }
    let span = if len >= end { len } else { end };
    let room = cbv_padded_bytes(span);
    let padded_end = if bounds_on { room } else { span };
    let zero_tail = padded_end.saturating_sub(len);
    Some((len, zero_tail, room))
}

/// Runtime wrapper around [`card_srv_padded_plan_with`] honoring `LARP_PROMOTED_CBV_BOUNDS`.
#[inline]
pub(crate) fn card_srv_padded_plan(len: u64, end: u64) -> Option<(u64, u64, u64)> {
    card_srv_padded_plan_with(len, end, promoted_cbv_bounds())
}

/// The bytes of a table shaders index by view heap slot (`SLOT_STRIDES` / `SLOT_SHIFTS`).
const HEAP_TABLE_BYTES: u64 = larp_shader::emit::SLOT_STRIDES_COUNT as u64 * 4;

/// A committed buffer of [`HEAP_TABLE_BYTES`] zeros for shaders that index
/// `SLOT_STRIDES` or `SLOT_SHIFTS` when no view heap is bound (`02-larpcity #6324`).
pub(crate) fn heap_table_zeros() -> Option<u64> {
    static ZEROS: std::sync::OnceLock<(ID3D12Resource, u64)> = std::sync::OnceLock::new();
    static FAILED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    kept_once(&ZEROS, &FAILED, crate::frame::current(), || {
        zeros_of(
            HEAP_TABLE_BYTES,
            crate::hostmem::Pool::Bind,
            "zeros for the tables of a view heap that is not set",
        )
    })
    .map(|z| z.1)
}

/// Diagnostics: asks in the first 64 KiB outside any buffer, by where in
/// our code they were made (`std::panic::Location` of the caller of
/// `find`; s1's backtraces had no symbols): the first of each
/// place said with its address and length, then every power of two.
#[cfg(feature = "diagnostics")]
fn say_null_ask(address: u64, len: u64, at: &'static std::panic::Location<'static>) {
    static SAID: Mutex<Vec<(&'static std::panic::Location<'static>, u64)>> = Mutex::new(Vec::new());
    let times = {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        match said.iter_mut().find(|s| s.0 == at) {
            Some(s) => {
                s.1 += 1;
                s.1
            }
            None => {
                said.push((at, 1));
                1
            }
        }
    };
    if !times.is_power_of_two() {
        return;
    }
    tracing::warn!(
        address = format_args!("{address:#x}"),
        len,
        times,
        asked_at = %at,
        "host copy: of title memory asked for in the first 64 KiB, or outside buffers where its window would begin there, \
         none is made"
    );
}

/// The innermost title buffer holding `[address, end)`: stops the reverse B-tree
/// walk once `key.0 + WIDE_THRESHOLD <= address` and checks wider buffers via
/// `table.wide` + `wide_max_end`.
fn holding<S: 'static>(table: &BuffersTable<S>, address: u64, end: u64) -> Option<(u64, usize)> {
    let mut stopped_key: Option<(u64, usize)> = None;
    for (k, e) in table.map.range(..=(address, usize::MAX)).rev() {
        if k.0.saturating_add(WIDE_THRESHOLD) <= address {
            stopped_key = Some(*k);
            break;
        }
        if e.end >= end {
            return Some(*k);
        }
    }
    if let Some(stop_k) = stopped_key {
        let mut i = table.wide.partition_point(|w| (w.start, w.resource) <= stop_k);
        while i > 0 && table.wide_max_end[i - 1] >= end {
            i -= 1;
            let w = &table.wide[i];
            if w.end >= end {
                return Some((w.start, w.resource));
            }
        }
    }
    None
}

/// The outermost registered title buffer of the graphics heap that holds
/// the buffer `key`, as `[start, end)`: the heap's own title buffer (the
/// title's resource over its transient pool, frame heaps and pools), inside
/// which every other buffer of the heap lies. `None` if `key` is not in the
/// graphics heap.
fn heap_buffer(map: &Buffers, key: (u64, usize)) -> Option<(u64, u64)> {
    let end = map.get(&key)?.end;
    if !crate::regions::in_graphics_heap(key.0 as usize, end as usize) {
        return None;
    }
    map.range(..=(key.0, usize::MAX))
        .filter(|(k, e)| e.end >= end && crate::regions::in_graphics_heap(k.0 as usize, e.end as usize))
        .map(|(k, e)| (k.0, e.end))
        .min_by_key(|&(start, end)| (start, std::cmp::Reverse(end)))
}

/// [`holding`], with the span of addresses whose asks ending at or below
/// the holder's end find the same holder while the table is as it is
/// ([`Kept`]): from the start of the first buffer at or below `address`, or
/// the furthest end of the buffers passed over if that is higher, up to the
/// start of the next buffer above `address`.
fn holding_span<'a, S: 'static>(
    table: &'a BuffersTable<S>,
    address: u64,
    end: u64,
) -> Option<((u64, usize), HoldingEntry<'a, S>, u64, u64)> {
    let mut from_opt = None;
    let mut passed = 0u64;
    let mut stopped_key: Option<(u64, usize)> = None;
    for (k, e) in table.map.range(..=(address, usize::MAX)).rev() {
        let from = *from_opt.get_or_insert(k.0);
        if k.0.saturating_add(WIDE_THRESHOLD) <= from {
            stopped_key = Some(*k);
            break;
        }
        if e.end >= end {
            let until = table
                .map
                .range((std::ops::Bound::Excluded((address, usize::MAX)), std::ops::Bound::Unbounded))
                .next()
                .map_or(u64::MAX, |(k, _)| k.0);
            return Some((*k, HoldingEntry::Map(e), from.max(passed), until));
        }
        passed = passed.max(e.end);
    }
    if let Some(stop_k) = stopped_key
        && let Some(from) = from_opt
    {
        let mut i = table.wide.partition_point(|w| (w.start, w.resource) <= stop_k);
        while i > 0 && table.wide_max_end[i - 1] >= end {
            i -= 1;
            let w = &table.wide[i];
            if w.end >= end {
                let until = table
                    .map
                    .range((std::ops::Bound::Excluded((address, usize::MAX)), std::ops::Bound::Unbounded))
                    .next()
                    .map_or(u64::MAX, |(k, _)| k.0);
                return Some(((w.start, w.resource), HoldingEntry::Wide(w), from.max(passed), until));
            }
            passed = passed.max(w.end);
        }
    }
    None
}

/// The bytes from `base` a buffer view described as `[base, base + width)`
/// is found by, the view's elements ending at `read_end`: `width`, or the
/// size of the buffer registered at `base` where the description pads it.
///
/// The title describes the placed views of its vertex and index buffers
/// with the buffer's count x stride rounded up to 16 B
/// (`desc_create_buffer_srv_r16_q` 0x1415E6C70, `desc_create_buffer_srv_raw_q`
/// 0x144EC5A70; `gbuf_create_resource` 0x14006DC20 sizes their API resource
/// so too), while their memory is count x stride, allocated on 16 B, and
/// such a buffer with no API resource is registered with count x stride
/// (`crate::bufobj`). The view's elements end inside count x stride; the 4
/// to 12 bytes past it are the allocation's alignment. Found by the padded
/// width, no registered buffer held the view and the lookup made a window
/// outside buffers over it. So when
/// no registered buffer holds `[base, base + width)`, `width` is the
/// longest buffer at `base` rounded up to 16 B and the view's elements end
/// inside that buffer, the view is that buffer's.
#[inline]
pub(crate) fn view_extent(base: u64, width: u64, read_end: u64) -> u64 {
    if width == 0 || !width.is_multiple_of(16) {
        return width;
    }
    #[cfg(not(feature = "diagnostics"))]
    if !unaligned_bloom_may_contain(base) {
        return width;
    }
    view_extent_slow(base, width, read_end)
}

#[cold]
#[inline(never)]
fn view_extent_slow(base: u64, width: u64, read_end: u64) -> u64 {
    let Some(end) = base.checked_add(width) else { return width };
    // (A kept answer: a registered buffer holds it.)
    if kept(base, end, |_| ()).is_some() {
        return width;
    }
    if let Some(res) = radix_check_held(base, end) {
        match res {
            radix::FastViewExtent::Held | radix::FastViewExtent::EmptyGranule => return width,
            radix::FastViewExtent::SlowPath => {}
        }
    }
    let map = buffers();
    // Check for an entry starting at `base` first: 99.996% of `kept()` misses have
    // no buffer at `base` (or one that already holds `end`), skipping the reverse
    // `holding()` walk completely.
    let Some((_, entry)) = map.range((base, 0)..=(base, usize::MAX)).max_by_key(|(_, e)| e.end) else {
        return width;
    };
    if entry.end >= end {
        return width;
    }
    let len = entry.end - base;
    let padded = len.next_multiple_of(16) == width;
    let inside = read_end <= entry.end;
    #[cfg(not(feature = "diagnostics"))]
    if !(padded && inside) {
        return width;
    }
    if holding(&map, base, end).is_some() {
        return width;
    }
    #[cfg(feature = "diagnostics")]
    {
        // Another buffer registered in the bytes the cut leaves out: they
        // would not be the allocation's alignment (must be 0).
        let tail_held = map.range((entry.end, 0)..(end, 0)).next().is_some();
        let chain = entry.object.as_ref().map(|o| o.chain());
        drop(map);
        padded::seen(base, len, width, padded, inside, tail_held, chain);
    }
    if padded && inside { len } else { width }
}

/// Diagnostics of [`view_extent`] and of the windows outside buffers in the
/// two heaps.
#[cfg(feature = "diagnostics")]
mod padded {
    use std::collections::{HashMap, HashSet};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use crate::writers::DEPTH;

    /// Views found by their buffer cut to its size, by the bytes cut
    /// (1 to 15); left to the padded width: not the buffer rounded up to
    /// 16 B, the view's elements past the buffer's end; cut with another
    /// buffer registered in the bytes left out; windows outside buffers
    /// made for asks in the two heaps.
    const CUT: usize = 0;
    const NOT_PADDED: usize = 16;
    const READ_PAST: usize = 17;
    const TAIL_HELD: usize = 18;
    const WINDOWS: usize = 19;
    const N: usize = 20;
    static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
    /// The counts at the last report.
    static LAST: Mutex<[u64; N]> = Mutex::new([0; N]);

    /// Per creation chain of the buffer cut to (none: a buffer of the
    /// API's): views cut, distinct buffers, the most bytes cut.
    #[derive(Default)]
    struct Site {
        views: u64,
        buffers: u64,
        most: u64,
    }
    type Sites = HashMap<[u64; DEPTH], Site>;
    static SITES: Mutex<Option<Sites>> = Mutex::new(None);
    /// The buffers (start, bytes) cut to so far, at most [`BUFFERS_MOST`].
    static CUT_TO: Mutex<Option<HashSet<(u64, u64)>>> = Mutex::new(None);
    const BUFFERS_MOST: usize = 1 << 16;

    pub(super) fn seen(
        base: u64,
        len: u64,
        width: u64,
        padded: bool,
        inside: bool,
        tail_held: bool,
        chain: Option<[u64; DEPTH]>,
    ) {
        let add = |i: usize| COUNTS[i].fetch_add(1, Relaxed);
        if !padded {
            add(NOT_PADDED);
            return;
        }
        if !inside {
            add(READ_PAST);
            return;
        }
        let cut = width - len;
        add(CUT + cut as usize);
        if tail_held {
            add(TAIL_HELD);
        }
        let new = {
            let mut set = CUT_TO.lock().unwrap_or_else(|e| e.into_inner());
            let set = set.get_or_insert_with(HashSet::new);
            set.len() < BUFFERS_MOST && set.insert((base, len))
        };
        let mut sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
        let site = sites.get_or_insert_with(HashMap::new).entry(chain.unwrap_or([0; DEPTH])).or_default();
        site.views += 1;
        site.buffers += u64::from(new);
        site.most = site.most.max(cut);
    }

    /// A window outside buffers was made for an ask in the two heaps.
    pub(super) fn window_made() {
        COUNTS[WINDOWS].fetch_add(1, Relaxed);
    }

    pub(super) fn report(frames: f64) {
        let now: [u64; N] = std::array::from_fn(|i| COUNTS[i].load(Relaxed));
        let last = std::mem::replace(&mut *LAST.lock().unwrap_or_else(|e| e.into_inner()), now);
        let per = |i: usize| (now[i] - last[i]) as f64 / frames.max(1.0);
        let cut_now: u64 = now[CUT..CUT + 16].iter().sum();
        let cut_last: u64 = last[CUT..CUT + 16].iter().sum();
        let by_bytes: Vec<String> =
            (1..16).filter(|&b| now[CUT + b] > 0).map(|b| format!("{b} B {}", now[CUT + b])).collect();
        let sites: Vec<String> = {
            let sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
            let mut rows: Vec<(&[u64; DEPTH], &Site)> = sites.iter().flatten().collect();
            rows.sort_by_key(|r| std::cmp::Reverse(r.1.views));
            rows.iter()
                .take(12)
                .map(|(chain, s)| {
                    let by = if chain.iter().all(|&f| f == 0) {
                        "a buffer of the API's".to_owned()
                    } else {
                        crate::writers::chain_text(chain)
                    };
                    format!("{} views, {} buffers, up to {} B cut: {by}", s.views, s.buffers, s.most)
                })
                .collect()
        };
        let (alive, alive_bytes) = super::windows_in_heaps();
        tracing::debug!(
            "  buffer views whose description pads their buffer (the width rounded up to 16 B past it), per frame: \
             found by the buffer cut to its size {:.1} ({cut_now} since the start; by the bytes cut: {}); left to the \
             padded width: not the buffer's size rounded up to 16 B {:.1} ({} since the start), elements past the \
             buffer's end {:.1} ({} since the start); cut with another buffer registered in the bytes left out (must \
             be 0) {} since the start; by the creation of the buffer cut to, since the start: {}. Windows outside \
             buffers for asks in the two heaps: made {:.2} a frame ({} since the start), alive {alive} ({:.1} MB)",
            (cut_now - cut_last) as f64 / frames.max(1.0),
            if by_bytes.is_empty() { "none".to_owned() } else { by_bytes.join(", ") },
            per(NOT_PADDED),
            now[NOT_PADDED],
            per(READ_PAST),
            now[READ_PAST],
            now[TAIL_HELD],
            if sites.is_empty() { "none".to_owned() } else { sites.join("; ") },
            per(WINDOWS),
            now[WINDOWS],
            alive_bytes as f64 / 1e6,
        );
    }
}

/// Diagnostics: the frame line of [`view_extent`] and of the windows
/// outside buffers in the two heaps.
#[cfg(feature = "diagnostics")]
pub(crate) fn padded_report(frames: f64) {
    padded::report(frames);
}

/// Diagnostics: the windows outside buffers alive whose lowest ask lies in
/// the two heaps, and their bytes.
#[cfg(feature = "diagnostics")]
fn windows_in_heaps() -> (u64, u64) {
    let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    loose
        .values()
        .filter(|s| crate::bufobj::counts_miss(s.asked[0].load(Ordering::Relaxed) as usize))
        .fold((0, 0), |(n, bytes), s| (n + 1, bytes + s.len))
}

/// Small copies asked for this frame, by placement ([`SMALL`]).
fn note_small(shadow: &Shadow) {
    if !tracing::enabled!(tracing::Level::DEBUG) {
        return;
    }
    if !shadow.is_owned_flag() && !shadow.mapped && shadow.len.next_multiple_of(1 << 16) < CARD_LEAST {
        // Read first: most asks find it noted (a store each time made
        // every binding thread write the copy's line).
        let frame = crate::frame::current();
        if shadow.seen.load(Ordering::Relaxed) != frame && shadow.seen.swap(frame, Ordering::Relaxed) != frame {
            SMALL[if shadow.card.is_some() { 1 } else { 2 }].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// How [`lookup`] makes a title buffer's copy: decided under the table's
/// read lock, made with no lock held.
enum Plan {
    /// A buffer object in its class (`crate::bufobj`): its copy
    /// ([`Shadow::uploaded_copy`]), to which title memory's bytes go up
    /// ahead of the next submission.
    Uploaded(Arc<crate::bufobj::Object>),
    /// Memory the GPU owns (`crate::regions::owned`): a copy in the card's
    /// memory and nothing else ([`Shadow::owned_copy`]).
    Owned { taken_ring: bool, initial_data: bool },
    /// The title's graphics heap while it is fed (`crate::heapfeed`): the
    /// fed heap's copy, which the heap's title buffer `[.0, .1)` is made
    /// and filled as if it is not yet ([`fed_for`]).
    Fed(u64, u64),
    /// Any other title memory: a copy of its own ([`mirrored`]).
    Mirrored,
}

/// What [`lookup`] read of a table entry when it decided its [`Plan`]:
/// the copy made is stored only in an entry that is still so.
struct Seen {
    end: u64,
    taken: bool,
    taken_ring: bool,
    object: Option<Arc<crate::bufobj::Object>>,
    in_class: bool,
}

impl Seen {
    fn of(entry: HoldingEntry<'_>) -> Seen {
        Seen {
            end: entry.end(),
            taken: entry.taken(),
            taken_ring: entry.taken_ring(),
            object: entry.object().clone(),
            in_class: entry.object().as_ref().is_some_and(|o| o.in_class()),
        }
    }

    fn holds(&self, entry: &Entry) -> bool {
        entry.end == self.end
            && entry.taken == self.taken
            && entry.taken_ring == self.taken_ring
            && match (&entry.object, &self.object) {
                (None, None) => true,
                (Some(now), Some(then)) => Arc::ptr_eq(now, then) && now.in_class() == self.in_class,
                _ => false,
            }
    }
}

/// Copies [`lookup`] made and let go because another thread stored one
/// first, or the entry changed meanwhile (diagnostics builds, for
/// [`kept_report`]).
#[cfg(feature = "diagnostics")]
static LOST: AtomicU64 = AtomicU64::new(0);

/// Single-flight shadow-copy creation dedup (`LARP_ONE_MAKER`, default ON;
/// `0`/`off`/`false` disables): when multiple recording threads concurrently
/// miss on the same title buffer, followers wait up to 200 ms for the leader
/// to store the copy instead of issuing redundant D3D12 buffer allocations
/// and discarding the loser.
mod one_maker {
    use std::cell::RefCell;
    use std::sync::{Condvar, Mutex, OnceLock};
    use std::time::{Duration, Instant};

    type MakeKey = (u64, u64, usize, bool);

    struct Making {
        keys: Mutex<crate::host::FastMap<MakeKey, u32>>,
        done: Condvar,
    }

    fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            !matches!(
                std::env::var("LARP_ONE_MAKER").ok().as_deref().map(str::trim),
                Some("0" | "false" | "off")
            )
        })
    }

    fn making() -> &'static Making {
        static M: OnceLock<Making> = OnceLock::new();
        M.get_or_init(|| Making {
            keys: Mutex::new(crate::host::FastMap::default()),
            done: Condvar::new(),
        })
    }

    thread_local! {
        /// Keys this thread is currently making (nested asks never wait on self).
        static MINE: RefCell<Vec<MakeKey>> = const { RefCell::new(Vec::new()) };
    }

    pub(super) struct Guard {
        key: MakeKey,
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            let m = making();
            {
                let mut keys = m.keys.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(n) = keys.get_mut(&self.key) {
                    *n -= 1;
                    if *n == 0 {
                        keys.remove(&self.key);
                    }
                }
            }
            MINE.with(|v| {
                let mut v = v.borrow_mut();
                if let Some(at) = v.iter().rposition(|k| *k == self.key) {
                    v.remove(at);
                }
            });
            m.done.notify_all();
        }
    }

    pub(super) enum Turn {
        Make(Option<Guard>),
        Waited,
    }

    pub(super) fn turn(start: u64, end: u64, object: usize, in_class: bool) -> Turn {
        if !enabled() {
            return Turn::Make(None);
        }
        let key = (start, end, object, in_class);
        if MINE.with(|v| v.borrow().contains(&key)) {
            return Turn::Make(None);
        }
        let m = making();
        let mut keys = m.keys.lock().unwrap_or_else(|e| e.into_inner());
        if keys.contains_key(&key) {
            let began = Instant::now();
            let most = Duration::from_millis(200);
            while keys.contains_key(&key) {
                let left = most.saturating_sub(began.elapsed());
                if left.is_zero() {
                    break;
                }
                keys = m.done.wait_timeout(keys, left).unwrap_or_else(|e| e.into_inner()).0;
            }
            if !keys.contains_key(&key) {
                return Turn::Waited;
            }
        }
        *keys.entry(key).or_insert(0) += 1;
        drop(keys);
        MINE.with(|v| v.borrow_mut().push(key));
        Turn::Make(Some(Guard { key }))
    }
}

/// [`found`] by the table of title buffers.
///
/// The table's lock protects the table; the host's calls that make a copy
/// are made with no lock of the table held, since every recording thread's
/// find waits for its write lock. So an ask that finds no copy decides what
/// to make under the read lock ([`Plan`], [`Seen`]), makes it with no lock
/// held, and stores it under the write lock with the entry looked up again:
/// if the buffer that holds the ask, its end or its class changed
/// meanwhile, it starts over; if another thread stored a usable copy
/// first, that one is the answer. A copy made and not stored is dropped
/// with the table let go; no submission named it, so it is not retired.
/// What its making counted (the host's account of its memory, the copies
/// alive, the bytes of copies in the card's memory, the small copies) its
/// drop takes back (`impl Drop for Shadow`).
#[track_caller]
fn lookup(address: u64, len: u64, end: u64) -> Option<Arc<Shadow>> {
    lookup_impl::<false>(address, len, end).map(|b| b.copy)
}

#[track_caller]
fn lookup_bounded(address: u64, len: u64, end: u64) -> Option<Bounded> {
    lookup_impl::<true>(address, len, end)
}

#[track_caller]
fn lookup_impl<const NEED_BOUNDED: bool>(address: u64, len: u64, end: u64) -> Option<Bounded> {
    // Upload memory made for a copy's first upload ([`first_sends`]),
    // carried to the next try. Declared before the table's guards: what is
    // left of it is dropped after they are let go.
    let mut upload: Option<crate::staging::Made> = None;
    'ask: loop {
        // Most asks find the buffer's copy made and its class as it was:
        // under the read lock, which all recording threads share. Else what
        // to make is decided there.
        let (key, seen, plan) = {
            let map = buffers();
            let Some((key, entry, from, until)) = holding_span(&map, address, end) else {
                let copy = missed(map, address, end, len)?;
                return Some(Bounded {
                    from: address,
                    until: address.saturating_add(1),
                    end,
                    opened: CACHE_EPOCHS.opened.load(Ordering::Acquire),
                    object: None,
                    copy,
                });
            };
            if let Some(shadow) = entry.shadow() {
                // Any entry whose copy stands until the table is opened (or a
                // buffer object leaves its class) is kept on this thread under
                // the read lock so subsequent offsets in `[from, until)` skip
                // the `BUFFERS` read lock and B-tree walk (e.g. indirect draw
                // argument buffers, root SRVs, constant buffers, fed heap).
                match entry.object() {
                    // A buffer object in its class: its copy as made.
                    Some(object) if object.in_class() => {
                        if shadow.has_direct() && !shadow.direct_ready.load(Ordering::Acquire) {
                            let shadow = shadow.clone();
                            drop(map);
                            shadow.wait_direct_ready();
                            return Some(Bounded {
                                from: address,
                                until: address.saturating_add(1),
                                end,
                                opened: CACHE_EPOCHS.opened.load(Ordering::Acquire),
                                object: None,
                                copy: shadow,
                            });
                        }
                        let o = CACHE_EPOCHS.opened.load(Ordering::Acquire);
                        let rem = CACHE_EPOCHS.opened_removed.load(Ordering::Acquire);
                        let fo = CACHE_EPOCHS.fed_opened.load(Ordering::Acquire);
                        let entry_end = entry.end();
                        let bounded_obj = if NEED_BOUNDED { Some(object.clone()) } else { None };
                        keep(
                            o,
                            rem,
                            fo,
                            false,
                            Kept {
                                from,
                                until,
                                end: entry_end,
                                object: Some(object.clone()),
                                copy: std::rc::Rc::new(shadow.clone()),
                            },
                        );
                        return Some(Bounded {
                            from,
                            until,
                            end: entry_end,
                            opened: o,
                            object: bounded_obj,
                            copy: shadow.clone(),
                        });
                    }
                    // One that left its class: once its uploaded copy is
                    // replaced (below), the mirrored copy.
                    Some(_) if shadow.uploaded.is_some() => {}
                    _ => {
                        if shadow.has_direct() && !shadow.direct_ready.load(Ordering::Acquire) {
                            let shadow = shadow.clone();
                            drop(map);
                            shadow.wait_direct_ready();
                            return Some(Bounded {
                                from: address,
                                until: address.saturating_add(1),
                                end,
                                opened: CACHE_EPOCHS.opened.load(Ordering::Acquire),
                                object: None,
                                copy: shadow,
                            });
                        }
                        let is_fed = entry.object().is_none() && shadow.is_fed();
                        #[cfg(feature = "diagnostics")]
                        if is_fed {
                            KEPT_ASKS[1].fetch_add(1, Ordering::Relaxed);
                        }
                        let o = CACHE_EPOCHS.opened.load(Ordering::Acquire);
                        let rem = CACHE_EPOCHS.opened_removed.load(Ordering::Acquire);
                        let fo = CACHE_EPOCHS.fed_opened.load(Ordering::Acquire);
                        let entry_end = entry.end();
                        keep(
                            o,
                            rem,
                            fo,
                            is_fed,
                            Kept {
                                from,
                                until,
                                end: entry_end,
                                object: None,
                                copy: std::rc::Rc::new(shadow.clone()),
                            },
                        );
                        note_small(shadow);
                        return Some(Bounded {
                            from,
                            until: if is_fed { until.min(entry_end) } else { until },
                            end: entry_end,
                            opened: o,
                            object: None,
                            copy: shadow.clone(),
                        });
                    }
                }
            }
            let bytes = entry.end() - key.0;
            let plan = match entry.object() {
                // A buffer object in its class: its copy is made at its first
                // use, and title memory's bytes go up to it ahead of the next
                // submission. Once it has left the class: its copy goes (the
                // lists and views holding it keep it) and another is made as
                // for any title buffer.
                Some(object) if object.in_class() => Plan::Uploaded(object.clone()),
                _ if crate::regions::owned(key.0 as usize, bytes as usize) => {
                    Plan::Owned {
                        taken_ring: entry.taken_ring(),
                        initial_data: entry.upload(),
                    }
                }
                // The title's graphics heap, whatever the size: fed in the
                // card's memory, another title buffer inside it sharing its
                // copy. While the card buffer is not yet made, the heap's own
                // title buffer is what is fed, whichever buffer of the heap is
                // asked for first ([`heap_buffer`]).
                _ if crate::regions::in_graphics_heap(key.0 as usize, (key.0 + bytes) as usize)
                    && crate::heapfeed::feeding(key.0, bytes) =>
                {
                    let heap = if crate::heapfeed::on() && !crate::heapfeed::made() { heap_buffer(&map, key) } else { None };
                    let (from, to) = heap.unwrap_or((key.0, key.0 + bytes));
                    Plan::Fed(from, to)
                }
                _ => Plan::Mirrored,
            };
            (key, Seen::of(entry), plan)
        };
        let bytes = seen.end - key.0;
        let object_id = seen.object.as_ref().map_or(0, |o| Arc::as_ptr(o) as usize);
        let _maker_guard = match one_maker::turn(key.0, seen.end, object_id, seen.in_class) {
            one_maker::Turn::Make(guard) => guard,
            one_maker::Turn::Waited => continue 'ask,
        };
        // Made with no lock held.
        let mut copy = match plan {
            Plan::Uploaded(object) => Arc::new(Shadow::uploaded_copy(object, false)?),
            Plan::Owned { taken_ring, initial_data } => {
                Arc::new(Shadow::owned_copy(key.0, bytes, false, taken_ring, initial_data)?)
            }
            Plan::Fed(from, to) => match fed_for(key.0, bytes, from, to) {
                Some(fed) => fed,
                None => Arc::new(mirrored(key.0, bytes)?),
            },
            Plan::Mirrored => Arc::new(mirrored(key.0, bytes)?),
        };
        // Register carded copies before publishing `entry.shadow` so concurrent
        // `card_dirty` sweeps cannot miss dirty ranges written right after `drop(map)`.
        if copy.card.is_some() {
            note_carded_in(&CARDED, &copy);
        }
        // Whether no upload memory could be made for its first upload: it
        // is stored without one.
        let mut no_memory = false;
        // Stored under the write lock, the entry found again.
        loop {
            let mut map = buffers_write();
            let entry = match holding(&map, address, end) {
                Some(k) if k == key => map.map.get_mut(&key).filter(|e| seen.holds(e)),
                _ => None,
            };
            let Some(entry) = entry else {
                drop(map);
                lost(copy);
                continue 'ask;
            };
            // An uploaded copy of a buffer object that left its class is
            // replaced; any other copy another thread stored is the answer.
            let stale = !seen.in_class && entry.shadow.as_ref().is_some_and(|s| s.uploaded.is_some());
            if !stale && let Some(shadow) = &entry.shadow {
                let shadow = shadow.clone();
                drop(map);
                lost(copy);
                if shadow.has_direct() && !shadow.direct_ready.load(Ordering::Acquire) {
                    shadow.wait_direct_ready();
                }
                note_small(&shadow);
                return Some(Bounded {
                    from: address,
                    until: address.saturating_add(1),
                    end,
                    opened: CACHE_EPOCHS.opened.load(Ordering::Acquire),
                    object: None,
                    copy: shadow,
                });
            }
            // A taken buffer whose title memory holds bytes the CPU wrote
            // (read here: a close may have said so since the plan) and a
            // buffer object: their bytes go up once, ahead of the next
            // submission, queued before another thread can find the copy
            // ([`first_sends`]), or written directly for ReBAR `direct` copies
            // under `copy.direct_lock` so `queued_copies` never underflows and
            // no concurrent `Upload::Written` can be clobbered by `Upload::First`.
            let first = copy.uploaded.is_some() || (entry.taken && entry.upload && copy.is_taken_flag());
            let direct_init = copy.has_direct();
            let direct_first = first && direct_init;
            let first_len = if copy.is_slab() {
                u64::from(copy.slot_len)
            } else {
                copy.len
            };
            let sends = if first && !direct_first && !no_memory {
                match first_sends(&copy, first_len, &mut upload) {
                    Ok(reserved) => Some(reserved),
                    Err(want) => {
                        // Nothing stored: both locks let go while it is made.
                        drop(map);
                        drop(upload.take());
                        match want.make() {
                            Some(made) => upload = Some(made),
                            None => {
                                no_memory = true;
                                if let Some(object) = copy.uploaded.clone() {
                                    let unzeroed = copy.unzeroed;
                                    let zeroed = || Shadow::uploaded_copy(object, true).map(Arc::new);
                                    copy = in_place_of_unfilled(copy, unzeroed, zeroed, lost)?;
                                }
                            }
                        }
                        continue;
                    }
                }
            } else {
                None
            };
            let (old, drained) = {
                let direct_first_guard = if direct_init {
                    Some(copy.direct_lock.lock().unwrap_or_else(|e| e.into_inner()))
                } else {
                    None
                };
                if !first && !direct_init && copy.needs_zero {
                    if let Some(zero) = slab::zero_buf() {
                        let mut s = OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner());
                        s.sends.push(OwnedSend {
                            copy: copy.clone(),
                            upload: zero,
                            offset: 0,
                            at: 0,
                            len: u64::from(copy.slot_len),
                            tail: 0,
                            arena: None,
                            zero_buf: true,
                        });
                        OWNED_WAITING.store(true, Ordering::Release);
                    }
                }
                if let Some(object) = &copy.uploaded {
                    object.first_use();
                }
                if let Some(rb) = &copy.readback {
                    rb.copy_made(&copy);
                }
                if first && copy.uploaded.is_none() {
                    entry.upload = false;
                }
                let entry_end = entry.end;
                let old = if stale { entry.shadow.take() } else { None };
                if old.is_some() {
                    crate::descriptor::stage::changed(key.0, entry_end);
                }
                if let Some(rb) = old.as_ref().and_then(|s| s.readback()) {
                    rb.invalidate_copy();
                }
                if let Some(object) = &copy.uploaded {
                    object.set_cached_shadow(Arc::downgrade(&copy));
                }
                map.set_entry_shadow(key, entry_end, Some(copy.clone()), old.is_some());
                let drained = map.reclaim_dir_retired(false);
                drop(map);
                if let Some(guard) = direct_first_guard {
                    if direct_first {
                        direct_bufobj_upload(&copy, Upload::First);
                    } else {
                        direct_zero_init(&copy);
                    }
                    copy.direct_ready.store(true, Ordering::Release);
                    drop(guard);
                } else {
                    match sends {
                        Some((epoch, data, copy_len)) => {
                            fill_owned_upload(epoch, data, &copy, Upload::First, copy_len, None);
                        }
                        None if first => no_upload(&copy),
                        None => {}
                    }
                }
                (old, drained)
            };
            reap_dir_retired(drained);
            if let Some(old) = old {
                retire_copy(old);
            }
            if copy.has_direct() && copy.is_taken_flag() {
                let saved = if copy.is_slab() {
                    u64::from(copy.slot_len)
                } else {
                    copy.len.next_multiple_of(1 << 16)
                };
                crate::wcheap::note_shadow_bytes_saved(saved);
            }
            if copy.len >= (64 << 10)
                && !copy.is_fed()
                && copy.uploaded.is_none()
                && ((copy.is_owned_flag() && !copy.is_window_flag()) || copy.card.is_some())
            {
                crate::memory::pre_register_slab(copy.start, copy.len);
            }
            note_small(&copy);
            crate::cardmem::placeline::note(&copy);
            crate::bufahead::note_created();
            return Some(Bounded {
                from: address,
                until: address.saturating_add(1),
                end,
                opened: CACHE_EPOCHS.opened.load(Ordering::Acquire),
                object: None,
                copy,
            });
        }
    }
}

/// A copy [`lookup`] made and did not store, let go with no lock of the
/// table held (counted, diagnostics builds). The fed heap's copy is not
/// lost: the feed holds it.
fn lost(copy: Arc<Shadow>) {
    #[cfg(feature = "diagnostics")]
    if !copy.is_fed() {
        LOST.fetch_add(1, Ordering::Relaxed);
    }
    drop(copy);
}

/// The fed heap's copy for the title buffer `[start, start + len)` of the
/// graphics heap, made and filled if it is not yet (`crate::heapfeed`
/// [`fill`](crate::heapfeed::fill)) as the copy of the heap's title buffer
/// `[from, to)`. `None` where the heap is not fed, or the card buffer is
/// made and does not hold the buffer: the buffer then has a copy of its own.
///
/// Made with no lock of the table held, under a lock of its own: it is made
/// once a run, and two threads would each make a card buffer of the heap's
/// size and the upload memory of its first fill.
fn fed_for(start: u64, len: u64, from: u64, to: u64) -> Option<Arc<Shadow>> {
    static MAKING: Mutex<()> = Mutex::new(());
    let making = MAKING.lock().unwrap_or_else(|e| e.into_inner());
    if !crate::heapfeed::feeding(start, len) {
        return None;
    }
    if let Some(fed) = crate::heapfeed::holding(start, len) {
        return Some(fed);
    }
    if crate::heapfeed::made() {
        crate::heapfeed::beside(start, len);
        return None;
    }
    let fed = Shadow::fed_copy(from, to - from).map(Arc::new);
    if let Some(fed) = &fed
        && crate::heapfeed::fill(fed)
    {
        return Some(fed.clone());
    }
    let filled = crate::heapfeed::holding(start, len);
    if filled.is_none() {
        crate::heapfeed::refused(start, len, "its card buffer, or upload memory for its first fill, could not be made");
    }
    // What was made and not filled goes with the lock let go.
    drop(making);
    drop(fed);
    filled
}

/// A mirrored copy of the title buffer `[start, start + len)`: a buffer in
/// the PC's memory of its size on 64 KiB (views ending in the buffer's last
/// 256 bytes fit; shaders write some buffers, so not upload memory), and,
/// for a big one with `cards`, a buffer in the card's memory that shaders
/// see, the one in the PC's memory then the CPU's side ([`card_for`]).
fn mirrored(start: u64, len: u64) -> Option<Shadow> {
    let size = len.next_multiple_of(1 << 16);
    let (buffer, data) = host()?.placed_shared_buffer_zeroed(crate::hostmem::Pool::Copies, size)?;
    crate::host::name(&buffer, || format!("title buffer {start:#x}+{len:#x}"));
    let (buffer, card) = match card_for(size) {
        Some(on_card) => {
            crate::host::name(&on_card, || format!("title buffer {start:#x}+{len:#x} on the card"));
            tracing::debug!(start = format_args!("{start:#x}"), len, "host copy: a buffer's is in the card's memory");
            let card = Card {
                staging: buffer,
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                size,
            };
            (on_card, Some(card))
        }
        None => (buffer, None),
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    if len >= 16 << 20 {
        tracing::debug!(start = format_args!("{start:#x}"), len, "host copy: a large buffer's made");
    } else {
        tracing::trace!(start = format_args!("{start:#x}"), len, "host copy: a buffer's made");
    }
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    // A small one in the PC's memory alone: counted alive until its drop.
    if card.is_none() && size < CARD_LEAST {
        SMALL[0].fetch_add(1, Ordering::Relaxed);
    } else if card.is_none() && size < (1 << 30) {
        shadow.place.refused(size);
    }
    shadow.card = card;
    Some(shadow)
}

/// An ask that no registered title buffer holds (`map`, the table as the
/// lookup read it, is let go first): no copy in the first 64 KiB, else the
/// window outside buffers ([`loose`]).
#[track_caller]
fn missed<M: std::ops::Deref<Target = BuffersTable>>(map: M, address: u64, end: u64, len: u64) -> Option<Arc<Shadow>> {
    // The miss count (`crate::bufobj`): an ask in the two heaps that
    // finds no registered object, and whether it begins inside a
    // registered buffer and ends beyond it.
    #[cfg(feature = "diagnostics")]
    let crossing = crate::bufobj::counts_miss(address as usize).then(|| {
        map.range(..=(address, usize::MAX)).rev().take(64).any(|(k, e)| k.0 <= address && e.end > address)
    });
    drop(map);
    // An ask in the first 64 KiB, which nothing maps (one run: a window
    // at 0 refreshed 2.2 times a frame, 15 ms, reaching a thread's
    // stack at 0x10000; a refresh of 0x0+0x20).
    if address < NULL_PAGE {
        #[cfg(feature = "diagnostics")]
        say_null_ask(address, len, std::panic::Location::caller());
        NULL_ASKS.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    #[cfg(feature = "diagnostics")]
    if let Some(crossing) = crossing {
        use crate::bufobj::Miss;
        let what = if crossing { Miss::Crossing } else { Miss::Unknown };
        crate::bufobj::missed(address as usize, (end - address) as usize, std::panic::Location::caller(), what);
    }
    loose(address, end, len <= 1)
}

/// Titles also use memory outside any buffer object as GPU memory (
/// the title's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// A window nothing names any more is let go ([`let_go_idle`]).
/// shortcut: a window is 4 MiB however little of it is read (the memory
/// line says how much was ever asked for, and how much was ever copied):
/// 803 windows held 3.3 GB in one run's gameplay, and all that was ever
/// asked for in them lay within 1.6 GB; of one run's 3,236 MB of windows,
/// 1,988 MB were ever copied, and 513 of its 782 windows (2,052 MB) were
/// asked for without a length, a root view that reads from its address to
/// the window's end. Cut on a 256 KiB grid, windows of draws that
/// bound different ranges of the same memory each copied their range: 350
/// MB copied per frame against 120 MB, 7,087 write-watch askings against
/// 2,600, and 5,263 windows (4.5 GB) let go in two minutes against 393 in
/// a whole run.
/// Stage 3.5: Default loose window grid shrunk from `4 MiB` -> `1 MiB` (matching
/// battle-tested `WINDOW_LOW_VRAM`, cutting per-window over-allocation 4x without
/// 256 KiB overlap thrash; override via `LARP_LOOSE_WINDOW_KB`, `256..=4096`).
const WINDOW: u64 = 1 << 20;

fn parse_loose_window_grid(raw: Option<&str>) -> u64 {
    if let Some(kb) = raw.and_then(|v| v.trim().parse::<u64>().ok()) {
        return (kb.clamp(256, 4096).next_power_of_two()) << 10;
    }
    WINDOW
}

fn loose_window_grid() -> u64 {
    static GRID: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *GRID.get_or_init(|| parse_loose_window_grid(std::env::var("LARP_LOOSE_WINDOW_KB").ok().as_deref()))
}

/// Resolves the exact taken-buffer shadow registered at `start` (`W9C-6` /
/// `50-larp-nerr 8952554`), returning `None` if released (never falling back
/// to a loose CPU window).
pub(crate) fn taken_view_at(start: usize) -> Option<Found> {
    let start = start as u64;
    let end = {
        let map = buffers();
        map.range((start, 0)..=(start, usize::MAX))
            .find(|(_, e)| e.taken)
            .map(|(_, e)| e.end)?
    };
    lookup(start, end.saturating_sub(start), end).map(Found::Shared)
}

/// Returns the single taken buffer's shadow if `[from, from + len)` lies
/// completely inside one taken allocation (`W9A-5` `RAVANA_FILLS_OVER_TAKES`).
pub(crate) fn taken_copy_for(from: u64, len: u64) -> Option<Arc<Shadow>> {
    if len == 0 || !crate::regions::in_taken(from as usize, len as usize) {
        return None;
    }
    let starts = crate::regions::taken_meeting(from as usize, len as usize);
    if starts.len() != 1 {
        return None;
    }
    let start = starts[0] as u64;
    let end = {
        let map = buffers();
        map.range((start, 0)..=(start, usize::MAX))
            .find(|(_, e)| e.taken && e.end >= from.saturating_add(len))
            .map(|(_, e)| e.end)?
    };
    lookup(start, end.saturating_sub(start), end)
}

/// Returns already-materialized taken-buffer shadows intersecting `[from, from + len)`
/// in ascending address order (`W9A-5` `RAVANA_FILLS_OVER_TAKES` run-by-run).
/// A taken buffer whose host copy was never created holds nothing the GPU wrote.
pub(crate) fn taken_copies_meeting(from: u64, len: u64) -> Vec<Arc<Shadow>> {
    if len == 0 || !crate::regions::touches_taken(from as usize, len as usize) {
        return Vec::new();
    }
    let mut starts = crate::regions::taken_meeting(from as usize, len as usize);
    if starts.is_empty() {
        return Vec::new();
    }
    starts.sort_unstable();
    starts.dedup();
    let map = buffers();
    let mut out = Vec::with_capacity(starts.len());
    for start in starts {
        let s = start as u64;
        if let Some((_, entry)) = map.range((s, 0)..=(s, usize::MAX)).find(|(_, e)| e.taken)
            && let Some(shadow) = entry.shadow.as_ref()
            && shadow.is_taken_flag()
        {
            out.push(shadow.clone());
        }
    }
    out
}

/// Partition a view `[at, end)` exactly once across disjoint, ascending
/// whole-allocation `bounds` intersecting it (`W9C-6` / `50-larp-nerr 8952554`).
/// `None` denotes intervening CPU bytes; `Some(i)` denotes the `i`-th GPU source.
fn gather_parts(
    mut at: u64,
    end: u64,
    bounds: impl Iterator<Item = (u64, u64)>,
    mut part: impl FnMut(u64, u64, Option<usize>),
) {
    for (index, (lo, hi)) in bounds.enumerate() {
        if at < lo {
            part(at, lo - at, None);
            at = lo;
        }
        let until = hi.min(end);
        if at < until {
            part(at, until - at, Some(index));
            at = until;
        }
    }
    if at < end {
        part(at, end - at, None);
    }
}

static GATHERS: Mutex<BTreeMap<(usize, usize), Arc<Shadow>>> = Mutex::new(BTreeMap::new());

/// Resolves or creates a read-only mixed GPU/CPU gather shadow for `[start, end)`
/// (`W9C-6` / `50-larp-nerr 8952554`), rechecking every source identity under
/// `BUFFERS` before publishing so a released/reused allocation is never aliased.
pub(crate) fn gather_view(start: usize, end: usize) -> Option<Found> {
    if start >= end {
        return None;
    }
    let mut starts = crate::regions::taken_meeting(start, end - start);
    if starts.is_empty() {
        return None;
    }
    starts.sort_unstable();
    starts.dedup();
    let sources: Vec<Arc<Shadow>> = starts
        .iter()
        .map(|&s| taken_view_at(s).map(Found::shared))
        .collect::<Option<Vec<_>>>()?;
    let mut made: Option<Arc<Shadow>> = None;
    loop {
        let map = buffers();
        let mut now_starts = crate::regions::taken_meeting(start, end - start);
        now_starts.sort_unstable();
        now_starts.dedup();
        let still_live = now_starts == starts
            && sources.iter().all(|s| {
                map.range((s.start, 0)..=(s.start, usize::MAX))
                    .find(|(_, e)| e.taken && e.end == s.start + s.len)
                    .and_then(|(_, e)| e.shadow.as_ref())
                    .is_some_and(|now| Arc::ptr_eq(now, s))
            });
        if !still_live {
            return None;
        }
        let mut views = GATHERS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(view) = views.get(&(start, end))
            && view.gather.len() == sources.len()
            && view.gather.iter().zip(&sources).all(|(a, b)| Arc::ptr_eq(a, b))
        {
            return Some(Found::Shared(view.clone()));
        }
        if let Some(view) = made {
            let old = views.insert((start, end), Arc::clone(&view));
            drop(views);
            drop(map);
            if let Some(old) = old {
                retire_copy(old);
            }
            return Some(Found::Shared(view));
        }
        drop(views);
        drop(map);
        let mut view = Shadow::owned_copy(start as u64, (end - start) as u64, true, false, false)?;
        view.gather = sources.clone().into_boxed_slice();
        view.set_gather_flag(!view.gather.is_empty());
        made = Some(Arc::new(view));
    }
}

/// The window (start, bytes) of title memory for an ask of `[address,
/// end)` on a grid of `grid` bytes.
fn window_of(address: u64, end: u64, grid: u64) -> (u64, u64) {
    let start = address & !(grid - 1);
    (start, end.next_multiple_of(grid) - start)
}

/// The unclamped loose window containing a view (`W9A-6` / `02-larpcity #6873`).
/// Taking or releasing bytes anywhere in it can change the gap selected by
/// `window_clear_of_taken`, even when the view's own bytes do not overlap.
pub(crate) fn window_watch((start, end): (u64, u64)) -> (u64, u64) {
    let grid = loose_window_grid();
    if end > u64::MAX - (grid - 1) {
        return (start & !(grid - 1), u64::MAX);
    }
    let (base, len) = window_of(start, end, grid);
    (base, base + len)
}

/// For the memory line: the bytes of title memory the windows alive lie
/// over (each byte once), beside the windows' own bytes in
/// [`memory`]: the difference is memory that is in more than one window,
/// which is copied once for each.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_cover() -> u64 {
    let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    cover(loose.keys().copied())
}

/// The bytes `windows` (start, bytes; in order of start) lie over, each
/// byte once.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
fn cover(windows: impl Iterator<Item = (u64, u64)>) -> u64 {
    let (mut covered, mut reached) = (0, 0);
    for (start, bytes) in windows {
        let end = start + bytes;
        if end > reached {
            covered += end - start.max(reached);
            reached = end;
        }
    }
    covered
}

/// Copies of title memory outside buffers, by (start, length).
static LOOSE: Mutex<BTreeMap<(u64, u64), Arc<Shadow>>> = Mutex::new(BTreeMap::new());
/// Fast lock-free count of entries in [`LOOSE`] (updated under `LOOSE` lock).
static LOOSE_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
// `loose_gen` lives inside `CACHE_EPOCHS`.
/// Largest loose window byte length ever inserted into [`LOOSE`], so range
/// queries never miss overlapping windows when `LARP_LOOSE_WINDOW_KB > 1024`
/// or a single request spanned multiple grid blocks (V2-Bug #001).
static LOOSE_MAX_LEN: AtomicU64 = AtomicU64::new(0);

#[inline]
fn loose_range_lookback() -> u64 {
    LOOSE_MAX_LEN.load(Ordering::Acquire).max(loose_window_grid())
}

/// The title memory an ask through a window reads, as (address, bytes):
/// its own range `[address, end)`, or, for an ask without a length (a root
/// view, which reads on to its copy's end), from its address to the
/// window's end.
fn window_reach(address: u64, end: u64, window_end: u64, unsized_ask: bool) -> (u64, u64) {
    let until = if unsized_ask { window_end } else { end };
    (address, until.max(address.saturating_add(1)) - address)
}

#[track_caller]
fn loose(address: u64, end: u64, unsized_ask: bool) -> Option<Arc<Shadow>> {
    let grid = loose_window_grid();
    let (start, len) = window_of(address, end, grid);
    // Reclaim any orphaned `Owner::Taken` entries left behind by a live reset
    // before acquiring `LOOSE` so lock order stays consistent.
    if crate::regions::touches_taken(start as usize, len as usize) {
        reclaim_orphaned_taken(start as usize, len as usize);
    }
    let map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    // Clamped clear of taken buffers, and whether it is still over one,
    // from one read of the region map (`window_clear_of_taken`, `#392`).
    let (start, len, over_taken) =
        crate::regions::window_clear_of_taken(address as usize, end as usize, start as usize, len as usize);
    let (start, len) = (start as u64, len as u64);
    // A window that would begin in the first 64 KiB, for an ask above it
    // ([`NULL_PAGE`]): none either. One run refused every ask below
    // 0x10000 and still had the window at 0 (1.3 refreshes a frame, 5.6 MB,
    // 4.6 ms): an ask at 0x10000 or a little above, outside every buffer,
    // makes the 4 MiB window from 0 all the same. Such asks come from the
    // directory of title memory by address (`crate::memory`), which makes
    // a copy for a 64 KiB page a shader reached by a raw address (the
    // structure builder's stages reached page 0x10000) and asks for the page's start
    // without a length; on Wine 0x10000 holds a thread's stack ("a copy of
    // title memory spans a guard page ... copy=0x0+0x400000 region=0x11000").
    if start < NULL_PAGE {
        drop(map);
        #[cfg(feature = "diagnostics")]
        say_null_ask(address, end - address, std::panic::Location::caller());
        NULL_ASKS.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    // `W12A-10` (`51-larp-battlemage 1c59951`, `Fuad`, GPL-3.0-or-later):
    // `lookup` already tried registered buffers. A loose mirror cannot serve
    // a view whose reach enters a taken buffer, even if the window predates it.
    // Refuse before recording use so callers can retry with the view's own size.
    let (at, bytes) = window_reach(address, end, start + len, unsized_ask);
    if crate::regions::touches_taken(at as usize, bytes as usize) {
        return None;
    }
    // Under the lock, with the handing out: see `let_go_idle`.
    let note = |shadow: &Shadow| {
        crate::host::note_used(&shadow.used);
        shadow.asked[0].fetch_min(address, Ordering::Relaxed);
        shadow.asked[1].fetch_max(end, Ordering::Relaxed);
        if unsized_ask {
            shadow.unsized_asks.fetch_add(1, Ordering::Relaxed);
        }
    };
    // Fast check under `LOOSE`: if already cached, return immediately; otherwise
    // DROP `LOOSE` BEFORE allocating D3D12 buffers/windows so other threads never
    // stall behind `CreateCommittedResource`/`CreatePlacedResource`!
    if let Some(shadow) = map.get(&(start, len)) {
        note(shadow);
        return Some(shadow.clone());
    }
    drop(map);
    // Memory the GPU owns: a window of its own in the card's memory, kept
    // for the run. Outside buffers there it shows bytes no buffer's copy
    // shares (said once: no such ask is expected, the title's pool holds
    // buffer and texture objects only).
    if crate::regions::owned(start as usize, len as usize) {
        crate::regions::refused(crate::regions::Refused::Window, address as usize, (end - address) as usize);
        let fresh = Arc::new(Shadow::owned_copy(start, len, true, false, false)?);
        let mut map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = map.get(&(start, len)) {
            let winner = existing.clone();
            note(&winner);
            drop(map);
            drop(fresh);
            return Some(winner);
        }
        note(&fresh);
        map.insert((start, len), fresh.clone());
        LOOSE_MAX_LEN.fetch_max(len, Ordering::Release);
        LOOSE_COUNT.store(map.len(), Ordering::Release);
        CACHE_EPOCHS.loose_gen.fetch_add(1, Ordering::Release);
        crate::descriptor::stage::changed(start, start + len);
        return Some(fresh);
    }
    // The aligned padding may still overlap a taken buffer (mirror refreshes
    // leave holes there via `skip_taken`). Keep the diagnostic and refuse if
    // ownership raced into `[at, at + bytes)` after the early check above.
    if over_taken {
        crate::regions::window_over_taken(
            address as usize,
            (end - address) as usize,
            start as usize,
            len as usize,
            std::panic::Location::caller(),
        );
        if crate::regions::touches_taken(at as usize, bytes as usize) {
            crate::regions::ask_reaches_taken(
                address as usize,
                bytes as usize,
                start as usize,
                len as usize,
                std::panic::Location::caller(),
            );
            return None;
        }
    }
    // Mapped in the card's memory, with room (`WINDOW_MAPPED_MOST`).
    let mapped = window_mapped_for(len);
    let is_mapped = mapped.is_some();
    let (buffer, data) = match mapped {
        Some(made) => made,
        None => host()?.shared_buffer(crate::hostmem::Pool::Copies, len)?,
    };
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::trace!(
        start = format_args!("{start:#x}"),
        len,
        "host copy: of loose memory, made"
    );
    #[cfg(feature = "diagnostics")]
    if crate::bufobj::counts_miss(address as usize) {
        padded::window_made();
    }
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.skip_taken = !over_taken;
    shadow.mapped = is_mapped;
    shadow.recompute_hot_flags(false, false, false, false, true, false);
    if !is_mapped {
        shadow.place.refused(len);
    }
    let fresh = Arc::new(shadow);
    let mut map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = map.get(&(start, len)) {
        let winner = existing.clone();
        note(&winner);
        drop(map);
        drop(fresh);
        return Some(winner);
    }
    note(&fresh);
    crate::cardmem::placeline::note(&fresh);
    map.insert((start, len), fresh.clone());
    LOOSE_MAX_LEN.fetch_max(len, Ordering::Release);
    LOOSE_COUNT.store(map.len(), Ordering::Release);
    CACHE_EPOCHS.loose_gen.fetch_add(1, Ordering::Release);
    crate::descriptor::stage::changed(start, start + len);
    crate::bufahead::note_created();
    Some(fresh)
}

/// Opt-in `LARP_PLACE_MOVE`: whether `copy` still has room under the card caps.
pub(crate) fn place_can_move(copy: &Arc<Shadow>, bytes: u64) -> bool {
    let Some(host) = host() else { return false };
    if copy.is_window_flag() {
        let most = window_mapped_limit();
        most > 0 && MAPPED[0].load(Ordering::Relaxed) + bytes <= most
    } else {
        let most = card_most_bytes();
        most > 0
            && (CARD_LEAST..1 << 30).contains(&bytes)
            && host.card_ready()
            && CARD_BYTES[0].load(Ordering::Relaxed) + bytes <= most
    }
}

/// Opt-in `LARP_PLACE_MOVE`: removes `copy` from its table so the next draw
/// re-creates it on the card.
pub(crate) fn place_move(copy: &Arc<Shadow>) -> bool {
    let (start, len) = (copy.start, copy.len);
    if copy.is_window_flag() {
        let old = {
            let mut map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
            if !map.get(&(start, len)).is_some_and(|s| Arc::ptr_eq(s, copy)) {
                return false;
            }
            let old = map.remove(&(start, len));
            LOOSE_COUNT.store(map.len(), Ordering::Release);
            CACHE_EPOCHS.loose_gen.fetch_add(1, Ordering::Release);
            crate::descriptor::stage::changed(start, start + len);
            old
        };
        drop(old);
        return true;
    }
    let (old, drained) = {
        let mut map = buffers_write();
        let found = map
            .map
            .range((start, 0)..=(start, usize::MAX))
            .find(|(_, e)| e.shadow.as_ref().is_some_and(|s| Arc::ptr_eq(s, copy)))
            .map(|(&key, entry)| (key, entry.end, entry.object.clone()));
        let Some((key, end, object)) = found else {
            return false;
        };
        if let Some(object) = object {
            object.invalidate_cached_shadow();
        }
        if let Some(rb) = copy.readback() {
            rb.invalidate_copy();
        }
        let old = map.map.get_mut(&key).and_then(|e| e.shadow.take());
        map.set_entry_shadow(key, end, None, true);
        crate::descriptor::stage::taken_changed(start, end);
        let drained = map.reclaim_dir_retired(false);
        (old, drained)
    };
    reap_dir_retired(drained);
    drop(old);
    true
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    // Non-blocking snapshot during device-removal reporting (`01-vodka 658fe2e`):
    // a thread holding `BUFFERS` or `LOOSE` may be unwinding or waiting on `fail()`.
    let Ok(buffers) = BUFFERS.try_read() else {
        return "; title memory copies unavailable (buffers)".into();
    };
    let mut all: Vec<(u64, u64, u64)> = buffers
        .values()
        .filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len)))
        .collect();
    drop(buffers);
    let Ok(loose) = LOOSE.try_lock() else {
        return "; title memory copies unavailable (loose)".into();
    };
    all.extend(loose.values().map(|s| (s.gpu, s.start, s.len)));
    drop(loose);
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}

#[cfg(test)]
mod mem6_tests {
    use super::*;

    static MEM6_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn merge_piece_and_back_piece_account_bytes_and_detect_conflicts() {
        let _guard = MEM6_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let before = mem6_counters();
        let now = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let was = [1u8, 2, 0, 0, 5, 6, 7, 8];
        let mut title = [1u8, 2, 9, 9, 5, 6, 7, 8];
        let mut runs = Vec::new();
        let merged = merge_piece(&now, &was, &mut title, 0, &mut runs);
        assert_eq!(merged, 2);
        assert_eq!(runs, vec![(2, 2)]);
        assert_eq!(title, [1, 2, 3, 4, 5, 6, 7, 8]);
        let after = mem6_counters();
        assert_eq!(after.merge_piece_calls, before.merge_piece_calls + 1);
        assert_eq!(after.merge_piece_bytes, before.merge_piece_bytes + 2);

        // Zero-diff promotion path: when GPU bytes equal snapshot, merged bytes stay 0.
        let mut title_same = now;
        let mut no_runs = Vec::new();
        let before_same = mem6_counters();
        let merged_same = merge_piece(&now, &now, &mut title_same, 0, &mut no_runs);
        assert_eq!(merged_same, 0);
        assert!(no_runs.is_empty());
        assert_eq!(
            mem6_counters().merge_piece_bytes,
            before_same.merge_piece_bytes
        );

        // Concurrent CPU write inside declared range (byte 0: host==old==1, title==99).
        let mut host_buf = now;
        let mut scratch = Vec::new();
        let mut bp_runs = Vec::new();
        let res_same = back_piece(&mut host_buf, &was, &mut scratch, &mut bp_runs, |_, dst| {
            dst.copy_from_slice(&[3, 4]);
            true
        });
        assert_eq!(res_same, None);
        let mut host_buf2 = now;
        let res_diff = back_piece(&mut host_buf2, &was, &mut scratch, &mut bp_runs, |_, dst| {
            dst.copy_from_slice(&[9, 9]);
            true
        });
        assert_eq!(res_diff, Some((2, 2, false)));
        assert!(!has_concurrent_cpu_write(&now, &was, &now));
        let mut cpu_mutated = was;
        cpu_mutated[0] = 0xAA;
        assert!(has_concurrent_cpu_write(&now, &was, &cpu_mutated));
    }

    #[test]
    fn readback_ring_counter_and_taken_skip_accounting() {
        let _guard = MEM6_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let before = mem6_counters();
        note_declared_writes(3);
        note_readback_ring_bytes(4096);
        note_gpu_internal_taken_skip();
        let after = mem6_counters();
        assert_eq!(after.declared_writes_total, before.declared_writes_total + 3);
        assert_eq!(after.readback_ring_bytes, before.readback_ring_bytes + 4096);
        assert_eq!(
            after.gpu_internal_taken_skips,
            before.gpu_internal_taken_skips + 1
        );
        assert_eq!(after.merge_piece_bytes, before.merge_piece_bytes);
    }

    #[test]
    fn readback_audit_formats_top_offenders_and_parses_env() {
        assert!(!parse_readback_audit(None));
        assert!(!parse_readback_audit(Some("0")));
        assert!(parse_readback_audit(Some("1")));
        assert!(parse_readback_audit(Some("true")));
        let mut map = BTreeMap::new();
        map.insert(
            0x1000,
            AuditOffender {
                guest_addr: 0x1000,
                byte_len: 4096,
                declared_writes: 10,
                merged_bytes: 128,
                is_window: false,
                is_card: false,
            },
        );
        map.insert(
            0x2000,
            AuditOffender {
                guest_addr: 0x2000,
                byte_len: 65536,
                declared_writes: 4,
                merged_bytes: 2048,
                is_window: true,
                is_card: true,
            },
        );
        let summary = format_readback_audit_summary(&map);
        let pos_2000 = summary.find("0x2000").expect("top offender first");
        let pos_1000 = summary.find("0x1000").expect("second offender");
        assert!(pos_2000 < pos_1000);
        assert!(summary.contains("win+card"));
        assert!(summary.contains("buf"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fault_lookup_skips_busy_shadow_tables() {
        let busy = BUFFERS.write().unwrap();
        assert!(near(1).contains("unavailable (buffers)"));
        drop(busy);
        let _busy = LOOSE.lock().unwrap();
        assert!(near(1).contains("unavailable (loose)"));
    }

    /// The memory line's count of windows: each copy once, and apart those
    /// the sweep cannot let go, by what keeps them.
    #[test]
    fn windows_are_counted_once_and_by_what_keeps_them() {
        const MIB: u64 = 1 << 20;
        // Copy, bytes, holders of the `Arc`, references on the host buffer.
        let windows = [
            // Held by the table alone, shown by no slot: the sweep's to take.
            (0x1000, 4 * MIB, 1, 1),
            // A list, a pass or a numbering holds it too.
            (0x2000, 4 * MIB, 2, 1),
            // A view slot shows its buffer.
            (0x3000, 8 * MIB, 1, 2),
            // Both.
            (0x4000, 4 * MIB, 3, 5),
            // The first again, under another key.
            (0x1000, 4 * MIB, 1, 1),
        ];
        assert_eq!(windows_held(windows.into_iter()), [4, 20 * MIB, 2, 8 * MIB, 2, 12 * MIB]);
        assert_eq!(windows_held(std::iter::empty()), [0; 6]);
    }

    /// A window's place and size follow from the ask alone, so the same
    /// memory asked for again finds the same window and the table gains no
    /// entry: it grows only with the memory the title's asks reach.
    #[test]
    fn asks_in_one_window_share_its_key() {
        let base = 0x4000_0000u64;
        let first = window_of(base + 0x1000, base + 0x1001, WINDOW);
        assert_eq!(first, (base, WINDOW));
        assert_eq!(window_of(base + WINDOW - 0x100, base + WINDOW, WINDOW), first);
        // An ask that crosses the window's end takes the next one too,
        // under a key of its own.
        assert_eq!(window_of(base + WINDOW - 0x100, base + WINDOW + 1, WINDOW), (base, 2 * WINDOW));
    }

    #[test]
    fn changed_runs_matches_scalar_across_edge_cases_and_fuzz() {
        // Empty, short, and exact-boundary lengths.
        for len in [0usize, 1, 7, 8, 15, 31, 32, 33, 63, 64, 65, 95, 96, 128, 257] {
            let a = vec![0x5Au8; len];
            let b = vec![0x5Au8; len];
            assert_eq!(changed_runs(&a, &b), changed_runs_scalar(&a, &b));

            let c = vec![0xA5u8; len];
            assert_eq!(changed_runs(&a, &c), changed_runs_scalar(&a, &c));
        }

        // Single-byte diff at every offset 0..72 and unaligned sub-slice offsets 0..32.
        let base = vec![0x11u8; 104];
        for start in 0..32 {
            let a = &base[start..start + 72];
            for pos in 0..72 {
                let mut b = a.to_vec();
                b[pos] ^= 0xFF;
                assert_eq!(changed_runs(a, &b), changed_runs_scalar(a, &b));
                assert_eq!(changed_runs(a, &b), vec![(pos, 1)]);
            }
        }

        // Unequal slice lengths: must stop at min(now.len(), was.len()).
        let short = vec![1u8; 40];
        let long = vec![2u8; 96];
        assert_eq!(changed_runs(&short, &long), changed_runs_scalar(&short, &long));
        assert_eq!(changed_runs(&long, &short), changed_runs_scalar(&long, &short));

        // Deterministic fuzz across 4 KiB buffers with sparse, dense, and alternating runs.
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for case in 0..64 {
            let len = 4096 - (case % 33);
            let mut a = vec![0u8; len];
            for byte in &mut a {
                *byte = (next() & 0xFF) as u8;
            }
            let mut b = a.clone();
            match case % 4 {
                0 => {
                    // Sparse 1..64 byte runs.
                    for _ in 0..12 {
                        let off = (next() as usize) % len;
                        let run = 1 + ((next() as usize) % 64).min(len - off);
                        for j in off..off + run {
                            b[j] ^= 1;
                        }
                    }
                }
                1 => {
                    // Alternating equal/diff every few bytes (float-like pattern).
                    for j in (0..len).step_by(4) {
                        b[j] ^= 0x0F;
                        if j + 1 < len {
                            b[j + 1] ^= 0xF0;
                        }
                    }
                }
                2 => {
                    // Long contiguous diff crossing multiple 32-byte boundaries.
                    let off = 17 + (case % 31);
                    let end = (len - 19).max(off);
                    for j in off..end {
                        b[j] = b[j].wrapping_add(1);
                    }
                }
                _ => {
                    // Identical buffer (hot unchanged-page fast path).
                }
            }
            assert_eq!(changed_runs(&a, &b), changed_runs_scalar(&a, &b));
        }
    }

    #[test]
    fn padded_fed_heap_resolves_all_12_byte_offsets_from_zero() {
        const PAD: u64 = 2 << 16;
        const TITLE_SIZE: u64 = 16 << 20;
        const HEAP_BYTES: u64 = PAD + TITLE_SIZE;
        for offset in [4u64, 8, 13_232, 25_408, 65_540, 131_080] {
            let (from, view_offset, bytes) =
                select_element_grid(PAD, HEAP_BYTES, offset, 12).expect("12-byte grid must exist");
            assert_eq!(from % (1 << 16), 0, "placed offset must be 64 KiB aligned");
            assert_eq!(view_offset % 12, 0, "view offset must be a multiple of 12");
            assert_eq!(from + view_offset, PAD + offset, "must address exact title byte");
            assert_eq!(from + bytes, HEAP_BYTES, "buffer end must stay clamped to title end");
            assert!(view_offset < bytes);
        }
    }
}

/// Chooses a 64 KiB-aligned heap offset `from` in a padded heap `[0, heap_bytes)`
/// whose title buffer starts at `origin`, such that `(origin + offset) - from` is a
/// whole multiple of `element`. Returns `(from, view_offset, buffer_bytes)`.
fn select_element_grid(origin: u64, heap_bytes: u64, offset: u64, element: u64) -> Option<(u64, u64, u64)> {
    if element == 0 {
        return None;
    }
    let line = 1u64 << 16;
    let abs_offset = origin.checked_add(offset)?;
    if abs_offset >= heap_bytes {
        return None;
    }
    // Prefer back-steps into the front pad (`from < origin`): valid for ANY `offset >= 0`.
    let back_lines = origin / line;
    for k in 1..=back_lines {
        let from = origin - k * line;
        let view_offset = abs_offset - from;
        if view_offset.is_multiple_of(element) && from < heap_bytes {
            return Some((from, view_offset, heap_bytes - from));
        }
    }
    // Forward steps for any non-12-byte element stride that needs more than `back_lines` phases.
    let k = (1..element).find(|&k| k * line <= offset && (offset - k * line).is_multiple_of(element))?;
    let from = origin.checked_add(k * line)?;
    if from >= heap_bytes {
        return None;
    }
    Some((from, abs_offset - from, heap_bytes - from))
}

/// Sub-allocator packing small (`<= 48 KiB`) `bufobj` and non-readback `wcheap`
/// host copies into 4 MiB `DEFAULT` slab `ID3D12Resource`s at `1536`-byte alignment
/// (`lcm(512, 256, 16, 12)`), eliminating 64 KiB D3D12 buffer alignment waste
/// (~300-350 MiB VRAM + WC commit across ~5,500 small buffers).
mod slab {
    use std::collections::BTreeMap;
    use std::sync::{Mutex, OnceLock};

    use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

    pub(super) const SLAB_BYTES: u64 = 8 << 20;
    const SLAB_BYTES_ULTRA_LOW: u64 = 4 << 20;

    fn slab_bytes_for(ultra_low: bool, env: Option<&str>) -> u64 {
        let on = match env.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("1" | "on" | "true" | "yes") => true,
            Some("0" | "off" | "false" | "no") => false,
            _ => ultra_low,
        };
        if on { SLAB_BYTES_ULTRA_LOW } else { SLAB_BYTES }
    }

    fn slab_bytes() -> u64 {
        static BYTES: OnceLock<u64> = OnceLock::new();
        *BYTES.get_or_init(|| {
            let env = std::env::var("LARP_SHADOW_SLAB_4MB").ok();
            let ultra = crate::cardmem::cached_figures()
                .or_else(crate::cardmem::figures)
                .is_some_and(|f| crate::texheap::is_ultra_low_vram_budget(f.budget));
            let bytes = slab_bytes_for(ultra, env.as_deref());
            if bytes != SLAB_BYTES {
                tracing::info!(
                    slab_mb = bytes >> 20,
                    ultra_low_vram = ultra,
                    "shadow slabs: using 4 MiB slabs (LARP_SHADOW_SLAB_4MB=0 restores 8 MiB)"
                );
            }
            bytes
        })
    }
    /// `3 * 512 = 1536`: divisible by 1, 2, 4, 8, 12 (`R32G32B32`), 16 (`raw_window`),
    /// 256 (CBV), and 512 (`D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT`).
    pub(super) const ALIGN: u64 = 1536;
    /// Stage 3.5: Exact multiple of `ALIGN` (`64 * 1536 = 98,304 = 96 KiB`), doubling
    /// ReBAR direct-write slab coverage for title buffer objects with zero 64 KiB rounding waste.
    pub(super) const MAX_LEN: u64 = 96 << 10;
    /// Cap for opt-in `LARP_SMALL_UPLOAD_SLAB=1` zeroed `Taken` ring `GPU_UPLOAD`
    /// sub-allocations (`32 * 1536 = 49,152 = 48 KiB`, `V6-C2`).
    pub(super) const SMALL_UPLOAD_MAX_LEN: u64 = 48 << 10;

    pub(super) fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        crate::host::Host::placed_shadows_enabled()
            && *ON.get_or_init(|| {
                !matches!(
                    std::env::var("LARP_SHADOW_SLABS").ok().as_deref(),
                    Some("0" | "false" | "off")
                )
            })
    }

    pub(super) fn zero_buf() -> Option<ID3D12Resource> {
        static ZERO: OnceLock<Option<ID3D12Resource>> = OnceLock::new();
        ZERO.get_or_init(|| {
            let host = crate::host::host()?;
            let (buf, data) = host.upload_buffer(crate::hostmem::Pool::Upload, 64 << 10)?;
            // SAFETY: persistent upload mapping of 64 KiB.
            unsafe { std::ptr::write_bytes(data, 0, 64 << 10) };
            crate::host::name(&buf, || "shadow slab zero-fill source (64 KiB)".into());
            Some(buf)
        })
        .clone()
    }

    pub(super) struct Lease {
        slab: usize,
        direct: bool,
        pub(super) base: u64,
        pub(super) len: u64,
    }

    impl Drop for Lease {
        fn drop(&mut self) {
            if self.len == 0 {
                return;
            }
            let drop_buf = {
                let mut pool = if self.direct {
                    DIRECT_SLABS.lock().unwrap_or_else(|e| e.into_inner())
                } else {
                    SLABS.lock().unwrap_or_else(|e| e.into_inner())
                };
                let Some(Some(s)) = pool.get_mut(self.slab) else {
                    return;
                };
                s.free_range(self.base, self.len);
                let empty = s.is_empty();
                let keep_one = pool.iter().flatten().count() <= 1;
                if empty && !keep_one {
                    pool[self.slab].take().map(|s| s.buffer)
                } else {
                    None
                }
            };
            drop(drop_buf);
        }
    }

    struct Slab {
        buffer: ID3D12Resource,
        data: *mut u8,
        gpu: u64,
        cap: u64,
        /// Bump frontier of guaranteed-zeroed virgin memory `[virgin, cap)`.
        virgin: u64,
        /// Coalesced freed intervals `(base -> len)` returned after GPU retirement.
        free: BTreeMap<u64, u64>,
        free_bytes: u64,
    }
    // SAFETY: D3D12 resources are free-threaded; `data` is a persistent WC mapping.
    unsafe impl Send for Slab {}

    impl Slab {
        fn is_empty(&self) -> bool {
            self.free_bytes + (self.cap - self.virgin) == self.cap
        }

        fn alloc_virgin(&mut self, slot: u64) -> Option<u64> {
            if self.virgin + slot <= self.cap {
                let base = self.virgin;
                self.virgin += slot;
                Some(base)
            } else {
                None
            }
        }

        fn alloc_free(&mut self, slot: u64) -> Option<u64> {
            if self.free_bytes < slot {
                return None;
            }
            let (&at, &n) = self.free.iter().find(|&(_, &n)| n >= slot)?;
            self.free.remove(&at);
            if n > slot {
                self.free.insert(at + slot, n - slot);
            }
            self.free_bytes -= slot;
            Some(at)
        }

        fn free_range(&mut self, mut base: u64, mut len: u64) {
            self.free_bytes += len;
            // Coalesce with preceding adjacent range if present.
            if let Some((&prev_at, &prev_len)) = self.free.range(..base).next_back()
                && prev_at + prev_len == base
            {
                self.free.remove(&prev_at);
                base = prev_at;
                len += prev_len;
            }
            // Coalesce with following adjacent range if present.
            if let Some(&next_len) = self.free.get(&(base + len)) {
                self.free.remove(&(base + len));
                len += next_len;
            }
            self.free.insert(base, len);
        }
    }

    static SLABS: Mutex<Vec<Option<Slab>>> = Mutex::new(Vec::new());
    static CREATING: Mutex<()> = Mutex::new(());
    static DIRECT_SLABS: Mutex<Vec<Option<Slab>>> = Mutex::new(Vec::new());
    static DIRECT_CREATING: Mutex<()> = Mutex::new(());

    fn try_alloc_locked(
        pool: &mut [Option<Slab>],
        slot: u64,
        prefer_virgin: bool,
        direct: bool,
    ) -> Option<(ID3D12Resource, *mut u8, u64, Lease, bool)> {
        if prefer_virgin {
            for (i, entry) in pool.iter_mut().enumerate() {
                if let Some(s) = entry
                    && let Some(base) = s.alloc_virgin(slot)
                {
                    let ptr = if s.data.is_null() {
                        std::ptr::null_mut()
                    } else {
                        // SAFETY: `base + slot <= SLAB_BYTES` within the mapped slab.
                        unsafe { s.data.add(base as usize) }
                    };
                    return Some((s.buffer.clone(), ptr, s.gpu + base, Lease { slab: i, direct, base, len: slot }, true));
                }
            }
            for (i, entry) in pool.iter_mut().enumerate() {
                if let Some(s) = entry
                    && let Some(base) = s.alloc_free(slot)
                {
                    let ptr = if s.data.is_null() {
                        std::ptr::null_mut()
                    } else {
                        // SAFETY: `base + slot <= SLAB_BYTES` within the mapped slab.
                        unsafe { s.data.add(base as usize) }
                    };
                    return Some((s.buffer.clone(), ptr, s.gpu + base, Lease { slab: i, direct, base, len: slot }, false));
                }
            }
        } else {
            for (i, entry) in pool.iter_mut().enumerate() {
                if let Some(s) = entry
                    && let Some(base) = s.alloc_free(slot)
                {
                    let ptr = if s.data.is_null() {
                        std::ptr::null_mut()
                    } else {
                        // SAFETY: `base + slot <= SLAB_BYTES` within the mapped slab.
                        unsafe { s.data.add(base as usize) }
                    };
                    return Some((s.buffer.clone(), ptr, s.gpu + base, Lease { slab: i, direct, base, len: slot }, false));
                }
            }
            for (i, entry) in pool.iter_mut().enumerate() {
                if let Some(s) = entry
                    && let Some(base) = s.alloc_virgin(slot)
                {
                    let ptr = if s.data.is_null() {
                        std::ptr::null_mut()
                    } else {
                        // SAFETY: `base + slot <= SLAB_BYTES` within the mapped slab.
                        unsafe { s.data.add(base as usize) }
                    };
                    return Some((s.buffer.clone(), ptr, s.gpu + base, Lease { slab: i, direct, base, len: slot }, true));
                }
            }
        }
        None
    }

    pub(super) fn alloc(len: u64, prefer_virgin: bool) -> Option<(ID3D12Resource, u64, Lease, bool)> {
        let slot = len.max(1).next_multiple_of(ALIGN);
        if slot > MAX_LEN {
            return None;
        }
        {
            let mut pool = SLABS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((b, _, g, l, v)) = try_alloc_locked(&mut pool, slot, prefer_virgin, false) {
                return Some((b, g, l, v));
            }
        }
        // Single-flight slab creation outside `SLABS` lock.
        let _creating = CREATING.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut pool = SLABS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((b, _, g, l, v)) = try_alloc_locked(&mut pool, slot, prefer_virgin, false) {
                return Some((b, g, l, v));
            }
        }
        let host = crate::host::host()?;
        let cap = slab_bytes();
        let buffer = host.uav_buffer(crate::hostmem::Pool::Copies, cap)?;
        crate::host::name(&buffer, || format!("shadow small-buffer slab ({} MiB)", cap >> 20));
        // SAFETY: live D3D12 buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut pool = SLABS.lock().unwrap_or_else(|e| e.into_inner());
        let idx = match pool.iter().position(Option::is_none) {
            Some(i) => {
                pool[i] = Some(Slab {
                    buffer: buffer.clone(),
                    data: std::ptr::null_mut(),
                    gpu,
                    cap,
                    virgin: slot,
                    free: BTreeMap::new(),
                    free_bytes: 0,
                });
                i
            }
            None => {
                let i = pool.len();
                pool.push(Some(Slab {
                    buffer: buffer.clone(),
                    data: std::ptr::null_mut(),
                    gpu,
                    cap,
                    virgin: slot,
                    free: BTreeMap::new(),
                    free_bytes: 0,
                }));
                i
            }
        };
        Some((buffer, gpu, Lease { slab: idx, direct: false, base: 0, len: slot }, true))
    }

    /// Allocates a slice inside a 4 MiB ReBAR `GPU_UPLOAD` small-buffer slab
    /// for `Shadow::uploaded_copy` (`bufobj`). Returns `None` when ReBAR is
    /// unavailable or `LARP_BUFOBJ_DIRECT=0`.
    pub(super) fn alloc_direct(len: u64) -> Option<(ID3D12Resource, *mut u8, u64, Lease, bool)> {
        let slot = len.max(1).next_multiple_of(ALIGN);
        if slot > MAX_LEN {
            return None;
        }
        {
            let mut pool = DIRECT_SLABS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(hit) = try_alloc_locked(&mut pool, slot, false, true) {
                return Some(hit);
            }
        }
        let _creating = DIRECT_CREATING.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut pool = DIRECT_SLABS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(hit) = try_alloc_locked(&mut pool, slot, false, true) {
                return Some(hit);
            }
        }
        let host = crate::host::host()?;
        let cap = slab_bytes();
        let (buffer, data) = host.uav_buffer_direct(crate::hostmem::Pool::Copies, cap)?;
        crate::host::name(&buffer, || format!("shadow direct GPU_UPLOAD slab ({} MiB)", cap >> 20));
        // SAFETY: live D3D12 buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut pool = DIRECT_SLABS.lock().unwrap_or_else(|e| e.into_inner());
        let idx = match pool.iter().position(Option::is_none) {
            Some(i) => {
                pool[i] = Some(Slab {
                    buffer: buffer.clone(),
                    data,
                    gpu,
                    cap,
                    virgin: slot,
                    free: BTreeMap::new(),
                    free_bytes: 0,
                });
                i
            }
            None => {
                let i = pool.len();
                pool.push(Some(Slab {
                    buffer: buffer.clone(),
                    data,
                    gpu,
                    cap,
                    virgin: slot,
                    free: BTreeMap::new(),
                    free_bytes: 0,
                }));
                i
            }
        };
        Some((buffer, data, gpu, Lease { slab: idx, direct: true, base: 0, len: slot }, true))
    }

    /// Guarantees a `DIRECT_SLABS` slice is zero-initialized before handing it
    /// to a caller expecting zeroed memory: virgin slices come from a zeroed
    /// committed `GPU_UPLOAD` heap (`D3D12_HEAP_FLAG_NONE`), while recycled
    /// slices from `free` are explicitly zeroed via the persistent mapping.
    ///
    /// # Safety
    /// When `!virgin && !ptr.is_null()`, `ptr` must be valid for `len` writable bytes.
    pub(super) unsafe fn ensure_direct_slice_zeroed(ptr: *mut u8, len: u64, virgin: bool) -> bool {
        if virgin {
            return true;
        }
        if ptr.is_null() {
            return false;
        }
        // SAFETY: caller guarantees `ptr` points to `len` writable mapped bytes.
        unsafe { std::ptr::write_bytes(ptr, 0, len as usize) };
        true
    }

    /// Allocates a guaranteed-zeroed `<= 48 KiB` slice from the 8 MiB
    /// `DIRECT_SLABS` `GPU_UPLOAD` pool (`LARP_SMALL_UPLOAD_SLAB=1`, `V6-C2`).
    pub(super) fn alloc_direct_zeroed(len: u64) -> Option<(ID3D12Resource, *mut u8, u64, Lease)> {
        if len == 0 || len > SMALL_UPLOAD_MAX_LEN {
            return None;
        }
        let (buffer, ptr, gpu, lease, virgin) = alloc_direct(len)?;
        // SAFETY: `alloc_direct` returns a slice valid for `lease.len` bytes.
        if unsafe { !ensure_direct_slice_zeroed(ptr, lease.len, virgin) } {
            drop(lease);
            return None;
        }
        Some((buffer, ptr, gpu, lease))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn slab_alignment_satisfies_all_d3d12_views_and_copies() {
            for div in [1u64, 2, 4, 8, 12, 16, 256, 512] {
                assert_eq!(ALIGN % div, 0, "ALIGN={ALIGN} must divide by {div}");
            }
            assert_eq!(MAX_LEN % ALIGN, 0);
            assert_eq!(SMALL_UPLOAD_MAX_LEN % ALIGN, 0);
            assert_eq!(SLAB_BYTES % 65536, 0);
            assert_eq!(SLAB_BYTES_ULTRA_LOW % 65536, 0);
            assert_eq!(slab_bytes_for(true, None), SLAB_BYTES_ULTRA_LOW);
            assert_eq!(slab_bytes_for(false, None), SLAB_BYTES);
            assert_eq!(slab_bytes_for(true, Some("0")), SLAB_BYTES);
            assert_eq!(slab_bytes_for(false, Some("1")), SLAB_BYTES_ULTRA_LOW);
        }

        #[test]
        fn small_upload_slab_defaults_off_and_zeroes_recycled_slices() {
            assert!(!super::super::Shadow::small_upload_slab_for(None));
            assert!(!super::super::Shadow::small_upload_slab_for(Some("0")));
            assert!(!super::super::Shadow::small_upload_slab_for(Some("off")));
            assert!(super::super::Shadow::small_upload_slab_for(Some("1")));
            assert!(super::super::Shadow::small_upload_slab_for(Some("true")));

            // Virgin slice leaves bytes untouched (already zeroed by D3D12_HEAP_FLAG_NONE).
            let mut buf = [0xA5u8; 64];
            assert!(unsafe { ensure_direct_slice_zeroed(buf.as_mut_ptr(), 64, true) });
            assert!(buf.iter().all(|&b| b == 0xA5));
            // Recycled non-virgin slice MUST be zeroed before handing out.
            assert!(unsafe { ensure_direct_slice_zeroed(buf.as_mut_ptr(), 64, false) });
            assert!(buf.iter().all(|&b| b == 0));
            // Null mapping on recycled slice fails closed instead of returning unzeroed memory.
            assert!(!unsafe { ensure_direct_slice_zeroed(std::ptr::null_mut(), 64, false) });
        }

        #[test]
        fn free_range_coalesces_left_right_and_both() {
            let mut free: BTreeMap<u64, u64> = BTreeMap::new();
            let mut free_bytes = 0u64;
            let insert = |free: &mut BTreeMap<u64, u64>, fb: &mut u64, mut base: u64, mut len: u64| {
                *fb += len;
                if let Some((&prev_at, &prev_len)) = free.range(..base).next_back()
                    && prev_at + prev_len == base
                {
                    free.remove(&prev_at);
                    base = prev_at;
                    len += prev_len;
                }
                if let Some(&next_len) = free.get(&(base + len)) {
                    free.remove(&(base + len));
                    len += next_len;
                }
                free.insert(base, len);
            };
            insert(&mut free, &mut free_bytes, 0, ALIGN);
            insert(&mut free, &mut free_bytes, 2 * ALIGN, ALIGN);
            assert_eq!(free.len(), 2);
            // Bridge the gap -> single coalesced interval `[0, 3 * ALIGN)`.
            insert(&mut free, &mut free_bytes, ALIGN, ALIGN);
            assert_eq!(free.len(), 1);
            assert_eq!(free.get(&0), Some(&(3 * ALIGN)));
            assert_eq!(free_bytes, 3 * ALIGN);
        }
    }
}

#[cfg(test)]
mod cold_skip_and_dirty4k_tests {
    use super::{cold_skip, plan_stale_piece_spans, plan_stale_spans};
    use crate::watch::PAGE;

    #[test]
    fn plan_stale_spans_copies_only_contiguous_dirty_4k_runs_and_falls_back_safely() {
        const KERNEL_PAGE: usize = 4096;
        let base_page = 0x10_000usize;
        let start = base_page * PAGE;
        let len = 2 * PAGE;
        let mut copied = vec![0u64; 2];

        let p0 = plan_stale_spans(
            start, len, &mut copied, None, start, start + len, 10,
            &[(base_page, 10)], &[(base_page, 10, 0, 0x0002)], None,
        );
        assert_eq!(p0.runs, vec![(start, start + len)]);
        assert_eq!(copied, vec![10, 10]);

        let mask0 = (1u16 << 1) | (1u16 << 2) | (1u16 << 5);
        let p1 = plan_stale_spans(
            start, len, &mut copied, None, start, start + len, 20,
            &[(base_page, 20)], &[(base_page, 20, 5, mask0)], None,
        );
        assert_eq!(
            p1.runs,
            vec![
                (start + KERNEL_PAGE, start + 3 * KERNEL_PAGE),
                (start + 5 * KERNEL_PAGE, start + 6 * KERNEL_PAGE),
            ]
        );

        let p2 = plan_stale_spans(
            start, len, &mut copied, None, start, start + len, 30,
            &[(base_page, 30), (base_page + 1, 30)],
            &[(base_page, 30, 15, 1u16 << 15), (base_page + 1, 30, 10, 1u16 << 0)],
            None,
        );
        assert_eq!(p2.runs, vec![(start + 15 * KERNEL_PAGE, start + 17 * KERNEL_PAGE)]);

        let p3 = plan_stale_spans(
            start, len, &mut copied, None, start, start + len, 40,
            &[(base_page, 40)], &[(base_page, 40, 35, 1u16 << 1)], None,
        );
        assert_eq!(p3.runs, vec![(start, start + PAGE)]);

        let p4 = plan_stale_spans(
            start, len, &mut copied, None, start, start + len, 50,
            &[(base_page, 50)], &[(base_page, 50, 40, u16::MAX)], None,
        );
        assert_eq!(p4.runs, vec![(start, start + PAGE)]);
    }

    #[test]
    fn plan_stale_piece_spans_copies_only_dirty_4k_runs_clipped_to_pieces() {
        const KERNEL_PAGE: usize = 4096;
        let base_page = 0x20_000usize;
        let start = base_page * PAGE;
        let len = 2 * PAGE;
        let mut copied = vec![10u64; 2];
        let pieces = [
            (start + 2 * KERNEL_PAGE, start + 7 * KERNEL_PAGE),
            (start + 12 * KERNEL_PAGE, start + 20 * KERNEL_PAGE),
        ];
        let (runs, _) = plan_stale_piece_spans(
            start, len, &mut copied, &pieces, (start, start + len), 20,
            &[(base_page, 20), (base_page + 1, 20)],
            &[
                (base_page, 20, 10, (1u16 << 0) | (1u16 << 3) | (1u16 << 4) | (1u16 << 12)),
                (base_page + 1, 20, 10, 1u16 << 1),
            ],
        );
        assert_eq!(
            runs,
            vec![
                (start + 3 * KERNEL_PAGE, start + 5 * KERNEL_PAGE),
                (start + 12 * KERNEL_PAGE, start + 13 * KERNEL_PAGE),
                (start + 17 * KERNEL_PAGE, start + 18 * KERNEL_PAGE),
            ]
        );
    }

    #[test]
    fn cold_skip_skips_untouched_2mib_chunks_and_catches_new_writes() {
        let base_page = 0x40_000usize;
        let chunk_pages = cold_skip::CHUNK_PAGES;
        let pages = 2 * chunk_pages;
        let start = base_page * PAGE;
        let len = pages * PAGE;
        let mut copied = vec![0u64; pages];
        let mut verified = vec![0u64; 2];
        let mut journal = cold_skip::Written::new();
        journal.insert(base_page + 3, 10);
        let mut written = Vec::new();
        let mut marks = Vec::new();
        journal.extend_noted(base_page, base_page + pages, Some(&mut marks), &mut written);
        let p1 = plan_stale_spans(
            start, len, &mut copied, Some(&mut verified), start, start + len, 10,
            &written, &[], Some(&marks),
        );
        assert_eq!(p1.runs, vec![(start, start + len)]);
        assert_eq!(p1.walked, 64);
        assert_eq!(p1.passed, 0);

        written.clear();
        marks.clear();
        journal.extend_noted(base_page, base_page + pages, Some(&mut marks), &mut written);
        let p2 = plan_stale_spans(
            start, len, &mut copied, Some(&mut verified), start, start + len, 11,
            &written, &[], Some(&marks),
        );
        assert!(p2.runs.is_empty());
        assert_eq!(p2.walked, 0);
        assert_eq!(p2.passed, 64);

        let dirty_page = base_page + chunk_pages + 5;
        journal.insert(dirty_page, 12);
        written.clear();
        marks.clear();
        journal.extend_noted(base_page, base_page + pages, Some(&mut marks), &mut written);
        let p3 = plan_stale_spans(
            start, len, &mut copied, Some(&mut verified), start, start + len, 12,
            &written, &[], Some(&marks),
        );
        assert_eq!(p3.passed, 32);
        assert_eq!(p3.walked, 32);
        assert_eq!(p3.runs, vec![(dirty_page * PAGE, (dirty_page + 1) * PAGE)]);
    }

    #[test]
    fn tls_scratch_reuses_capacity_handles_reentrancy_unwind_and_cap() {
        use super::Scratch;
        thread_local! {
            static A: std::cell::Cell<Vec<(usize, u64)>> = const { std::cell::Cell::new(Vec::new()) };
            static B: std::cell::Cell<Vec<(usize, u64)>> = const { std::cell::Cell::new(Vec::new()) };
        }
        let mut list = Scratch::take(&A);
        list.extend((0..100).map(|i| (i, 1)));
        let (ptr, cap) = (list.as_ptr(), list.capacity());
        drop(list);
        for _ in 0..3 {
            let mut again = Scratch::take(&A);
            assert!(again.is_empty());
            assert_eq!((again.as_ptr(), again.capacity()), (ptr, cap));
            again.push((7, 7));
        }
        assert_eq!(Scratch::take(&B).capacity(), 0);

        // Nested take gets an independent Vec without panicking.
        let mut outer = Scratch::take(&A);
        outer.push((1, 10));
        {
            let mut inner = Scratch::take(&A);
            assert!(inner.is_empty());
            inner.push((2, 20));
            assert_eq!(outer.as_slice(), &[(1, 10)][..]);
        }
        outer.push((3, 30));
        assert_eq!(outer.as_slice(), &[(1, 10), (3, 30)][..]);
        drop(outer);
        assert!(Scratch::take(&A).is_empty());

        // Unwind still restores an empty Vec.
        let unwound = std::panic::catch_unwind(|| {
            let mut s = Scratch::take(&A);
            s.push((1, 1));
            panic!("unwind inside scratch scope");
        });
        assert!(unwound.is_err());
        assert!(Scratch::take(&A).is_empty());

        // Oversized capacity above KEEP_BYTES releases its heap buffer on drop.
        let most = crate::host::KEEP_BYTES / std::mem::size_of::<(usize, u64)>();
        let mut s = Scratch::take(&A);
        s.reserve_exact(most);
        assert_eq!(s.capacity(), most);
        drop(s);
        let mut s = Scratch::take(&A);
        assert_eq!(s.capacity(), most);
        s.reserve_exact(most + 1);
        drop(s);
        assert_eq!(Scratch::take(&A).capacity(), 0);
    }

    #[test]
    fn direct_bufobj_write_blocks_on_any_in_flight_or_recorded_hazard() {
        use super::can_direct_bufobj_write;
        // Completely idle shadow: safe for direct CPU ReBAR write.
        assert!(can_direct_bufobj_write(0, true, 10, 0, false, 10, 10));
        assert!(can_direct_bufobj_write(0, true, 0, 0, false, 0, 0));
        // Queued copy-queue upload pending in OWNED_SENDS.
        assert!(!can_direct_bufobj_write(1, true, 10, 0, false, 10, 10));
        // Standalone copy-queue DMA still in flight (copy_dma_idle == false).
        assert!(!can_direct_bufobj_write(0, false, 10, 0, false, 10, 10));
        // Graphics-queue PreBatch upload submitted in submission 11, GPU only finished 10.
        assert!(!can_direct_bufobj_write(0, true, 11, 0, false, 10, 10));
        // Command list recorded a reference in copies_held (not yet retired).
        assert!(!can_direct_bufobj_write(0, true, 10, 1, false, 10, 10));
        // Heap-indexed shadow blocked when frame-ahead is outstanding (or conservative mode unsubmitted).
        assert!(!can_direct_bufobj_write(0, true, 10, 0, true, 10, 10));
        // GPU still executing submission 11 that explicitly reads this shadow.
        assert!(!can_direct_bufobj_write(0, true, 10, 0, false, 11, 10));
        // Once submission 11 completes and copy DMA is idle, direct write is safe again.
        assert!(can_direct_bufobj_write(0, true, 11, 0, false, 11, 11));
    }

    #[test]
    fn inflight_read_uses_exact_fences_and_fails_closed() {
        use super::{InflightRead, classify_inflight_read};
        // Untracked or bindless-heap shadows always fail closed to Ahead.
        assert_eq!(classify_inflight_read(false, false, 0, 0, 0, [0, 0], 10, [100, 50]), InflightRead::Ahead);
        assert_eq!(classify_inflight_read(true, true, 0, 0, 0, [0, 0], 10, [100, 50]), InflightRead::Ahead);
        // Never submitted or already landed on relay -> None.
        assert_eq!(classify_inflight_read(true, false, 0, 0, 0, [0, 0], 0, [0, 0]), InflightRead::None);
        assert_eq!(classify_inflight_read(true, false, 10, 10, 0, [0, 0], 10, [0, 0]), InflightRead::None);
        // Submitted without finalized fence yet (or older unfenced submission still in flight) -> Ahead.
        assert_eq!(classify_inflight_read(true, false, 11, 0, 10, [110, 0], 10, [120, 50]), InflightRead::Ahead);
        assert_eq!(classify_inflight_read(true, false, 12, 11, 12, [110, 0], 10, [120, 50]), InflightRead::Ahead);
        // Once unfenced submission 11 finishes, exact fences of 12 are trusted.
        assert_eq!(classify_inflight_read(true, false, 12, 11, 12, [110, 40], 11, [120, 50]), InflightRead::None);
        // Only uncompleted queue fence(s) are returned.
        assert_eq!(
            classify_inflight_read(true, false, 12, 0, 12, [110, 60], 10, [120, 50]),
            InflightRead::Fences([0, 60])
        );
        assert_eq!(
            classify_inflight_read(true, false, 12, 0, 12, [130, 60], 10, [120, 50]),
            InflightRead::Fences([130, 60])
        );
        // Both queue fences completed ahead of relay FINISHED -> None.
        assert_eq!(
            classify_inflight_read(true, false, 12, 0, 12, [110, 50], 10, [110, 50]),
            InflightRead::None
        );
    }

    #[test]
    fn inflight_read_ignores_preparing_submission_until_finalized() {
        use super::{InflightRead, can_direct_bufobj_write, classify_inflight_read};
        // Submission 10 completed at gfx fence 110; submission 12 is currently
        // being prepared (`last_sub = 12`, `submitted_sub` still `10`, `last_fence_sub = 10`).
        // Direct CPU writes stay blocked by `last_sub = 12 > finished = 10`.
        assert!(!can_direct_bufobj_write(0, true, 0, 0, false, 12, 10));
        // Meanwhile `small_and_heap_send(12)` checks `submitted_sub = 10 <= finished = 10`
        // and does NOT self-poison into `Ahead`.
        assert_eq!(
            classify_inflight_read(true, false, 10, 0, 10, [110, 0], 10, [110, 0]),
            InflightRead::None
        );
        // Same if prior submission 11 is still in flight at gfx fence 125: exact fence, not Ahead.
        assert_eq!(
            classify_inflight_read(true, false, 11, 0, 11, [125, 0], 10, [120, 0]),
            InflightRead::Fences([125, 0])
        );
    }

    #[test]
    fn shadow_cache_line_layout() {
        use std::mem::{align_of, offset_of, size_of};
        use super::{
            FLAG_FED, FLAG_HAS_GATHER, FLAG_ONLY_HELD, FLAG_OWNED, FLAG_PIECES, FLAG_TAKEN,
            FLAG_TRACKS_INFLIGHT, FLAG_WINDOW, Shadow, pack_hot_flags,
        };

        assert_eq!(align_of::<Shadow>(), 64);
        assert_eq!(size_of::<Shadow>() % 64, 0);
        assert!(size_of::<Shadow>() <= 1024, "unexpected Shadow size: {}", size_of::<Shadow>());

        // CL0 (0..64): immutable / write-once hot bind, slab & tracking fields; `buffer` first for drop order.
        assert_eq!(offset_of!(Shadow, buffer), 0);
        assert!(offset_of!(Shadow, gpu) < 64);
        assert!(offset_of!(Shadow, start) < 64);
        assert!(offset_of!(Shadow, len) < 64);
        assert!(offset_of!(Shadow, direct) < 64);
        assert!(offset_of!(Shadow, uploaded) < 64);
        assert!(offset_of!(Shadow, base) < 64);
        assert!(offset_of!(Shadow, slot_len) < 64);
        assert!(offset_of!(Shadow, hot_flags) < 64);
        assert!(offset_of!(Shadow, mapped) < 64);
        assert!(offset_of!(Shadow, skip_taken) < 64);
        assert!(offset_of!(Shadow, wb_l0) < 64);
        assert!(offset_of!(Shadow, needs_zero) < 64);
        assert!(offset_of!(Shadow, unzeroed) < 64);
        assert!(offset_of!(Shadow, direct_ready) < 64);

        // CL1 (64..128): secondary read-mostly metadata (zero hot runtime writes).
        assert_eq!(offset_of!(Shadow, data), 64);
        assert!((64..128).contains(&offset_of!(Shadow, fed_direct)));
        assert!((64..128).contains(&offset_of!(Shadow, readback)));
        assert!((64..128).contains(&offset_of!(Shadow, host_shape)));
        assert!((64..128).contains(&offset_of!(Shadow, watched)));

        // CL2 (128..192): hold counter isolated from CL0/CL1 and submit stamps.
        assert_eq!(offset_of!(Shadow, held_lists), 128);

        // CL3 (192..256): submission & per-queue reader fence stamps (`V4-B4b`).
        assert_eq!(offset_of!(Shadow, last_sub), 192);
        assert!((192..256).contains(&offset_of!(Shadow, submitted_sub)));
        assert!((192..256).contains(&offset_of!(Shadow, last_fence_sub)));
        assert!((192..256).contains(&offset_of!(Shadow, unfenced_sub)));
        assert!((192..256).contains(&offset_of!(Shadow, last_fence)));
        assert!((192..256).contains(&offset_of!(Shadow, in_heap_spans)));

        // CL4 (256..320): direct upload & copy-queue synchronization (incl. `tail_zeroed`).
        assert_eq!(offset_of!(Shadow, direct_lock), 256);
        assert!((256..320).contains(&offset_of!(Shadow, last_copy_sub)));
        assert!((256..320).contains(&offset_of!(Shadow, last_copy_fence)));
        assert!((256..320).contains(&offset_of!(Shadow, watch_since)));
        assert!((256..320).contains(&offset_of!(Shadow, queued_copies)));
        assert!((256..320).contains(&offset_of!(Shadow, tail_zeroed)));

        // CL5 (320..384): relaxed usage counters.
        assert_eq!(offset_of!(Shadow, used), 320);
        assert!((320..384).contains(&offset_of!(Shadow, whole_at)));
        assert!((320..384).contains(&offset_of!(Shadow, seen)));
        assert!((320..384).contains(&offset_of!(Shadow, unsized_asks)));
        assert!((320..384).contains(&offset_of!(Shadow, asked)));

        // CL6+ (384..): cold read-only fields (`place` before all mirror mutexes on a separate CL).
        assert_eq!(offset_of!(Shadow, id), 384);
        let place_off = offset_of!(Shadow, place);
        assert!(place_off >= 384);
        let place_cl = place_off / 64;
        for mutex_off in [
            offset_of!(Shadow, copied),
            offset_of!(Shadow, sent),
            offset_of!(Shadow, verified),
            offset_of!(Shadow, clean_spans),
            offset_of!(Shadow, pending),
            offset_of!(Shadow, flights),
            offset_of!(Shadow, before),
            offset_of!(Shadow, held),
        ] {
            assert!(mutex_off > place_off && mutex_off / 64 > place_cl);
        }
        assert_eq!(offset_of!(Shadow, copied) % 64, 0);

        // Exhaustive 256-case parity check for packed CL0 `hot_flags`.
        for bits in 0u16..256 {
            let fed = (bits & 1) != 0;
            let owned = (bits & 2) != 0;
            let taken = (bits & 4) != 0;
            let pieces = (bits & 8) != 0;
            let window = (bits & 16) != 0;
            let has_gather = (bits & 32) != 0;
            let has_direct = (bits & 64) != 0;
            let has_uploaded = (bits & 128) != 0;
            let packed = pack_hot_flags(fed, owned, taken, pieces, window, has_gather, has_direct, has_uploaded);
            assert_eq!((packed & FLAG_FED) != 0, fed);
            assert_eq!((packed & FLAG_OWNED) != 0, owned);
            assert_eq!((packed & FLAG_TAKEN) != 0, taken);
            assert_eq!((packed & FLAG_PIECES) != 0, pieces);
            assert_eq!((packed & FLAG_WINDOW) != 0, window);
            assert_eq!((packed & FLAG_HAS_GATHER) != 0, has_gather);
            assert_eq!((packed & FLAG_ONLY_HELD) != 0, owned && !has_gather);
            assert_eq!(
                (packed & FLAG_TRACKS_INFLIGHT) != 0,
                has_direct || ((has_uploaded || taken) && !fed && !pieces && !has_gather)
            );
        }
    }

    #[test]
    fn pending_interval_set_carves_reopens_and_maintains_has_pending_flag() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let mut p = super::Pending::default();
        let flag = AtomicBool::new(false);
        assert!(super::clear_pending_if_empty(&flag, &p));
        assert!(!flag.load(Ordering::Acquire));

        // Closed range blocks `overlaps_clamped` but NOT `overlaps_open_clamped`.
        assert!(super::publish_pending_write(&flag, &mut p, |p| p.insert_closed((100, 140))));
        assert!(flag.load(Ordering::Acquire));
        assert_eq!(p.len(), 1);
        assert!(p.contains(&(100, 140)));
        assert_eq!(p.overlaps_clamped(90, 150), [(100, 140)]);
        assert!(p.overlaps_open_clamped(90, 150).is_empty());

        // Overlapping open carve still takes [120, 160) shifted by base=100.
        let mut parts = Vec::new();
        assert!(super::publish_pending_write(&flag, &mut p, |p| {
            p.insert_open_carving((120, 160), 120, 160, 100, &mut parts)
        }));
        assert_eq!(parts, [(20, 60)]);
        assert_eq!(p.overlaps_clamped(90, 170), [(100, 160)]);
        assert_eq!(p.overlaps_open_clamped(90, 170), [(120, 160)]);
        p.assert_invariants();

        // Reopening (100, 140) carves only the still-uncovered [100, 120) -> [0, 20).
        parts.clear();
        assert!(super::publish_pending_write(&flag, &mut p, |p| {
            p.insert_open_carving((100, 140), 100, 140, 100, &mut parts)
        }));
        assert_eq!(parts, [(0, 20)]);
        assert!(!p.insert_open_carving((100, 140), 100, 140, 100, &mut parts));
        assert_eq!(p.overlaps_open_clamped(0, 300), [(100, 160)]);

        // Removing one overlapping range preserves the other's coverage and keeps `flag` set.
        p.remove_many(&[(100, 140), (999, 1000)]);
        assert!(!super::clear_pending_if_empty(&flag, &p));
        assert!(flag.load(Ordering::Acquire));
        assert_eq!(p.overlaps_clamped(0, 300), [(120, 160)]);
        assert_eq!(p.overlaps_open_clamped(0, 300), [(120, 160)]);
        p.assert_invariants();

        // Removing the last range empties both interval sets and clears `flag`.
        p.remove_many(&[(120, 160)]);
        assert!(super::clear_pending_if_empty(&flag, &p));
        assert!(!flag.load(Ordering::Acquire));
        assert!(p.is_empty());
        assert!(p.overlaps_clamped(0, 300).is_empty());
        assert!(p.overlaps_open_clamped(0, 300).is_empty());
    }

    #[test]
    fn a_reference_keeps_its_bytes_where_the_store_failed() {
        let now: Vec<u8> = (0..32).map(|i| 100 + i).collect();
        let mut held = vec![0u8; 32];
        super::take_stored(&mut held, &now, 0, &[(4, 4), (20, 2)]);
        for (i, &b) in held.iter().enumerate() {
            let failed = (4..8).contains(&i) || (20..22).contains(&i);
            assert_eq!(b, if failed { 0 } else { now[i] }, "byte {i}");
        }
        let mut held = vec![0u8; 10];
        super::take_stored(&mut held, &now[6..16], 6, &[(4, 4), (14, 8)]);
        assert_eq!(held, [0, 0, 108, 109, 110, 111, 112, 113, 0, 0]);
        let mut held = vec![0u8; 32];
        super::take_stored(&mut held, &now, 0, &[]);
        assert_eq!(held, now);
    }

    #[test]
    fn a_store_into_memory_not_there_is_reported() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let bytes = [7u8; 64];
        // SAFETY: memory of the test's own, reserved and then committed in part.
        unsafe {
            let region = VirtualAlloc(std::ptr::null(), 0x2000, MEM_RESERVE, PAGE_READWRITE);
            assert!(!region.is_null());
            assert!(!VirtualAlloc(region, 0x1000, MEM_COMMIT, PAGE_READWRITE).is_null());
            let at = region.cast::<u8>();
            assert!(crate::host::write_mapped(at, bytes.as_ptr(), 64));
            assert_eq!(std::slice::from_raw_parts(at, 64), &bytes);
            assert_eq!(std::slice::from_raw_parts(at.add(0x1000 - 32), 32), &[0u8; 32]);
            assert!(!crate::host::write_mapped(at.add(0x1000 - 32), bytes.as_ptr(), 64));
            assert_eq!(std::slice::from_raw_parts(at.add(0x1000 - 32), 32), &bytes[..32]);
            assert!(!crate::host::write_mapped(at.add(0x1000), bytes.as_ptr(), 64));
            assert_ne!(VirtualFree(region, 0, MEM_RELEASE), 0);
        }
    }
}

#[cfg(test)]
mod retire_and_carded_tests {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex, RwLock, Weak};

    use super::{Entry, batch_shadow_chunks, card_dirty_from, insert_entry, note_carded_in, unregister_from};

    #[test]
    fn batch_shadow_chunks_splits_at_16mib_budget() {
        const MB: usize = 1024 * 1024;
        let mut chunks: Vec<(usize, Vec<usize>)> = Vec::new();
        batch_shadow_chunks(
            vec![6 * MB, 6 * MB, 6 * MB, 20 * MB, 4 * MB],
            16 * MB,
            |&b| b,
            |bytes, batch| chunks.push((bytes, batch)),
        );
        assert_eq!(
            chunks,
            vec![
                (12 * MB, vec![6 * MB, 6 * MB]),
                (6 * MB, vec![6 * MB]),
                (20 * MB, vec![20 * MB]),
                (4 * MB, vec![4 * MB]),
            ]
        );
    }

    struct TrackDrop(Arc<AtomicBool>);
    impl Drop for TrackDrop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    fn test_entry<S>(end: u64, shadow: Option<S>) -> Entry<S> {
        Entry {
            end,
            shadow,
            taken: false,
            taken_ring: false,
            upload: false,
            object: None,
            radix: super::radix::RadixHandle::Unindexed,
        }
    }

    #[test]
    fn unregister_retires_shadow_after_releasing_buffers_lock() {
        let dropped = Arc::new(AtomicBool::new(false));
        let table = RwLock::new(BTreeMap::from([(
            (0x1000, 0x2000),
            test_entry(0x1400, Some(TrackDrop(Arc::clone(&dropped)))),
        )]));

        let mut changed_range = None;
        let mut retired = None;
        unregister_from(
            || table.write().unwrap(),
            0x2000,
            0x1000,
            |start, end| {
                assert!(table.try_read().is_err());
                assert!(!dropped.load(Ordering::SeqCst));
                changed_range = Some((start, end));
            },
            |shadow| {
                assert!(table.try_write().is_ok());
                assert!(!dropped.load(Ordering::SeqCst));
                retired = Some(shadow);
            },
        );

        assert_eq!(changed_range, Some((0x1000, 0x1400)));
        assert!(retired.is_some());
        assert!(table.read().unwrap().is_empty());
        assert!(!dropped.load(Ordering::SeqCst));
        drop(retired);
        assert!(dropped.load(Ordering::SeqCst));
    }

    #[test]
    fn insert_entry_collects_replaced_shadow_for_retirement() {
        let dropped = Arc::new(AtomicBool::new(false));
        let mut map = BTreeMap::from([(
            (0x4000, 0x5000),
            test_entry(0x4800, Some(TrackDrop(Arc::clone(&dropped)))),
        )]);
        let mut told = 0x4400;
        let mut stale = Vec::new();
        insert_entry(&mut map, (0x4000, 0x5000), test_entry(0x4400, None), &mut told, &mut stale);
        assert_eq!(told, 0x4800);
        assert_eq!(stale.len(), 1);
        assert!(!dropped.load(Ordering::SeqCst));
        drop(stale);
        assert!(dropped.load(Ordering::SeqCst));
    }

    #[derive(Default)]
    struct MockCard {
        dirty: Mutex<Vec<(usize, usize)>>,
    }

    fn take_mock_dirty(card: &MockCard) -> Vec<(usize, usize)> {
        std::mem::take(&mut *card.dirty.lock().unwrap())
    }

    #[test]
    fn note_carded_and_card_dirty_prune_dropped_losers_and_coalesce_ranges() {
        let carded: Mutex<Vec<Weak<MockCard>>> = Mutex::new(Vec::new());
        let loser = Arc::new(MockCard::default());
        note_carded_in(&carded, &loser);
        drop(loser);
        let winner = Arc::new(MockCard::default());
        note_carded_in(&carded, &winner);
        assert_eq!(carded.lock().unwrap().len(), 1);
        winner.dirty.lock().unwrap().extend([(64, 128), (0, 64), (256, 512)]);
        let dirty = card_dirty_from(&carded, take_mock_dirty);
        assert_eq!(dirty.len(), 1);
        assert!(Arc::ptr_eq(&dirty[0].0, &winner));
        assert_eq!(dirty[0].1, vec![(0, 128), (256, 512)]);
        drop(dirty);
        drop(winner);
        assert!(card_dirty_from(&carded, take_mock_dirty).is_empty());
        assert!(carded.lock().unwrap().is_empty());
    }

    #[test]
    fn collect_overlapping_entries_handles_nested_dedup_unbacked_and_cap() {
        use super::{MAX_SCOPED_BARRIER_COPIES, collect_overlapping_entries};
        // Outer 174 MiB buffer with 3 inner sub-buffers (two sharing resource 10, one unbacked).
        let mut map = BTreeMap::from([
            ((0x1000_0000, 1), test_entry(0x1ae0_0000, Some(10u32))),
            ((0x1001_0000, 2), test_entry(0x1002_0000, Some(10u32))),
            ((0x1005_0000, 3), test_entry(0x1006_0000, Some(20u32))),
            ((0x1008_0000, 4), test_entry(0x1009_0000, None)),
        ]);
        let mut out = Vec::new();
        let enclosed = collect_overlapping_entries(
            &map,
            0x1000_0000,
            0x1ae0_0000,
            MAX_SCOPED_BARRIER_COPIES,
            |a, b| a == b,
            &mut out,
        );
        assert_eq!(enclosed, Some(true));
        assert_eq!(out, vec![10, 20]);

        // Unbacked registered range (no shadow on outer or inner) -> enclosed=true, out=[].
        let map_empty: BTreeMap<(u64, usize), Entry<u32>> = BTreeMap::from([
            ((0x2000_0000, 1), test_entry(0x2010_0000, None)),
            ((0x2002_0000, 2), test_entry(0x2003_0000, None)),
        ]);
        out.clear();
        assert_eq!(
            collect_overlapping_entries(&map_empty, 0x2000_0000, 0x2010_0000, MAX_SCOPED_BARRIER_COPIES, |a, b| a == b, &mut out),
            Some(true),
        );
        assert!(out.is_empty());

        // Unregistered range -> enclosed=false, out=[].
        assert_eq!(
            collect_overlapping_entries(&map_empty, 0x3000_0000, 0x3001_0000, MAX_SCOPED_BARRIER_COPIES, |a, b| a == b, &mut out),
            Some(false),
        );
        assert!(out.is_empty());

        // Exceeding MAX_SCOPED_BARRIER_COPIES returns None (caller falls back to global barrier).
        for k in 0..=(MAX_SCOPED_BARRIER_COPIES as u64) {
            map.insert((0x1100_0000 + k * 0x1000, 100 + k as usize), test_entry(0x1100_0800 + k * 0x1000, Some(100 + k as u32)));
        }
        out.clear();
        assert_eq!(
            collect_overlapping_entries(&map, 0x1000_0000, 0x1ae0_0000, MAX_SCOPED_BARRIER_COPIES, |a, b| a == b, &mut out),
            None,
        );
        assert!(out.is_empty());
    }

    #[test]
    fn unfilled_tail_and_oom_fallback_guard_placed_copies() {
        assert_eq!(super::unfilled_tail(65536, 4096), 61440);
        assert_eq!(super::unfilled_tail(65536, 65536), 0);
        assert_eq!(super::unfilled_tail(1024, 4096), 0);

        let events = std::cell::RefCell::new(Vec::new());
        let kept = super::in_place_of_unfilled(
            "committed",
            false,
            || {
                events.borrow_mut().push("zeroed");
                Some("replacement")
            },
            |_| events.borrow_mut().push("let_go"),
        );
        assert_eq!(kept, Some("committed"));
        assert!(events.borrow().is_empty());

        let replaced = super::in_place_of_unfilled(
            "placed",
            true,
            || {
                events.borrow_mut().push("zeroed");
                Some("committed_fallback")
            },
            |_| events.borrow_mut().push("let_go"),
        );
        assert_eq!(replaced, Some("committed_fallback"));
        assert_eq!(*events.borrow(), ["let_go", "zeroed"]);

        events.borrow_mut().clear();
        let failed = super::in_place_of_unfilled("placed", true, || None::<&str>, |_| {
            events.borrow_mut().push("let_go")
        });
        assert_eq!(failed, None);
        assert_eq!(*events.borrow(), ["let_go"]);
    }
}

#[cfg(test)]
mod shadow_dir_tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    use super::{
        BuffersTable, DIR_PAGE_MASK, DIR_PAGE_SHIFT, DIR_PAGE_SIZE, DIR_WIDE_LIMIT, Entry,
        MAX_SCOPED_BARRIER_COPIES, collect_overlapping_dir_pinned, collect_overlapping_table,
        dir_holding_span, dir_pin, holding_span, parse_shadow_radix,
    };

    static EBR_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn mk_entry<S>(end: u64, shadow: Option<S>) -> Entry<S> {
        Entry {
            end,
            shadow,
            taken: false,
            taken_ring: false,
            upload: false,
            object: None,
            radix: super::radix::RadixHandle::Unindexed,
        }
    }

    fn assert_dir_table_parity(table: &BuffersTable<u32>, queries: &[(u64, u64)]) {
        let pin = dir_pin().expect("test thread must acquire EBR reader pin");
        let dir = table.dir_ref();
        for &(address, len) in queries {
            let end = address + len.max(1);
            let page_start = address & DIR_PAGE_MASK;
            let page_end = page_start + DIR_PAGE_SIZE;

            let t_res = holding_span(table, address, end);
            let d_res = dir_holding_span(
                dir.get_page(&pin, address >> DIR_PAGE_SHIFT),
                dir.get_wide(&pin),
                address,
                end,
            );

            match (t_res, d_res) {
                (None, None) => {}
                (Some((t_key, t_entry, t_from, t_until)), Some((d_entry, d_from, d_until))) => {
                    assert_eq!(
                        (d_entry.start, d_entry.resource),
                        t_key,
                        "winner key mismatch at {address:#x}+{len:#x}"
                    );
                    assert_eq!(
                        d_entry.end,
                        t_entry.end(),
                        "winner end mismatch at {address:#x}+{len:#x}"
                    );
                    assert_eq!(
                        d_entry.shadow,
                        *t_entry.shadow(),
                        "winner shadow mismatch at {address:#x}+{len:#x}"
                    );
                    assert_eq!(
                        d_from,
                        t_from.max(page_start),
                        "from mismatch at {address:#x}+{len:#x}"
                    );
                    assert_eq!(
                        d_until,
                        t_until.min(page_end),
                        "until mismatch at {address:#x}+{len:#x}"
                    );
                    let valid_end = d_until.min(t_entry.end());
                    if d_from < valid_end {
                        let (lo_key, _, _, _) =
                            holding_span(table, d_from, d_from + 1).expect("d_from must hold");
                        assert_eq!(lo_key, t_key, "span start soundness failed at {address:#x}+{len:#x}");
                        let hi = valid_end - 1;
                        let (hi_key, _, _, _) =
                            holding_span(table, hi, hi + 1).expect("valid_end-1 must hold");
                        assert_eq!(hi_key, t_key, "span end soundness failed at {address:#x}+{len:#x}");
                    }
                }
                (t, d) => panic!(
                    "holding_span parity mismatch at {address:#x}+{len:#x}: table={}, dir={}",
                    t.is_some(),
                    d.is_some()
                ),
            }

            if len > 0 {
                let mut out_t = Vec::new();
                let mut out_d = Vec::new();
                let ov_t = collect_overlapping_table(
                    table,
                    address,
                    end,
                    MAX_SCOPED_BARRIER_COPIES,
                    |a, b| a == b,
                    &mut out_t,
                );
                let ov_d = collect_overlapping_dir_pinned(
                    dir,
                    &pin,
                    address,
                    end,
                    MAX_SCOPED_BARRIER_COPIES,
                    |a, b| a == b,
                    &mut out_d,
                );
                assert_eq!(ov_d, ov_t, "overlap enclosed mismatch at {address:#x}+{len:#x}");
                out_t.sort_unstable();
                out_d.sort_unstable();
                assert_eq!(out_d, out_t, "overlap shadows mismatch at {address:#x}+{len:#x}");
            }
        }
    }

    #[test]
    fn parse_shadow_radix_handles_default_and_falsy_values() {
        assert!(parse_shadow_radix(None));
        assert!(parse_shadow_radix(Some("1")));
        assert!(parse_shadow_radix(Some("true")));
        assert!(parse_shadow_radix(Some("yes")));
        assert!(parse_shadow_radix(Some("")));
        assert!(!parse_shadow_radix(Some("0")));
        assert!(!parse_shadow_radix(Some("false")));
        assert!(!parse_shadow_radix(Some("FALSE")));
        assert!(!parse_shadow_radix(Some(" off ")));
        assert!(!parse_shadow_radix(Some("No")));
    }

    #[test]
    fn shadow_dir_parity_2level_3level_wide_nested_and_duplicate_keys() {
        let _lock = EBR_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut table: BuffersTable<u32> = BuffersTable::new_test();

        // 2-level (< 1 TiB): sub-page, page-straddling, duplicate starts (short + wide),
        // exact 4 MiB boundary, 0-length entry, and unbacked registered buffer.
        table.insert((0x1000_0000, 1), mk_entry(0x1000_4000, Some(10)));
        table.insert((0x1000_F000, 2), mk_entry(0x1002_2000, Some(20)));
        table.insert((0x1000_F000, 3), mk_entry(0x1001_0800, Some(21)));
        table.insert((0x1000_F000, 4), mk_entry(0x1080_F000, Some(22))); // 8 MiB wide
        table.insert((0x1000_F000, 5), mk_entry(0x1000_F400, Some(23))); // 1 KiB short
        table.insert((0x1003_0000, 6), mk_entry(0x1003_0000 + DIR_WIDE_LIMIT, Some(30)));
        table.insert((0x1050_0000, 7), mk_entry(0x1050_0000, Some(31))); // 0-length
        table.insert((0x1060_0000, 8), mk_entry(0x1062_0000, None));

        // 3-level (1..256 TiB, 41..48-bit VAs): host VirtualAlloc & 47/48-bit ranges.
        table.insert((0x1e9_1000_0000, 10), mk_entry(0x1e9_1002_0000, Some(100)));
        table.insert((0x26d_0ea8_0000, 11), mk_entry(0x26d_1988_0000, Some(200))); // 174 MiB wide
        table.insert((0x26d_0ea9_0000, 12), mk_entry(0x26d_0eaa_0000, Some(201)));
        table.insert((0x26d_0ea9_4000, 13), mk_entry(0x26d_0ea9_8000, Some(201))); // dedup shadow id
        table.insert((0x26d_0eab_0000, 14), mk_entry(0x26d_0eac_0000, None));
        table.insert((0x7fff_ffe0_0000, 15), mk_entry(0x7fff_ffe3_0000, Some(300))); // 47-bit
        table.insert((0x7fff_ffe1_0000, 16), mk_entry(0x7fff_ffe1_8000, Some(301)));
        table.insert((0x7fff_fd00_0000, 17), mk_entry(0x7fff_fd80_0000, Some(302))); // 47-bit wide
        table.insert((0xffff_fff0_0000, 18), mk_entry(0xffff_fff2_0000, Some(400))); // 48-bit top

        let queries = [
            // 2-level hits, duplicate starts, passed-over inner entries, and misses.
            (0x0fff_0000, 0x100),
            (0x1000_0000, 0),
            (0x1000_0000, 0x4000),
            (0x1000_3fff, 1),
            (0x1000_4000, 0x100),
            (0x1000_F000, 0x200),  // hits res 5
            (0x1000_F000, 0x600),  // passes res 5 -> hits res 4 (wide)
            (0x1000_F100, 0x1000), // passes res 5 -> hits res 4 (wide)
            (0x1001_0000, 0x400),  // inside res 4 & res 3 & res 2
            (0x1001_0400, 0x1000), // passes res 5 & res 3? res 4 > res 3
            (0x1002_0000, 0x1000), // straddled page 2
            (0x1002_1000, 0x2000), // passes res 2 -> hits res 4
            (0x1003_0000, 0x1000), // hits exact 4 MiB boundary
            (0x1042_ffff, 1),      // last byte of exact 4 MiB entry
            (0x1043_0000, 0x1000), // right after 4 MiB entry -> falls back to wide res 4
            (0x1050_0000, 0x100),  // 0-length entry passed over -> falls back to wide res 4
            (0x1060_0000, 0x10000),
            (0x1060_0000, 0x20000),
            (0x1080_F000, 0x100), // outside all
            // 3-level hits, nested overlaps, dedup, unbacked, and 47/48-bit VAs.
            (0x1e9_1000_0000, 0x1000),
            (0x1e9_1001_8000, 0x8000),
            (0x1e9_1002_0000, 0x100),
            (0x26d_0ea8_0000, 0x100),
            (0x26d_0ea8_f000, 0x4000),  // crosses from wide into inner res 12
            (0x26d_0ea9_0000, 0x1000),  // inner res 12
            (0x26d_0ea9_4000, 0x2000),  // inner res 13 (dedup shadow 201)
            (0x26d_0ea9_5000, 0x5000),  // passes res 13 -> hits res 12
            (0x26d_0ea9_8000, 0x8000),  // after res 13 inside res 12
            (0x26d_0eab_0000, 0x10000), // unbacked inner res 14
            (0x26d_0eab_8000, 0x10000), // crosses out of res 14 into wide res 11
            (0x26d_0ea8_0000, 0x5_0000), // multi-page overlap spanning wide + inner 12/13/14
            (0x7fff_ffe0_0000, 0x1000),
            (0x7fff_ffe1_0000, 0x4000),
            (0x7fff_ffe1_4000, 0x8000), // passes res 16 -> hits res 15
            (0x7fff_ffe2_f000, 0x1000),
            (0x7fff_fd00_0000, 0x4000),
            (0x7fff_fd7f_f000, 0x1000),
            (0xffff_fff0_0000, 0x1000),
            (0xffff_fff1_f000, 0x1000),
            (0xffff_fff2_0000, 0x1000),
        ];
        assert_dir_table_parity(&table, &queries);

        // Mutate: short->wide promotion, wide->short demotion, multi-page shrink,
        // shadow update, shadow clear, and removal; verify parity after every step.
        table.insert((0x1000_0000, 1), mk_entry(0x1060_0000, Some(11))); // short -> wide
        table.insert((0x1000_F000, 4), mk_entry(0x1002_0000, Some(24))); // wide -> short
        table.insert((0x7fff_ffe0_0000, 15), mk_entry(0x7fff_ffe1_0000, Some(305))); // shrink 3->1 page
        table.set_entry_shadow((0x26d_0ea8_0000, 11), 0x26d_1988_0000, Some(250), false);
        table.set_entry_shadow((0x1000_F000, 2), 0x1002_2000, None, true);
        table.remove(&(0x1000_F000, 5));
        table.remove(&(0x26d_0ea9_4000, 13));
        assert_dir_table_parity(&table, &queries);

        // Verify cap overflow returns None and clears `out`.
        let pin = dir_pin().expect("reader pin");
        let mut out = Vec::new();
        assert_eq!(
            collect_overlapping_dir_pinned(
                table.dir_ref(),
                &pin,
                0x1000_F000,
                0x1004_0000,
                1,
                |a, b| a == b,
                &mut out,
            ),
            None
        );
        assert!(out.is_empty());
    }

    #[test]
    fn meets_registered_and_over_keys_find_wide_buffers_past_256_entries() {
        let mut table: BuffersTable<u32> = BuffersTable::new_test();
        // Wide 32 MiB buffer followed by 400 small buffers (> 256 entries behind!).
        table.insert((0x4000_0000, 1), mk_entry(0x4200_0000, Some(1)));
        for i in 0..400u64 {
            let start = 0x4001_0000 + i * 0x1000;
            table.insert((start, 100 + i as usize), mk_entry(start + 0x800, Some(100 + i as u32)));
        }

        // Address far past the 400 small buffers still overlaps the wide buffer.
        assert!(table.meets_registered_range(0x4100_0000, 0x4100_1000));
        assert_eq!(
            table.collect_over_keys(0x4100_0000, 0x4100_1000, 999, false),
            vec![(0x4000_0000, 1)]
        );
        // Same-resource key excluded when `uploaded == false`, included when `uploaded == true`.
        assert!(table.collect_over_keys(0x4100_0000, 0x4100_1000, 1, false).is_empty());
        assert_eq!(
            table.collect_over_keys(0x4100_0000, 0x4100_1000, 1, true),
            vec![(0x4000_0000, 1)]
        );
        // Unregistered range reports false / empty.
        assert!(!table.meets_registered_range(0x5000_0000, 0x5000_1000));
        assert!(table.collect_over_keys(0x5000_0000, 0x5000_1000, 999, false).is_empty());
    }

    #[test]
    fn shadow_dir_lifecycle_and_ebr_blocks_reclamation_until_unpinned() {
        struct TrackDrop(Arc<AtomicBool>);
        impl super::ShadowLike for Arc<TrackDrop> {}
        impl Drop for TrackDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let _lock = EBR_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut table: BuffersTable<Arc<TrackDrop>> = BuffersTable::new_test();

        let short_key = (0x26d_0001_0000u64, 7usize);
        let short_end = 0x26d_0003_0000u64; // 2 pages in 3-level high space
        let wide_key = (0x1000_0000u64, 8usize);
        let wide_end = 0x1100_0000u64; // 16 MiB wide

        let drop_short = Arc::new(AtomicBool::new(false));
        let drop_wide = Arc::new(AtomicBool::new(false));

        table.insert(short_key, mk_entry(short_end, None));
        table.insert(wide_key, mk_entry(wide_end, None));
        table.set_entry_shadow(short_key, short_end, Some(Arc::new(TrackDrop(Arc::clone(&drop_short)))), false);
        table.set_entry_shadow(wide_key, wide_end, Some(Arc::new(TrackDrop(Arc::clone(&drop_wide)))), false);

        // Drain initial `shadow: None` buckets retired before the reader pins.
        let _ = table.reclaim_dir_retired(true);

        // Verify both shadows are visible via `ShadowDir`.
        {
            let pin = dir_pin().expect("main pin");
            let s_hit = dir_holding_span(
                table.dir_ref().get_page(&pin, short_key.0 >> DIR_PAGE_SHIFT),
                table.dir_ref().get_wide(&pin),
                short_key.0,
                short_key.0 + 16,
            );
            assert!(s_hit.is_some_and(|(e, _, _)| e.shadow.is_some()));
            let w_hit = dir_holding_span(
                table.dir_ref().get_page(&pin, wide_key.0 >> DIR_PAGE_SHIFT),
                table.dir_ref().get_wide(&pin),
                wide_key.0 + 0x40_0000,
                wide_key.0 + 0x40_0010,
            );
            assert!(w_hit.is_some_and(|(e, _, _)| e.shadow.is_some()));
        }

        // Spawn a reader thread that holds an active EBR pin (testing nested re-entrancy too).
        let (pinned_tx, pinned_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let reader = std::thread::spawn(move || {
            let pin = dir_pin().expect("reader outer pin");
            let nested = dir_pin().expect("reader nested pin");
            drop(nested); // Outer pin MUST remain active!
            pinned_tx.send(()).unwrap();
            release_rx.recv().unwrap();
            drop(pin);
        });
        pinned_rx.recv().unwrap();

        // Clear shadows (`place_move` path) and remove both buffers while reader is pinned.
        table.set_entry_shadow(short_key, short_end, None, true);
        table.set_entry_shadow(wide_key, wide_end, None, true);
        {
            let pin = dir_pin().expect("verify cleared");
            let s_hit = dir_holding_span(
                table.dir_ref().get_page(&pin, short_key.0 >> DIR_PAGE_SHIFT),
                table.dir_ref().get_wide(&pin),
                short_key.0,
                short_key.0 + 16,
            );
            assert!(s_hit.is_some_and(|(e, _, _)| e.shadow.is_none()));
        }
        table.remove(&short_key);
        table.remove(&wide_key);
        {
            let pin = dir_pin().expect("verify removed");
            assert!(dir_holding_span(
                table.dir_ref().get_page(&pin, short_key.0 >> DIR_PAGE_SHIFT),
                table.dir_ref().get_wide(&pin),
                short_key.0,
                short_key.0 + 16,
            )
            .is_none());
            assert!(dir_holding_span(
                table.dir_ref().get_page(&pin, wide_key.0 >> DIR_PAGE_SHIFT),
                table.dir_ref().get_wide(&pin),
                wide_key.0,
                wide_key.0 + 16,
            )
            .is_none());
        }

        // While the reader thread holds its pin, EBR MUST NOT reclaim any retired objects!
        assert!(!table.dir_retired.is_empty());
        let drained_pinned = table.reclaim_dir_retired(true);
        assert!(
            drained_pinned.is_empty(),
            "pinned reader must block EBR reclamation of buckets/snapshots retired at >= pin epoch"
        );
        assert!(!drop_short.load(Ordering::Acquire));
        assert!(!drop_wide.load(Ordering::Acquire));

        // Unpin reader thread and join; EBR must now reclaim all retired objects cleanly.
        release_tx.send(()).unwrap();
        reader.join().unwrap();

        let mut reclaimed = Vec::new();
        for _ in 0..1000 {
            reclaimed.extend(table.reclaim_dir_retired(true));
            if table.dir_retired.is_empty() {
                break;
            }
            std::thread::yield_now();
        }
        assert!(table.dir_retired.is_empty(), "all retired objects must drain after unpin");
        assert!(!reclaimed.is_empty());
        // Nothing drops inside `reclaim_dir_retired` (caller drops outside `BUFFERS.write()`).
        assert!(!drop_short.load(Ordering::Acquire));
        assert!(!drop_wide.load(Ordering::Acquire));
        drop(reclaimed);
        assert!(drop_short.load(Ordering::Acquire), "short bucket shadow must drop after EBR reclaim");
        assert!(drop_wide.load(Ordering::Acquire), "wide snapshot shadow must drop after EBR reclaim");
    }

    #[test]
    fn diff_copy_wb_skips_equal_and_updates_changed_bytes() {
        let mut dst = vec![0xAAu8; 257];
        let mut src = dst.clone();
        // Equal buffer: zero bytes written.
        let w0 = unsafe { super::diff_copy_wb(dst.as_mut_ptr(), &src) };
        assert_eq!(w0, 0);
        assert_eq!(dst, src);

        // Mutate one byte in first 64B chunk and the very last tail byte.
        src[17] = 0x55;
        src[256] = 0x99;
        let w1 = unsafe { super::diff_copy_wb(dst.as_mut_ptr(), &src) };
        assert!(w1 > 0 && w1 < dst.len());
        assert_eq!(dst, src);

        // Second pass on identical bytes writes zero.
        let w2 = unsafe { super::diff_copy_wb(dst.as_mut_ptr(), &src) };
        assert_eq!(w2, 0);
    }

    #[test]
    fn loose_window_range_lookback_catches_4mib_and_multigrid_windows() {
        // V2-Bug #001: a 4 MiB loose window (e.g. LARP_LOOSE_WINDOW_KB=4096)
        // or multi-grid spanning window starting >1 MiB below a queried address
        // must still be matched by the BTreeMap range lookback.
        let win_start: u64 = 0x1000_0000;
        let win_len: u64 = 4 << 20; // 4 MiB
        let query_addr: u64 = win_start + (3 << 20); // +3 MiB inside the 4 MiB window
        let query_end: u64 = query_addr + 0x1000;

        let mut map: std::collections::BTreeMap<(u64, u64), u64> = std::collections::BTreeMap::new();
        map.insert((win_start, win_len), 1);

        // Old 1 MiB hardcoded WINDOW lookback misses this window completely!
        let old_hits = map
            .range((query_addr.saturating_sub(super::WINDOW), 0)..(query_end, 0))
            .filter(|(k, _)| k.0 + k.1 > query_addr)
            .count();
        assert_eq!(old_hits, 0);

        // Verify LARP_LOOSE_WINDOW_KB=4096 parser produces 4 MiB and finds the window cleanly.
        let grid_4m = super::parse_loose_window_grid(Some("4096"));
        assert_eq!(grid_4m, 4 << 20);
        let lookback = win_len.max(grid_4m);
        let new_hits = map
            .range((query_addr.saturating_sub(lookback), 0)..(query_end, 0))
            .filter(|(k, _)| k.0 + k.1 > query_addr)
            .count();
        assert_eq!(new_hits, 1);

        // Also verify LOOSE_MAX_LEN updates loose_range_lookback().
        super::LOOSE_MAX_LEN.fetch_max(win_len, Ordering::Release);
        assert!(super::loose_range_lookback() >= win_len);
    }

    #[test]
    fn mixed_reads_partition_the_logged_view_and_clip_adjacent_owners() {
        let start = 0x17ccadf00u64;
        let end = start + 270_000;
        let a = 0x17ccc1e00u64;
        let b = 0x17ccdb4e0u64;
        let mut parts = Vec::new();
        super::gather_parts(start, end, [(a, a + 0x196e0), (b, b + 0x10004)].into_iter(), |at, n, i| {
            parts.push((at, n, i));
        });
        assert_eq!(
            parts,
            [
                (start, a - start, None),
                (a, 0x196e0, Some(0)),
                (b, 0x10004, Some(1)),
                (b + 0x10004, end - b - 0x10004, None),
            ]
        );
        parts.clear();
        super::gather_parts(13, 90, [(0, 32), (32, 48), (60, 96)].into_iter(), |at, n, i| {
            parts.push((at, n, i));
        });
        assert_eq!(
            parts,
            [(13, 19, Some(0)), (32, 16, Some(1)), (48, 12, None), (60, 30, Some(2))]
        );
    }

    #[test]
    fn logical_offset_and_window_watch_handle_edges() {
        assert_eq!(super::logical_offset((0x1000, 16), 0x1000), Some(0));
        assert_eq!(super::logical_offset((0x1000, 16), 0x100f), Some(15));
        assert_eq!(super::logical_offset((0x1000, 16), 0x1010), None);
        assert_eq!(super::logical_offset((0x1000, 16), 0x0fff), None);
        let grid = super::loose_window_grid();
        assert_eq!(super::window_watch((grid + 0x100, grid + 0x200)), (grid, grid * 2));
        assert_eq!(super::window_watch((u64::MAX - 10, u64::MAX)), (u64::MAX & !(grid - 1), u64::MAX));
    }

    #[test]
    fn reclaim_orphaned_taken_drops_orphans_and_keeps_live_entries() {
        let orphan_a = 0x7100_D000_0000usize;
        let orphan_b = 0x7100_D002_0000usize;
        let live_c = 0x7100_D004_0000usize;
        let len = 0x4000usize;
        assert!(crate::regions::take(orphan_a, len));
        assert!(crate::regions::take(orphan_b, len));
        assert!(crate::regions::take(live_c, len));
        super::insert(
            0xCAFE,
            live_c as u64,
            len as u64,
            super::Registered::Taken { initial_data: false, ring: false },
        );
        assert!(super::is_taken_live(live_c as u64));
        assert!(!super::is_taken_live(orphan_a as u64));

        // Scoped reclaim untakes `orphan_a` and leaves `live_c` untouched.
        assert_eq!(super::reclaim_orphaned_taken(orphan_a, 0x60000), 2);
        assert!(!crate::regions::touches_taken(orphan_a, len));
        assert!(!crate::regions::touches_taken(orphan_b, len));
        assert!(crate::regions::touches_taken(live_c, len));
        assert!(super::is_taken_live(live_c as u64));

        // Once the live `BUFFERS` entry is removed, `taken_meeting(0, usize::MAX)`
        // exposes it as an orphan and `reclaim_orphaned_starts` reclaims it.
        super::unregister(0xCAFE, live_c as u64);
        assert!(!super::is_taken_live(live_c as u64));
        assert!(crate::regions::taken_meeting(0, usize::MAX).contains(&live_c));
        assert_eq!(super::reclaim_orphaned_starts(vec![live_c]), 1);
        assert!(!crate::regions::touches_taken(live_c, len));
    }

    #[test]
    fn barrier_copy_cache_const_tls_and_invalidation_on_add_remove() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(align_of::<super::CacheEpochs>(), 64);
        assert!(size_of::<super::CacheEpochs>() <= 64);
        assert_eq!(size_of::<super::CachedCopies<Arc<super::Shadow>>>(), 16);
        assert_eq!(align_of::<super::BarrierCacheSet<Arc<super::Shadow>>>(), 64);
        assert_eq!(size_of::<super::BarrierCacheSet<Arc<super::Shadow>>>(), 128);
        assert_eq!(offset_of!(super::BarrierCacheSet<Arc<super::Shadow>>, address), 0);
        assert!(offset_of!(super::BarrierCacheSet<Arc<super::Shadow>>, copy0) < 64);
        assert_eq!(offset_of!(super::BarrierCacheSet<Arc<super::Shadow>>, copy1), 64);

        let base = 0x7200_0000_0000u64;
        let a = Arc::new(11u32);
        let b = Arc::new(22u32);
        let mut cache: super::BarrierCopyCache<Arc<u32>> = super::BarrierCopyCache::new();
        let (o, rem, lg) = super::cache_epochs();
        cache.insert(o, rem, lg, base + 0x1000, 0x1000, super::CachedCopies::Single(Arc::clone(&a)));
        cache.insert(o, rem, lg, base + 0x4000, 0x1000, super::CachedCopies::Single(Arc::clone(&b)));
        cache.insert(
            o,
            rem,
            lg,
            base + 0x8000,
            0x1000,
            super::CachedCopies::Multi(Box::new(vec![Arc::clone(&a), Arc::clone(&b)])),
        );
        cache.insert(o, rem, lg, base + 0xC000, 0x1000, super::CachedCopies::NoneBacked);
        cache.insert(o, rem, lg, base + 0xD000, 0x1000, super::CachedCopies::Fallback);

        let probe = |c: &mut super::BarrierCopyCache<Arc<u32>>, addr: u64, o: u64, rem: u64, lg: u64| {
            let mut vals = Vec::new();
            let res = c.lookup_with(o, rem, lg, addr, 0x1000, &mut |v| vals.push(**v));
            (res, vals)
        };
        assert_eq!(probe(&mut cache, base + 0x1000, o, rem, lg), (Some(super::ExistingCopies::Scoped(1)), vec![11]));
        assert_eq!(
            probe(&mut cache, base + 0x8000, o, rem, lg),
            (Some(super::ExistingCopies::Scoped(2)), vec![11, 22])
        );
        assert_eq!(probe(&mut cache, base + 0xC000, o, rem, lg), (Some(super::ExistingCopies::NoneBacked), vec![]));
        assert_eq!(probe(&mut cache, base + 0xD000, o, rem, lg), (Some(super::ExistingCopies::Fallback), vec![]));

        // Disjoint add keeps all cached slots warm via `OPENED_RING`.
        super::insert(0xC160_0001, base + 0x2_0000, 0x1000, super::Registered::Mirrored);
        let (o1, rem1, lg1) = super::cache_epochs();
        assert_eq!(probe(&mut cache, base + 0x1000, o1, rem1, lg1), (Some(super::ExistingCopies::Scoped(1)), vec![11]));
        assert_eq!(probe(&mut cache, base + 0x4000, o1, rem1, lg1), (Some(super::ExistingCopies::Scoped(1)), vec![22]));

        // Overlapping add invalidates only the overlapping slot and drops its `Arc`.
        super::insert(0xC160_0002, base + 0x1800, 0x1000, super::Registered::Mirrored);
        let (o2, rem2, lg2) = super::cache_epochs();
        assert_eq!(probe(&mut cache, base + 0x1000, o2, rem2, lg2), (None, vec![]));
        assert_eq!(Arc::strong_count(&a), 2); // local `a` + `Multi` entry at `0x8000`
        assert_eq!(probe(&mut cache, base + 0x4000, o2, rem2, lg2), (Some(super::ExistingCopies::Scoped(1)), vec![22]));

        // Removal bumps `opened_removed`, flushing every cached slot and dropping all pinned `Arc`s.
        super::unregister(0xC160_0002, base + 0x1800);
        let (o3, rem3, lg3) = super::cache_epochs();
        assert!(rem3 > rem2);
        assert_eq!(probe(&mut cache, base + 0x4000, o3, rem3, lg3), (None, vec![]));
        assert_eq!(probe(&mut cache, base + 0x8000, o3, rem3, lg3), (None, vec![]));
        assert_eq!(Arc::strong_count(&a), 1);
        assert_eq!(Arc::strong_count(&b), 1);

        // `loose_gen` bump also flushes and releases pinned `Arc`s.
        cache.insert(o3, rem3, lg3, base + 0x4000, 0x1000, super::CachedCopies::Single(Arc::clone(&b)));
        assert_eq!(Arc::strong_count(&b), 2);
        assert_eq!(probe(&mut cache, base + 0x4000, o3, rem3, lg3 + 1), (None, vec![]));
        assert_eq!(Arc::strong_count(&b), 1);

        // Crossing a 32-bit `opened` high-word boundary also flushes so `verified_lo: u32` never aliases.
        let wrap_before = 0x0000_0000_FFFF_FFFFu64;
        let wrap_after = 0x0000_0001_0000_0000u64;
        cache.insert(wrap_before, rem3, lg3 + 1, base + 0x4000, 0x1000, super::CachedCopies::Single(Arc::clone(&b)));
        assert_eq!(Arc::strong_count(&b), 2);
        assert_eq!(probe(&mut cache, base + 0x4000, wrap_after, rem3, lg3 + 1), (None, vec![]));
        assert_eq!(Arc::strong_count(&b), 1);
        super::unregister(0xC160_0001, base + 0x2_0000);

        // End-to-end TLS pointer cache stability, add/remove invalidation, and teardown poison.
        std::thread::spawn(move || {
            let p1 = super::barrier_copy_cache_ptr().expect("barrier TLS ptr");
            let p2 = super::barrier_copy_cache_ptr().expect("barrier TLS ptr");
            assert_eq!(p1, p2);
            let k1 = super::kept_answers_ptr().expect("kept TLS ptr");
            let k2 = super::kept_answers_ptr().expect("kept TLS ptr");
            assert_eq!(k1, k2);

            let addr = base + 0x5_0000;
            let mut scratch = Vec::new();
            assert_eq!(super::existing_copies_with(addr, 0x1000, &mut scratch, |_| {}), super::ExistingCopies::Fallback);
            // Adding an enclosing in-class entry invalidates the cached `Fallback` -> `NoneBacked`.
            super::insert(0xC160_0003, addr, 0x1000, super::Registered::Mirrored);
            assert_eq!(
                super::existing_copies_with(addr, 0x1000, &mut scratch, |_| {}),
                super::ExistingCopies::NoneBacked
            );
            // Removing it invalidates the cached `NoneBacked` -> `Fallback`.
            super::unregister(0xC160_0003, addr);
            assert_eq!(super::existing_copies_with(addr, 0x1000, &mut scratch, |_| {}), super::ExistingCopies::Fallback);

            // Simulate thread-local teardown poison: lookups fail closed without dereferencing TLS.
            super::BARRIER_COPY_CACHE_PTR.set(std::ptr::without_provenance_mut(super::TLS_CACHE_DESTROYED_ADDR));
            super::KEPT_ANSWERS_PTR.set(std::ptr::without_provenance_mut(super::TLS_CACHE_DESTROYED_ADDR));
            assert!(super::barrier_copy_cache_ptr().is_none());
            assert!(super::kept_answers_ptr().is_none());
            assert_eq!(super::existing_copies_with(addr, 0x1000, &mut scratch, |_| {}), super::ExistingCopies::Fallback);
        })
        .join()
        .expect("worker thread completed");
    }

    #[test]
    fn direct_watch_since_pack_backoff_and_coalesce_dirty_spans() {
        use super::{
            DIRECT_WATCH_MIN_LEN, PAGE, WATCH_FULL_STREAK_LIMIT, WATCH_UNAVAILABLE,
            coalesce_dirty_spans, pack_watch_since, unpack_watch_since,
        };

        assert_eq!(DIRECT_WATCH_MIN_LEN, 32 << 10);
        assert_eq!(unpack_watch_since(0), Some((0, 0)));
        let p0 = pack_watch_since(12345, 0);
        assert_eq!(unpack_watch_since(p0), Some((12345, 0)));
        let p2 = pack_watch_since(987_654, 2);
        assert_eq!(unpack_watch_since(p2), Some((987_654, 2)));
        assert_eq!(pack_watch_since(987_654, WATCH_FULL_STREAK_LIMIT), WATCH_UNAVAILABLE);
        assert_eq!(unpack_watch_since(WATCH_UNAVAILABLE), None);

        // Unaligned start/end with adjacent and disjoint dirty 64 KiB pages.
        let start = 2 * PAGE + 0x1000;
        let len = 5 * PAGE + 0x2000;
        let end = start + len;
        let pages = [
            (2, 10), // stale (<= since=10)
            (3, 11), // dirty
            (4, 12), // dirty, contiguous with page 3
            (5, 9),  // stale
            (6, 15), // dirty
            (7, 16), // dirty tail partial page, contiguous with page 6
        ];
        let (spans, dirty_pages) = coalesce_dirty_spans(start, end, 10, &pages);
        assert_eq!(dirty_pages, 4);
        assert_eq!(
            spans,
            vec![
                (3 * PAGE - start, 5 * PAGE - start),
                (6 * PAGE - start, len),
            ]
        );
        // No dirty pages -> empty spans.
        let (empty_spans, empty_dirty) = coalesce_dirty_spans(start, end, 20, &pages);
        assert!(empty_spans.is_empty());
        assert_eq!(empty_dirty, 0);

        // 4 KiB sub-page refinement: sparse dirty runs, cross-64KiB coalescing,
        // neighbor-only dirty sub-page exclusion, and fail-closed fallback.
        const K4: usize = 4096;
        let s4 = 10 * PAGE + K4; // starts 4 KiB into page 10
        let l4 = 3 * PAGE;       // ends 4 KiB into page 13
        let e4 = s4 + l4;
        let p4 = [(10, 20), (11, 20), (12, 20), (13, 20)];
        let subs4 = [
            // Page 10: only sub-page 0 dirty (strictly before `s4`), valid prev=10 <= since=10 -> skipped!
            (10, 20, 10, 1u16 << 0),
            // Page 11: sub-pages 2..4 and 15 dirty, valid prev=5 <= since=10 -> refined + coalesces with page 12 sub 0!
            (11, 20, 5, (1u16 << 2) | (1u16 << 3) | (1u16 << 15)),
            // Page 12: sub-page 0 dirty (coalesces with page 11 sub 15) and sub-page 10 dirty.
            (12, 20, 10, (1u16 << 0) | (1u16 << 10)),
            // Page 13: prev=15 > since=10 -> MUST fail closed to full clipped page 13 ([13*PAGE..e4])!
            (13, 20, 15, 1u16 << 5),
        ];
        let (spans4, bytes4) = super::coalesce_dirty_spans_4k(s4, e4, 10, &p4, &subs4);
        assert_eq!(
            spans4,
            vec![
                (11 * PAGE + 2 * K4 - s4, 11 * PAGE + 4 * K4 - s4),
                (11 * PAGE + 15 * K4 - s4, 12 * PAGE + K4 - s4),
                (12 * PAGE + 10 * K4 - s4, 12 * PAGE + 11 * K4 - s4),
                (13 * PAGE - s4, l4),
            ]
        );
        assert_eq!(bytes4, 2 * K4 + 2 * K4 + K4 + K4);

        // Fail closed when `last_ask != asked`, `mask == 0`, or `mask == u16::MAX`.
        let p_fc = [(20, 30), (21, 30), (22, 30)];
        let subs_fc = [
            (20, 31, 10, 1u16 << 1), // last_ask mismatch (concurrent newer query)
            (21, 30, 10, 0u16),      // empty mask
            (22, 30, 10, u16::MAX),  // promoted whole page
        ];
        let (spans_fc, bytes_fc) =
            super::coalesce_dirty_spans_4k(20 * PAGE, 23 * PAGE, 10, &p_fc, &subs_fc);
        assert_eq!(spans_fc, vec![(0, 3 * PAGE)]);
        assert_eq!(bytes_fc, 3 * PAGE);

        // Streak progression: >= 75% dirty increments; < 75% resets to 0.
        assert_eq!(super::next_watch_streak(0, 3, 4), 1);
        assert_eq!(super::next_watch_streak(2, 3, 4), 3);
        assert_eq!(super::next_watch_streak(2, 2, 4), 0);
        assert_eq!(super::next_watch_streak(1, 0, 16), 0);
        assert_eq!(pack_watch_since(500, super::next_watch_streak(2, 3, 4)), WATCH_UNAVAILABLE);
    }

    #[test]
    fn mirror_refresh_preserves_taken_bytes_and_copies_every_gap() {
        const BASE: usize = 0x7e00_0200_0000;
        let gaps = |a, b| {
            let mut skip = Vec::new();
            super::skip_taken(BASE + a, BASE + b, &mut skip);
            if skip.is_empty() {
                assert_eq!(skip.capacity(), 0, "miss must stay allocation-free");
            }
            super::outside(BASE + a, BASE + b, skip)
                .into_iter()
                .map(|(lo, hi)| (lo - BASE, hi - BASE))
                .collect::<Vec<_>>()
        };
        assert!(crate::regions::take(BASE + 10, 10));
        assert!(crate::regions::take(BASE + 30, 10));
        assert_eq!(gaps(20, 30), [(20, 30)]);
        assert!(gaps(12, 18).is_empty());
        assert_eq!(gaps(15, 25), [(20, 25)]);
        assert_eq!(gaps(5, 15), [(5, 10)]);
        assert_eq!(gaps(5, 25), [(5, 10), (20, 25)]);
        assert_eq!(gaps(5, 45), [(5, 10), (20, 30), (40, 45)]);
        assert!(crate::regions::untake(BASE + 10).is_some());
        assert!(crate::regions::untake(BASE + 30).is_some());
        assert_eq!(gaps(5, 45), [(5, 45)]);
    }

    #[test]
    fn loose_refuses_taken_reach_before_window_allocation() {
        let ask = 0x7e00_0300_1000u64;
        let taken_start = ask + 128;
        assert!(crate::regions::take(taken_start as usize, 64));
        super::insert(
            0xC10A_0001,
            taken_start,
            64,
            super::Registered::Taken { initial_data: false, ring: false },
        );
        // Sized ask crossing into a live taken buffer must return None.
        assert!(super::loose(ask, ask + 256, false).is_none());
        // Unsized ask landing inside a live taken buffer must return None.
        assert!(super::loose(taken_start, taken_start + 1, true).is_none());
        super::unregister(0xC10A_0001, taken_start);
        assert!(crate::regions::untake(taken_start as usize).is_some());
    }

    #[test]
    fn crc_skip_matches_bytes_detects_single_words_and_honors_whole() {
        use super::changed_crc::{self, Last, STEP, Sum};
        use super::SENT_PAGE as PAGE;

        struct Rng(u64);
        impl Rng {
            fn below(&mut self, n: usize) -> usize {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                (self.0 % n as u64) as usize
            }
        }

        let apply = |last: &mut Last, title: &[u8], card: &mut [u8]| -> Vec<(u64, u64)> {
            let diff = last.diff_chunks(title.len(), |at, dst| dst.copy_from_slice(&title[at..at + dst.len()]));
            let mut off = 0usize;
            for &(at, rlen) in &diff.runs {
                let n = rlen as usize;
                card[at as usize..at as usize + n].copy_from_slice(&diff.bytes[off..off + n]);
                off += n;
            }
            assert_eq!(off, diff.bytes.len());
            last.commit(diff.next_sums);
            diff.runs
        };

        // Randomized fuzz across partial, exact-step, and multi-step lengths.
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for len in [1, 100, PAGE, PAGE + 1, STEP - 1, STEP, STEP + PAGE + 7, 5 * STEP + 33] {
            let (mut title, mut card, mut last) = (vec![7u8; len], vec![0u8; len], Last::default());
            for round in 0..100 {
                for _ in 0..rng.below(4) {
                    let at = rng.below(len);
                    let n = 1 + rng.below((len - at).min(9000));
                    let byte = rng.below(256) as u8;
                    title[at..at + n].fill(byte);
                }
                apply(&mut last, &title, &mut card);
                assert_eq!(card, title, "len={len} round={round}");
            }
        }

        // Single byte change sends only its page; neighbors coalesce across STEP boundary.
        let len = 3 * STEP + PAGE + 100;
        let (mut title, mut card, mut last) = (vec![1u8; len], vec![0u8; len], Last::default());
        assert_eq!(apply(&mut last, &title, &mut card), vec![(0, len as u64)]);
        assert_eq!(apply(&mut last, &title, &mut card), Vec::<(u64, u64)>::new());
        for at in [0, PAGE - 1, PAGE, 2 * STEP + 5, len - 1] {
            title[at] ^= 0x80;
            let page = at / PAGE * PAGE;
            assert_eq!(
                apply(&mut last, &title, &mut card),
                vec![(page as u64, (len - page).min(PAGE) as u64)],
                "byte {at}"
            );
        }
        for at in [STEP - 1, STEP, STEP + PAGE] {
            title[at] = 9;
        }
        assert_eq!(apply(&mut last, &title, &mut card), vec![((STEP - PAGE) as u64, (3 * PAGE) as u64)]);
        assert_eq!(card, title);

        // SSE4.2 lanes match scalar Castagnoli fallback bit-for-bit across full & partial pages.
        let mut page: Vec<u8> = (0..PAGE).map(|_| rng.below(256) as u8).collect();
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("sse4.2") {
            for take in [1, 7, 8, 31, 32, 33, 127, 4095, PAGE] {
                let hw = unsafe { changed_crc::lanes_sse42(&page[..take]) };
                let sw = changed_crc::lanes_scalar(&page[..take]);
                assert_eq!(hw, sw, "sse4.2 vs scalar mismatch len={take}");
            }
        }

        // Every single bit flip and CRC generator-polynomial collision word is detected.
        let was = Sum::of(&page);
        for bit in 0..8 * PAGE {
            page[bit / 8] ^= 1 << (bit % 8);
            assert_ne!(Sum::of(&page), was, "bit {bit}");
            page[bit / 8] ^= 1 << (bit % 8);
        }
        for poly in [0x1_04c1_1db7u64, 0x1_1edc_6f41u64] {
            for word in (0..PAGE).step_by(8) {
                for shift in 0..32 {
                    let change = (poly << shift).reverse_bits().to_le_bytes();
                    for (b, c) in page[word..word + 8].iter_mut().zip(change) {
                        *b ^= c;
                    }
                    assert_ne!(Sum::of(&page), was, "poly {poly:#x} word {word} shift {shift}");
                    for (b, c) in page[word..word + 8].iter_mut().zip(change) {
                        *b ^= c;
                    }
                }
            }
        }
    }

    #[test]
    fn card_srv_padded_plan_zero_pads_full_256b_tail() {
        use crate::shadow::{card_srv_padded_plan_with, cbv_padded_bytes};
        assert_eq!(cbv_padded_bytes(0), 0);
        assert_eq!(cbv_padded_bytes(1), 256);
        assert_eq!(cbv_padded_bytes(256), 256);
        assert_eq!(cbv_padded_bytes(257), 512);

        assert_eq!(card_srv_padded_plan_with(0, 256, true), None);
        // When `end` is not 256 B aligned (128), `bounds_on=true` pads the entire [100..256] tail.
        assert_eq!(card_srv_padded_plan_with(100, 128, true), Some((100, 156, 256)));
        assert_eq!(card_srv_padded_plan_with(100, 128, false), Some((100, 28, 256)));
        // When `len > end` (e.g. unaligned 300 B buffer), tail still pads [300..512].
        assert_eq!(card_srv_padded_plan_with(300, 256, true), Some((300, 212, 512)));
        assert_eq!(card_srv_padded_plan_with(300, 256, false), Some((300, 0, 512)));
        // Exact 256 B multiple requires zero extra bytes.
        assert_eq!(card_srv_padded_plan_with(256, 256, true), Some((256, 0, 256)));
        assert_eq!(card_srv_padded_plan_with(512, 512, true), Some((512, 0, 512)));
    }

    #[test]
    fn open_existing_heap_l0_validates_alignment_and_overflow() {
        use crate::shadow::{open_existing_heap_l0, validate_open_existing_heap_args};
        assert!(!validate_open_existing_heap_args(0, 65536));
        assert!(!validate_open_existing_heap_args(0x10000, 0));
        assert!(!validate_open_existing_heap_args(0x10100, 65536));
        assert!(!validate_open_existing_heap_args(0x10000, 65535));
        assert!(!validate_open_existing_heap_args(usize::MAX - 0xFFFF, 0x20000));
        assert!(validate_open_existing_heap_args(0x10000, 65536));
        // Without a live D3D12 device in unit tests, fallback returns None cleanly.
        assert!(open_existing_heap_l0(0x10000, 65536, false).is_none());
    }

    #[test]
    fn card_most_bytes_selects_ultra_low_low_high_and_env_override() {
        use super::{CARD_MOST, CARD_MOST_LOW_VRAM, CARD_MOST_ULTRA_LOW_VRAM, card_most_bytes_for};
        assert_eq!(CARD_MOST_ULTRA_LOW_VRAM, 64 << 20);
        assert_eq!(card_most_bytes_for(false, false, None), CARD_MOST);
        assert_eq!(card_most_bytes_for(true, false, None), CARD_MOST_LOW_VRAM);
        assert_eq!(card_most_bytes_for(true, true, None), 64 << 20);
        assert_eq!(card_most_bytes_for(false, true, None), 64 << 20);
        assert_eq!(card_most_bytes_for(true, true, Some("0")), 0);
        assert_eq!(card_most_bytes_for(true, true, Some(" 256 ")), 256 << 20);
        assert_eq!(card_most_bytes_for(false, false, Some("9999")), 4096 << 20);
        assert_eq!(card_most_bytes_for(true, false, Some("bad")), CARD_MOST_LOW_VRAM);
    }

    #[test]
    fn host_settle_parses_default_on_and_kill_switch_values() {
        use super::parse_host_settle;
        assert!(parse_host_settle(None));
        assert!(parse_host_settle(Some("")));
        assert!(parse_host_settle(Some("1")));
        assert!(parse_host_settle(Some("true")));
        assert!(!parse_host_settle(Some("0")));
        assert!(!parse_host_settle(Some(" off ")));
        assert!(!parse_host_settle(Some("FALSE")));
        assert!(!parse_host_settle(Some("no")));
    }

    #[test]
    fn host_merge_under_writes_settles_on_diff_without_mutating_live_data() {
        use super::apply_host_merge_page;
        // Identical page (e.g. re-dirtied by `store_runs`): no settle, no write.
        let title_same = [1u8, 2, 3, 4];
        let mut held_same = [1u8, 2, 3, 4];
        let mut data_same = [9u8, 9, 9, 9];
        let (settle, runs, bytes) =
            unsafe { apply_host_merge_page(&title_same, &mut held_same, data_same.as_mut_ptr(), true) };
        assert!(!settle);
        assert_eq!((runs, bytes), (0, 0));
        assert_eq!(data_same, [9, 9, 9, 9]);
        assert_eq!(held_same, [1, 2, 3, 4]);

        // Changed page with `host_settle=true`: forces settle, leaves `data` and `held` untouched.
        let title_diff = [1u8, 7, 3, 8];
        let mut held = [1u8, 2, 3, 4];
        let mut data = [5u8, 5, 5, 5];
        let (settle, runs, bytes) =
            unsafe { apply_host_merge_page(&title_diff, &mut held, data.as_mut_ptr(), true) };
        assert!(settle);
        assert_eq!((runs, bytes), (0, 0));
        assert_eq!(data, [5, 5, 5, 5]);
        assert_eq!(held, [1, 2, 3, 4]);

        // Legacy `LARP_SHADOW_HOST_SETTLE=0`: writes changed runs straight into `data` and `held`.
        let (settle, runs, bytes) =
            unsafe { apply_host_merge_page(&title_diff, &mut held, data.as_mut_ptr(), false) };
        assert!(!settle);
        assert_eq!((runs, bytes), (2, 2));
        assert_eq!(data, [5, 7, 5, 8]);
        assert_eq!(held, [1, 7, 3, 8]);
    }

    #[test]
    fn overlapping_host_writer_fences_detects_overlap_and_tracks_max_per_queue() {
        use super::overlapping_host_writer_fences;
        let reads = [(0x100usize, 16usize, 64usize)];
        // Different shadow or disjoint ranges: safe (None).
        let safe = [
            (0x200, 0, 128, 0, 10),
            (0x100, 0, 16, 0, 11),
            (0x100, 64, 96, 1, 12),
        ];
        assert_eq!(overlapping_host_writer_fences(&reads, &safe), None);

        // Overlapping writers across both queues: returns max fence per queue.
        let writers = [
            (0x100, 32, 80, 0, 15),
            (0x100, 10, 20, 0, 21),
            (0x100, 63, 70, 1, 7),
            (0x200, 16, 64, 1, 99),
        ];
        assert_eq!(overlapping_host_writer_fences(&reads, &writers), Some([Some(21), Some(7)]));
    }

    #[test]
    fn window_mapped_limit_selects_zero_on_ultra_low_and_preserves_tiers() {
        use super::{
            WINDOW_MAPPED_MOST, WINDOW_MAPPED_MOST_HIGH_VRAM, WINDOW_MAPPED_MOST_LOW_VRAM,
            WINDOW_MAPPED_MOST_ULTRA_LOW_VRAM, WINDOW_MAPPED_MOST_ULTRA_VRAM,
            window_mapped_limit_for,
        };
        assert_eq!(WINDOW_MAPPED_MOST_ULTRA_LOW_VRAM, 0);
        assert_eq!(window_mapped_limit_for(true, true, true, 3 << 30, None), 0);
        assert_eq!(window_mapped_limit_for(false, true, false, 4 << 30, None), 0);
        assert_eq!(
            window_mapped_limit_for(true, true, true, 3 << 30, Some(256 << 20)),
            256 << 20
        );
        assert_eq!(
            window_mapped_limit_for(true, false, true, 8 << 30, None),
            WINDOW_MAPPED_MOST_LOW_VRAM
        );
        assert_eq!(
            window_mapped_limit_for(false, false, true, 12 << 30, None),
            WINDOW_MAPPED_MOST
        );
        assert_eq!(
            window_mapped_limit_for(false, false, false, 16 << 30, None),
            WINDOW_MAPPED_MOST_HIGH_VRAM
        );
        assert_eq!(
            window_mapped_limit_for(false, false, false, 24 << 30, None),
            WINDOW_MAPPED_MOST_ULTRA_VRAM
        );
    }
}

/// Zero-copy `L0` (`WRITE_BACK`) buffer backed by `ID3D12Device13::OpenExistingHeapFromAddress1`
/// (with `ID3D12Device3::OpenExistingHeapFromAddress` whole-allocation fallback)
/// (`FN2-MEM.3`; approach adapted from `OtherRepos/lowtide-vi/src/graphics/src/host/memory.cpp:83-106`,
/// `GPL-3.0-or-later`).
///
/// **Safety invariants:**
/// - NEVER uses `OpenExistingHeapFromFileMapping` (leaks Windows commit after process exit).
/// - NEVER performs tile mappings into an opened heap (removes the device!).
/// - `buffer` is declared before `heap` so D3D12 drops the placed resource strictly
///   before releasing the underlying heap.
pub(crate) struct ExistingL0Heap {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) heap: windows::Win32::Graphics::Direct3D12::ID3D12Heap,
    pub(crate) gpu: u64,
    pub(crate) base: usize,
    pub(crate) size: u64,
    pub(crate) resident: std::sync::atomic::AtomicBool,
}

impl ExistingL0Heap {
    /// Makes the underlying cross-adapter heap resident on demand before first
    /// GPU bind/read (paired with immediate `Evict()` right after opening).
    pub(crate) fn ensure_resident(&self, device: &windows::Win32::Graphics::Direct3D12::ID3D12Device) -> bool {
        if self.resident.load(Ordering::Acquire) {
            return true;
        }
        use windows::core::Interface;
        let Ok(pageable) = self.heap.cast::<windows::Win32::Graphics::Direct3D12::ID3D12Pageable>() else {
            return false;
        };
        // SAFETY: `self.heap` is a live heap opened on brand-new zero-writer memory.
        if unsafe { device.MakeResident(&[Some(pageable)]) }.is_ok() {
            self.resident.store(true, Ordering::Release);
            true
        } else {
            false
        }
    }

    /// Makes the heap resident on demand via the global `Host` device.
    pub(crate) fn ensure_resident_on_host(&self) -> bool {
        let Some(h) = host() else {
            return false;
        };
        self.ensure_resident(&h.device)
    }

    /// Evicts the underlying cross-adapter heap when idle so pages return to Windows.
    #[allow(dead_code)]
    pub(crate) fn evict(&self, device: &windows::Win32::Graphics::Direct3D12::ID3D12Device) {
        if !self.resident.swap(false, Ordering::AcqRel) {
            return;
        }
        use windows::core::Interface;
        if let Ok(pageable) = self.heap.cast::<windows::Win32::Graphics::Direct3D12::ID3D12Pageable>() {
            // SAFETY: caller ensures no active GPU work reads `self.buffer`.
            let _ = unsafe { device.Evict(&[Some(pageable)]) };
        }
    }
}

/// Brand-new zero-writer guard for `OpenExistingHeapFromAddress*` (`121-cointosser`
/// `space.rs` / `pieces.rs` invariant): Windows reads and rewrites the first byte of
/// every opened page during heap creation, silently clobbering concurrent writers on
/// live/streamed memory. Only explicitly registered brand-new zero-writer regions may
/// be opened, and each registration is consumed once.
#[derive(Default)]
struct BrandNewHeapGuard {
    registered: std::collections::HashSet<(usize, usize)>,
    opened: std::collections::HashSet<(usize, usize)>,
}

impl BrandNewHeapGuard {
    fn register(&mut self, base: usize, size: usize) -> bool {
        if !validate_open_existing_heap_args(base, size) || self.opened.contains(&(base, size)) {
            return false;
        }
        self.registered.insert((base, size))
    }

    fn claim_for_open(&mut self, base: usize, size: usize) -> bool {
        if !self.registered.remove(&(base, size)) {
            return false;
        }
        self.opened.insert((base, size))
    }

    fn mark_dirty_or_released(&mut self, base: usize, size: usize) {
        self.registered.remove(&(base, size));
    }
}

static BRAND_NEW_L0_GUARD: std::sync::OnceLock<Mutex<BrandNewHeapGuard>> = std::sync::OnceLock::new();

fn brand_new_l0_guard() -> &'static Mutex<BrandNewHeapGuard> {
    BRAND_NEW_L0_GUARD.get_or_init(|| Mutex::new(BrandNewHeapGuard::default()))
}

/// Registers a freshly allocated zero-writer region eligible for a single
/// `OpenExistingHeapFromAddress*` open followed immediately by `Evict()`.
#[allow(dead_code)]
pub(crate) fn register_brand_new_l0_region(base: usize, size: usize) -> bool {
    brand_new_l0_guard()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .register(base, size)
}

/// Marks a region dirty/non-brand-new so future `OpenExistingHeapFromAddress*`
/// calls refuse it cleanly (`0` concurrent page corruption).
#[allow(dead_code)]
pub(crate) fn taint_l0_region(base: usize, size: usize) {
    brand_new_l0_guard()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .mark_dirty_or_released(base, size);
}

/// Verifies `OpenExistingHeapFromAddress*` 64 KiB alignment and overflow invariants.
#[inline]
pub(crate) const fn validate_open_existing_heap_args(base: usize, size: usize) -> bool {
    base != 0
        && size != 0
        && (base & 0xFFFF) == 0
        && (size & 0xFFFF) == 0
        && base.checked_add(size).is_some()
}

/// Opens an existing committed host RAM sub-range `[base, base + size)` strictly for
/// CPU-read + 1x-GPU-read constant sub-ranges via `ID3D12Device13::OpenExistingHeapFromAddress1`
/// (falling back to `ID3D12Device3::OpenExistingHeapFromAddress` for whole allocations)
/// with `D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER`.
///
/// Returns `None` cleanly when disabled (`LARP_DIRECT_GRAPHICS_HEAP=0` or
/// `LARP_HEAPFEED_L0_DIRECT=0`), unaligned, uncommitted, unavailable, or rejected
/// by D3D12 (logging the exact `HRESULT`).
pub(crate) fn open_existing_heap_l0(base: usize, size: usize, allow_uav: bool) -> Option<ExistingL0Heap> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BARRIER_LAYOUT_UNDEFINED, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DESC1,
        D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON,
        D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Device3, ID3D12Device13, ID3D12Heap,
    };
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::core::Interface;

    if !crate::heapfeed::direct_graphics_heap_enabled()
        || !crate::heapfeed::l0_direct_enabled()
        || !validate_open_existing_heap_args(base, size)
    {
        return None;
    }
    if !brand_new_l0_guard()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .claim_for_open(base, size)
    {
        crate::heapfeed::record_l0_open_error();
        tracing::warn!(
            base = format_args!("{base:#x}"),
            size = format_args!("{size:#x}"),
            "heapfeed L0: refused OpenExistingHeapFromAddress* on non-brand-new/unregistered memory (zero-writer invariant)"
        );
        return None;
    }
    let h = host()?;
    if !crate::regions::query_open_existing_heap_ready(base, size) {
        crate::heapfeed::record_l0_open_error();
        tracing::warn!(
            base = format_args!("{base:#x}"),
            size = format_args!("{size:#x}"),
            "heapfeed L0: skipped uncommitted/non-RW/guard/multi-VAD sub-range before OpenExistingHeapFromAddress1"
        );
        return None;
    }
    let device10 = h.device10()?;
    let device3: ID3D12Device3 = device10.cast().ok()?;
    let heap: ID3D12Heap = if let Ok(device13) = device10.cast::<ID3D12Device13>() {
        // SAFETY: `base` and `size` are non-null 64 KiB-aligned committed RW pages;
        // NEVER uses OpenExistingHeapFromFileMapping (leaks Windows commit after exit).
        match unsafe { device13.OpenExistingHeapFromAddress1(base as *const core::ffi::c_void, size) } {
            Ok(heap) => heap,
            Err(err1) => {
                // Whole-allocation fallback on older drivers/edge cases.
                // SAFETY: same verified committed RW base.
                match unsafe { device3.OpenExistingHeapFromAddress(base as *const core::ffi::c_void) } {
                    Ok(heap) => heap,
                    Err(err3) => {
                        crate::heapfeed::record_l0_open_error();
                        tracing::warn!(
                            base = format_args!("{base:#x}"),
                            size = format_args!("{size:#x}"),
                            hr_addr1 = format_args!("{:#010x}", err1.code().0 as u32),
                            hr_addr = format_args!("{:#010x}", err3.code().0 as u32),
                            "heapfeed L0: OpenExistingHeapFromAddress1 and fallback OpenExistingHeapFromAddress failed; keeping ReBAR copy"
                        );
                        return None;
                    }
                }
            }
        }
    } else {
        // SAFETY: `base` is non-null 64 KiB-aligned committed RW allocation.
        match unsafe { device3.OpenExistingHeapFromAddress(base as *const core::ffi::c_void) } {
            Ok(heap) => heap,
            Err(err3) => {
                crate::heapfeed::record_l0_open_error();
                tracing::warn!(
                    base = format_args!("{base:#x}"),
                    size = format_args!("{size:#x}"),
                    hr_addr = format_args!("{:#010x}", err3.code().0 as u32),
                    "heapfeed L0: OpenExistingHeapFromAddress failed (ID3D12Device13 unavailable); keeping ReBAR copy"
                );
                return None;
            }
        }
    };
    // Mandatory immediate `Evict()` right after opening brand-new zero-writer memory:
    // pages stay unpinned until `ensure_resident()` / `MakeResident()` is called on demand.
    if let Ok(pageable) = heap.cast::<windows::Win32::Graphics::Direct3D12::ID3D12Pageable>() {
        // SAFETY: freshly opened brand-new zero-writer heap with zero placed resources bound yet.
        let _ = unsafe { h.device.Evict(&[Some(pageable)]) };
    }
    // SAFETY: live ID3D12Heap returned above.
    let heap_size = unsafe { heap.GetDesc() }.SizeInBytes;
    if heap_size < size as u64 {
        let vad_info = {
            #[cfg(windows)]
            {
                use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
                let mut mbi = MEMORY_BASIC_INFORMATION::default();
                // SAFETY: queries our own address space into `mbi`.
                if unsafe { VirtualQuery(base as *const _, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()) } != 0 {
                    (mbi.AllocationBase as usize, mbi.RegionSize, mbi.Type)
                } else {
                    (0, 0, 0)
                }
            }
            #[cfg(not(windows))]
            {
                (0usize, 0usize, 0u32)
            }
        };
        crate::heapfeed::record_l0_open_error();
        tracing::warn!(
            base = format_args!("{base:#x}"),
            size = format_args!("{size:#x}"),
            heap_size = format_args!("{heap_size:#x}"),
            alloc_base = format_args!("{:#x}", vad_info.0),
            region_size = format_args!("{:#x}", vad_info.1),
            mem_type = format_args!("{:#x}", vad_info.2),
            "heapfeed L0: opened heap smaller than requested sub-range; keeping ReBAR copy"
        );
        return None;
    }
    let mut flags = D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER;
    if allow_uav {
        flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    }
    let desc1 = D3D12_RESOURCE_DESC1 {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // Prefer Enhanced-Barrier-native `CreatePlacedResource2` (matches `host.rs` buffers);
    // fall back to `CreatePlacedResource` only if `CreatePlacedResource2` rejects.
    // SAFETY: placed resource inside verified `OpenExistingHeapFromAddress*` heap of >= `size` bytes.
    let created = unsafe {
        device10.CreatePlacedResource2(
            &heap,
            0,
            &desc1,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            None,
            None,
            &mut buffer,
        )
    }
    .or_else(|_| {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
            ..Default::default()
        };
        // SAFETY: same verified heap & size.
        unsafe {
            device3.CreatePlacedResource(
                &heap,
                0,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
        }
    });
    if let Err(err) = created {
        crate::heapfeed::record_l0_open_error();
        tracing::warn!(
            base = format_args!("{base:#x}"),
            size = format_args!("{size:#x}"),
            hr = format_args!("{:#010x}", err.code().0 as u32),
            "heapfeed L0: CreatePlacedResource2/CreatePlacedResource failed; keeping ReBAR copy"
        );
        return None;
    }
    let buffer = buffer?;
    // SAFETY: live placed buffer resource.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    crate::heapfeed::record_l0_bytes(size as u64);
    tracing::info!(
        base = format_args!("{base:#x}"),
        size = format_args!("{size:#x}"),
        gpu = format_args!("{gpu:#x}"),
        "heapfeed L0: opened zero-copy brand-new WRITE_BACK heap via OpenExistingHeapFromAddress* (evicted until MakeResident)"
    );
    Some(ExistingL0Heap {
        buffer,
        heap,
        gpu,
        base,
        size: size as u64,
        resident: std::sync::atomic::AtomicBool::new(false),
    })
}

#[cfg(test)]
mod l0_brand_new_tests {
    use super::*;

    #[test]
    fn brand_new_guard_allows_single_open_and_rejects_unregistered_or_tainted() {
        let mut g = BrandNewHeapGuard::default();
        assert!(!g.claim_for_open(0x10_0000, 0x1_0000), "unregistered must fail closed");
        assert!(!g.register(0x10_0001, 0x1_0000), "unaligned base rejected");
        assert!(g.register(0x10_0000, 0x1_0000));
        assert!(g.claim_for_open(0x10_0000, 0x1_0000), "first open on brand-new succeeds");
        assert!(!g.claim_for_open(0x10_0000, 0x1_0000), "re-open rejected");
        assert!(!g.register(0x10_0000, 0x1_0000), "already-opened range cannot re-register");

        assert!(g.register(0x20_0000, 0x2_0000));
        g.mark_dirty_or_released(0x20_0000, 0x2_0000);
        assert!(!g.claim_for_open(0x20_0000, 0x2_0000), "tainted/dirty range rejected");
    }
}
