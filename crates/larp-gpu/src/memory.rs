//! Title memory by address, for translated shaders that read and write
//! through raw 40-bit addresses (`larp_shader::emit::SLOT_MEMORY`: the
//! title's programs that walk the console's ray-tracing structures, the
//! only ones whose translations do; the structures lie in plain title
//! memory, in no buffer object, and nothing builds them).
//!
//! The copies are the ones every other access uses ([`crate::shadow`]: a
//! title buffer's copy, or the 4 MiB window of memory outside buffers), so
//! a root view and a raw address reach the same host bytes. This module
//! keeps what a shader needs to find them:
//!
//! - the **directory**: per 64 KiB page of title address space the number
//!   of the copy that holds the page (0: none) and the page's byte offset
//!   in it; one buffer for all lists, entries only ever go from empty to
//!   filled;
//! - per view heap a run of slots with a raw unordered access view of each
//!   numbered copy (slot 0 of the run: a null view, for pages without a
//!   copy);
//! - the **faults**: the page numbers shaders found empty, read back here
//!   once a frame, so the copies exist from the next frame on. A pointer a
//!   shader takes out of memory cannot be known before it runs; the
//!   addresses a dispatch is given as root views are made ready before it.
//!
//! **A page that is not there when a shader touches it is a lost access**:
//! the read gives 0, the store is dropped, and the fault note only helps
//! the next frame. So before a dispatch the host makes ready everything it
//! can see the dispatch name: the whole copy around each root view, around
//! each pair of root constants that is a title address and around each
//! root constant that is one in 256-byte units, and the 4 MiB after each
//! (a structure may cross a window's end).
//!
//! shortcut: a copy that is numbered is kept until nothing named it for
//! [`IDLE_FRAMES`] frames, and there are at most [`COPIES`] of them (4 MiB
//! windows mostly: 4 GiB at most). Every list of such a shader brings up
//! to date the numbered copies something named in the last [`IDLE_FRAMES`]
//! frames and, if it can store by address, declares them written (the
//! bytes are compared on the CPU afterwards, as for any unordered access
//! view): a dirty-page mask written by the shader would bound both.

mod staged;

pub(crate) use staged::{StagedDirectory, active as staging_active};

use std::collections::{BTreeSet, BinaryHeap, HashMap};
use std::sync::{Arc, Mutex, Weak};

use larp_shader::emit::{MEMORY_FAULTS, MEMORY_PAGES};
use windows::Win32::Graphics::Direct3D12::*;

use crate::askwhy::{Ask, Who};
use crate::descriptor::host::HostHeap;
use crate::host::{HostList, host};
use crate::shadow::Shadow;

/// Copies that can be numbered (the run of heap slots is one longer). A
/// listed frame of the opening cutscene names about 50 windows.
const COPIES: u32 = 1023;
type CopyNumber = u16;
const _: () = assert!(COPIES <= CopyNumber::MAX as u32);
/// A window of memory outside buffers (`shadow.rs`).
const CELL: u64 = 4 << 20;
/// A directory page.
const PAGE: u64 = 1 << 16;
/// A buffer of pieces (`crate::pieces`) is numbered in sections of this
/// size (a large one is one section): a raw view reaches 2^27 dwords at
/// most, and a directory offset is 32 bits.
const SECTION: u64 = crate::pieces::LARGE;

struct Memory {
    /// Legacy CPU-mapped buffer, its mapping, and GPU address. When `None`,
    /// each host view heap owns a staged device-local directory (`StagedRun`).
    directory: Option<(ID3D12Resource, *mut u32, u64)>,
    /// CPU mirror of directory copy numbers only. Zero means no copy;
    /// page offsets live in the GPU-facing directory (or `staged_offsets` when staged).
    copy_numbers: Vec<CopyNumber>,
    /// Page byte offsets, allocated only when staged directory mode is active
    /// (zero bytes on ReBAR GPUs).
    staged_offsets: Vec<u32>,
    /// Nonzero entries, populated only when staged directory mode is active.
    occupied: BTreeSet<u32>,
    /// O(1) folded 1 MiB bucket counts + retirement generations backing
    /// `Memory::map` TLS caching and bucket-empty fast skips (`recompdev/tequila` `8626d11f`).
    hints: Hints,
    faults: (ID3D12Resource, *mut u32, u64),
    /// Copy `n` is `copies[n - 1]`; None: a number given back
    /// ([`Memory::give_back`]), free for the next copy.
    copies: Vec<Option<Numbered>>,
    /// Numbered copies by their `Arc` (its address while numbered) and
    /// section ([`Numbered::section`]; `u64::MAX` for a whole copy).
    by_shadow: HashMap<(usize, u64), CopyNumber>,
    /// Zero-based copy indices given back, free.
    free: Vec<CopyNumber>,
    /// Idle copies in least-recently-used order, built at most once per frame.
    idle_candidates: BinaryHeap<std::cmp::Reverse<(u64, usize)>>,
    /// Frame in which `idle_candidates` was built.
    idle_candidates_frame: u64,
    /// Staged ReBAR directory fills `(page, offset)` awaiting descriptor sync
    /// across all live view heaps before 2-pass single-`SeqCst` publication (`103-pinacolada fc9fc42`).
    pending_pages: Vec<(u32, u32)>,
    /// Numbers handed out so far: each hand-out's id (`Numbered::id`).
    handed: u64,
    /// `handed` when every live registered heap was last synced (`#4942`).
    synced_handed: u64,
    /// Per host view heap (by address): the first slot of its run, the
    /// hand-out whose view each slot shows (0: the null view), and
    /// `handed` when the run was last brought up to date.
    heaps: HashMap<usize, HeapRun>,
    /// The frame the faults were last read in.
    frame: u64,
    /// Reused scratch space for fault pages read at each frame boundary.
    fault_pages: Vec<u32>,
    /// The frame now, for `Numbered::used`.
    now: u64,
    /// Pages asked for this frame that are not the title's memory.
    refused: crate::host::FastSet<u64>,
    /// Unmappable fault pages already reported at WARN (capped to bound memory).
    refused_logged: std::collections::HashSet<u64>,
}

/// A numbered copy.
struct Numbered {
    shadow: Arc<Shadow>,
    /// Which hand-out of its number this is (unique over the run).
    id: u64,
    /// The last frame something named one of its pages (a root view, a
    /// constant, a fault).
    used: std::cell::Cell<u64>,
    /// The directory pages that show it.
    pages: Vec<u32>,
    /// Of a buffer of pieces: the section numbered, as its offset in the
    /// copy and its bytes; the directory's offsets and the
    /// raw view are the section's.
    section: Option<(u64, u64)>,
}

impl Numbered {
    /// The title memory the number stands for: the copy's, or its section's.
    fn span(&self) -> (u64, u64) {
        let (start, len) = self.shadow.span();
        self.section.map_or((start, len), |(at, n)| (start + at, n))
    }

    fn key(&self) -> (usize, u64) {
        (Arc::as_ptr(&self.shadow) as usize, self.section.map_or(u64::MAX, |s| s.0))
    }
}

struct HeapRun {
    life: Weak<()>,
    base: u32,
    shown: Vec<u64>,
    handed: u64,
    staged: Option<StagedRun>,
}

struct StagedRun {
    directory: Arc<StagedDirectory>,
    retired: Vec<Arc<StagedDirectory>>,
    dirty: BTreeSet<u32>,
    reaped_at: Option<u64>,
}

// Each version is a 16 MiB VRAM buffer; cap versions so old recordings don't grow unbounded.
const STAGED_VERSIONS: usize = 4;

impl StagedRun {
    fn can_replace(&self) -> bool {
        Arc::strong_count(&self.directory) == 1
            || self.retired.len() + 1 < STAGED_VERSIONS
            || self.retired.iter().any(|dir| Arc::strong_count(dir) == 1)
    }

    fn replace(
        &mut self,
        heap: &HostHeap,
        occupied: &BTreeSet<u32>,
        copy_numbers: &[CopyNumber],
        offsets: &[u32],
    ) -> Option<()> {
        let next = if let Some(i) = self.retired.iter().position(|dir| Arc::strong_count(dir) == 1) {
            let next = self.retired.swap_remove(i);
            next.release_views(heap);
            next
        } else if self.retired.len() + 1 < STAGED_VERSIONS {
            StagedDirectory::new(host()?, heap)?
        } else {
            return None;
        };
        next.reseed(occupied, copy_numbers, offsets);
        self.retired.push(std::mem::replace(&mut self.directory, next));
        self.dirty.clear();
        Some(())
    }

    fn reap_idle_views(&mut self, heap: &HostHeap, frame: u64) {
        if self.reaped_at != Some(frame) {
            self.reaped_at = Some(frame);
            for dir in self.retired.iter().filter(|dir| Arc::strong_count(dir) == 1) {
                dir.release_views(heap);
            }
        }
    }
}

/// A number is given back only if nothing named its copy for this many
/// frames: lists recorded since have run by then, and none of those after
/// reaches the copy through the directory (they find the page empty, note
/// a fault, and it gets a number again).
const IDLE_FRAMES: u64 = 8;

/// Per frame: numbers given back, pages left without a copy for want of a
/// number (diagnostics).
static GIVEN_BACK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static NO_NUMBER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DIR_PUBLISHED_PAGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DIR_PUBLISH_BATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DIR_SYNCED_HEAPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Always-on Stage 0 counters for `FN2-MEM.4` and `NS3-9.4` `Hints`.
static MEMORY_FAULTS_SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MEMORY_PREREG_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MEMORY_PREREG_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MEMORY_RECENT_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MEMORY_BUCKET_SKIPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MEMORY_PREREG_BUCKET_SKIPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MEMORY_LAST_LOG_FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MEMORY_FIRST_PREREG_LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static MEMORY_FIRST_FAULT_LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

const HINT_BUCKETS: usize = 16_384; // 1 MiB folded buckets (address >> 20)
const HINT_RETIRED: usize = 1_024; // retirement generation slots per hashed 64 KiB page
const HINT_MAX_SPAN_BUCKETS: u64 = 64;
const RECENT_SETS: usize = 16;
const RECENT_SLOTS: usize = 4;

#[inline]
fn page_hash(page: u64) -> u64 {
    page.wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

#[inline]
fn bucket_index(region_1m: u64) -> usize {
    (region_1m as usize) % HINT_BUCKETS
}

/// O(1) folded 1 MiB bucket counts + per-page retirement generations adapted
/// from `recompdev/tequila` `8626d11f` (GPL-3.0-or-later). Collisions are
/// conservative: they only fall through to the exact lookup.
struct Hints {
    id: u64,
    starts: Box<[std::sync::atomic::AtomicU64]>,
    retired: Box<[std::sync::atomic::AtomicU64]>,
}

impl Hints {
    fn new() -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        Self {
            id: NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            starts: (0..HINT_BUCKETS)
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            retired: (0..HINT_RETIRED)
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
        }
    }

    #[inline]
    fn bucket(&self, region_1m: u64) -> &std::sync::atomic::AtomicU64 {
        &self.starts[bucket_index(region_1m)]
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    fn bucket_empty(&self, address: u64) -> bool {
        self.bucket(address >> 20)
            .load(std::sync::atomic::Ordering::Acquire)
            == 0
    }

    #[inline]
    fn page_bucket_empty(&self, page: u64) -> bool {
        // 1 MiB = 16 * 64 KiB pages (`page >> 4 == (page * PAGE) >> 20`).
        self.bucket(page >> 4)
            .load(std::sync::atomic::Ordering::Acquire)
            == 0
    }

    #[inline]
    fn span_empty(&self, address: u64, len: u64) -> bool {
        if len == 0 {
            return true;
        }
        let first = address >> 20;
        let last = address.saturating_add(len - 1) >> 20;
        last - first < HINT_MAX_SPAN_BUCKETS
            && (first..=last).all(|r| {
                self.bucket(r).load(std::sync::atomic::Ordering::Acquire) == 0
            })
    }

    #[inline]
    fn generation(&self, page: u64) -> &std::sync::atomic::AtomicU64 {
        &self.retired[(page_hash(page) >> 54) as usize]
    }

    #[inline]
    fn insert_page(&self, page: u64) {
        // 1 MiB = 16 * 64 KiB pages (`page >> 4 == (page * PAGE) >> 20`).
        self.bucket(page >> 4)
            .fetch_add(1, std::sync::atomic::Ordering::Release);
    }

    #[inline]
    fn remove_page(&self, page: u64) {
        // Revoke any TLS `RECENT_PAGES` entry before dropping the bucket count.
        self.generation(page)
            .fetch_add(1, std::sync::atomic::Ordering::Release);
        self.bucket(page >> 4)
            .fetch_sub(1, std::sync::atomic::Ordering::Release);
    }

    #[inline]
    fn revoke_page(&self, page: u64) {
        self.generation(page)
            .fetch_add(1, std::sync::atomic::Ordering::Release);
    }

    #[inline]
    fn recent_hit(&self, page: u64, page_gen: u64, frame: u64) -> bool {
        RECENT_PAGES.with(|sets| {
            let set = &sets[(page_hash(page) >> 60) as usize];
            for slot in &set.slots {
                if let Some(hit) = slot.get()
                    && hit.id == self.id
                    && hit.page == page
                    && hit.generation == page_gen
                    && hit.frame == frame
                {
                    return true;
                }
            }
            false
        })
    }

    #[inline]
    fn record_recent(&self, page: u64, page_gen: u64, frame: u64) {
        RECENT_PAGES.with(|sets| {
            let set = &sets[(page_hash(page) >> 60) as usize];
            let entry = Some(RecentPage {
                id: self.id,
                page,
                generation: page_gen,
                frame,
            });
            // Refresh an existing entry for the same `(id, page)` in place so
            // frame-to-frame refreshes do not duplicate one page across all 4 slots.
            for slot in &set.slots {
                if let Some(hit) = slot.get()
                    && hit.id == self.id
                    && hit.page == page
                {
                    slot.set(entry);
                    return;
                }
            }
            let next = set.next.get();
            set.slots[next].set(entry);
            set.next.set((next + 1) % RECENT_SLOTS);
        });
    }
}

#[derive(Clone, Copy)]
struct RecentPage {
    id: u64,
    page: u64,
    generation: u64,
    frame: u64,
}

#[derive(Default)]
struct RecentSet {
    slots: [std::cell::Cell<Option<RecentPage>>; RECENT_SLOTS],
    next: std::cell::Cell<usize>,
}

thread_local! {
    static RECENT_PAGES: [RecentSet; RECENT_SETS] = Default::default();
}

/// Folded 1 MiB bucket counts for `PREREG_SLABS` so `unregister_slab` skips
/// locking and scanning `PREREG_SLABS` on empty 1 MiB regions.
static PREREG_STARTS: [std::sync::atomic::AtomicU64; HINT_BUCKETS] =
    [const { std::sync::atomic::AtomicU64::new(0) }; HINT_BUCKETS];

#[inline]
fn prereg_bucket_empty(start: u64) -> bool {
    PREREG_STARTS[bucket_index(start >> 20)].load(std::sync::atomic::Ordering::Acquire) == 0
}

#[inline]
fn prereg_bucket_add(start: u64) {
    PREREG_STARTS[bucket_index(start >> 20)].fetch_add(1, std::sync::atomic::Ordering::Release);
}

#[inline]
fn prereg_bucket_sub(start: u64) {
    PREREG_STARTS[bucket_index(start >> 20)].fetch_sub(1, std::sync::atomic::Ordering::Release);
}

const PREREG_QUEUE_CAP: usize = 512;
const PREREG_MAX_COPIES: usize = 768; // reserve >=255 of COPIES=1023 for dynamic discoveries
const PREREG_MAX_RETRIES: u8 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PreregSlab {
    start: u64,
    len: u64,
    retries_left: u8,
}

static PREREG_SLABS: Mutex<Vec<PreregSlab>> = Mutex::new(Vec::new());
static PREREG_DIRTY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static PREREG_FRESH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn register_stage0_exit_log() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        unsafe extern "C" {
            fn atexit(func: extern "C" fn()) -> std::ffi::c_int;
        }
        extern "C" fn log_at_exit() {
            log_stage0();
        }
        // SAFETY: registers an idempotent atomic-only exit log callback.
        unsafe {
            let _ = atexit(log_at_exit);
        }
    });
}

fn log_stage0() {
    use std::sync::atomic::Ordering::Relaxed;
    let mf = MEMORY_FAULTS_SEEN.load(Relaxed);
    let ph = MEMORY_PREREG_HITS.load(Relaxed);
    let pb = MEMORY_PREREG_BYTES.load(Relaxed);
    let rh = MEMORY_RECENT_HITS.load(Relaxed);
    let bs = MEMORY_BUCKET_SKIPS.load(Relaxed);
    let pbs = MEMORY_PREREG_BUCKET_SKIPS.load(Relaxed);
    tracing::info!(
        "fn2_mem4_memory: memory_faults={mf} memory_faults_seen={mf} memory_prereg_hits={ph} memory_prereg_bytes={pb} memory_recent_hits={rh} memory_bucket_skips={bs} prereg_bucket_skips={pbs}"
    );
}

/// Always-on Stage 0 counter of reactive shader memory faults seen since boot.
#[inline]
pub(crate) fn faults_seen() -> u64 {
    MEMORY_FAULTS_SEEN.load(std::sync::atomic::Ordering::Relaxed)
}

fn maybe_log_stage0(frame: u64, force_first: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    if force_first {
        log_stage0();
        MEMORY_LAST_LOG_FRAME.store(frame, Relaxed);
        return;
    }
    let last = MEMORY_LAST_LOG_FRAME.load(Relaxed);
    if frame >= last.saturating_add(300)
        && MEMORY_LAST_LOG_FRAME
            .compare_exchange(last, frame, Relaxed, Relaxed)
            .is_ok()
    {
        log_stage0();
    }
}

/// Proactively pre-registers a committed 40-bit GPU-visible / RT title slab
/// into the deferred page-table queue so frame-1 dispatches find it mapped
/// with `0` reactive `MEMORY_FAULTS`. Lock-order-safe (locks only `PREREG_SLABS`).
pub(crate) fn pre_register_slab(start: u64, len: u64) {
    if start == 0 || len < PAGE || start / PAGE >= u64::from(MEMORY_PAGES) - 1 {
        return;
    }
    register_stage0_exit_log();
    {
        let mut q = PREREG_SLABS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(evicted) = prereg_insert(&mut q, start, len) {
            if let Some(old_start) = evicted {
                prereg_bucket_sub(old_start);
            }
            prereg_bucket_add(start);
        }
    }
    PREREG_DIRTY.store(true, std::sync::atomic::Ordering::Release);
    PREREG_FRESH.store(true, std::sync::atomic::Ordering::Release);
}

/// Registers a 40-bit GPU-visible / RT scene slab to be pre-mapped eagerly
/// inside [`ready`] before the first dispatch traverses it.
pub(crate) fn register_slab(start: u64, len: u64) {
    pre_register_slab(start, len);
}

/// Removes a released slab from the deferred pre-registration queue.
pub(crate) fn unregister_slab(start: u64) {
    if start == 0 || !PREREG_DIRTY.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    if prereg_bucket_empty(start) {
        MEMORY_PREREG_BUCKET_SKIPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return;
    }
    let mut q = PREREG_SLABS.lock().unwrap_or_else(|e| e.into_inner());
    let before = q.len();
    q.retain(|s| s.start != start);
    for _ in 0..(before - q.len()) {
        prereg_bucket_sub(start);
    }
    if q.is_empty() {
        PREREG_DIRTY.store(false, std::sync::atomic::Ordering::Release);
        PREREG_FRESH.store(false, std::sync::atomic::Ordering::Release);
    }
}

/// Inserts or widens `start` inside `queue`. Returns `None` when an existing
/// entry was updated in place, or `Some(evicted_start)` when a new entry was pushed.
fn prereg_insert(queue: &mut Vec<PreregSlab>, start: u64, len: u64) -> Option<Option<u64>> {
    if let Some(existing) = queue.iter_mut().find(|s| s.start == start) {
        existing.len = existing.len.max(len);
        existing.retries_left = PREREG_MAX_RETRIES;
        return None;
    }
    let evicted = (queue.len() >= PREREG_QUEUE_CAP).then(|| queue.remove(0).start);
    queue.push(PreregSlab {
        start,
        len,
        retries_left: PREREG_MAX_RETRIES,
    });
    Some(evicted)
}

/// Runs pre-registration over `slabs` using `is_mapped` and `try_map`, keeping
/// headroom below `PREREG_MAX_COPIES` so dynamic discoveries never starve `COPIES`.
fn drain_prereg_slabs(
    slabs: Vec<PreregSlab>,
    mut live_copies: usize,
    mut is_mapped: impl FnMut(u64) -> bool,
    mut try_map: impl FnMut(u64) -> (Result<(), &'static str>, bool),
) -> (Vec<PreregSlab>, u64, u64) {
    let mut retry = Vec::new();
    let mut hits = 0u64;
    let mut hit_bytes = 0u64;
    for mut slab in slabs {
        if slab.start / PAGE >= u64::from(MEMORY_PAGES) - 1 || is_mapped(slab.start) {
            continue;
        }
        if live_copies >= PREREG_MAX_COPIES {
            continue;
        }
        match try_map(slab.start) {
            (Ok(()), allocated) => {
                hits += 1;
                hit_bytes = hit_bytes.saturating_add(slab.len);
                if allocated {
                    live_copies += 1;
                }
            }
            (Err("no copy holds the page"), _) => {
                if slab.retries_left > 1 {
                    slab.retries_left -= 1;
                    retry.push(slab);
                }
            }
            (Err(_), _) => {}
        }
    }
    (retry, hits, hit_bytes)
}

#[cfg(test)]
pub(crate) fn stage0_counters() -> (u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        MEMORY_FAULTS_SEEN.load(Relaxed),
        MEMORY_PREREG_HITS.load(Relaxed),
        MEMORY_PREREG_BYTES.load(Relaxed),
    )
}

/// For the memory line (`crate::shadow::memory_line`): the copies numbered
/// now and their bytes, and of them those nothing named in the last
/// [`IDLE_FRAMES`] frames and their bytes.
pub(crate) fn held() -> [u64; 4] {
    let mut out = [0u64; 4];
    if let Some(m) = memory().as_ref() {
        let now = crate::frame::current();
        for c in m.copies.iter().flatten() {
            let (_, len) = c.span();
            out[0] += 1;
            out[1] += len;
            if c.used.get() + IDLE_FRAMES <= now {
                out[2] += 1;
                out[3] += len;
            }
        }
    }
    out
}

/// Per frame, what the lists of shaders that read title memory by address
/// asked of the refreshes ([`ready`]): lists that looked over the numbered
/// copies, then copies and bytes brought up to date, and left out as idle.
static WHOLE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
const W_LISTS: usize = 0;
const W_REFRESHED: usize = 1;
const W_IDLE: usize = 3;

// SAFETY: the mappings are of buffers the struct owns; all access is under
// the mutex.
unsafe impl Send for Memory {}

static MEMORY: Mutex<Option<Memory>> = Mutex::new(None);

/// What a draw binds.
pub(crate) struct Ready {
    pub(crate) directory: u64,
    pub(crate) faults: u64,
    /// The view heap slot of the null view; copy `n`'s view is `n` further.
    pub(crate) base: u32,
}

impl Memory {
    fn new() -> Option<Memory> {
        register_stage0_exit_log();
        let host = host()?;
        let make = |dwords: u64, what: &str| {
            let (buffer, data) = host.shared_buffer(crate::hostmem::Pool::Bind, dwords * 4)?;
            crate::host::name(&buffer, || format!("title memory by address: {what}"));
            // SAFETY: a fresh mapping of at least that many bytes.
            unsafe { std::ptr::write_bytes(data, 0, (dwords * 4) as usize) };
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            Some((buffer, data.cast::<u32>(), gpu))
        };
        tracing::debug!("title memory by address: a shader reads or writes through raw addresses");
        let dwords = u64::from(MEMORY_PAGES) * 2;
        // The directory is in the card's memory where the host can map it
        // there: every access of a shader that walks a structure reads it
        // first, and the next node's address waits for the read. In the
        // PC's memory each was a trip over the bus.
        let staged_mode = match std::env::var("LARP_STAGED_MEMORY_DIRECTORY")
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref()
        {
            Ok("1" | "on" | "true" | "yes") => 1u8,    // force staged VRAM
            Ok("0" | "off" | "false" | "no") => 0u8,   // legacy mapped (PC fallback)
            _ => 2u8,                                   // auto: ReBAR if available, else staged VRAM
        };
        let directory = if staged_mode == 1 {
            tracing::debug!("title memory by address: forced staged VRAM directory (LARP_STAGED_MEMORY_DIRECTORY=1)");
            None
        } else if let Some((buffer, data)) = host.card_mapped_buffer(crate::hostmem::Pool::Bind, dwords * 4) {
            crate::host::name(&buffer, || "title memory by address: directory, in the card's memory".into());
            // SAFETY: a fresh mapping of that many bytes.
            unsafe { std::ptr::write_bytes(data, 0, (dwords * 4) as usize) };
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            tracing::debug!("title memory by address: the directory is in the card's memory");
            Some((buffer, data.cast::<u32>(), gpu))
        } else if staged_mode == 2 {
            tracing::debug!(
                "title memory by address: no CPU-visible VRAM mapping; using staged VRAM directory (DelusionUMFIX)"
            );
            None
        } else {
            tracing::debug!(
                "title memory by address: the host maps no buffer in the card's memory; the directory is in the PC's"
            );
            Some(make(dwords, "directory")?)
        };
        #[cfg(feature = "diagnostics")]
        DIRECTORY_ON_CARD.store(
            if directory.as_ref().is_some_and(|(buffer, _, _)| crate::host::heap_kind(buffer).contains("PC memory")) {
                1
            } else {
                2
            },
            std::sync::atomic::Ordering::Relaxed,
        );
        // The faults: in the PC's memory. Shaders store to them only for a
        // page that has no copy, and the host reads them once a frame (16
        // KiB; from the card's write-combined memory that is a read over the
        // bus).
        let fault_dwords = u64::from(MEMORY_FAULTS);
        let faults = make(fault_dwords, "faults")?;
        let staged_offsets = if directory.is_none() { vec![0; MEMORY_PAGES as usize] } else { Vec::new() };
        Some(Memory {
            directory,
            copy_numbers: vec![0; MEMORY_PAGES as usize],
            staged_offsets,
            occupied: BTreeSet::new(),
            hints: Hints::new(),
            faults,
            copies: Vec::new(),
            by_shadow: HashMap::new(),
            free: Vec::new(),
            idle_candidates: BinaryHeap::with_capacity(COPIES as usize),
            idle_candidates_frame: u64::MAX,
            pending_pages: Vec::new(),
            handed: 0,
            synced_handed: 0,
            heaps: HashMap::new(),
            frame: u64::MAX,
            fault_pages: Vec::with_capacity(MEMORY_FAULTS as usize - 1),
            now: crate::frame::current(),
            refused: Default::default(),
            refused_logged: Default::default(),
        })
    }

    /// Gives the page of `address` its copy, if it has none and the memory
    /// is the title's; why not, if it has none after. A page that has one is
    /// noted used this frame.
    fn map(&mut self, address: u64) -> Result<(), &'static str> {
        let page = address / PAGE;
        // The last entry stays empty: addresses past the directory read it.
        if page >= u64::from(MEMORY_PAGES) - 1 {
            return Err("past the directory");
        }
        let page_gen = self
            .hints
            .generation(page)
            .load(std::sync::atomic::Ordering::Acquire);
        if self.hints.recent_hit(page, page_gen, self.now) {
            MEMORY_RECENT_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(());
        }
        if self.hints.page_bucket_empty(page) {
            MEMORY_BUCKET_SKIPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        } else {
            let n = self.copy_number(page);
            if n != 0 {
                if let Some(Some(c)) = self.copies.get(usize::from(n) - 1) {
                    c_used(c, self.now);
                }
                self.hints.record_recent(page, page_gen, self.now);
                return Ok(());
            }
        }
        let start = page * PAGE;
        // A shader's pointer, or a constant taken for an address, may be
        // anything: only memory the title has.
        if self.refused.contains(&page) {
            return Err("not the title's memory");
        }
        // A piece's address is no memory of the process's (`crate::pieces`).
        if !crate::pieces::holds(start, PAGE) && !crate::texture::committed(start as *const u8, PAGE as usize) {
            self.refused.insert(page);
            return Err("not the title's memory");
        }
        // The copy a root view at that address would get; a buffer that
        // ends inside the page is passed over for what holds all of it.
        let whole = |s: &Arc<Shadow>| s.offset_in(start).is_some_and(|_| s.left(start) >= PAGE);
        let Some(shadow) = crate::shadow::find(start, 1)
            .filter(whole)
            .or_else(|| crate::shadow::find(start, PAGE).filter(whole))
        else {
            return Err("no copy holds the page");
        };
        // SAFETY: a live buffer.
        let flags = unsafe { shadow.buffer.GetDesc() }.Flags;
        if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
            return Err("its copy cannot be written by shaders");
        }
        // A buffer of pieces: the section around the page.
        let section = shadow.pieces_buffer().then(|| {
            let (first, len) = shadow.span();
            let at = (start - first) / SECTION * SECTION;
            (at, SECTION.min(len - at))
        });
        let key = (Arc::as_ptr(&shadow) as usize, section.map_or(u64::MAX, |s| s.0));
        let n = match self.by_shadow.get(&key) {
            Some(&n) => usize::from(n),
            None => {
                let Some(n) = self.number() else {
                    NO_NUMBER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!(
                            COPIES,
                            "title memory by address: no number left for another copy (none given back: every \
                             numbered copy was named in the last frames); its pages read zeros"
                        )
                    });
                    return Err("no number left for another copy");
                };
                self.handed += 1;
                shadow.reached_by_address();
                self.by_shadow.insert(
                    key,
                    CopyNumber::try_from(n).expect("copy index is bounded by COPIES"),
                );
                // Every page the copy holds whole, not only the one asked
                // for: a structure is more than 64 KiB.
                // shortcut: a page of a title buffer inside this one that
                // has a copy of its own is given this copy too.
                let mut pages = Vec::new();
                let (first, len) = {
                    let (first, len) = shadow.span();
                    section.map_or((first, len), |(at, n)| (first + at, n))
                };
                let span_empty = self.hints.span_empty(first, len);
                let fills = if span_empty {
                    whole_copy_fills(first, len, |_| false)
                } else {
                    whole_copy_fills(first, len, |p| {
                        !self.hints.page_bucket_empty(p) && self.copy_number(p) != 0
                    })
                };
                for (page, off) in fills {
                    self.fill(
                        page,
                        CopyNumber::try_from(n + 1).expect("copy number is bounded by COPIES"),
                        off,
                    );
                    pages.push(page as u32);
                }
                self.copies[n] = Some(Numbered {
                    shadow: shadow.clone(),
                    id: self.handed,
                    used: std::cell::Cell::new(self.now),
                    pages,
                    section,
                });
                n
            }
        };
        let offset = shadow.offset_in(start).unwrap_or(0) - section.map_or(shadow.base(), |s| s.0);
        if self.copy_number(page) == 0 {
            let off = match direct_fill_offset(offset) {
                Ok(off) => off,
                Err(fault) => {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!(
                            offset,
                            "title memory by address: a page past the directory's 32-bit offsets is left unmapped"
                        )
                    });
                    return Err(fault);
                }
            };
            self.fill(
                page,
                CopyNumber::try_from(n + 1).expect("copy number is bounded by COPIES"),
                off,
            );
            if let Some(Some(c)) = self.copies.get_mut(n) {
                c.pages.push(page as u32);
            }
        }
        if let Some(Some(c)) = self.copies.get(n) {
            c_used(c, self.now);
            if self.copy_number(page) != 0 {
                let latest_gen = self
                    .hints
                    .generation(page)
                    .load(std::sync::atomic::Ordering::Acquire);
                self.hints.record_recent(page, latest_gen, self.now);
            }
        }
        Ok(())
    }

    /// Copy number for a directory page (0: no copy).
    fn copy_number(&self, page: u64) -> CopyNumber {
        self.copy_numbers[page as usize]
    }

    /// Records directory entry `page`: on the ReBAR directory path, stages
    /// `(page, offset)` in `pending_pages` so GPU copy numbers are published
    /// only after every live view heap holds its updated raw UAV slot (`#4942`).
    fn fill(&mut self, page: u64, n: CopyNumber, offset: u32) {
        let page_idx = page as usize;
        let prev = self.copy_numbers[page_idx];
        self.copy_numbers[page_idx] = n;
        if prev == 0 && n != 0 {
            self.hints.insert_page(page);
        } else if prev != 0 && n == 0 {
            self.hints.remove_page(page);
        } else if prev != 0 && prev != n {
            self.hints.revoke_page(page);
        }
        if self.directory.is_none() {
            self.staged_offsets[page_idx] = offset;
            self.occupied.insert(page_idx as u32);
            self.directory_changed(page_idx as u32);
            return;
        }
        self.pending_pages.push((page_idx as u32, offset));
    }

    /// Publishes staged ReBAR directory entries in two passes around a single
    /// `SeqCst` fence: all offsets first, then one fence ordering descriptor
    /// writes + offsets before publishing copy numbers on WC mappings.
    fn publish_pages(&mut self) {
        let Some((_, mapping, _)) = &self.directory else {
            self.pending_pages.clear();
            return;
        };
        let mapping = *mapping;
        let published = publish_directory_entries(
            &self.copy_numbers,
            &mut self.pending_pages,
            |at, offset| {
                // SAFETY: inside the directory's mapping.
                unsafe { mapping.add(at + 1).write_volatile(offset) };
            },
            || std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst),
            |at, copy_num| {
                // SAFETY: inside the directory's mapping.
                unsafe { mapping.add(at).write_volatile(u32::from(copy_num)) };
            },
        );
        if published > 0 {
            DIR_PUBLISHED_PAGES.fetch_add(published, std::sync::atomic::Ordering::Relaxed);
            DIR_PUBLISH_BATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Empties directory entry `page`: the number first, so that a shader
    /// that sees no number reads no offset.
    fn empty(&mut self, page: u64) {
        let page_idx = page as usize;
        let at = page_idx * 2;
        let prev = self.copy_numbers[page_idx];
        self.copy_numbers[page_idx] = 0;
        if prev != 0 {
            self.hints.remove_page(page);
        }
        let Some((_, mapping, _)) = &self.directory else {
            self.staged_offsets[page_idx] = 0;
            self.occupied.remove(&(page_idx as u32));
            self.directory_changed(page_idx as u32);
            return;
        };
        // SAFETY: inside the directory's mapping.
        unsafe {
            let entry = mapping.add(at);
            entry.write_volatile(0);
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            entry.add(1).write_volatile(0);
        }
    }

    fn directory_changed(&mut self, page: u32) {
        for run in self.heaps.values_mut().filter_map(|run| run.staged.as_mut()) {
            run.dirty.insert(page);
        }
    }

    /// A free number (index into `copies`, whose entry is then None): a
    /// new one while there are, else one given back, else the one whose
    /// copy was named longest ago, if that was [`IDLE_FRAMES`] or more ago.
    fn number(&mut self) -> Option<usize> {
        if let Some(n) = self.free.pop() {
            return Some(usize::from(n));
        }
        if self.copies.len() < COPIES as usize {
            self.copies.push(None);
            return Some(self.copies.len() - 1);
        }
        // Don't invalidate a canonical mapping if a heap would have to
        // overwrite a descriptor still named by an older recording.
        if self.heaps.values().filter_map(|run| run.staged.as_ref()).any(|run| !run.can_replace()) {
            return None;
        }
        if self.idle_candidates_frame != self.now {
            collect_idle_candidates(
                self.copies
                    .iter()
                    .enumerate()
                    .filter_map(|(n, c)| c.as_ref().map(|c| (n, c.used.get()))),
                self.now,
                &mut self.idle_candidates,
            );
            self.idle_candidates_frame = self.now;
        }
        let (candidates, copies) = (&mut self.idle_candidates, &self.copies);
        let n = take_idle_candidate(candidates, self.now, |n| {
            copies.get(n).and_then(Option::as_ref).map(|c| c.used.get())
        })?;
        self.give_back(n);
        self.free.pop().map(usize::from)
    }

    /// Takes number `n` (an index) from its copy: the directory pages that
    /// show it are emptied (a shader that reaches one notes a fault), the
    /// view heaps' slots show the next copy given the number when they are
    /// next brought up to date, and the copy is let go by its other holders
    /// in their time.
    fn give_back(&mut self, n: usize) {
        drop(self.take_back(n));
    }

    /// [`Memory::give_back`], with the copy that had the number.
    fn take_back(&mut self, n: usize) -> Option<Numbered> {
        let c = self.copies.get_mut(n).and_then(Option::take)?;
        let number = CopyNumber::try_from(n + 1).expect("copy number is bounded by COPIES");
        for &page in &c.pages {
            if self.copy_number(u64::from(page)) == number {
                self.empty(u64::from(page));
            }
        }
        self.by_shadow.remove(&c.key());
        finalize_take_back(&mut self.handed, &mut self.free, n);
        Some(c)
    }

    /// Eagerly pre-maps registered 40-bit GPU-visible / RT scene slabs before
    /// the first dispatch that traverses them, preventing frame-1 zero reads.
    fn premap_pending_slabs(&mut self) {
        if !PREREG_DIRTY.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        let drained = {
            let mut q = PREREG_SLABS.lock().unwrap_or_else(|e| e.into_inner());
            let out = std::mem::take(&mut *q);
            for s in &out {
                prereg_bucket_sub(s.start);
            }
            PREREG_DIRTY.store(false, std::sync::atomic::Ordering::Release);
            PREREG_FRESH.store(false, std::sync::atomic::Ordering::Release);
            out
        };
        if drained.is_empty() {
            return;
        }
        let live_copies = self.copies.iter().filter(|c| c.is_some()).count();
        let this = std::cell::RefCell::new(self);
        let (retry, hits, hit_bytes) = drain_prereg_slabs(
            drained,
            live_copies,
            |start| {
                let m = this.borrow();
                let page = start / PAGE;
                !m.hints.page_bucket_empty(page) && m.copy_number(page) != 0
            },
            |start| {
                let mut m = this.borrow_mut();
                let handed_before = m.handed;
                let res = m.map(start);
                (res, m.handed != handed_before)
            },
        );
        let this = this.into_inner();
        if !retry.is_empty() {
            let mut q = PREREG_SLABS.lock().unwrap_or_else(|e| e.into_inner());
            for s in retry {
                if !q.iter().any(|existing| existing.start == s.start) && q.len() < PREREG_QUEUE_CAP {
                    prereg_bucket_add(s.start);
                    q.push(s);
                }
            }
            if !q.is_empty() {
                PREREG_DIRTY.store(true, std::sync::atomic::Ordering::Release);
            }
        }
        if hits > 0 {
            MEMORY_PREREG_HITS.fetch_add(hits, std::sync::atomic::Ordering::Relaxed);
            MEMORY_PREREG_BYTES.fetch_add(hit_bytes, std::sync::atomic::Ordering::Relaxed);
            let first = !MEMORY_FIRST_PREREG_LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed);
            maybe_log_stage0(this.now, first);
        }
    }

    /// The pages shaders found empty since the last frame: each gets its
    /// copy now.
    fn take_faults(&mut self) {
        self.fault_pages.clear();
        for i in 1..MEMORY_FAULTS as usize {
            // SAFETY: inside the faults' mapping; the GPU may be writing, a
            // number missed now is written again next frame.
            let at = unsafe { self.faults.1.add(i) };
            // SAFETY: as above.
            let page = unsafe { at.read_volatile() };
            record_fault_page(&mut self.fault_pages, page);
            if page != 0 {
                MEMORY_FAULTS_SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                crate::askwhy::note_memory_fault(u64::from(page) * PAGE);
                // SAFETY: as above.
                unsafe { at.write_volatile(0) };
            }
        }
        let mut summary = FaultBatchSummary::default();
        for i in 0..self.fault_pages.len() {
            let page = u64::from(self.fault_pages[i]);
            let mapped = self.map(page * PAGE);
            summarize_fault_map(&mut summary, page, mapped, &mut self.refused_logged);
        }
        if summary.mapped > 0 {
            let first = !MEMORY_FIRST_FAULT_LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed);
            maybe_log_stage0(self.now, first);
            // Each is an access that read 0 or was dropped before its copy existed.
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 50 {
                tracing::warn!(
                    pages = summary.mapped,
                    first = format_args!("{:#x}", summary.first_mapped.unwrap_or(0)),
                    "title memory by address: shaders touched pages that had no copy (those accesses read 0 or were dropped); the copies are made now"
                );
            }
        }
        if let Some((first_addr, why)) = summary.first_new_failed {
            static SAID_FAIL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID_FAIL.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                tracing::warn!(
                    failed = summary.failed,
                    first = format_args!("{first_addr:#x}"),
                    reason = why,
                    "title memory by address: shaders touched pages that could not be mapped (left unmapped; logged once per page)"
                );
            }
        }
    }

    /// What a dispatch names: the copy around `address` and the 4 MiB
    /// after it.
    fn name(&mut self, address: u64) {
        let _ = self.map(address);
        let _ = self.map((address & !(CELL - 1)) + CELL);
    }
}

/// Builds a reusable min-heap of copies old enough to be reclaimed.
/// `Reverse((last, index))` makes the oldest copy, then the lowest index,
/// come out first, matching the former `min_by_key` scan's behavior.
fn collect_idle_candidates(
    used: impl Iterator<Item = (usize, u64)>,
    now: u64,
    candidates: &mut BinaryHeap<std::cmp::Reverse<(u64, usize)>>,
) {
    let mut entries = std::mem::take(candidates).into_vec();
    entries.clear();
    entries.extend(
        used.filter(|(_, last)| *last + IDLE_FRAMES <= now)
            .map(|(n, last)| std::cmp::Reverse((last, n))),
    );
    *candidates = BinaryHeap::from(entries);
}

/// Takes the oldest still-idle candidate. A copy may have been named again
/// or released since the per-frame candidate snapshot was built.
fn take_idle_candidate(
    candidates: &mut BinaryHeap<std::cmp::Reverse<(u64, usize)>>,
    now: u64,
    mut used: impl FnMut(usize) -> Option<u64>,
) -> Option<usize> {
    while let Some(std::cmp::Reverse((_, n))) = candidates.pop() {
        if used(n).is_some_and(|last| last + IDLE_FRAMES <= now) {
            return Some(n);
        }
    }
    None
}

/// Records a nonzero page in the reusable per-frame fault scratch buffer.
#[inline]
fn record_fault_page(pages: &mut Vec<u32>, page: u32) {
    if page != 0 {
        pages.push(page);
    }
}

const MAX_LOGGED_FAULT_FAILURES: usize = 4096;

#[derive(Default, Debug, PartialEq, Eq)]
struct FaultBatchSummary {
    mapped: usize,
    failed: usize,
    first_mapped: Option<u64>,
    first_new_failed: Option<(u64, &'static str)>,
}

fn summarize_fault_map(
    summary: &mut FaultBatchSummary,
    page: u64,
    result: Result<(), &'static str>,
    logged_failures: &mut std::collections::HashSet<u64>,
) {
    let addr = page * PAGE;
    match result {
        Ok(()) => {
            summary.mapped += 1;
            if summary.first_mapped.is_none() {
                summary.first_mapped = Some(addr);
            }
        }
        Err(why) => {
            summary.failed += 1;
            if logged_failures.len() < MAX_LOGGED_FAULT_FAILURES
                && logged_failures.insert(page)
                && summary.first_new_failed.is_none()
            {
                summary.first_new_failed = Some((addr, why));
            }
        }
    }
}

/// Notes copy `c` named in frame `now`.
fn c_used(c: &Numbered, now: u64) {
    c.used.set(c.used.get().max(now));
}

fn memory() -> std::sync::MutexGuard<'static, Option<Memory>> {
    MEMORY.lock().unwrap_or_else(|e| e.into_inner())
}

/// Where the directory is (diagnostics): 0 not made yet, 1 the PC's
/// memory, 2 the card's.
#[cfg(feature = "diagnostics")]
static DIRECTORY_ON_CARD: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether the directory of title memory by address is in the PC's memory
/// (diagnostics; `None` before it is made).
#[cfg(feature = "diagnostics")]
pub(crate) fn directory_in_pc() -> Option<bool> {
    match DIRECTORY_ON_CARD.load(std::sync::atomic::Ordering::Relaxed) {
        1 => Some(true),
        2 => Some(false),
        _ => None,
    }
}

/// What a program that reads title memory by address may reach, for the
/// timing run's report on the slowest programs (diagnostics): the heaps of
/// the directory and the fault notes, and the numbered copies by
/// placement (how many, MB), with those named this frame apart.
#[cfg(feature = "diagnostics")]
pub(crate) fn where_text() -> String {
    let guard = memory();
    let Some(m) = guard.as_ref() else {
        return "directory not made yet".into();
    };
    let mut by: Vec<(&'static str, u64, u64, u64, u64)> = Vec::new();
    for c in m.copies.iter().flatten() {
        let (_, len) = c.span();
        let now = c.used.get() == m.now;
        let place = c.shadow.placement();
        match by.iter_mut().find(|b| b.0 == place) {
            Some(b) => {
                b.1 += 1;
                b.2 += len;
                b.3 += u64::from(now);
                b.4 += if now { len } else { 0 };
            }
            None => by.push((place, 1, len, u64::from(now), if now { len } else { 0 })),
        }
    }
    let copies: Vec<String> = by
        .iter()
        .map(|(p, n, len, n_now, len_now)| {
            format!("{p} {n} ({:.1} MB; named this frame {n_now}, {:.1} MB)", *len as f64 / 1e6, *len_now as f64 / 1e6)
        })
        .collect();
    let dir_kind = match &m.directory {
        Some((buf, _, _)) => crate::host::heap_kind(buf),
        None => "staged VRAM (DelusionUMFIX)".to_string(),
    };
    format!(
        "directory {dir_kind}, fault notes {}, numbered copies by placement: {}",
        crate::host::heap_kind(&m.faults.0),
        copies.join(", ")
    )
}

/// Copies numbered now, of them named in the last [`IDLE_FRAMES`] frames,
/// how many can be, and since the last call: numbers given back, pages
/// left without a copy for want of a number (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn numbered() -> (usize, usize, u32, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let (now, recent) = memory().as_ref().map_or((0, 0), |m| {
        let now = crate::frame::current();
        let live = m.copies.iter().flatten();
        (live.clone().count(), live.filter(|c| c.used.get() + IDLE_FRAMES > now).count())
    });
    (now, recent, COPIES, GIVEN_BACK.swap(0, Relaxed), NO_NUMBER.swap(0, Relaxed))
}

/// The report's line of title memory by address (diagnostics): the numbered copies and what
/// the lists of shaders that read it asked of the refreshes ([`WHOLE`]) since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    if memory().is_none() {
        return;
    }
    let (copies, recent, cap, given_back, no_number) = numbered();
    let w: [u64; 5] = std::array::from_fn(|i| WHOLE[i].swap(0, Relaxed));
    let dir_pages = DIR_PUBLISHED_PAGES.swap(0, Relaxed);
    let dir_batches = DIR_PUBLISH_BATCHES.swap(0, Relaxed);
    let dir_heaps = DIR_SYNCED_HEAPS.swap(0, Relaxed);
    let mf = MEMORY_FAULTS_SEEN.load(Relaxed);
    let ph = MEMORY_PREREG_HITS.load(Relaxed);
    let rh = MEMORY_RECENT_HITS.load(Relaxed);
    let bs = MEMORY_BUCKET_SKIPS.load(Relaxed);
    let pbs = MEMORY_PREREG_BUCKET_SKIPS.load(Relaxed);
    let per = |v: u64| v as f64 / frames;
    let mb = |v: u64| v as f64 / frames / (1 << 20) as f64;
    tracing::debug!(
        "  title memory by address: numbered copies {copies} of {cap}, {recent} of them named in the last \
         {IDLE_FRAMES} frames; per frame {:.1} numbers given back, {:.1} pages left without a copy for want of a \
         number, {:.1} lists looked over the numbered copies and brought {:.0} copies up to date ({:.1} MB), left \
         out {:.0} named by none in the last {IDLE_FRAMES} frames ({:.1} MB); \
         dir_published_pages={dir_pages}, dir_publish_batches={dir_batches}, dir_synced_heaps={dir_heaps}, \
         memory_faults={mf}, memory_faults_seen={mf}, memory_prereg_hits={ph}, \
         memory_recent_hits={rh}, memory_bucket_skips={bs}, prereg_bucket_skips={pbs}",
        per(given_back),
        per(no_number),
        per(w[W_LISTS]),
        per(w[W_REFRESHED]),
        mb(w[W_REFRESHED + 1]),
        per(w[W_IDLE]),
        mb(w[W_IDLE + 1]),
    );
}

/// Before a draw whose shader reads title memory by address: what its
/// root arguments name gets its copies (`addresses`: its root views;
/// `constants`: its root constants, see the module), every numbered copy
/// has its view in `heap`'s run and is brought up to date when `list` is
/// submitted (and, with `writes`, copied back after). None if the host
/// cannot hold it; the draw is then dropped.
pub(crate) fn ready(
    list: &HostList,
    heap: &HostHeap,
    addresses: &[u64],
    constants: &[u32],
    writes: bool,
) -> Option<Ready> {
    let mut guard = memory();
    if guard.is_none() {
        *guard = Memory::new();
    }
    let m = guard.as_mut()?;
    let frame = crate::frame::current();
    m.now = frame;
    if m.frame != frame {
        m.frame = frame;
        m.refused.clear();
        m.heaps.retain(|_, run| run.life.strong_count() != 0);
        // Pre-map proactively admitted slabs before draining/checking faults so
        // frame-1 dispatches hit populated page-table entries immediately.
        m.premap_pending_slabs();
        m.take_faults();
        maybe_log_stage0(frame, false);
    } else if PREREG_FRESH.load(std::sync::atomic::Ordering::Acquire) {
        m.premap_pending_slabs();
    }
    for &address in addresses {
        m.name(address);
    }
    // A title address in two constants (low dword, then bits 32 to 39), or
    // in one in 256-byte units. A constant that only looks like one names
    // memory nothing reads; one that is not the title's memory is refused.
    for (i, &c) in constants.iter().enumerate() {
        if let Some(&high) = constants.get(i + 1)
            && (1..=0xFF).contains(&high)
            && c >= 0x1_0000
        {
            m.name(u64::from(c) | u64::from(high) << 32);
        }
        if c >= 0x0100_0000 {
            m.name(u64::from(c) << 8);
        }
    }
    let key = Arc::as_ptr(&heap.directory_life) as usize;
    let new_heap = !m.heaps.contains_key(&key);
    if new_heap {
        let (base, staged) = if m.directory.is_none() {
            let directory = StagedDirectory::new(host()?, heap)?;
            directory.reseed(&m.occupied, &m.copy_numbers, &m.staged_offsets);
            (
                directory.base,
                Some(StagedRun {
                    directory,
                    retired: Vec::new(),
                    dirty: BTreeSet::new(),
                    reaped_at: None,
                }),
            )
        } else {
            // Held for the heap's life: not given back with a list's slots.
            let base = heap.dynamic(COPIES + 1)?;
            heap.null_raw_uav_at(base);
            (base, None)
        };
        m.heaps.insert(
            key,
            HeapRun {
                life: Arc::downgrade(&heap.directory_life),
                base,
                shown: Vec::new(),
                handed: 0,
                staged,
            },
        );
    }
    if m.directory.is_some() {
        // ReBAR path: update raw UAV slots on every live view heap BEFORE publishing
        // staged directory copy numbers via 2-pass single-`SeqCst` `publish_pages()`.
        if needs_heap_sync(new_heap, !m.pending_pages.is_empty(), m.synced_handed, m.handed) {
            let (handed, copies, heaps) = (m.handed, &m.copies, &mut m.heaps);
            let mut synced_current = false;
            let mut synced_heaps = 0u64;
            crate::descriptor::host::for_each_view_heap(|target| {
                let tkey = Arc::as_ptr(&target.directory_life) as usize;
                if let Some(run) = heaps.get_mut(&tkey)
                    && run.handed != handed
                {
                    sync_heap_run(run, target, copies, handed);
                    synced_heaps += 1;
                    if tkey == key {
                        synced_current = true;
                    }
                }
            });
            if !synced_current
                && let Some(run) = heaps.get_mut(&key)
                && run.handed != handed
            {
                sync_heap_run(run, heap, copies, handed);
                synced_heaps += 1;
            }
            if synced_heaps > 0 {
                DIR_SYNCED_HEAPS.fetch_add(synced_heaps, std::sync::atomic::Ordering::Relaxed);
            }
            m.synced_handed = handed;
            m.publish_pages();
        }
    } else {
        // Staged non-ReBAR directory path (`StagedDirectory`): keep per-heap versioned uploads.
        let (handed, copies) = (m.handed, &m.copies);
        let run = m.heaps.get_mut(&key)?;
        if let Some(stage) = &mut run.staged {
            stage.reap_idle_views(heap, frame);
        }
        if run.handed != handed {
            if let Some(stage) = run.staged.as_mut()
                && Arc::strong_count(&stage.directory) != 1
                && run.shown.iter().copied().enumerate().any(|(n, old)| {
                    old != 0 && copies.get(n).and_then(Option::as_ref).is_none_or(|copy| copy.id != old)
                })
            {
                stage.replace(heap, &m.occupied, &m.copy_numbers, &m.staged_offsets)?;
                run.base = stage.directory.base;
                run.shown.clear();
            }
            sync_heap_run(run, heap, copies, handed);
            if let Some(stage) = run.staged.as_mut() {
                stage.directory.hold_copies(
                    copies.iter().enumerate().filter_map(|(n, copy)| copy.as_ref().map(|copy| (n as u32, copy.shadow.clone()))),
                );
                stage.directory.changed(&mut stage.dirty, &m.copy_numbers, &m.staged_offsets);
            }
        } else if let Some(stage) = run.staged.as_mut()
            && !stage.dirty.is_empty()
        {
            stage.directory.changed(&mut stage.dirty, &m.copy_numbers, &m.staged_offsets);
        }
        m.synced_handed = handed;
    }
    let run = m.heaps.get(&key)?;
    let base = run.base;
    let directory = if let Some(stage) = &run.staged {
        list.use_staged_directory(&stage.directory);
        stage.directory.gpu
    } else {
        m.directory.as_ref()?.2
    };
    const READ: usize = usize::MAX - 0x6d;
    let first_read = list.first_use(READ);
    // Each copy once per list, whichever list numbered it. The title records
    // its lists on several threads, so a copy can be numbered by another list
    // (or by the frame's fault notes) after this list's first dispatch: this
    // list's shaders reach it through the directory all the same, and a copy
    // it has not brought up to date, or not declared written, would be read
    // as it stands and its stores never looked for. Keyed by hand-out (a
    // number given back and handed out again is another copy), and looked
    // over only when numbers were handed out since the list last looked.
    // Keys: bits 63 and 62 set, then the kind in bits 61..59, apart from
    // textures' and the others'.
    //
    // Not every numbered copy: not one nothing named in the last
    // [`IDLE_FRAMES`] frames (by a root view, a constant or a fault). Before,
    // every list with such a shader brought all of them up to date: the 1,023
    // copies of one run, over 4 GB a list, most of the 31 GB a frame asked of
    // the refreshes.
    // shortcut: a shader that reaches a page of an idle copy through a
    // pointer it read (no root view, no constant, no fault: the page has its
    // copy) reads it as it stands; the copy is brought up to date again once
    // something names it.
    let key = |kind: usize, value: u64| 3 << 62 | kind << 59 | (value as usize & ((1 << 59) - 1));
    let looks = [(0, 2, true), (1, 3, writes)];
    let now = m.now;
    for (epoch, each, wanted) in looks {
        if !wanted || !list.first_use(key(epoch, m.handed)) {
            continue;
        }
        let count = |w: usize, bytes: u64| {
            WHOLE[w].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            WHOLE[w + 1].fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        };
        if each == 2 {
            WHOLE[W_LISTS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        for c in m.copies.iter().flatten() {
            if !list.first_use(key(each, c.id)) {
                continue;
            }
            let (start, len) = c.span();
            if c.used.get() + IDLE_FRAMES <= now {
                if each == 2 {
                    count(W_IDLE, len);
                }
                continue;
            }
            if each == 2 {
                count(W_REFRESHED, len);
                c.shadow.refresh(list, start, len, Ask::sizeless(Who::RtWhole));
            } else if c.shadow.uploaded() {
                // A buffer object the title made for the CPU to write and the
                // GPU to read: that a program storing by address could reach
                // its copy through the directory is not a write of it
                // (counted).
                crate::bufobj::directory_declared();
            } else {
                c.shadow.gpu_writes(list, start, len);
            }
        }
    }
    if first_read {
        if let Some((buffer, _, _)) = &m.directory {
            list.keep(buffer);
        }
        list.keep(&m.faults.0);
    }
    Some(Ready { directory, faults: m.faults.2, base })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A numbered copy another holder still has (the table that hands it
    /// out, a list that reads it) keeps its number however long ago it was
    /// named: its pages stay as shaders reach them.
    #[test]
    fn idle_copy_candidates_are_lru_ordered_with_stable_index_ties() {
        let used = [100, 104, 100, 105, 99];
        let mut candidates = BinaryHeap::with_capacity(used.len());

        collect_idle_candidates(used.iter().copied().enumerate(), 112, &mut candidates);
        let reclaimed: Vec<usize> =
            std::iter::from_fn(|| candidates.pop().map(|std::cmp::Reverse((_, n))| n)).collect();
        assert_eq!(reclaimed, [4, 0, 2, 1]);
    }

    #[test]
    fn idle_copy_candidates_skip_copies_named_again_after_snapshot() {
        let mut used = [Some(100), Some(99), None];
        let mut candidates = BinaryHeap::with_capacity(used.len());

        collect_idle_candidates(
            used.iter()
                .enumerate()
                .filter_map(|(n, used)| used.map(|used| (n, used))),
            108,
            &mut candidates,
        );
        used[0] = Some(108);

        assert_eq!(
            take_idle_candidate(&mut candidates, 108, |n| used[n]),
            Some(1)
        );
        assert_eq!(take_idle_candidate(&mut candidates, 108, |n| used[n]), None);
    }

    #[test]
    fn idle_copy_candidate_batch_avoids_repeated_full_table_scans() {
        let used: Vec<u64> = (0..u64::from(COPIES)).collect();
        let mut candidates = BinaryHeap::with_capacity(COPIES as usize);
        let mut scanned = 0;
        let now = IDLE_FRAMES + u64::from(COPIES);

        collect_idle_candidates(
            used.iter().copied().enumerate().map(|(n, last)| {
                scanned += 1;
                (n, last)
            }),
            now,
            &mut candidates,
        );

        let mut checked = 0;
        let mut reclaimed = 0;
        while take_idle_candidate(&mut candidates, now, |n| {
            checked += 1;
            Some(used[n])
        })
        .is_some()
        {
            reclaimed += 1;
        }

        assert_eq!(scanned, COPIES as usize);
        assert_eq!(checked, COPIES as usize);
        assert_eq!(reclaimed, COPIES as usize);
    }

    #[test]
    fn idle_copy_candidate_scratch_handles_a_full_table_without_growth() {
        let used: Vec<u64> = (0..u64::from(COPIES)).collect();
        let mut candidates = BinaryHeap::with_capacity(COPIES as usize);
        let capacity = candidates.capacity();

        for frame in 0..8 {
            collect_idle_candidates(
                used.iter().copied().enumerate(),
                IDLE_FRAMES + u64::from(COPIES) + frame,
                &mut candidates,
            );
            assert_eq!(candidates.len(), COPIES as usize);
            assert_eq!(candidates.capacity(), capacity);
        }
    }

    #[test]
    fn fault_page_scratch_handles_maximum_faults_without_reallocation() {
        let mut pages = Vec::with_capacity(MEMORY_FAULTS as usize - 1);
        let capacity = pages.capacity();

        for frame in 0..8 {
            pages.clear();
            for page in 1..MEMORY_FAULTS {
                record_fault_page(&mut pages, page);
            }
            record_fault_page(&mut pages, 0);

            assert_eq!(pages.len(), MEMORY_FAULTS as usize - 1);
            assert_eq!(pages.first(), Some(&1));
            assert_eq!(pages.last(), Some(&(MEMORY_FAULTS - 1)));
            assert_eq!(
                pages.capacity(),
                capacity,
                "frame {frame} must not grow the scratch buffer"
            );
        }
    }

    #[test]
    fn directory_offsets_fit_or_stay_unmapped() {
        assert_eq!(directory_offset(0), Some(0));
        assert_eq!(directory_offset(u64::from(u32::MAX)), Some(u32::MAX));
        assert_eq!(directory_offset(1 << 32), None);
        assert_eq!(directory_offset(u64::MAX), None);
        let fills = whole_copy_fills(0, (1 << 32) + PAGE, |_| false);
        assert!(fills.contains(&(0, 0)));
        assert!(fills.contains(&((1 << 16) - 1, 0xffff_0000)));
        assert!(!fills.iter().any(|&(page, _)| page == 1 << 16));
        assert_eq!(direct_fill_offset(0), Ok(0));
        assert_eq!(direct_fill_offset(1 << 32), Err("past the directory's 32-bit offsets"));
    }

    #[test]
    fn fault_summary_separates_mapped_and_dedups_unmappable_pages() {
        let mut logged = std::collections::HashSet::new();
        let mut s1 = FaultBatchSummary::default();
        let bad = 0x9dbd1u64;
        summarize_fault_map(&mut s1, bad, Err("no copy holds the page"), &mut logged);
        assert_eq!(s1.mapped, 0);
        assert_eq!(s1.failed, 1);
        assert_eq!(s1.first_mapped, None);
        assert_eq!(s1.first_new_failed, Some((0x9dbd10000, "no copy holds the page")));

        let mut s2 = FaultBatchSummary::default();
        summarize_fault_map(&mut s2, bad, Err("no copy holds the page"), &mut logged);
        assert_eq!(s2.mapped, 0);
        assert_eq!(s2.failed, 1);
        assert_eq!(s2.first_new_failed, None);

        let mut s3 = FaultBatchSummary::default();
        summarize_fault_map(&mut s3, bad, Err("no copy holds the page"), &mut logged);
        summarize_fault_map(&mut s3, 0x9dbe0, Err("not the title's memory"), &mut logged);
        summarize_fault_map(&mut s3, 0x1234, Ok(()), &mut logged);
        assert_eq!(s3.mapped, 1);
        assert_eq!(s3.failed, 2);
        assert_eq!(s3.first_mapped, Some(0x1234_0000));
        assert_eq!(s3.first_new_failed, Some((0x9dbe00000, "not the title's memory")));
    }

    #[test]
    fn take_back_bumps_handed_monotonically_and_triggers_heap_sync() {
        let mut handed = 10u64;
        let synced_handed = handed;
        let mut free = Vec::new();
        assert!(!needs_heap_sync(false, false, synced_handed, handed));

        finalize_take_back(&mut handed, &mut free, 7);
        assert_eq!(handed, 11);
        assert_eq!(free, [7]);
        assert!(needs_heap_sync(false, false, synced_handed, handed));

        finalize_take_back(&mut handed, &mut free, 3);
        assert_eq!(handed, 12);
        assert_eq!(free, [7, 3]);
        assert!(needs_heap_sync(false, false, 11, handed));
        assert!(!needs_heap_sync(false, false, 12, handed));
        assert!(needs_heap_sync(true, false, 12, handed));
        assert!(needs_heap_sync(false, true, 12, handed));
    }

    #[test]
    fn publish_pages_writes_all_offsets_before_single_fence_then_numbers() {
        #[derive(Debug, PartialEq, Eq)]
        enum Op {
            Offset(usize, u32),
            Fence,
            Number(usize, CopyNumber),
        }

        let mut copy_numbers = vec![0u16; 16];
        copy_numbers[5] = 2;
        copy_numbers[6] = 2;
        copy_numbers[7] = 0; // emptied before publish -> skipped
        copy_numbers[9] = 4; // filled, emptied, refilled before publish -> latest offset wins before fence

        let mut pending = vec![(5, 0x10000), (6, 0x20000), (7, 0x30000), (9, 0x40000), (9, 0x50000)];
        let ops = std::cell::RefCell::new(Vec::new());
        let published = publish_directory_entries(
            &copy_numbers,
            &mut pending,
            |at, off| ops.borrow_mut().push(Op::Offset(at, off)),
            || ops.borrow_mut().push(Op::Fence),
            |at, n| ops.borrow_mut().push(Op::Number(at, n)),
        );
        assert_eq!(published, 4);
        assert!(pending.is_empty());
        assert_eq!(
            *ops.borrow(),
            [
                Op::Offset(10, 0x10000),
                Op::Offset(12, 0x20000),
                Op::Offset(18, 0x40000),
                Op::Offset(18, 0x50000),
                Op::Fence,
                Op::Number(10, 2),
                Op::Number(12, 2),
                Op::Number(18, 4),
                Op::Number(18, 4),
            ]
        );

        // Empty batch emits neither writes nor a fence.
        ops.borrow_mut().clear();
        assert_eq!(
            publish_directory_entries(
                &copy_numbers,
                &mut pending,
                |at, off| ops.borrow_mut().push(Op::Offset(at, off)),
                || ops.borrow_mut().push(Op::Fence),
                |at, n| ops.borrow_mut().push(Op::Number(at, n)),
            ),
            0
        );
        assert!(ops.borrow().is_empty());

        // Emptied-only batch drains pending without emitting a fence.
        pending.push((7, 0x30000));
        assert_eq!(
            publish_directory_entries(
                &copy_numbers,
                &mut pending,
                |at, off| ops.borrow_mut().push(Op::Offset(at, off)),
                || ops.borrow_mut().push(Op::Fence),
                |at, n| ops.borrow_mut().push(Op::Number(at, n)),
            ),
            0
        );
        assert!(pending.is_empty());
        assert!(ops.borrow().is_empty());
    }

    #[test]
    fn prereg_slab_queue_dedups_retries_respects_budget_and_prevents_faults() {
        let mut q = Vec::new();
        let a = 0x10_0000u64;
        let b = 0x20_0000u64;
        let c = 0x30_0000u64;
        prereg_insert(&mut q, a, PAGE);
        prereg_insert(&mut q, a, 2 * PAGE); // dedup + widen
        assert_eq!(q.len(), 1);
        assert_eq!(q[0].len, 2 * PAGE);
        prereg_insert(&mut q, b, 4 * PAGE);
        prereg_insert(&mut q, c, PAGE);

        let mapped = std::cell::RefCell::new(std::collections::HashSet::new());
        let (retry, hits, bytes) = drain_prereg_slabs(
            q,
            0,
            |addr| mapped.borrow().contains(&addr),
            |addr| {
                if addr == a {
                    mapped.borrow_mut().insert(addr);
                    (Ok(()), true)
                } else if addr == b {
                    (Err("no copy holds the page"), false)
                } else {
                    (Err("not the title's memory"), false)
                }
            },
        );
        assert_eq!(hits, 1);
        assert_eq!(bytes, 2 * PAGE);
        assert!(mapped.borrow().contains(&a));
        assert_eq!(retry.len(), 1);
        assert_eq!(retry[0].start, b);
        assert_eq!(retry[0].retries_left, PREREG_MAX_RETRIES - 1);

        // Once b's Shadow exists, retry succeeds and prevents frame-1 fault.
        let (retry2, hits2, bytes2) = drain_prereg_slabs(
            retry,
            1,
            |addr| mapped.borrow().contains(&addr),
            |addr| {
                mapped.borrow_mut().insert(addr);
                (Ok(()), true)
            },
        );
        assert!(retry2.is_empty());
        assert_eq!(hits2, 1);
        assert_eq!(bytes2, 4 * PAGE);
        assert!(mapped.borrow().contains(&b));

        // Budget ceiling preserves >=255 slots for dynamic discoveries.
        let (retry3, hits3, _) = drain_prereg_slabs(
            vec![PreregSlab {
                start: 0x40_0000,
                len: PAGE,
                retries_left: PREREG_MAX_RETRIES,
            }],
            PREREG_MAX_COPIES,
            |_| false,
            |_| (Ok(()), true),
        );
        assert!(retry3.is_empty());
        assert_eq!(hits3, 0);

        // Public register/unregister roundtrip (within 128 GiB MEMORY_PAGES * PAGE window).
        let d = 0x10_0000_0000u64;
        register_slab(d, 0x4000); // below PAGE -> ignored
        assert!(!PREREG_SLABS.lock().unwrap().iter().any(|s| s.start == d));
        register_slab(d, PAGE);
        assert!(PREREG_SLABS.lock().unwrap().iter().any(|s| s.start == d));
        unregister_slab(d);
        assert!(!PREREG_SLABS.lock().unwrap().iter().any(|s| s.start == d));
    }

    #[test]
    fn memory_fault_and_prereg_stage0_counters_record_values() {
        let (mf0, ph0, pb0) = stage0_counters();
        let amf0 = crate::askwhy::fn2_mem4_totals().1;
        MEMORY_FAULTS_SEEN.fetch_add(3, std::sync::atomic::Ordering::Relaxed);
        crate::askwhy::note_memory_fault(0x1234_0000);
        MEMORY_PREREG_HITS.fetch_add(2, std::sync::atomic::Ordering::Relaxed);
        MEMORY_PREREG_BYTES.fetch_add(2 * PAGE, std::sync::atomic::Ordering::Relaxed);
        let (mf1, ph1, pb1) = stage0_counters();
        let amf1 = crate::askwhy::fn2_mem4_totals().1;
        assert!(mf1 >= mf0 + 3);
        assert!(ph1 >= ph0 + 2);
        assert!(pb1 >= pb0 + 2 * PAGE);
        assert!(amf1 >= amf0 + 1);
    }

    #[test]
    fn pre_register_slab_eliminates_reactive_faults_on_registered_range() {
        let slab = 0x12_0000_0000u64;
        // Out-of-bounds, zero, and sub-page inputs are rejected cleanly.
        pre_register_slab(0, PAGE);
        pre_register_slab(slab, PAGE - 1);
        pre_register_slab(u64::from(MEMORY_PAGES) * PAGE, PAGE);
        assert!(!PREREG_SLABS.lock().unwrap().iter().any(|s| s.start == slab));

        pre_register_slab(slab, 4 * PAGE);
        let queued: Vec<PreregSlab> = {
            let mut q = PREREG_SLABS.lock().unwrap();
            let mine: Vec<PreregSlab> = q.iter().copied().filter(|s| s.start == slab).collect();
            q.retain(|s| s.start != slab);
            for s in &mine {
                prereg_bucket_sub(s.start);
            }
            mine
        };
        assert_eq!(queued.len(), 1);
        assert_eq!(queued[0].len, 4 * PAGE);

        let directory = std::cell::RefCell::new(std::collections::HashSet::new());
        let (retry, hits, bytes) = drain_prereg_slabs(
            queued,
            0,
            |addr| directory.borrow().contains(&addr),
            |addr| {
                directory.borrow_mut().insert(addr);
                (Ok(()), true)
            },
        );
        assert!(retry.is_empty());
        assert_eq!(hits, 1);
        assert_eq!(bytes, 4 * PAGE);
        // First dispatch touching `slab` sees a mapped entry -> 0 reactive faults.
        let reactive_faults = u64::from(!directory.borrow().contains(&slab));
        assert_eq!(reactive_faults, 0);
        unregister_slab(slab);
    }

    #[test]
    fn hints_handle_boundary_crossing_spans_collisions_and_refcounts() {
        let hints = Hints::new();
        let boundary = (1u64 << 20) - 1;
        let page_before = boundary / PAGE; // 15 (region 0)
        let page_after = (1u64 << 20) / PAGE; // 16 (region 1)
        let colliding_page = page_before + ((HINT_BUCKETS as u64) << 4);
        assert!(hints.span_empty(boundary, 2));
        assert!(hints.bucket_empty(boundary));

        hints.insert_page(page_before);
        hints.insert_page(colliding_page);
        assert!(!hints.bucket_empty(boundary));
        assert!(!hints.span_empty(boundary, 2));
        assert!(hints.bucket_empty(1u64 << 20));
        // Empty spans and huge spans (> HINT_MAX_SPAN_BUCKETS MiB) remain conservative.
        assert!(hints.span_empty(boundary, 0));
        assert!(!hints.span_empty(0, (HINT_MAX_SPAN_BUCKETS + 1) << 20));

        // Removing one colliding entry must keep the bucket occupied for the other.
        hints.remove_page(page_before);
        assert!(!hints.bucket_empty(boundary));
        hints.remove_page(colliding_page);
        assert!(hints.bucket_empty(boundary));
        assert!(hints.span_empty(boundary, 2));

        // Page inserted strictly after the 1 MiB boundary lights up the crossing span.
        hints.insert_page(page_after);
        assert!(hints.bucket_empty(boundary));
        assert!(!hints.span_empty(boundary, 2));
        hints.remove_page(page_after);
        assert!(hints.span_empty(boundary, 2));
    }

    #[test]
    fn hints_recent_tls_hits_respect_frame_generation_and_instance_id() {
        let a = Hints::new();
        let b = Hints::new();
        let page = 0x2468u64;
        let gen0 = a.generation(page).load(std::sync::atomic::Ordering::Acquire);
        a.insert_page(page);
        a.record_recent(page, gen0, 10);

        // Same instance, generation, and frame hits TLS; frame change or other instance misses.
        assert!(a.recent_hit(page, gen0, 10));
        assert!(!a.recent_hit(page, gen0, 11));
        assert!(!b.recent_hit(page, gen0, 10));

        // Removing the page bumps its retirement generation and invalidates TLS immediately.
        a.remove_page(page);
        let gen1 = a.generation(page).load(std::sync::atomic::Ordering::Acquire);
        assert_ne!(gen0, gen1);
        assert!(!a.recent_hit(page, gen1, 10));

        // Cross-thread removal also revokes this thread's cached entry.
        a.insert_page(page);
        a.record_recent(page, gen1, 12);
        assert!(a.recent_hit(page, gen1, 12));
        std::thread::scope(|s| {
            s.spawn(|| a.remove_page(page));
        });
        let gen2 = a.generation(page).load(std::sync::atomic::Ordering::Acquire);
        assert_ne!(gen1, gen2);
        assert!(!a.recent_hit(page, gen2, 12));
    }

    #[test]
    fn prereg_bucket_skips_empty_1m_regions_and_cleans_up_on_unregister() {
        let slab = 0x18_0000_0000u64;
        let empty = 0x19_0000_0000u64;
        assert!(prereg_bucket_empty(slab));
        assert!(prereg_bucket_empty(empty));

        pre_register_slab(slab, PAGE);
        pre_register_slab(slab, 2 * PAGE); // dedup + widen must not double-count bucket
        assert!(!prereg_bucket_empty(slab));

        let skips_before = MEMORY_PREREG_BUCKET_SKIPS.load(std::sync::atomic::Ordering::Relaxed);
        unregister_slab(empty);
        let skips_after = MEMORY_PREREG_BUCKET_SKIPS.load(std::sync::atomic::Ordering::Relaxed);
        assert!(skips_after >= skips_before + 1);

        unregister_slab(slab);
        assert!(prereg_bucket_empty(slab));
    }

    #[test]
    fn hints_recent_ring_updates_in_place_across_frames_without_self_eviction() {
        let hints = Hints::new();
        // Find 5 distinct pages that hash into the exact same TLS set (top 4 bits of `page_hash`).
        let target_set = (page_hash(0x100) >> 60) as usize;
        let same_set: Vec<u64> = (0x100u64..0x2000)
            .filter(|&p| (page_hash(p) >> 60) as usize == target_set)
            .take(5)
            .collect();
        assert_eq!(same_set.len(), 5);
        for &p in &same_set {
            hints.insert_page(p);
        }
        let gens: Vec<u64> = same_set
            .iter()
            .map(|&p| hints.generation(p).load(std::sync::atomic::Ordering::Acquire))
            .collect();

        // Populate all 4 ring slots with pages 0..4 on frame 100.
        for i in 0..4 {
            hints.record_recent(same_set[i], gens[i], 100);
        }
        for i in 0..4 {
            assert!(hints.recent_hit(same_set[i], gens[i], 100), "slot {i} should hit on frame 100");
        }

        // Refreshing page 0 across 6 consecutive frames must update its own slot in place
        // and NEVER evict pages 1, 2, or 3 from the 4-slot ring.
        for frame in 101..=106 {
            assert!(!hints.recent_hit(same_set[0], gens[0], frame));
            hints.record_recent(same_set[0], gens[0], frame);
            assert!(hints.recent_hit(same_set[0], gens[0], frame));
        }
        for i in 1..4 {
            assert!(
                hints.recent_hit(same_set[i], gens[i], 100),
                "sibling page {i} must remain intact after refreshing page 0 across frames"
            );
        }

        // A 5th distinct page in the same set replaces round-robin slot 0 (page 0),
        // leaving siblings 1..3 intact.
        hints.record_recent(same_set[4], gens[4], 106);
        assert!(hints.recent_hit(same_set[4], gens[4], 106));
        assert!(!hints.recent_hit(same_set[0], gens[0], 106));
        for i in 1..4 {
            assert!(hints.recent_hit(same_set[i], gens[i], 100));
        }

        // `revoke_page` invalidates a cached slot without changing the 1 MiB bucket count.
        assert!(!hints.page_bucket_empty(same_set[4]));
        hints.revoke_page(same_set[4]);
        assert!(!hints.page_bucket_empty(same_set[4]));
        let new_gen = hints.generation(same_set[4]).load(std::sync::atomic::Ordering::Acquire);
        assert_ne!(new_gen, gens[4]);
        assert!(!hints.recent_hit(same_set[4], new_gen, 106));

        for &p in &same_set {
            hints.remove_page(p);
        }
        for &p in &same_set {
            assert!(hints.page_bucket_empty(p));
        }
    }

    #[test]
    fn hints_span_empty_accelerates_whole_copy_fills() {
        let hints = Hints::new();
        let base = 4 * CELL; // 16 MiB aligned
        assert!(hints.span_empty(base, CELL));
        let empty_fills = whole_copy_fills(base, CELL, |_| false);
        assert_eq!(empty_fills.len(), (CELL / PAGE) as usize);

        // Once one page inside the 4 MiB cell is inserted, span_empty turns false and
        // page_bucket_empty pinpoints only its 1 MiB sub-bucket.
        let occupied_page = (base + (2 << 20)) / PAGE;
        hints.insert_page(occupied_page);
        assert!(!hints.span_empty(base, CELL));
        assert!(hints.page_bucket_empty(base / PAGE));
        assert!(!hints.page_bucket_empty(occupied_page));

        let partial = whole_copy_fills(base, CELL, |p| {
            !hints.page_bucket_empty(p) && p == occupied_page
        });
        assert_eq!(partial.len(), (CELL / PAGE) as usize - 1);
        assert!(!partial.iter().any(|&(p, _)| p == occupied_page));

        hints.remove_page(occupied_page);
        assert!(hints.span_empty(base, CELL));
    }
}

fn finalize_take_back(handed: &mut u64, free: &mut Vec<CopyNumber>, n: usize) {
    // Bump `handed` on eviction so every live heap nulls the freed UAV slot on sync.
    *handed += 1;
    free.push(CopyNumber::try_from(n).expect("copy index is bounded by COPIES"));
    GIVEN_BACK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

#[inline]
fn needs_heap_sync(new_heap: bool, has_pending: bool, synced_handed: u64, handed: u64) -> bool {
    new_heap || has_pending || synced_handed != handed
}

fn sync_heap_run(run: &mut HeapRun, heap: &HostHeap, copies: &[Option<Numbered>], handed: u64) {
    // Slots of numbers handed out (or given back) since: the copy that
    // has the number now, or the null view.
    run.shown.resize(copies.len(), 0);
    for (n, c) in copies.iter().enumerate() {
        let id = c.as_ref().map_or(0, |c| c.id);
        if run.shown[n] == id {
            continue;
        }
        match c {
            Some(c) => {
                let (_, len) = c.span();
                let at = c.section.map_or(c.shadow.base(), |s| s.0);
                heap.raw_uav_at(run.base + 1 + n as u32, &c.shadow.buffer, at, len);
            }
            None => heap.null_raw_uav_at(run.base + 1 + n as u32),
        }
        run.shown[n] = id;
    }
    run.handed = handed;
}

/// 2-pass single-fence publisher for staged ReBAR directory entries:
/// Pass 1 writes all live offsets, executes one fence (ordering prior descriptor
/// writes and all offsets on write-combined mappings), then Pass 2 publishes copy numbers.
fn publish_directory_entries(
    copy_numbers: &[CopyNumber],
    pending: &mut Vec<(u32, u32)>,
    mut write_offset: impl FnMut(usize, u32),
    mut fence: impl FnMut(),
    mut write_number: impl FnMut(usize, CopyNumber),
) -> u64 {
    if pending.is_empty() {
        return 0;
    }
    let mut live = 0u64;
    for &(page, offset) in pending.iter() {
        let idx = page as usize;
        if copy_numbers[idx] == 0 {
            continue;
        }
        write_offset(idx * 2, offset);
        live += 1;
    }
    if live > 0 {
        fence();
        for (page, _) in pending.drain(..) {
            let idx = page as usize;
            let n = copy_numbers[idx];
            if n != 0 {
                write_number(idx * 2, n);
            }
        }
    } else {
        pending.clear();
    }
    live
}

/// A directory offset that fits the entry's 32 bits, or `None` past 4 GiB (`#4974`).
fn directory_offset(offset: u64) -> Option<u32> {
    u32::try_from(offset).ok()
}

/// Direct-address directory offset, or the fault when past 32 bits.
fn direct_fill_offset(offset: u64) -> Result<u32, &'static str> {
    directory_offset(offset).ok_or("past the directory's 32-bit offsets")
}

/// `(page, offset)` pairs filling a whole copy `[first, first + len)` whose
/// offsets fit 32 bits and leave the final sentinel entry empty.
fn whole_copy_fills(first: u64, len: u64, has_copy: impl Fn(u64) -> bool) -> Vec<(u64, u32)> {
    let mut fills = Vec::new();
    let mut at = first.next_multiple_of(PAGE);
    while at + PAGE <= first + len && at / PAGE < u64::from(MEMORY_PAGES) - 1 {
        if !has_copy(at / PAGE)
            && let Some(off) = directory_offset(at - first)
        {
            fills.push((at / PAGE, off));
        }
        at += PAGE;
    }
    fills
}
