//! `V5-D2` Lock-Free 64 KiB Page-Epoch Directory fronting `LINE: Mutex<Line>`:
//!
//! `plan_card_order`, `late_blocked`, `wait_for_planned_fills`, `late_met`,
//! `flights_write`, and `flights_write_only` frequently check whether CPU-side
//! title memory ranges overlap any in-flight GPU shader/copy-back/read-back
//! write tracked inside `LINE`. Taking `LINE.lock()` and cloning `line.written`
//! / `line.by_copy` on every submission costs `~86.5 us/submit` (`~3.04 ms/f`
//! on `larp-submit`) even when zero pages overlap.
//!
//! [`LineDir`] maintains a direct-mapped 65,536-slot atomic 64 KiB page-epoch
//! table (`512 KiB`) indexed by mixed page number plus a monotonic
//! `completed_epoch` watermark:
//! - Publishers (`execute_late` / `execute_own`, under `LINE`) allocate a
//!   strictly ascending `write_epoch`, publish every touched 64 KiB page via
//!   `slots[idx].fetch_max(write_epoch, Release)` (or `overflow_epoch` for
//!   spans > 256 MiB), and record `write_epoch` on `WriteFlightMeta`.
//! - Landers (`relay_land_batch`, under `LINE`, strictly after CPU writebacks
//!   and `line.written` / `IN_AIR` removal) advance
//!   `completed_epoch.fetch_max(safe_write_epoch, Release)` where
//!   `safe_write_epoch = oldest_live_write_epoch - 1` (or `next_write_epoch`
//!   when no write flights remain).
//! - Lock-free readers load `completed = completed_epoch.load(Acquire)` FIRST,
//!   then check `overflow_epoch > completed` and each queried page's
//!   `slots[idx].load(Acquire) > completed`. Because `completed` only increases
//!   and stays `< E` for the entire lifetime of any live flight with epoch `E`,
//!   returning `false` proves ZERO overlap with zero false negatives and skips
//!   `LINE.lock()` completely. Any hit (or hash collision, wide query, or
//!   `LARP_LINE_DIR=0`) seamlessly falls back to `LINE.lock()`.

use std::alloc::{Layout, alloc_zeroed, dealloc, handle_alloc_error};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// 64 KiB page granularity (`1 << 16 = 65536` bytes).
pub(crate) const PAGE_SHIFT: u32 = 16;
/// Direct-mapped slot count (`65,536 * 8 B = 512 KiB`).
const SLOT_COUNT: usize = 1 << 16;
const SLOT_MASK: usize = SLOT_COUNT - 1;
/// Ranges larger than `4096 * 64 KiB = 256 MiB` bump `overflow_epoch` in `O(1)`.
const MAX_DIRECT_WRITE_PAGES: usize = 4096;
/// Queries larger than `64 * 64 KiB = 4 MiB` conservatively fall back to `LINE.lock()`.
const MAX_DIRECT_QUERY_PAGES: usize = 64;

#[repr(align(64))]
struct CachePadded<T>(T);

#[inline(always)]
fn slot_index(page: usize) -> usize {
    // Mix upper address bits (48-bit Windows/Xbox VA) into 16 bits to avoid
    // aliasing across 4 GiB-strided heaps.
    let p = page as u64;
    let mixed = p ^ (p >> 16) ^ (p >> 32);
    (mixed as usize) & SLOT_MASK
}

const STAT_FAST_HITS: usize = 0;
const STAT_FALLBACKS: usize = 1;
const STAT_PUBLISHES: usize = 2;
const STAT_LANDINGS: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) struct LineDirStats {
    pub(crate) fast_hits: u64,
    pub(crate) fallbacks: u64,
    pub(crate) publishes: u64,
    pub(crate) landings: u64,
}

/// Lock-free 64 KiB page-epoch filter fronting `LINE.written`.
pub(crate) struct LineDir {
    completed_epoch: CachePadded<AtomicU64>,
    overflow_epoch: CachePadded<AtomicU64>,
    stats: CachePadded<[AtomicU64; 4]>,
    slots: Box<[AtomicU64]>,
}

impl LineDir {
    pub(crate) fn new() -> Self {
        let mut slots = Vec::with_capacity(SLOT_COUNT);
        slots.resize_with(SLOT_COUNT, || AtomicU64::new(0));
        Self {
            completed_epoch: CachePadded(AtomicU64::new(0)),
            overflow_epoch: CachePadded(AtomicU64::new(0)),
            stats: CachePadded([const { AtomicU64::new(0) }; 4]),
            slots: slots.into_boxed_slice(),
        }
    }

    /// Publishes `[from, to)` at strictly ascending `write_epoch` before the
    /// write flight becomes visible to lock-free readers.
    #[inline]
    pub(crate) fn publish_range(&self, write_epoch: u64, from: usize, to: usize) {
        if write_epoch == 0 || from >= to {
            return;
        }
        let first_page = from >> PAGE_SHIFT;
        let last_page = (to - 1) >> PAGE_SHIFT;
        let count = last_page - first_page + 1;
        if count > MAX_DIRECT_WRITE_PAGES {
            self.overflow_epoch.0.fetch_max(write_epoch, Ordering::Release);
        } else {
            for page in first_page..=last_page {
                self.slots[slot_index(page)].fetch_max(write_epoch, Ordering::Release);
            }
        }
    }

    /// Publishes all `(from, to)` write ranges belonging to `write_epoch`.
    #[inline]
    pub(crate) fn publish_ranges(
        &self,
        write_epoch: u64,
        ranges: impl IntoIterator<Item = (usize, usize)>,
    ) {
        if write_epoch == 0 {
            return;
        }
        let mut published = false;
        for (from, to) in ranges {
            if from < to {
                self.publish_range(write_epoch, from, to);
                published = true;
            }
        }
        if published {
            self.stats.0[STAT_PUBLISHES].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Advances the completed write-epoch watermark to `safe_write_epoch`
    /// (`oldest_live_write_epoch - 1`, or `next_write_epoch` when empty)
    /// strictly AFTER CPU writebacks and `LINE.written` / `IN_AIR` removal.
    #[inline]
    pub(crate) fn mark_landed(&self, safe_write_epoch: u64) {
        if safe_write_epoch == 0 {
            return;
        }
        let prev = self.completed_epoch.0.fetch_max(safe_write_epoch, Ordering::Release);
        if safe_write_epoch > prev {
            self.stats.0[STAT_LANDINGS].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Lock-free conservative overlap predicate for `[from, to)`.
    ///
    /// - Returns `false` ONLY when it is mathematically guaranteed that NO
    ///   currently live write flight in `LINE.written` overlaps `[from, to)`.
    /// - Returns `true` on real overlap, direct-mapped hash collision, active
    ///   >256 MiB overflow write, or >4 MiB query span (caller falls back to
    ///   exact `LINE.lock()` check).
    #[inline]
    pub(crate) fn may_overlap(&self, from: usize, to: usize) -> bool {
        if from >= to {
            return false;
        }
        // Load `completed` FIRST (`Acquire`) so any write published before this
        // call with `epoch > completed` is guaranteed visible in `overflow_epoch`
        // or `slots[idx]`.
        let completed = self.completed_epoch.0.load(Ordering::Acquire);
        if self.overflow_epoch.0.load(Ordering::Acquire) > completed {
            self.stats.0[STAT_FALLBACKS].fetch_add(1, Ordering::Relaxed);
            return true;
        }
        let first_page = from >> PAGE_SHIFT;
        let last_page = (to - 1) >> PAGE_SHIFT;
        let count = last_page - first_page + 1;
        if count > MAX_DIRECT_QUERY_PAGES {
            self.stats.0[STAT_FALLBACKS].fetch_add(1, Ordering::Relaxed);
            return true;
        }
        for page in first_page..=last_page {
            if self.slots[slot_index(page)].load(Ordering::Acquire) > completed {
                self.stats.0[STAT_FALLBACKS].fetch_add(1, Ordering::Relaxed);
                return true;
            }
        }
        self.stats.0[STAT_FAST_HITS].fetch_add(1, Ordering::Relaxed);
        false
    }

    #[allow(dead_code)]
    pub(crate) fn stats(&self) -> LineDirStats {
        LineDirStats {
            fast_hits: self.stats.0[STAT_FAST_HITS].load(Ordering::Relaxed),
            fallbacks: self.stats.0[STAT_FALLBACKS].load(Ordering::Relaxed),
            publishes: self.stats.0[STAT_PUBLISHES].load(Ordering::Relaxed),
            landings: self.stats.0[STAT_LANDINGS].load(Ordering::Relaxed),
        }
    }
}

/// Mode cache folding `LARP_LINE_DIR` (default ON) and `LARP_LINE_EBR` (default OFF)
/// into one relaxed byte load on the hot path:
/// - `0`: uninitialized
/// - `1`: disabled (all queries fall back to `LINE.lock()`)
/// - `2`: direct-mapped [`LineDir`] (`LARP_LINE_DIR=1`, default)
/// - `3`: lock-free 2-level 48-bit [`EbrPageDir`] (`LARP_LINE_EBR=1`)
const DIR_MODE_OFF: u8 = 1;
const DIR_MODE_LINE: u8 = 2;
const DIR_MODE_EBR: u8 = 3;

static ENABLED_CACHE: AtomicU8 = AtomicU8::new(0);

fn parse_dir_mode(line_dir_raw: Option<&str>, line_ebr_raw: Option<&str>) -> u8 {
    let ebr_off = matches!(
        line_ebr_raw.map(str::trim),
        Some("0" | "false" | "FALSE" | "off" | "OFF" | "no" | "NO")
    );
    let ebr_on = matches!(
        line_ebr_raw.map(str::trim),
        Some(v)
            if v == "1"
                || v.eq_ignore_ascii_case("true")
                || v.eq_ignore_ascii_case("on")
                || v.eq_ignore_ascii_case("yes")
    );
    if ebr_on {
        return DIR_MODE_EBR;
    }
    let line_off = matches!(
        line_dir_raw.map(str::trim),
        Some("0" | "false" | "FALSE" | "off" | "OFF" | "no" | "NO")
    );
    if line_off {
        DIR_MODE_OFF
    } else if ebr_off {
        DIR_MODE_LINE
    } else {
        DIR_MODE_EBR
    }
}

#[inline(always)]
fn dir_mode() -> u8 {
    let m = ENABLED_CACHE.load(Ordering::Relaxed);
    if m != 0 { m } else { init_enabled() }
}

#[inline(always)]
pub(crate) fn enabled() -> bool {
    dir_mode() >= DIR_MODE_LINE
}

#[inline(always)]
#[allow(dead_code)]
pub(crate) fn ebr_enabled() -> bool {
    dir_mode() == DIR_MODE_EBR
}

#[cold]
#[inline(never)]
fn init_enabled() -> u8 {
    let line_dir_raw = std::env::var("LARP_LINE_DIR").ok();
    let line_ebr_raw = std::env::var("LARP_LINE_EBR").ok();
    let mode = parse_dir_mode(line_dir_raw.as_deref(), line_ebr_raw.as_deref());
    ENABLED_CACHE.store(mode, Ordering::Relaxed);
    tracing::info!(
        mode = match mode {
            DIR_MODE_EBR => "ebr",
            DIR_MODE_LINE => "line_dir",
            _ => "off",
        },
        "line_dir: lock-free 64 KiB page-epoch directory (LARP_LINE_DIR / LARP_LINE_EBR)"
    );
    mode
}

static GLOBAL: OnceLock<LineDir> = OnceLock::new();

struct EbrLineDir {
    dir: EbrPageDir<()>,
    next_entry_id: AtomicU64,
}

impl EbrLineDir {
    fn new() -> Self {
        Self {
            dir: EbrPageDir::new(),
            next_entry_id: AtomicU64::new(1),
        }
    }

    #[inline]
    fn publish_ranges(
        &self,
        write_epoch: u64,
        ranges: impl IntoIterator<Item = (usize, usize)>,
    ) {
        let next_id = &self.next_entry_id;
        self.dir.publish_write_ranges(write_epoch, ranges, (), || {
            next_id.fetch_add(1, Ordering::Relaxed)
        });
    }

    #[inline]
    fn mark_landed(&self, safe_write_epoch: u64) {
        self.dir.mark_landed(safe_write_epoch);
    }

    #[inline]
    fn may_overlap(&self, from: usize, to: usize) -> bool {
        self.dir.may_overlap(from, to)
    }

    #[inline]
    fn may_overlap_pinned(&self, guard: &EbrGuard<'_>, from: usize, to: usize) -> bool {
        self.dir.may_overlap_pinned(guard, from, to)
    }
}

static GLOBAL_EBR: OnceLock<EbrLineDir> = OnceLock::new();

#[inline]
fn global() -> &'static LineDir {
    GLOBAL.get_or_init(LineDir::new)
}

#[inline]
fn global_ebr() -> &'static EbrLineDir {
    GLOBAL_EBR.get_or_init(EbrLineDir::new)
}

/// Optional hoisted read guard amortizing the single EBR `SeqCst` pin fence
/// across batched overlap queries (`late_blocked`, `plan_card_order`).
/// Zero-cost (`None`, no fence, no alloc) when `LARP_LINE_EBR=0`.
pub(crate) struct LinePin(Option<EbrGuard<'static>>);

impl LinePin {
    #[inline(always)]
    pub(crate) fn may_overlap(&self, from: usize, to: usize) -> bool {
        if from >= to {
            return false;
        }
        match (&self.0, dir_mode()) {
            (Some(guard), DIR_MODE_EBR) => match GLOBAL_EBR.get() {
                Some(dir) => dir.may_overlap_pinned(guard, from, to),
                None => false,
            },
            (None, DIR_MODE_EBR) => match GLOBAL_EBR.get() {
                Some(dir) => dir.may_overlap(from, to),
                None => false,
            },
            (_, DIR_MODE_LINE) => match GLOBAL.get() {
                Some(dir) => dir.may_overlap(from, to),
                None => false,
            },
            _ => true,
        }
    }
}

#[inline(always)]
pub(crate) fn pin() -> LinePin {
    if dir_mode() == DIR_MODE_EBR
        && let Some(dir) = GLOBAL_EBR.get()
    {
        return LinePin(Some(dir.dir.pin()));
    }
    LinePin(None)
}

#[inline]
pub(crate) fn publish_ranges(
    write_epoch: u64,
    ranges: impl IntoIterator<Item = (usize, usize)>,
) {
    match dir_mode() {
        DIR_MODE_EBR => global_ebr().publish_ranges(write_epoch, ranges),
        DIR_MODE_LINE => global().publish_ranges(write_epoch, ranges),
        _ => {}
    }
}

#[inline]
pub(crate) fn mark_landed(safe_write_epoch: u64) {
    match dir_mode() {
        DIR_MODE_EBR => {
            if let Some(dir) = GLOBAL_EBR.get() {
                dir.mark_landed(safe_write_epoch);
            }
        }
        DIR_MODE_LINE => {
            if let Some(dir) = GLOBAL.get() {
                dir.mark_landed(safe_write_epoch);
            }
        }
        _ => {}
    }
}

#[inline]
pub(crate) fn may_overlap(from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    match dir_mode() {
        DIR_MODE_EBR => match GLOBAL_EBR.get() {
            Some(dir) => dir.may_overlap(from, to),
            None => false,
        },
        DIR_MODE_LINE => match GLOBAL.get() {
            Some(dir) => dir.may_overlap(from, to),
            None => false,
        },
        _ => true,
    }
}

/// Opportunistically reclaims retired `EbrPageDir` buckets when `LARP_LINE_EBR=1`.
/// Single relaxed byte load returning `0` when `LARP_LINE_EBR=0`.
#[inline(always)]
pub(crate) fn try_reclaim() -> usize {
    if ENABLED_CACHE.load(Ordering::Relaxed) != DIR_MODE_EBR {
        return 0;
    }
    match GLOBAL_EBR.get() {
        Some(dir) => dir.dir.try_reclaim(),
        None => 0,
    }
}

#[allow(dead_code)]
pub(crate) fn stats() -> LineDirStats {
    match GLOBAL.get() {
        Some(dir) => dir.stats(),
        None => LineDirStats { fast_hits: 0, fallbacks: 0, publishes: 0, landings: 0 },
    }
}

#[allow(dead_code)]
pub(crate) fn ebr_stats() -> Option<EbrPageDirStats> {
    GLOBAL_EBR.get().map(|d| d.dir.stats())
}

// ---------------------------------------------------------------------------
// `V6-E1` Lock-Free EBR 2-Level 48-Bit Page Directory
// Unifies `LineDir` + `ShadowDir` + `shadow/radix.rs` (eliminating `LINE` locks)
// ---------------------------------------------------------------------------

const L1_BITS: u32 = 16;
const L1_COUNT: usize = 1 << L1_BITS; // 65,536 * 8 B = 512 KiB root table
const L2_BITS: u32 = 16;
const L2_COUNT: usize = 1 << L2_BITS; // 65,536 * 8 B per touched 4 GiB slab (demand-zeroed)
const L2_MASK: usize = L2_COUNT - 1;
const TOTAL_DIRECT_PAGES: u64 = 1u64 << (L1_BITS + L2_BITS); // full 48-bit VA space
const MAX_VISIT_PAGES: usize = 4096; // 256 MiB direct scan cap
const EBR_INLINE_SLOTS: usize = 256;
const EBR_RECLAIM_THRESHOLD: usize = 64;

const _: () = {
    assert!(std::mem::size_of::<AtomicPtr<u8>>() == std::mem::size_of::<usize>());
    assert!(std::mem::align_of::<CachePadded<AtomicU64>>() >= 64);
    assert!(std::mem::size_of::<CachePadded<AtomicU64>>() % 64 == 0);
};

struct EbrSlot {
    active_epoch: AtomicU64,
    in_use: AtomicBool,
}

impl EbrSlot {
    fn new() -> Self {
        Self {
            active_epoch: AtomicU64::new(0),
            in_use: AtomicBool::new(false),
        }
    }
}

struct ThreadSlotEntry {
    domain_id: u64,
    slot: Weak<CachePadded<EbrSlot>>,
    pin_depth: u32,
}

impl Drop for ThreadSlotEntry {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.upgrade() {
            slot.0.active_epoch.store(0, Ordering::Release);
            slot.0.in_use.store(false, Ordering::Release);
        }
    }
}

thread_local! {
    static EBR_TLS: RefCell<Vec<ThreadSlotEntry>> = const { RefCell::new(Vec::new()) };
}

static NEXT_DOMAIN_ID: AtomicU64 = AtomicU64::new(1);

struct RetiredNode {
    epoch: u64,
    ptr: *mut u8,
    drop_fn: unsafe fn(*mut u8),
}

// SAFETY: Retired allocations are unlinked from readers before entering the queue
// and only dropped once all readers from `epoch` and earlier have unpinned.
unsafe impl Send for RetiredNode {}

/// Lock-free 3-epoch reclamation domain with re-entrant TLS pinning and
/// automatic thread-exit slot cleanup.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct EbrDomain {
    id: u64,
    global_epoch: CachePadded<AtomicU64>,
    inline_slots: Box<[Arc<CachePadded<EbrSlot>>]>,
    overflow_slots: Mutex<Vec<Arc<CachePadded<EbrSlot>>>>,
    overflow_count: AtomicUsize,
    retired: Mutex<VecDeque<RetiredNode>>,
    retired_count: AtomicUsize,
    reclaimed_count: AtomicU64,
}

/// Active re-entrant EBR read guard (`!Send + !Sync`). Holding one guard across
/// a batch of lookups (e.g. `draw::bind_inner` / `encode_chunk`) amortizes the
/// single `SeqCst` pin fence over the entire batch.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct EbrGuard<'a> {
    domain: &'a EbrDomain,
    slot_ptr: *const CachePadded<EbrSlot>,
    cached_in_tls: bool,
}

impl Drop for EbrGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        if !self.cached_in_tls {
            // SAFETY: `self.domain` outlives `'a`, keeping the `Arc<CachePadded<EbrSlot>>` alive.
            unsafe {
                (*self.slot_ptr).0.active_epoch.store(0, Ordering::Release);
                (*self.slot_ptr).0.in_use.store(false, Ordering::Release);
            }
            return;
        }
        let domain_id = self.domain.id;
        let slot_ptr = self.slot_ptr;
        let unpin_now = EBR_TLS
            .try_with(|cell| {
                let mut entries = cell.borrow_mut();
                if let Some(entry) = entries.iter_mut().find(|e| e.domain_id == domain_id) {
                    if entry.pin_depth > 1 {
                        entry.pin_depth -= 1;
                        return false;
                    }
                    entry.pin_depth = 0;
                }
                true
            })
            .unwrap_or(true);
        if unpin_now {
            // SAFETY: `self.domain` outlives `'a`, keeping the `Arc<CachePadded<EbrSlot>>` alive.
            unsafe {
                (*slot_ptr).0.active_epoch.store(0, Ordering::Release);
            }
        }
    }
}

#[cfg_attr(not(test), allow(dead_code))]
impl EbrDomain {
    pub(crate) fn new() -> Self {
        let mut slots = Vec::with_capacity(EBR_INLINE_SLOTS);
        slots.resize_with(EBR_INLINE_SLOTS, || Arc::new(CachePadded(EbrSlot::new())));
        Self {
            id: NEXT_DOMAIN_ID.fetch_add(1, Ordering::Relaxed),
            global_epoch: CachePadded(AtomicU64::new(1)),
            inline_slots: slots.into_boxed_slice(),
            overflow_slots: Mutex::new(Vec::new()),
            overflow_count: AtomicUsize::new(0),
            retired: Mutex::new(VecDeque::new()),
            retired_count: AtomicUsize::new(0),
            reclaimed_count: AtomicU64::new(0),
        }
    }

    fn acquire_slot(&self) -> Arc<CachePadded<EbrSlot>> {
        for slot in self.inline_slots.iter() {
            if !slot.0.in_use.load(Ordering::Relaxed)
                && slot
                    .0
                    .in_use
                    .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
            {
                return Arc::clone(slot);
            }
        }
        let mut overflow = self.overflow_slots.lock().unwrap_or_else(|e| e.into_inner());
        for slot in overflow.iter() {
            if !slot.0.in_use.load(Ordering::Relaxed)
                && slot
                    .0
                    .in_use
                    .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
            {
                return Arc::clone(slot);
            }
        }
        let slot = Arc::new(CachePadded(EbrSlot::new()));
        slot.0.in_use.store(true, Ordering::Release);
        overflow.push(Arc::clone(&slot));
        self.overflow_count.store(overflow.len(), Ordering::Release);
        slot
    }

    #[inline(always)]
    fn enter_epoch(&self, slot: &CachePadded<EbrSlot>) {
        loop {
            let e = self.global_epoch.0.load(Ordering::Acquire);
            slot.0.active_epoch.store(e, Ordering::Relaxed);
            // Full StoreLoad barrier prevents reader dereferences from reordering
            // before publishing `active_epoch`, and pairs with reclaimer's fence.
            fence(Ordering::SeqCst);
            if self.global_epoch.0.load(Ordering::Acquire) == e {
                break;
            }
        }
    }

    /// Pins the calling thread into the current EBR epoch (re-entrant).
    #[inline]
    pub(crate) fn pin(&self) -> EbrGuard<'_> {
        let domain_id = self.id;
        let acquired = EBR_TLS.try_with(|cell| {
            let mut entries = cell.borrow_mut();
            if let Some(entry) = entries.iter_mut().find(|e| e.domain_id == domain_id) {
                let slot_arc = entry.slot.upgrade().expect("EbrDomain slot alive during pin");
                let slot_ptr = Arc::as_ptr(&slot_arc);
                if entry.pin_depth == 0 {
                    self.enter_epoch(&slot_arc);
                }
                entry.pin_depth += 1;
                return slot_ptr;
            }
            // Prune entries belonging to dropped domains before allocating a new slot.
            entries.retain(|e| e.slot.strong_count() > 0);
            let slot_arc = self.acquire_slot();
            let slot_ptr = Arc::as_ptr(&slot_arc);
            self.enter_epoch(&slot_arc);
            entries.push(ThreadSlotEntry {
                domain_id,
                slot: Arc::downgrade(&slot_arc),
                pin_depth: 1,
            });
            slot_ptr
        });
        match acquired {
            Ok(slot_ptr) => EbrGuard { domain: self, slot_ptr, cached_in_tls: true },
            Err(_) => {
                // Thread teardown fallback: uncached single-use slot.
                let slot_arc = self.acquire_slot();
                let slot_ptr = Arc::as_ptr(&slot_arc);
                self.enter_epoch(&slot_arc);
                EbrGuard { domain: self, slot_ptr, cached_in_tls: false }
            }
        }
    }

    #[inline(always)]
    pub(crate) fn current_epoch(&self) -> u64 {
        self.global_epoch.0.load(Ordering::Acquire)
    }

    #[inline(always)]
    pub(crate) fn pending_retired(&self) -> usize {
        self.retired_count.load(Ordering::Acquire)
    }

    #[inline(always)]
    pub(crate) fn reclaimed_total(&self) -> u64 {
        self.reclaimed_count.load(Ordering::Relaxed)
    }

    /// Defers destruction of a `Box::into_raw` pointer until two epoch advances
    /// confirm no reader thread can still observe it.
    ///
    /// # Safety
    /// `ptr` must have come from `Box::into_raw(Box<U>)` and must already be
    /// unreachable to any future reader (unlinked with `Release` before calling).
    pub(crate) unsafe fn retire_box<U: Send + 'static>(&self, ptr: *mut U) {
        unsafe fn drop_box<U>(p: *mut u8) {
            // SAFETY: `p` originated from `Box::into_raw(Box<U>)`.
            unsafe {
                drop(Box::from_raw(p.cast::<U>()));
            }
        }
        if ptr.is_null() {
            return;
        }
        let should_reclaim = {
            let mut q = self.retired.lock().unwrap_or_else(|e| e.into_inner());
            let epoch = self.global_epoch.0.load(Ordering::Acquire);
            q.push_back(RetiredNode { epoch, ptr: ptr.cast::<u8>(), drop_fn: drop_box::<U> });
            let len = q.len();
            self.retired_count.store(len, Ordering::Release);
            len >= EBR_RECLAIM_THRESHOLD
        };
        if should_reclaim {
            let _ = self.try_reclaim();
        }
    }

    fn all_readers_at_least(&self, min_epoch: u64) -> bool {
        for slot in self.inline_slots.iter() {
            let ae = slot.0.active_epoch.load(Ordering::Acquire);
            if ae != 0 && ae < min_epoch {
                return false;
            }
        }
        if self.overflow_count.load(Ordering::Acquire) > 0 {
            let overflow = self.overflow_slots.lock().unwrap_or_else(|e| e.into_inner());
            for slot in overflow.iter() {
                let ae = slot.0.active_epoch.load(Ordering::Acquire);
                if ae != 0 && ae < min_epoch {
                    return false;
                }
            }
        }
        true
    }

    /// Non-blocking epoch advance + reclamation of all safely retired allocations.
    pub(crate) fn try_reclaim(&self) -> usize {
        if self.retired_count.load(Ordering::Acquire) == 0 {
            return 0;
        }
        self.reclaim_inner(false)
    }

    /// Blocking epoch advance + reclamation (waits for the retired mutex, never
    /// blocks on pinned readers).
    pub(crate) fn force_reclaim(&self) -> usize {
        self.reclaim_inner(true)
    }

    fn reclaim_inner(&self, blocking: bool) -> usize {
        let mut ready = Vec::new();
        {
            let mut q = if blocking {
                self.retired.lock().unwrap_or_else(|e| e.into_inner())
            } else {
                match self.retired.try_lock() {
                    Ok(g) => g,
                    Err(_) => return 0,
                }
            };
            // Up to two quiescent advances allow nodes retired in the current
            // epoch to reclaim cleanly once all readers have unpinned.
            for _ in 0..2 {
                let cur = self.global_epoch.0.load(Ordering::Acquire);
                fence(Ordering::SeqCst);
                if self.all_readers_at_least(cur) {
                    let _ = self.global_epoch.0.compare_exchange(
                        cur,
                        cur.saturating_add(1),
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    );
                } else {
                    break;
                }
            }
            let safe_epoch = self.global_epoch.0.load(Ordering::Acquire);
            let mut i = 0usize;
            while i < q.len() {
                if q[i].epoch.saturating_add(2) <= safe_epoch {
                    if let Some(node) = q.swap_remove_back(i) {
                        ready.push(node);
                    }
                } else {
                    i += 1;
                }
            }
            self.retired_count.store(q.len(), Ordering::Release);
        }
        let reclaimed = ready.len();
        if reclaimed > 0 {
            for node in ready {
                // SAFETY: `node.epoch + 2 <= safe_epoch` guarantees zero active readers.
                unsafe {
                    (node.drop_fn)(node.ptr);
                }
            }
            self.reclaimed_count.fetch_add(reclaimed as u64, Ordering::Relaxed);
        }
        reclaimed
    }
}

impl Drop for EbrDomain {
    fn drop(&mut self) {
        let q = self.retired.get_mut().unwrap_or_else(|e| e.into_inner());
        for node in q.drain(..) {
            // SAFETY: `&mut self` proves zero active `EbrGuard` references remain.
            unsafe {
                (node.drop_fn)(node.ptr);
            }
        }
    }
}

/// Entry classification inside [`EbrPageDir`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum PageEntryKind {
    /// Ephemeral GPU write flight (auto-expires when `completed_epoch >= epoch`).
    WriteFlight = 0,
    /// Persistent host/GPU shadow buffer mapping (`epoch == 0`, removed explicitly by `id`).
    ShadowMapping = 1,
    /// Generic radix page entry.
    RadixMapping = 2,
}

/// Immutable entry stored inside a 64 KiB page bucket of [`EbrPageDir`].
#[derive(Debug, Clone)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct PageEntry<T: Clone + Send + Sync + 'static> {
    pub(crate) id: u64,
    /// `0` = persistent until removed; `>= 1` = auto-expired once `completed_epoch >= epoch`.
    pub(crate) epoch: u64,
    pub(crate) from: usize,
    pub(crate) to: usize,
    pub(crate) kind: PageEntryKind,
    pub(crate) payload: T,
}

struct PageBucket<T: Clone + Send + Sync + 'static> {
    entries: Box<[PageEntry<T>]>,
}

#[repr(C)]
struct L2Table<T: Clone + Send + Sync + 'static> {
    slots: [AtomicPtr<PageBucket<T>>; L2_COUNT],
}

fn alloc_l2_table<T: Clone + Send + Sync + 'static>() -> *mut L2Table<T> {
    let layout = Layout::new::<L2Table<T>>();
    // SAFETY: `AtomicPtr` is pointer-sized and null is all-zero bits on all targets.
    let raw = unsafe { alloc_zeroed(layout) };
    if raw.is_null() {
        handle_alloc_error(layout);
    }
    raw.cast::<L2Table<T>>()
}

unsafe fn free_l2_table<T: Clone + Send + Sync + 'static>(ptr: *mut L2Table<T>) {
    // SAFETY: caller has exclusive ownership during `EbrPageDir::drop`.
    unsafe {
        let table = &mut *ptr;
        for slot in &mut table.slots {
            let bucket = *slot.get_mut();
            if !bucket.is_null() {
                drop(Box::from_raw(bucket));
            }
        }
        dealloc(ptr.cast::<u8>(), Layout::new::<L2Table<T>>());
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct EbrPageDirStats {
    pub(crate) fast_hits: u64,
    pub(crate) fallbacks: u64,
    pub(crate) publishes: u64,
    pub(crate) removals: u64,
    pub(crate) landings: u64,
    pub(crate) pending_retired: usize,
    pub(crate) reclaimed_total: u64,
}

const EBR_STAT_FAST_HITS: usize = 0;
const EBR_STAT_FALLBACKS: usize = 1;
const EBR_STAT_PUBLISHES: usize = 2;
const EBR_STAT_REMOVALS: usize = 3;
const EBR_STAT_LANDINGS: usize = 4;

#[inline(always)]
#[cfg_attr(not(test), allow(dead_code))]
fn entry_is_live<T: Clone + Send + Sync + 'static>(entry: &PageEntry<T>, completed: u64) -> bool {
    entry.epoch == 0 || entry.epoch > completed
}

#[inline(always)]
#[cfg_attr(not(test), allow(dead_code))]
fn page_is_direct(page: usize) -> bool {
    (page as u64) < TOTAL_DIRECT_PAGES
}

/// Lock-free EBR 2-level 48-bit virtual-address page directory (64 KiB pages).
///
/// Designed to unify `LineDir` (in-flight write flights), `ShadowDir` (host
/// shadow buffer mappings), and `shadow/radix.rs` under one wait-free read path
/// with zero `LINE` / `BUFFERS` lock acquisitions on readers:
/// - **L1 root:** 65,536 `AtomicPtr<L2Table<T>>` (`512 KiB`, collision-free across
///   the entire 48-bit VA space).
/// - **L2 leaves:** demand-zeroed 65,536-slot tables allocated once per touched
///   4 GiB slab; individual 64 KiB page buckets are updated via CoW and deferred
///   EBR reclamation.
/// - **Spans > 256 MiB or >= 256 TiB:** stored in an exact CoW `overflow` bucket.
/// - **O(1) landing:** ephemeral `WriteFlight` entries (`epoch >= 1`) expire
///   globally in `O(1)` via [`mark_landed`] and auto-prune lazily on writes.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct EbrPageDir<T: Clone + Send + Sync + 'static> {
    domain: EbrDomain,
    write_lock: Mutex<()>,
    completed_epoch: CachePadded<AtomicU64>,
    overflow: CachePadded<AtomicPtr<PageBucket<T>>>,
    l1: Box<[AtomicPtr<L2Table<T>>]>,
    stats: CachePadded<[AtomicU64; 5]>,
}

impl<T: Clone + Send + Sync + 'static> Default for EbrPageDir<T> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg_attr(not(test), allow(dead_code))]
impl<T: Clone + Send + Sync + 'static> EbrPageDir<T> {
    pub(crate) fn new() -> Self {
        let mut l1 = Vec::with_capacity(L1_COUNT);
        l1.resize_with(L1_COUNT, || AtomicPtr::new(null_mut()));
        Self {
            domain: EbrDomain::new(),
            write_lock: Mutex::new(()),
            completed_epoch: CachePadded(AtomicU64::new(0)),
            overflow: CachePadded(AtomicPtr::new(null_mut())),
            l1: l1.into_boxed_slice(),
            stats: CachePadded([const { AtomicU64::new(0) }; 5]),
        }
    }

    /// Acquires a re-entrant EBR guard to batch multiple lock-free queries.
    #[inline]
    pub(crate) fn pin(&self) -> EbrGuard<'_> {
        self.domain.pin()
    }

    /// Inserts or replaces an entry covering `[from, to)`. Readers never block.
    pub(crate) fn insert_range(
        &self,
        id: u64,
        epoch: u64,
        kind: PageEntryKind,
        from: usize,
        to: usize,
        payload: T,
    ) {
        if from >= to {
            return;
        }
        let first_page = from >> PAGE_SHIFT;
        let last_page = (to - 1) >> PAGE_SHIFT;
        let count = last_page - first_page + 1;
        let entry = PageEntry { id, epoch, from, to, kind, payload };

        let _w = self.write_lock.lock().unwrap_or_else(|e| e.into_inner());
        let completed = self.completed_epoch.0.load(Ordering::Acquire);
        if !page_is_direct(last_page) || count > MAX_DIRECT_WRITE_PAGES {
            self.upsert_bucket_locked(&self.overflow.0, entry, completed);
        } else {
            for page in first_page..=last_page {
                let l2 = self.ensure_l2_locked(page >> L2_BITS);
                // SAFETY: `l2` remains allocated for the lifetime of `self`.
                let slot = unsafe { &(*l2).slots[page & L2_MASK] };
                self.upsert_bucket_locked(slot, entry.clone(), completed);
            }
        }
        self.stats.0[EBR_STAT_PUBLISHES].fetch_add(1, Ordering::Relaxed);
    }

    /// Publishes an ephemeral `LINE` write-flight range auto-expiring on `mark_landed`.
    #[inline]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn publish_write_flight(
        &self,
        id: u64,
        write_epoch: u64,
        from: usize,
        to: usize,
        payload: T,
    ) {
        if write_epoch == 0 {
            return;
        }
        self.insert_range(id, write_epoch, PageEntryKind::WriteFlight, from, to, payload);
    }

    /// Publishes multiple write-flight ranges for one `write_epoch` under a single
    /// `write_lock` acquisition, allocating a distinct entry `id` per range so
    /// multiple sub-page ranges sharing one 64 KiB page never overwrite each other.
    pub(crate) fn publish_write_ranges(
        &self,
        write_epoch: u64,
        ranges: impl IntoIterator<Item = (usize, usize)>,
        payload: T,
        mut next_id: impl FnMut() -> u64,
    ) -> bool {
        if write_epoch == 0 {
            return false;
        }
        let mut published = false;
        let _w = self.write_lock.lock().unwrap_or_else(|e| e.into_inner());
        let completed = self.completed_epoch.0.load(Ordering::Acquire);
        for (from, to) in ranges {
            if from >= to {
                continue;
            }
            let first_page = from >> PAGE_SHIFT;
            let last_page = (to - 1) >> PAGE_SHIFT;
            let count = last_page - first_page + 1;
            let entry = PageEntry {
                id: next_id(),
                epoch: write_epoch,
                from,
                to,
                kind: PageEntryKind::WriteFlight,
                payload: payload.clone(),
            };
            if !page_is_direct(last_page) || count > MAX_DIRECT_WRITE_PAGES {
                self.upsert_bucket_locked(&self.overflow.0, entry, completed);
            } else {
                for page in first_page..=last_page {
                    let l2 = self.ensure_l2_locked(page >> L2_BITS);
                    // SAFETY: `l2` remains allocated for the lifetime of `self`.
                    let slot = unsafe { &(*l2).slots[page & L2_MASK] };
                    self.upsert_bucket_locked(slot, entry.clone(), completed);
                }
            }
            published = true;
        }
        if published {
            self.stats.0[EBR_STAT_PUBLISHES].fetch_add(1, Ordering::Relaxed);
        }
        published
    }

    /// Publishes or updates a persistent `ShadowDir` mapping (`epoch = 0`).
    #[inline]
    pub(crate) fn upsert_shadow(&self, id: u64, from: usize, to: usize, payload: T) {
        self.insert_range(id, 0, PageEntryKind::ShadowMapping, from, to, payload);
    }

    /// Removes all entries with matching `id` across `[from, to)`, retiring old
    /// buckets via EBR. Returns the number of modified page buckets.
    pub(crate) fn remove_range_by_id(&self, id: u64, from: usize, to: usize) -> usize {
        if from >= to {
            return 0;
        }
        let first_page = from >> PAGE_SHIFT;
        let last_page = (to - 1) >> PAGE_SHIFT;
        let count = last_page - first_page + 1;
        let mut modified = 0usize;

        let _w = self.write_lock.lock().unwrap_or_else(|e| e.into_inner());
        let completed = self.completed_epoch.0.load(Ordering::Acquire);
        if !page_is_direct(last_page) || count > MAX_DIRECT_WRITE_PAGES {
            if self.remove_from_bucket_locked(&self.overflow.0, id, completed) {
                modified += 1;
            }
        } else {
            let mut page = first_page;
            while page <= last_page {
                let l1_idx = page >> L2_BITS;
                let l2 = self.l1[l1_idx].load(Ordering::Relaxed);
                if l2.is_null() {
                    let next_slab = ((l1_idx as u64 + 1) << L2_BITS) as usize;
                    if next_slab <= page {
                        break;
                    }
                    page = next_slab;
                    continue;
                }
                // SAFETY: `l2` remains allocated for the lifetime of `self`.
                let slot = unsafe { &(*l2).slots[page & L2_MASK] };
                if self.remove_from_bucket_locked(slot, id, completed) {
                    modified += 1;
                }
                page += 1;
            }
        }
        if modified > 0 {
            self.stats.0[EBR_STAT_REMOVALS].fetch_add(1, Ordering::Relaxed);
        }
        modified
    }

    /// Advances the `WriteFlight` completion watermark in `O(1)`.
    #[inline]
    pub(crate) fn mark_landed(&self, safe_write_epoch: u64) {
        if safe_write_epoch == 0 {
            return;
        }
        let prev = self.completed_epoch.0.fetch_max(safe_write_epoch, Ordering::Release);
        if safe_write_epoch > prev {
            self.stats.0[EBR_STAT_LANDINGS].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Wait-free conservative overlap check across `[from, to)`.
    #[inline]
    pub(crate) fn may_overlap(&self, from: usize, to: usize) -> bool {
        if from >= to {
            return false;
        }
        let guard = self.domain.pin();
        self.may_overlap_pinned(&guard, from, to)
    }

    /// Wait-free overlap check reusing a hoisted [`EbrGuard`].
    #[inline]
    pub(crate) fn may_overlap_pinned(&self, _guard: &EbrGuard<'_>, from: usize, to: usize) -> bool {
        if from >= to {
            return false;
        }
        let completed = self.completed_epoch.0.load(Ordering::Acquire);
        let ov = self.overflow.0.load(Ordering::Acquire);
        if !ov.is_null() {
            // SAFETY: pinned `_guard` keeps `ov` alive until after drop.
            let entries = unsafe { &(*ov).entries };
            if entries
                .iter()
                .any(|e| entry_is_live(e, completed) && e.from < to && from < e.to)
            {
                self.stats.0[EBR_STAT_FALLBACKS].fetch_add(1, Ordering::Relaxed);
                return true;
            }
        }
        let first_page = from >> PAGE_SHIFT;
        let last_page = (to - 1) >> PAGE_SHIFT;
        if !page_is_direct(last_page) || last_page - first_page + 1 > MAX_DIRECT_QUERY_PAGES {
            self.stats.0[EBR_STAT_FALLBACKS].fetch_add(1, Ordering::Relaxed);
            return true;
        }
        let mut page = first_page;
        while page <= last_page {
            let l1_idx = page >> L2_BITS;
            let l2 = self.l1[l1_idx].load(Ordering::Acquire);
            if l2.is_null() {
                let next_slab = ((l1_idx as u64 + 1) << L2_BITS) as usize;
                if next_slab <= page {
                    break;
                }
                page = next_slab;
                continue;
            }
            // SAFETY: `l2` stays allocated for the lifetime of `self`; `_guard` protects `bucket`.
            let bucket = unsafe { (*l2).slots[page & L2_MASK].load(Ordering::Acquire) };
            if !bucket.is_null() {
                let entries = unsafe { &(*bucket).entries };
                if entries
                    .iter()
                    .any(|e| entry_is_live(e, completed) && e.from < to && from < e.to)
                {
                    self.stats.0[EBR_STAT_FALLBACKS].fetch_add(1, Ordering::Relaxed);
                    return true;
                }
            }
            page += 1;
        }
        self.stats.0[EBR_STAT_FAST_HITS].fetch_add(1, Ordering::Relaxed);
        false
    }

    /// Wait-free point lookup reusing a hoisted [`EbrGuard`].
    #[inline]
    pub(crate) fn lookup_at_pinned(
        &self,
        _guard: &EbrGuard<'_>,
        addr: usize,
        mut pred: impl FnMut(&PageEntry<T>) -> bool,
    ) -> Option<T> {
        let completed = self.completed_epoch.0.load(Ordering::Acquire);
        let ov = self.overflow.0.load(Ordering::Acquire);
        if !ov.is_null() {
            // SAFETY: pinned `_guard` keeps `ov` alive.
            for e in unsafe { (*ov).entries.iter() } {
                if entry_is_live(e, completed) && e.from <= addr && addr < e.to && pred(e) {
                    return Some(e.payload.clone());
                }
            }
        }
        let page = addr >> PAGE_SHIFT;
        if !page_is_direct(page) {
            return None;
        }
        let l2 = self.l1[page >> L2_BITS].load(Ordering::Acquire);
        if l2.is_null() {
            return None;
        }
        // SAFETY: `l2` stays allocated for the lifetime of `self`; `_guard` protects `bucket`.
        let bucket = unsafe { (*l2).slots[page & L2_MASK].load(Ordering::Acquire) };
        if bucket.is_null() {
            return None;
        }
        for e in unsafe { (*bucket).entries.iter() } {
            if entry_is_live(e, completed) && e.from <= addr && addr < e.to && pred(e) {
                return Some(e.payload.clone());
            }
        }
        None
    }

    /// Wait-free exact-once overlap visitor over `[from, to)` with zero allocation.
    /// Returns `false` if the query exceeded [`MAX_VISIT_PAGES`] or 48-bit VA range.
    pub(crate) fn visit_overlaps_pinned(
        &self,
        _guard: &EbrGuard<'_>,
        from: usize,
        to: usize,
        mut visit: impl FnMut(&PageEntry<T>),
    ) -> bool {
        if from >= to {
            return true;
        }
        let completed = self.completed_epoch.0.load(Ordering::Acquire);
        let ov = self.overflow.0.load(Ordering::Acquire);
        if !ov.is_null() {
            // SAFETY: pinned `_guard` keeps `ov` alive.
            for e in unsafe { (*ov).entries.iter() } {
                if entry_is_live(e, completed) && e.from < to && from < e.to {
                    visit(e);
                }
            }
        }
        let first_page = from >> PAGE_SHIFT;
        let last_page = (to - 1) >> PAGE_SHIFT;
        if !page_is_direct(last_page) || last_page - first_page >= MAX_VISIT_PAGES {
            return false;
        }
        let mut page = first_page;
        while page <= last_page {
            let l1_idx = page >> L2_BITS;
            let l2 = self.l1[l1_idx].load(Ordering::Acquire);
            if l2.is_null() {
                let next_slab = ((l1_idx as u64 + 1) << L2_BITS) as usize;
                if next_slab <= page {
                    break;
                }
                page = next_slab;
                continue;
            }
            // SAFETY: `l2` stays allocated for the lifetime of `self`; `_guard` protects `bucket`.
            let bucket = unsafe { (*l2).slots[page & L2_MASK].load(Ordering::Acquire) };
            if !bucket.is_null() {
                for e in unsafe { (*bucket).entries.iter() } {
                    // Emit each multi-page entry exactly once at its first overlapping page.
                    if entry_is_live(e, completed)
                        && e.from < to
                        && from < e.to
                        && (e.from.max(from) >> PAGE_SHIFT) == page
                    {
                        visit(e);
                    }
                }
            }
            page += 1;
        }
        true
    }

    #[inline]
    pub(crate) fn try_reclaim(&self) -> usize {
        self.domain.try_reclaim()
    }

    #[inline]
    pub(crate) fn force_reclaim(&self) -> usize {
        self.domain.force_reclaim()
    }

    #[inline]
    pub(crate) fn pending_retired(&self) -> usize {
        self.domain.pending_retired()
    }

    pub(crate) fn stats(&self) -> EbrPageDirStats {
        EbrPageDirStats {
            fast_hits: self.stats.0[EBR_STAT_FAST_HITS].load(Ordering::Relaxed),
            fallbacks: self.stats.0[EBR_STAT_FALLBACKS].load(Ordering::Relaxed),
            publishes: self.stats.0[EBR_STAT_PUBLISHES].load(Ordering::Relaxed),
            removals: self.stats.0[EBR_STAT_REMOVALS].load(Ordering::Relaxed),
            landings: self.stats.0[EBR_STAT_LANDINGS].load(Ordering::Relaxed),
            pending_retired: self.domain.pending_retired(),
            reclaimed_total: self.domain.reclaimed_total(),
        }
    }

    fn ensure_l2_locked(&self, l1_idx: usize) -> *mut L2Table<T> {
        let existing = self.l1[l1_idx].load(Ordering::Relaxed);
        if !existing.is_null() {
            return existing;
        }
        let fresh = alloc_l2_table::<T>();
        self.l1[l1_idx].store(fresh, Ordering::Release);
        fresh
    }

    fn upsert_bucket_locked(
        &self,
        slot: &AtomicPtr<PageBucket<T>>,
        entry: PageEntry<T>,
        completed: u64,
    ) {
        let old = slot.load(Ordering::Relaxed);
        let mut next = if old.is_null() {
            Vec::with_capacity(1)
        } else {
            // SAFETY: caller holds `write_lock`; no other writer modifies `slot`.
            let old_entries = unsafe { &(*old).entries };
            let mut v = Vec::with_capacity(old_entries.len() + 1);
            for e in old_entries.iter() {
                if entry_is_live(e, completed) && e.id != entry.id {
                    v.push(e.clone());
                }
            }
            v
        };
        next.push(entry);
        let new_ptr = Box::into_raw(Box::new(PageBucket { entries: next.into_boxed_slice() }));
        slot.store(new_ptr, Ordering::Release);
        if !old.is_null() {
            // SAFETY: `old` originated from `Box::into_raw` and is now unlinked.
            unsafe {
                self.domain.retire_box(old);
            }
        }
    }

    fn remove_from_bucket_locked(
        &self,
        slot: &AtomicPtr<PageBucket<T>>,
        id: u64,
        completed: u64,
    ) -> bool {
        let old = slot.load(Ordering::Relaxed);
        if old.is_null() {
            return false;
        }
        // SAFETY: caller holds `write_lock`; no other writer modifies `slot`.
        let old_entries = unsafe { &(*old).entries };
        let mut next = Vec::with_capacity(old_entries.len());
        let mut changed = false;
        for e in old_entries.iter() {
            if e.id == id || !entry_is_live(e, completed) {
                changed = true;
            } else {
                next.push(e.clone());
            }
        }
        if !changed {
            return false;
        }
        let new_ptr = if next.is_empty() {
            null_mut()
        } else {
            Box::into_raw(Box::new(PageBucket { entries: next.into_boxed_slice() }))
        };
        slot.store(new_ptr, Ordering::Release);
        // SAFETY: `old` originated from `Box::into_raw` and is now unlinked.
        unsafe {
            self.domain.retire_box(old);
        }
        true
    }
}

impl<T: Clone + Send + Sync + 'static> Drop for EbrPageDir<T> {
    fn drop(&mut self) {
        let ov = *self.overflow.0.get_mut();
        if !ov.is_null() {
            // SAFETY: `&mut self` proves exclusive ownership.
            unsafe {
                drop(Box::from_raw(ov));
            }
        }
        for slot in self.l1.iter_mut() {
            let l2 = *slot.get_mut();
            if !l2.is_null() {
                // SAFETY: `&mut self` proves exclusive ownership.
                unsafe {
                    free_l2_table(l2);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Mutex};

    #[test]
    fn basic_publish_overlap_disjoint_and_o1_landing() {
        let dir = LineDir::new();
        assert!(!dir.may_overlap(0x1000, 0x2000));
        assert!(!dir.may_overlap(0x1000, 0x1000)); // empty range

        // Flight epoch 1 writes [0x10_0000, 0x12_0001) -> pages 0x10, 0x11, 0x12.
        dir.publish_ranges(1, [(0x10_0000, 0x12_0001)]);
        assert!(dir.may_overlap(0x10_0000, 0x10_0010));
        assert!(dir.may_overlap(0x11_8000, 0x11_9000));
        assert!(dir.may_overlap(0x12_0000, 0x12_0001));
        // Adjacent untouched pages 0x0F and 0x13 are guaranteed disjoint.
        assert!(!dir.may_overlap(0x0F_0000, 0x10_0000));
        assert!(!dir.may_overlap(0x13_0000, 0x14_0000));

        // Flight epoch 2 writes page 0x20.
        dir.publish_ranges(2, [(0x20_0000, 0x20_1000)]);
        assert!(dir.may_overlap(0x20_0000, 0x20_0100));

        // Out-of-order landing: flight 2 lands while flight 1 is still live ->
        // safe_write_epoch remains 0, so both stay conservatively visible (zero false negatives).
        dir.mark_landed(0);
        assert!(dir.may_overlap(0x10_0000, 0x10_0010));
        assert!(dir.may_overlap(0x20_0000, 0x20_0100));

        // Flight 1 lands -> safe_write_epoch advances to 1: page 0x10..0x12 clears in O(1),
        // while epoch 2 (page 0x20) remains live!
        dir.mark_landed(1);
        assert!(!dir.may_overlap(0x10_0000, 0x12_0001));
        assert!(dir.may_overlap(0x20_0000, 0x20_0100));

        // Flight 2 lands -> safe_write_epoch advances to 2: everything clears in O(1).
        dir.mark_landed(2);
        assert!(!dir.may_overlap(0x20_0000, 0x20_0100));
        let s = dir.stats();
        assert_eq!(s.publishes, 2);
        assert_eq!(s.landings, 2);
        assert!(s.fast_hits >= 5);
        assert!(s.fallbacks >= 6);
    }

    #[test]
    fn overflow_write_and_wide_query_fail_closed() {
        let dir = LineDir::new();
        // > 4096 pages (300 MiB) triggers overflow_epoch at epoch 5.
        dir.publish_ranges(5, [(0x1_0000_0000, 0x1_0000_0000 + (300 << 20))]);
        // Every non-empty query conservatively returns true until epoch 5 lands.
        assert!(dir.may_overlap(0x50_0000, 0x50_0100));
        assert!(dir.may_overlap(0x9000_0000, 0x9000_0004));
        dir.mark_landed(4);
        assert!(dir.may_overlap(0x50_0000, 0x50_0100));
        dir.mark_landed(5);
        assert!(!dir.may_overlap(0x50_0000, 0x50_0100));

        // Wide query (> 64 pages = > 4 MiB) always fails closed even when empty.
        assert!(dir.may_overlap(0x100_0000, 0x100_0000 + (5 << 20)));
    }

    #[test]
    fn multithreaded_stress_zero_false_negatives() {
        // Models exact `LINE` synchronization: a mutex guards `(next_epoch, live_flights)`.
        // Publishers allocate ascending epochs and publish into `LineDir` under the mutex;
        // landers remove arbitrary flights (including out of order) and advance
        // `LineDir::mark_landed(oldest - 1)` under the mutex.
        // Readers snapshot a live flight's range while holding the mutex (proving it is
        // live before the query), drop the mutex, OR verify that for any flight kept
        // live across the query, `may_overlap` NEVER returns `false`!
        #[derive(Default)]
        struct Model {
            next_epoch: u64,
            /// `(epoch, ranges, pinned_readers)` - a flight is not landed while pinned.
            live: Vec<(u64, Vec<(usize, usize)>, bool)>,
        }

        let dir = Arc::new(LineDir::new());
        let model = Arc::new(Mutex::new(Model::default()));
        let stop = Arc::new(AtomicBool::new(false));

        // 2 producer threads publishing writes in hot bands [0x1000_0000..0x1800_0000).
        let mut producers = Vec::new();
        for tid in 0..2usize {
            let dir = Arc::clone(&dir);
            let model = Arc::clone(&model);
            producers.push(std::thread::spawn(move || {
                let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ ((tid as u64 + 1) << 32);
                for _ in 0..1500 {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let page = ((state >> 20) as usize) & 0x3FF; // 1024 pages in hot band
                    let span_pages = (((state >> 12) as usize) & 3) + 1;
                    let from = 0x1000_0000usize + (page << PAGE_SHIFT) + (((state >> 4) as usize) & 0xFF0);
                    let to = from + (span_pages << PAGE_SHIFT);
                    let ranges = vec![(from, to)];
                    {
                        let mut m = model.lock().unwrap();
                        m.next_epoch += 1;
                        let epoch = m.next_epoch;
                        dir.publish_ranges(epoch, ranges.iter().copied());
                        m.live.push((epoch, ranges, false));
                    }
                    if (state & 3) == 0 {
                        std::thread::yield_now();
                    }
                }
            }));
        }

        // 1 lander thread removing unpinned flights (sometimes out of order!) and
        // advancing `mark_landed(safe_write_epoch)`.
        let lander = {
            let dir = Arc::clone(&dir);
            let model = Arc::clone(&model);
            let stop = Arc::clone(&stop);
            std::thread::spawn(move || {
                let mut rng = 0x1234_5678_9ABC_DEF0u64;
                while !stop.load(Ordering::Relaxed) || !model.lock().unwrap().live.is_empty() {
                    let mut m = model.lock().unwrap();
                    if !m.live.is_empty() {
                        rng = rng.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
                        // Pick either oldest or second-oldest unpinned flight to test out-of-order landings.
                        let pick = if m.live.len() >= 2 && (rng & 1) == 1 && !m.live[1].2 {
                            Some(1)
                        } else if !m.live[0].2 {
                            Some(0)
                        } else {
                            m.live.iter().position(|f| !f.2)
                        };
                        if let Some(idx) = pick {
                            m.live.remove(idx);
                            let safe = match m.live.first() {
                                Some(&(oldest_epoch, _, _)) => oldest_epoch - 1,
                                None => m.next_epoch,
                            };
                            dir.mark_landed(safe);
                        }
                    }
                    drop(m);
                    std::thread::yield_now();
                }
            })
        };

        // 4 concurrent lock-free reader threads verifying:
        // (a) ZERO false negatives on pinned live flights (guaranteed live across query)
        // (b) Cold disjoint band [0x8000_0000..0x8100_0000) hits the fast path (`false`).
        let mut readers = Vec::new();
        for tid in 0..4usize {
            let dir = Arc::clone(&dir);
            let model = Arc::clone(&model);
            let stop = Arc::clone(&stop);
            readers.push(std::thread::spawn(move || {
                let mut checked_live = 0u64;
                let mut cold_hits = 0u64;
                let mut iter = 0usize;
                while !stop.load(Ordering::Relaxed) {
                    // Cold untouched page band -> must pass lock-free fast path.
                    let cold_addr = 0x8000_0000usize + (((iter + tid * 37) & 0xFF) << PAGE_SHIFT);
                    assert!(
                        !dir.may_overlap(cold_addr, cold_addr + 256),
                        "untouched cold page should not alias hot band"
                    );
                    cold_hits += 1;

                    // Pin one live flight so it cannot land during our lock-free query.
                    let pinned = {
                        let mut m = model.lock().unwrap();
                        if let Some(pos) = m.live.iter().position(|f| !f.2) {
                            m.live[pos].2 = true;
                            Some((m.live[pos].0, m.live[pos].1[0]))
                        } else {
                            None
                        }
                    };
                    if let Some((epoch, (from, to))) = pinned {
                        // Lock-free query OUTSIDE mutex MUST return `true`!
                        assert!(
                            dir.may_overlap(from, to),
                            "FALSE NEGATIVE for live epoch {epoch} range {from:#x}..{to:#x}"
                        );
                        // Sub-range at end of write MUST also return `true`!
                        assert!(
                            dir.may_overlap(to - 1, to),
                            "FALSE NEGATIVE at tail byte for live epoch {epoch}"
                        );
                        checked_live += 1;
                        let mut m = model.lock().unwrap();
                        if let Some(f) = m.live.iter_mut().find(|f| f.0 == epoch) {
                            f.2 = false;
                        }
                    }
                    iter = iter.wrapping_add(1);
                }
                (checked_live, cold_hits)
            }));
        }

        for p in producers {
            p.join().expect("producer completed");
        }
        stop.store(true, Ordering::Release);
        let mut total_checked = 0u64;
        let mut total_cold = 0u64;
        for r in readers {
            let (c, h) = r.join().expect("reader completed");
            total_checked += c;
            total_cold += h;
        }
        lander.join().expect("lander completed");

        assert!(total_checked > 0, "readers must exercise live overlap checks");
        assert!(total_cold > 0, "readers must exercise lock-free cold fast hits");
        // After all flights land, hot band must clear cleanly in O(1).
        for page in 0..1024usize {
            let addr = 0x1000_0000usize + (page << PAGE_SHIFT);
            assert!(!dir.may_overlap(addr, addr + 64), "hot page {page} did not clear on land");
        }
    }

    #[test]
    fn ebr_page_dir_unifies_write_flights_shadow_mappings_and_high_va() {
        let dir: EbrPageDir<u64> = EbrPageDir::default();
        assert!(!dir.may_overlap(0x10_0000, 0x10_1000));

        // Persistent shadow mapping at high 48-bit VA (no hash aliasing!).
        let shadow_base = 0x7FF0_0010_0000usize;
        dir.upsert_shadow(100, shadow_base, shadow_base + (3 << PAGE_SHIFT), 0xAAA1);
        // Ephemeral write flight overlapping part of the shadow range.
        dir.publish_write_flight(200, 5, shadow_base + (1 << PAGE_SHIFT), shadow_base + (2 << PAGE_SHIFT), 0xBBB2);
        // Generic radix mapping on a separate page.
        dir.insert_range(202, 0, PageEntryKind::RadixMapping, 0x30_0000, 0x30_1000, 0xDDD4);
        assert_eq!(dir.remove_range_by_id(202, 0x30_0000, 0x30_1000), 1);
        // Zero-epoch write flight is ignored.
        dir.publish_write_flight(201, 0, 0x20_0000, 0x20_1000, 0);
        assert!(!dir.may_overlap(0x20_0000, 0x20_1000));

        // Oversized > 256 MiB span routes through exact overflow bucket.
        let huge_base = 0x0020_0000_0000usize;
        dir.upsert_shadow(300, huge_base, huge_base + (300 << 20), 0xCCC3);

        // Hoisted re-entrant EBR guard batches all lookups with zero lock.
        let g1 = dir.pin();
        let g2 = dir.pin();
        assert!(dir.may_overlap_pinned(&g1, shadow_base, shadow_base + 16));
        assert_eq!(
            dir.lookup_at_pinned(&g2, shadow_base + (1 << PAGE_SHIFT) + 8, |e| e.kind == PageEntryKind::WriteFlight),
            Some(0xBBB2)
        );
        assert_eq!(
            dir.lookup_at_pinned(&g1, huge_base + (128 << 20), |e| e.kind == PageEntryKind::ShadowMapping),
            Some(0xCCC3)
        );

        // Multi-page visitor must emit each overlapping entry EXACTLY ONCE.
        let mut seen = Vec::new();
        assert!(dir.visit_overlaps_pinned(&g1, shadow_base, shadow_base + (3 << PAGE_SHIFT), |e| {
            seen.push((e.id, e.kind, e.payload));
        }));
        seen.sort_by_key(|&(id, _, _)| id);
        assert_eq!(
            seen,
            vec![
                (100, PageEntryKind::ShadowMapping, 0xAAA1),
                (200, PageEntryKind::WriteFlight, 0xBBB2),
            ]
        );
        drop(g2);
        drop(g1);

        // Landing write_epoch 5 expires WriteFlight (200) in O(1) while preserving ShadowMapping (100)!
        dir.mark_landed(5);
        let g3 = dir.pin();
        assert_eq!(
            dir.lookup_at_pinned(&g3, shadow_base + (1 << PAGE_SHIFT) + 8, |e| e.kind == PageEntryKind::WriteFlight),
            None
        );
        assert_eq!(
            dir.lookup_at_pinned(&g3, shadow_base + (1 << PAGE_SHIFT) + 8, |e| e.kind == PageEntryKind::ShadowMapping),
            Some(0xAAA1)
        );
        drop(g3);

        // Explicit removal clears both direct and overflow buckets to empty.
        assert_eq!(dir.remove_range_by_id(100, shadow_base, shadow_base + (3 << PAGE_SHIFT)), 3);
        assert_eq!(dir.remove_range_by_id(300, huge_base, huge_base + (300 << 20)), 1);
        assert!(!dir.may_overlap(shadow_base, shadow_base + (3 << PAGE_SHIFT)));
        assert!(!dir.may_overlap(huge_base, huge_base + 4096));

        let s = dir.stats();
        assert_eq!(s.publishes, 4);
        assert_eq!(s.removals, 3);
        assert_eq!(s.landings, 1);
        assert!(s.fast_hits >= 3);
        assert!(s.fallbacks >= 1);
        assert!(dir.force_reclaim() > 0 || s.reclaimed_total > 0);
        assert_eq!(dir.pending_retired(), 0);
    }

    #[test]
    fn ebr_deferred_reclaim_holds_bucket_until_reader_unpins() {
        let dir: EbrPageDir<Arc<u64>> = EbrPageDir::new();
        let addr = 0x5000_0000usize;
        dir.upsert_shadow(1, addr, addr + 4096, Arc::new(11));

        // Reader pins BEFORE writer replaces bucket.
        let guard = dir.pin();
        let ep_before = dir.domain.current_epoch();
        let old_val = dir.lookup_at_pinned(&guard, addr, |_| true).unwrap();
        assert_eq!(*old_val, 11);

        // Writer replaces bucket, retiring old bucket at `ep_before`.
        dir.upsert_shadow(1, addr, addr + 4096, Arc::new(22));
        assert!(dir.pending_retired() >= 1);

        // While `guard` stays pinned at `ep_before`, `force_reclaim()` MUST NOT free the old bucket!
        assert_eq!(dir.force_reclaim(), 0);
        assert!(dir.pending_retired() >= 1);
        assert_eq!(dir.domain.current_epoch(), ep_before + 1);

        // Once reader drops `guard`, two epoch advances reclaim every retired bucket safely!
        drop(guard);
        assert!(dir.force_reclaim() >= 1);
        assert_eq!(dir.pending_retired(), 0);
        assert!(dir.stats().reclaimed_total >= 1);

        let cur = dir.pin();
        assert_eq!(*dir.lookup_at_pinned(&cur, addr, |_| true).unwrap(), 22);
    }

    #[test]
    fn ebr_page_dir_concurrent_readers_writers_and_reclaim() {
        let dir = Arc::new(EbrPageDir::<Arc<u64>>::new());
        let stop = Arc::new(AtomicBool::new(false));
        let pinned_base = 0x0040_0000_0000usize;
        // Permanent sentinel shadow that readers must ALWAYS observe intact.
        dir.upsert_shadow(999_999, pinned_base, pinned_base + 4096, Arc::new(0x5EED_CAFE));

        let mut writers = Vec::new();
        for tid in 0..2u64 {
            let dir = Arc::clone(&dir);
            writers.push(std::thread::spawn(move || {
                for i in 0..600u64 {
                    let page = ((tid * 64) + (i & 31)) as usize;
                    let base = 0x0010_0000_0000usize + (page << PAGE_SHIFT);
                    let id = (tid << 32) | i;
                    dir.upsert_shadow(id, base, base + 4096, Arc::new(i));
                    if (i & 1) == 0 {
                        let ep = i + 1;
                        dir.publish_write_flight(id + 10_000, ep, base, base + 4096, Arc::new(ep));
                        if ep > 8 {
                            dir.mark_landed(ep - 8);
                        }
                    }
                    dir.remove_range_by_id(id, base, base + 4096);
                    if (i & 15) == 0 {
                        let _ = dir.try_reclaim();
                    }
                }
            }));
        }

        let mut readers = Vec::new();
        for _ in 0..4usize {
            let dir = Arc::clone(&dir);
            let stop = Arc::clone(&stop);
            readers.push(std::thread::spawn(move || {
                let mut checks = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    let g = dir.pin();
                    let sentinel = dir.lookup_at_pinned(&g, pinned_base + 128, |e| e.id == 999_999);
                    assert_eq!(sentinel.as_deref().copied(), Some(0x5EED_CAFE));
                    let probe = 0x0010_0000_0000usize + (((checks as usize) & 127) << PAGE_SHIFT);
                    let mut count = 0usize;
                    assert!(dir.visit_overlaps_pinned(&g, probe, probe + 4096, |_| count += 1));
                    let _ = dir.may_overlap_pinned(&g, probe, probe + 4096);
                    checks += 1;
                }
                checks
            }));
        }

        for w in writers {
            w.join().expect("EBR writer completed");
        }
        stop.store(true, Ordering::Release);
        for r in readers {
            assert!(r.join().expect("EBR reader completed") > 0);
        }
        dir.mark_landed(u64::MAX - 1);
        let _ = dir.force_reclaim();
        assert_eq!(dir.pending_retired(), 0);
    }

    #[test]
    fn parse_dir_mode_defaults_line_dir_and_gates_ebr() {
        assert_eq!(parse_dir_mode(None, None), DIR_MODE_EBR);
        assert_eq!(parse_dir_mode(Some("0"), None), DIR_MODE_OFF);
        assert_eq!(parse_dir_mode(Some("0"), Some("0")), DIR_MODE_OFF);
        assert_eq!(parse_dir_mode(Some("1"), Some("0")), DIR_MODE_LINE);
        assert_eq!(parse_dir_mode(None, Some("0")), DIR_MODE_LINE);
        assert_eq!(parse_dir_mode(None, Some("1")), DIR_MODE_EBR);
        assert_eq!(parse_dir_mode(Some("0"), Some("1")), DIR_MODE_EBR);
        assert_eq!(parse_dir_mode(Some("1"), Some("true")), DIR_MODE_EBR);
    }

    #[test]
    fn ebr_line_dir_multi_subpage_same_epoch_and_exact_overflow() {
        let dir = EbrLineDir::new();
        let page_base = 0x7FF0_0020_0000usize;
        let huge_base = 0x0024_0000_0000usize;
        let huge_end = huge_base + (300 << 20);
        // Two disjoint sub-page ranges inside the SAME 64 KiB page under the SAME write_epoch,
        // plus a >256 MiB span that must NOT poison unrelated pages.
        dir.publish_ranges(
            7,
            [
                (page_base + 0x100, page_base + 0x200),
                (page_base + 0x800, page_base + 0x900),
                (huge_base, huge_end),
            ],
        );
        let guard = dir.dir.pin();
        assert!(dir.may_overlap_pinned(&guard, page_base + 0x100, page_base + 0x180));
        assert!(dir.may_overlap_pinned(&guard, page_base + 0x800, page_base + 0x840));
        assert!(!dir.may_overlap_pinned(&guard, page_base + 0x300, page_base + 0x400));
        assert!(dir.may_overlap_pinned(&guard, huge_base + (128 << 20), huge_base + (128 << 20) + 64));
        // Disjoint page outside the >256 MiB overflow span passes lock-free!
        assert!(!dir.may_overlap_pinned(&guard, 0x0050_0000_0000, 0x0050_0000_0100));
        drop(guard);

        dir.mark_landed(6);
        assert!(dir.may_overlap(page_base + 0x100, page_base + 0x180));
        dir.mark_landed(7);
        assert!(!dir.may_overlap(page_base + 0x100, page_base + 0x180));
        assert!(!dir.may_overlap(page_base + 0x800, page_base + 0x840));
        assert!(!dir.may_overlap(huge_base + (128 << 20), huge_base + (128 << 20) + 64));
    }
}
