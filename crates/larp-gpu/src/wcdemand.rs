//! The title's write-combined heap, committed as it is used.
//!
//! The title commits the whole heap at start (`xmem_init_memtype_heaps`,
//! the console's size for it) and its allocator hands out ranges of it;
//! an allocation that finds no room stops the title at a break. The
//! allocator keeps its books beside the heap, not in it, and takes and
//! frees through two entries of its class (`xmem_extheap_alloc_vfn`,
//! `xmem_extheap_free_vfn`).
//! Nothing of the title's needs a byte of the heap
//! outside a live allocation, and none relies on an allocation's memory
//! being cleared.
//!
//! So the heap is only reserved here ([`on_demand`], asked by
//! `XMemVirtualAlloc`), at a size no quality option reaches, and the two
//! entries are detoured: an allocation's pages are committed when the
//! allocator hands it out ([`allocated`]), and when it is freed the pages
//! no neighbour shares are given back ([`freeing`]). The process then
//! holds what the title has allocated, not the console's worst case.
//!
//! The pages are given back before the allocator hears of the free: until
//! then no other allocation can be handed their range, and one handed a
//! neighbouring range meanwhile commits its own pages again before its
//! caller has the address.
//!
//! On the console a freed range stays readable. A read or write of the
//! heap outside a live allocation (the title's after a free, or one of
//! ours of a buffer just released) faults here; the handler commits the
//! page and has the instruction run again, and the count is in the memory
//! line ([`figures`]).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};

use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_DECOMMIT, VirtualAlloc, VirtualFree};

/// The host's page.
const PAGE: usize = 4096;

/// The title's allocator object for the heap, 0 until [`arm`].
static ALLOCATOR: AtomicUsize = AtomicUsize::new(0);
/// The heap's reservation and the protection its pages are committed with,
/// zeros until [`reserved`].
static RANGE: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static PROTECT: AtomicUsize = AtomicUsize::new(0);
/// Live allocation record in the write-combined heap: `(length, interior bytes decommitted, commit_failed)`.
#[derive(Clone, Copy, Debug)]
struct LiveEntry {
    len: usize,
    decommitted: usize,
    /// True if eager `VirtualAlloc(MEM_COMMIT)` failed at allocation time (`02-larpcity #6784`).
    commit_failed: bool,
}

/// Live allocations by address.
static LIVE: Mutex<BTreeMap<usize, LiveEntry>> = Mutex::new(BTreeMap::new());
/// Set once [`decommit_owned`] has ever decommitted a live GPU-owned range on
/// AMD APU UMA (`17-revive` `8236357`). Keeps [`ensure_committed`] a single
/// relaxed atomic load on discrete GPUs.
static EVER_DECOMMITTED: AtomicBool = AtomicBool::new(false);
/// Bytes committed now and at most, pages committed by the handler, and
/// commits the host refused; then, since [`figures`] last took them, the
/// commits of [`allocated`], nanoseconds in them, the decommits of
/// [`freeing`] and nanoseconds in them (each under the live allocations'
/// lock, in every build).
static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const COMMITS: usize = 4;
const COMMIT_NS: usize = 5;
const DECOMMITS: usize = 6;
const DECOMMIT_NS: usize = 7;
/// Frames presented when [`figures`] last took the per-frame counts.
static FIGURES_FRAME: AtomicU64 = AtomicU64::new(0);

/// Bytes currently committed in the on-demand write-combined heap.
pub fn committed_bytes() -> usize {
    COUNTS[0].load(Relaxed) as usize
}

/// Lock-free snapshot of `(committed_live_bytes, kept_freed_bytes)` for `crate::memman`.
#[inline]
pub(crate) fn live_bytes() -> (u64, u64) {
    (COUNTS[0].load(Relaxed), KEPT_BYTES.load(Relaxed))
}

/// The detours on the allocator's entries are in place for the allocator
/// object at `allocator`: from now on the heap's reservation is not
/// committed. Call before the title runs.
pub fn arm(allocator: usize) {
    ALLOCATOR.store(allocator, Relaxed);
}

/// Whether a reservation with these arguments of `XMemVirtualAlloc` is the
/// heap's and is to be made without its commit.
pub fn on_demand(kind: u32, flags: u64, protect: u32) -> bool {
    ALLOCATOR.load(Relaxed) != 0 && crate::regions::is_wc_heap(kind, flags, protect)
}

/// The heap was reserved at `[base, base + len)`, its pages to be
/// committed with the host protection `protect`.
pub fn reserved(base: usize, len: usize, protect: u32) {
    PROTECT.store(protect as usize, Relaxed);
    RANGE[1].store(base + len, Relaxed);
    RANGE[0].store(base, Relaxed);
    install();
}

fn in_range(at: usize) -> bool {
    let base = RANGE[0].load(Relaxed);
    base != 0 && base <= at && at < RANGE[1].load(Relaxed)
}

fn live() -> std::sync::MutexGuard<'static, BTreeMap<usize, LiveEntry>> {
    LIVE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whole interior pages strictly inside `[at, at + len)` that no neighbouring
/// live allocation in `live` shares (`17-revive` `8236357`, GPL-3.0).
fn unshared_interior_pages(
    live: &BTreeMap<usize, LiveEntry>,
    at: usize,
    len: usize,
) -> Option<(usize, usize)> {
    let below = live.range(..at).next_back().map_or(0, |(&a, e)| a + e.len);
    let above = live
        .range((std::ops::Bound::Excluded(at), std::ops::Bound::Unbounded))
        .next()
        .map_or(usize::MAX, |(&a, _)| a);
    let from = at.next_multiple_of(PAGE).max(below.next_multiple_of(PAGE));
    let to = ((at + len) & !(PAGE - 1)).min(above & !(PAGE - 1));
    (from < to).then_some((from, to))
}

/// On AMD APU UMA: decommits the unshared interior pages of a live GPU-owned
/// allocation (`wcheap::create_ended`) that has no initial data and is not a
/// ring buffer so system RAM is not held twice (`17-revive` `8236357`, GPL-3.0).
pub(crate) fn decommit_owned(start: usize) {
    if start == 0 || !in_range(start) {
        return;
    }
    let mut live = live();
    let Some(&entry) = live.get(&start) else {
        return;
    };
    if entry.decommitted != 0 || entry.commit_failed {
        return;
    }
    let Some((from, to)) = unshared_interior_pages(&live, start, entry.len) else {
        return;
    };
    let bytes = to - from;
    // Wave B.5 (Wall V2-22): Skip tiny `< 64 KiB` allocations on discrete GPUs
    // so we reclaim 99% of multi-GB GPU-owned WC buffers without triggering
    // thousands of tiny 4 KiB TLB shootdowns.
    if bytes < (64 << 10) && !crate::host::uma_opt() {
        return;
    }
    let started = std::time::Instant::now();
    // SAFETY: whole interior pages of a live GPU-owned allocation in our heap
    // reservation that no neighbouring allocation shares.
    let ok = unsafe { VirtualFree(from as *mut _, bytes, MEM_DECOMMIT) } != 0;
    COUNTS[DECOMMIT_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    COUNTS[DECOMMITS].fetch_add(1, Relaxed);
    if !ok {
        return;
    }
    if keep_on() {
        kept().mark(from, to, false);
    }
    if let Some(entry) = live.get_mut(&start) {
        entry.decommitted = bytes;
    }
    COUNTS[0].fetch_sub(bytes as u64, Relaxed);
    EVER_DECOMMITTED.store(true, std::sync::atomic::Ordering::Release);
}

/// Ensures any live allocation overlapping `[start, start + len)` that was
/// previously decommitted by [`decommit_owned`] is re-committed before a CPU
/// lock or kernel write touches it (`17-revive` `8236357`, GPL-3.0).
///
/// Fast-path on discrete GPUs: a single relaxed atomic load returns immediately.
#[inline]
pub(crate) fn ensure_committed(start: usize, len: usize) {
    if !EVER_DECOMMITTED.load(Relaxed) || len == 0 || !in_range(start) {
        return;
    }
    let end = start.saturating_add(len).min(RANGE[1].load(Relaxed));
    if end <= start {
        return;
    }
    let mut live = live();
    let scan_start = live.range(..=start).next_back().map_or(start, |(&a, _)| a);
    let mut to_commit: Vec<(usize, usize, usize)> = Vec::new();
    for (&a, &entry) in live.range(scan_start..end) {
        if a + entry.len > start && entry.decommitted > 0 {
            to_commit.push((a, entry.len, entry.decommitted));
        }
    }
    if to_commit.is_empty() {
        return;
    }
    let protect = PROTECT.load(Relaxed) as u32;
    for (a, n, given) in to_commit {
        let from = a & !(PAGE - 1);
        let to = (a + n).next_multiple_of(PAGE);
        let started = std::time::Instant::now();
        // SAFETY: pages of the heap's reservation; committing committed pages is a no-op.
        let done = unsafe { VirtualAlloc(from as *const _, to - from, MEM_COMMIT, protect) };
        COUNTS[COMMIT_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        COUNTS[COMMITS].fetch_add(1, Relaxed);
        if done.is_null() {
            let err = std::io::Error::last_os_error();
            let _ = larp_core::commit::record_failure(
                larp_core::commit::Subsystem::WriteCombinedHeap,
                from,
                to - from,
                err.raw_os_error().unwrap_or(0),
            );
            COUNTS[3].fetch_add(1, Relaxed);
            continue;
        }
        if keep_on() {
            kept().mark(from, to, true);
        }
        if let Some(entry) = live.get_mut(&a) {
            entry.decommitted = 0;
        }
        let now = COUNTS[0].fetch_add(given as u64, Relaxed) + given as u64;
        COUNTS[1].fetch_max(now, Relaxed);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Recommit {
    Committed,
    Refused,
    Gone,
}

fn recommit_if_still_failed(
    live: &mut BTreeMap<usize, LiveEntry>,
    committed: &AtomicU64,
    peak: &AtomicU64,
    at: usize,
    len: usize,
    commit_fn: impl FnOnce(usize, usize) -> bool,
) -> Recommit {
    let Some(entry) = live.get_mut(&at) else {
        return Recommit::Gone;
    };
    if entry.len != len || !entry.commit_failed {
        return Recommit::Gone;
    }
    let (from, to) = (at & !(PAGE - 1), (at + len).next_multiple_of(PAGE));
    if !commit_fn(from, to - from) {
        return Recommit::Refused;
    }
    entry.commit_failed = false;
    let now = committed.fetch_add((to - from) as u64, Relaxed) + (to - from) as u64;
    peak.fetch_max(now, Relaxed);
    Recommit::Committed
}

fn refused_live_at(live: &BTreeMap<usize, LiveEntry>, at: usize) -> bool {
    live.range(..=at)
        .next_back()
        .is_some_and(|(&base, e)| e.commit_failed && at < base.saturating_add(e.len))
}

/// The allocator object `allocator` handed out `[at, at + len)`: its pages
/// are committed before the caller has the address. If eager commit fails under
/// Windows commit pressure (`02-larpcity #6784`), releases `LIVE` and retries
/// up to 3 times before removing `at` from `LIVE` and returning `false` so the
/// caller returns the block to the allocator and hands `0` to the title
/// (`72-kittygasm 7e0bafb`, `apps/larp` `hooks::wc_heap_alloc`).
#[must_use = "an address whose pages were refused must not reach the title"]
pub fn allocated(allocator: usize, at: usize, len: usize) -> bool {
    if at == 0 || allocator != ALLOCATOR.load(Relaxed) || !in_range(at) {
        return true;
    }
    let len = len.max(1);
    let Some(end) = at.checked_add(len).and_then(|e| e.checked_next_multiple_of(PAGE)) else {
        return true;
    };
    let (from, to) = (at & !(PAGE - 1), end);
    let protect = PROTECT.load(Relaxed) as u32;
    let keep = keep_on();
    {
        let mut live = live();
        live.insert(at, LiveEntry { len, decommitted: 0, commit_failed: false });
        if keep && kept_take(from, to) {
            let now = COUNTS[0].fetch_add((to - from) as u64, Relaxed) + (to - from) as u64;
            COUNTS[1].fetch_max(now, Relaxed);
            return true;
        }
        let started = std::time::Instant::now();
        // SAFETY: pages of the heap's reservation; committing a committed page
        // leaves it as it is.
        let done = unsafe { VirtualAlloc(from as *const _, to - from, MEM_COMMIT, protect) };
        COUNTS[COMMIT_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        COUNTS[COMMITS].fetch_add(1, Relaxed);
        if !done.is_null() {
            if keep {
                kept().mark(from, to, true);
            }
            let now = COUNTS[0].fetch_add((to - from) as u64, Relaxed) + (to - from) as u64;
            COUNTS[1].fetch_max(now, Relaxed);
            return true;
        }
        if let Some(entry) = live.get_mut(&at) {
            entry.commit_failed = true;
        }
    }

    // Unlocked retries (`02-larpcity #6784`) so concurrent frees/decommits can proceed and return commit.
    for delay_ms in [1u64, 2, 4] {
        std::thread::sleep(std::time::Duration::from_millis(delay_ms));
        let mut live = live();
        let outcome = recommit_if_still_failed(&mut live, &COUNTS[0], &COUNTS[1], at, len, |f, bytes| {
            let started = std::time::Instant::now();
            // SAFETY: pages of the heap's reservation still owned by this refused allocation.
            let done = unsafe { VirtualAlloc(f as *const _, bytes, MEM_COMMIT, protect) };
            COUNTS[COMMIT_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
            COUNTS[COMMITS].fetch_add(1, Relaxed);
            !done.is_null()
        });
        match outcome {
            Recommit::Committed => {
                if keep {
                    kept().mark(from, to, true);
                }
                return true;
            }
            Recommit::Gone => return true,
            Recommit::Refused => {}
        }
    }

    let error = std::io::Error::last_os_error();
    {
        // Only remove if this exact refused allocation is still live; if freed/reused
        // between dropping the retry lock and here, leave the newer entry intact.
        let mut live = live();
        if !live.get(&at).is_some_and(|e| e.len == len && e.commit_failed) {
            return true;
        }
        // Not live: kept, it would hold on to the pages its neighbours free (`72-kittygasm 7e0bafb`).
        live.remove(&at);
    }
    let _ = larp_core::commit::record_failure(
        larp_core::commit::Subsystem::WriteCombinedHeap,
        from,
        to - from,
        error.raw_os_error().unwrap_or(0),
    );
    COUNTS[3].fetch_add(1, Relaxed);
    if larp_core::commit::is_commitment_limit(&error) {
        let msg = larp_core::commit::format_limit_message(
            "write-combined heap",
            to - from,
            &error,
            larp_core::commit::system_commit_mib(),
        );
        tracing::error!(at = format_args!("{at:#x}"), len, "{msg}");
    } else {
        tracing::error!(
            at = format_args!("{at:#x}"),
            len,
            %error,
            "write-combined heap: an allocation's pages could not be committed after retries"
        );
    }
    false
}

/// The allocator object `allocator` is about to free the allocation at
/// `at`: the pages no live neighbour shares are given back.
pub fn freeing(allocator: usize, at: usize) {
    if at == 0 || allocator != ALLOCATOR.load(Relaxed) || !in_range(at) {
        return;
    }
    let mut live = live();
    let Some(entry) = live.remove(&at) else {
        return;
    };
    let len = entry.len;
    let below = live.range(..at).next_back().map_or(0, |(&a, e)| a + e.len);
    let above = live.range(at..).next().map_or(usize::MAX, |(&a, _)| a);
    let from = (at & !(PAGE - 1)).max(below.next_multiple_of(PAGE));
    let to = (at + len).next_multiple_of(PAGE).min(above & !(PAGE - 1));
    // Only subtract pages that were actually committed (`!entry.commit_failed`).
    if !entry.commit_failed {
        let still_counted = ((at + len).next_multiple_of(PAGE) - (at & !(PAGE - 1))).saturating_sub(entry.decommitted);
        COUNTS[0].fetch_sub(still_counted as u64, Relaxed);
    }
    if from < to {
        if keep_on() && !entry.commit_failed {
            keep_range(&live, from, to);
            return;
        }
        let started = std::time::Instant::now();
        // SAFETY: whole pages of the heap's reservation that no live
        // allocation reaches; the allocator has not freed the range yet,
        // so none is handed it meanwhile.
        unsafe { VirtualFree(from as *mut _, to - from, MEM_DECOMMIT) };
        COUNTS[DECOMMIT_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        COUNTS[DECOMMITS].fetch_add(1, Relaxed);
    }
}

/// Bytes of the heap committed for live allocations now and at most (a
/// page two allocations share counted for each), pages the handler
/// committed for an access outside a live allocation, and commits the host
/// refused; then per frame since the last call, commits, milliseconds in
/// them, decommits and milliseconds in them. `None` while the heap is the
/// title's own commit.
pub(crate) fn figures() -> Option<([u64; 4], [f64; 4])> {
    if RANGE[0].load(Relaxed) == 0 {
        return None;
    }
    let now = crate::queue::presented();
    let frames = now.saturating_sub(FIGURES_FRAME.swap(now, Relaxed)).max(1) as f64;
    let per_frame = [COMMITS, COMMIT_NS, DECOMMITS, DECOMMIT_NS].map(|i| {
        let n = COUNTS[i].swap(0, Relaxed) as f64 / frames;
        if i == COMMIT_NS || i == DECOMMIT_NS { n / 1e6 } else { n }
    });
    Some((std::array::from_fn(|i| COUNTS[i].load(Relaxed)), per_frame))
}

/// Installs the handler for an access of the heap outside a live
/// allocation, once.
fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn outside(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let (what, at) = (r.ExceptionInformation[0], r.ExceptionInformation[1]);
        if what > 1 || !in_range(at) {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let page = at & !(PAGE - 1);
        // SAFETY: a page of the heap's reservation. No lock is taken: a
        // free giving the same page back at this moment leaves it to fault
        // once more.
        if unsafe { VirtualAlloc(page as *const _, PAGE, MEM_COMMIT, PROTECT.load(Relaxed) as u32) }.is_null() {
            let code = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            let _ = larp_core::commit::record_failure(
                larp_core::commit::Subsystem::WriteCombinedFault,
                page,
                PAGE,
                code,
            );
            return EXCEPTION_CONTINUE_SEARCH;
        }
        if COUNTS[2].fetch_add(1, Relaxed) < 8 {
            let from_refused = LIVE.try_lock().ok().is_some_and(|live| refused_live_at(&live, at));
            if from_refused {
                tracing::warn!(
                    at = format_args!("{at:#x}"),
                    code = format_args!("{:#x}", r.ExceptionAddress as usize),
                    write = what == 1,
                    "write-combined heap: a page of an uncommitted live allocation was committed on fault"
                );
            } else {
                tracing::warn!(
                    at = format_args!("{at:#x}"),
                    code = format_args!("{:#x}", r.ExceptionAddress as usize),
                    write = what == 1,
                    "write-combined heap: an access outside a live allocation, its page committed"
                );
            }
        }
        EXCEPTION_CONTINUE_EXECUTION
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: a handler that reads the record it is given and commits
    // memory of ours.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(outside));
    });
}

// ---- `LARP_WC_KEEP` (default ON; set `0`/`off` to disable) ------------------
// Keeps up to `LARP_WC_KEEP_MB` (default 256 MiB) of freed write-combined pages
// committed in a FIFO cache under the `LIVE` lock so rapid alloc/free churn
// avoids repeated `VirtualAlloc`/`VirtualFree` syscalls and TLB shootdowns.

fn keep_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let v = std::env::var("LARP_WC_KEEP").unwrap_or_default();
        let on = match v.trim().to_ascii_lowercase().as_str() {
            "" | "1" | "on" | "true" => true,
            "0" | "off" | "false" | "no" => false,
            other => {
                tracing::warn!(value = other, "LARP_WC_KEEP: 0 or 1; defaulting to on");
                true
            }
        };
        if on {
            tracing::info!(
                budget_mb = keep_budget() >> 20,
                "write-combined heap (LARP_WC_KEEP=1): keeping freed pages committed up to budget"
            );
        }
        on
    })
}

fn keep_budget() -> usize {
    static BUDGET: OnceLock<usize> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        std::env::var("LARP_WC_KEEP_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(256)
            .min(1 << 16)
            << 20
    })
}

struct Kept {
    bits: Vec<u64>,
    /// `start -> (end, monotonic_seq_age, kept_at_secs)`.
    ranges: BTreeMap<usize, (usize, u64, u32)>,
    ages: BTreeSet<(u64, usize)>,
    bytes: usize,
    next: u64,
}

static KEPT: Mutex<Kept> = Mutex::new(Kept {
    bits: Vec::new(),
    ranges: BTreeMap::new(),
    ages: BTreeSet::new(),
    bytes: 0,
    next: 0,
});

/// Lock-free mirror of `KEPT.bytes` updated after each global `KEPT` mutation.
static KEPT_BYTES: AtomicU64 = AtomicU64::new(0);

fn kept() -> std::sync::MutexGuard<'static, Kept> {
    KEPT.lock().unwrap_or_else(|e| e.into_inner())
}

impl Kept {
    fn pages_in(&mut self, base: usize, end: usize, from: usize, to: usize) -> std::ops::Range<usize> {
        if self.bits.is_empty() && end > base {
            let n = (end - base) / PAGE;
            self.bits = vec![0; n.div_ceil(64)];
        }
        let most = self.bits.len() * 64;
        (from.saturating_sub(base) / PAGE).min(most)..(to.saturating_sub(base) / PAGE).min(most)
    }

    fn pages(&mut self, from: usize, to: usize) -> std::ops::Range<usize> {
        let base = RANGE[0].load(Relaxed);
        let end = RANGE[1].load(Relaxed);
        self.pages_in(base, end, from, to)
    }

    fn mark(&mut self, from: usize, to: usize, on: bool) {
        for i in self.pages(from, to) {
            if on {
                self.bits[i / 64] |= 1 << (i % 64);
            } else {
                self.bits[i / 64] &= !(1 << (i % 64));
            }
        }
    }

    fn all(&mut self, from: usize, to: usize) -> bool {
        let pages = self.pages(from, to);
        pages.len() == (to - from) / PAGE && pages.into_iter().all(|i| (self.bits[i / 64] >> (i % 64)) & 1 != 0)
    }

    fn insert(&mut self, start: usize, end: usize, age: u64, kept_s: u32) {
        self.ranges.insert(start, (end, age, kept_s));
        self.ages.insert((age, start));
        self.bytes += end - start;
    }

    fn take(&mut self, from: usize, to: usize) {
        let mut hit: Vec<(usize, usize, u64, u32)> = Vec::new();
        if let Some((&s, &(e, age, kept_s))) = self.ranges.range(..from).next_back()
            && e > from
        {
            hit.push((s, e, age, kept_s));
        }
        hit.extend(self.ranges.range(from..to).map(|(&s, &(e, age, kept_s))| (s, e, age, kept_s)));
        for (s, e, age, kept_s) in hit {
            self.ranges.remove(&s);
            self.ages.remove(&(age, s));
            self.bytes -= e - s;
            if s < from {
                self.insert(s, from, age, kept_s);
            }
            if e > to {
                self.insert(to, e, age, kept_s);
            }
        }
    }

    fn keep_at(&mut self, from: usize, to: usize, now_s: u32) {
        self.take(from, to);
        let age = self.next;
        self.next += 1;
        self.insert(from, to, age, now_s);
    }

    fn keep(&mut self, from: usize, to: usize) {
        self.keep_at(from, to, crate::memman::now_s());
    }

    fn oldest(&mut self) -> Option<(usize, usize)> {
        let &(age, start) = self.ages.iter().next()?;
        self.ages.remove(&(age, start));
        let (end, _, _) = self.ranges.remove(&start)?;
        self.bytes -= end - start;
        Some((start, end))
    }

    /// Pops the oldest kept range (or its page-aligned prefix) only when `self.bytes > target_budget`
    /// and the range has been idle for at least `min_age_s` seconds, splitting a large slab so
    /// retained bytes never dip below `target_budget`.
    fn oldest_if_aged(&mut self, target_budget: usize, min_age_s: u32, now_s: u32) -> Option<(usize, usize)> {
        if self.bytes <= target_budget {
            return None;
        }
        let &(age, start) = self.ages.iter().next()?;
        let &(end, _, kept_s) = self.ranges.get(&start)?;
        if now_s.saturating_sub(kept_s) < min_age_s {
            return None;
        }
        self.ages.remove(&(age, start));
        self.ranges.remove(&start);
        self.bytes -= end - start;
        if self.bytes < target_budget {
            let keep_back = (target_budget - self.bytes).next_multiple_of(PAGE);
            if end - start > keep_back {
                let evict_end = end - keep_back;
                self.insert(evict_end, end, age, kept_s);
                return Some((start, evict_end));
            }
            self.insert(start, end, age, kept_s);
            return None;
        }
        Some((start, end))
    }
}

fn kept_take(from: usize, to: usize) -> bool {
    let mut k = kept();
    k.take(from, to);
    KEPT_BYTES.store(k.bytes as u64, Relaxed);
    k.all(from, to)
}

fn keep_range(live: &BTreeMap<usize, LiveEntry>, from: usize, to: usize) {
    let budget = keep_budget();
    let mut k = kept();
    k.keep(from, to);
    while k.bytes > budget {
        let Some((s, e)) = k.oldest() else { break };
        KEPT_BYTES.store(k.bytes as u64, Relaxed);
        if live.range(..e).next_back().is_some_and(|(&a, e)| (a + e.len).next_multiple_of(PAGE) > s) {
            tracing::error!(
                start = format_args!("{s:#x}"),
                end = format_args!("{e:#x}"),
                "write-combined keep (LARP_WC_KEEP=1): kept range overlapped live allocation; left committed"
            );
            continue;
        }
        let started = std::time::Instant::now();
        // SAFETY: whole pages of the heap's reservation outside all live allocations (checked under `live` lock).
        unsafe { VirtualFree(s as *mut _, e - s, MEM_DECOMMIT) };
        COUNTS[DECOMMIT_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        COUNTS[DECOMMITS].fetch_add(1, Relaxed);
        k.mark(s, e, false);
    }
    KEPT_BYTES.store(k.bytes as u64, Relaxed);
}

/// Decommits oldest kept write-combined pages down to `target_budget` bytes
/// under OS memory pressure (`crate::memman`), returning bytes released.
/// Releases `live()`/`kept()` locks between ranges and respects `max_bytes`
/// and `budget` so title threads never block behind a `VirtualFree` storm.
pub(crate) fn ram_trim_keep(target_budget: usize, max_bytes: u64, budget: std::time::Duration) -> u64 {
    if !keep_on() || RANGE[0].load(Relaxed) == 0 || max_bytes == 0 {
        return 0;
    }
    let t0 = std::time::Instant::now();
    let mut released = 0u64;
    while released < max_bytes && t0.elapsed() < budget {
        let live = live();
        let mut k = kept();
        if k.bytes <= target_budget {
            break;
        }
        let Some((s, e)) = k.oldest() else { break };
        KEPT_BYTES.store(k.bytes as u64, Relaxed);
        if live.range(..e).next_back().is_some_and(|(&a, e)| (a + e.len).next_multiple_of(PAGE) > s) {
            tracing::error!(
                start = format_args!("{s:#x}"),
                end = format_args!("{e:#x}"),
                "write-combined keep (LARP_WC_KEEP=1): kept range overlapped live allocation during ram_trim_keep; left committed"
            );
            continue;
        }
        let started = std::time::Instant::now();
        // SAFETY: whole pages of the heap's reservation outside all live allocations (checked under `live` lock).
        unsafe { VirtualFree(s as *mut _, e - s, MEM_DECOMMIT) };
        COUNTS[DECOMMIT_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        COUNTS[DECOMMITS].fetch_add(1, Relaxed);
        k.mark(s, e, false);
        released += (e - s) as u64;
    }
    released
}

/// Like [`ram_trim_keep`], but only decommits kept ranges idle for at least
/// `min_age_s` seconds and splits oversized slabs so the `target_budget` warm
/// headroom floor is strictly preserved (`crate::memman` soft-LRU budgeter).
pub(crate) fn ram_trim_keep_aged(
    target_budget: usize,
    min_age_s: u32,
    max_bytes: u64,
    budget: std::time::Duration,
) -> u64 {
    if !keep_on() || RANGE[0].load(Relaxed) == 0 || max_bytes == 0 {
        return 0;
    }
    if KEPT_BYTES.load(Relaxed) as usize <= target_budget {
        return 0;
    }
    let now_s = crate::memman::now_s();
    let t0 = std::time::Instant::now();
    let mut released = 0u64;
    while released < max_bytes && t0.elapsed() < budget {
        let live = live();
        let mut k = kept();
        let Some((s, e)) = k.oldest_if_aged(target_budget, min_age_s, now_s) else {
            break;
        };
        KEPT_BYTES.store(k.bytes as u64, Relaxed);
        if live.range(..e).next_back().is_some_and(|(&a, e)| (a + e.len).next_multiple_of(PAGE) > s) {
            tracing::error!(
                start = format_args!("{s:#x}"),
                end = format_args!("{e:#x}"),
                "write-combined keep (LARP_WC_KEEP=1): kept range overlapped live allocation during ram_trim_keep_aged; left committed"
            );
            continue;
        }
        let started = std::time::Instant::now();
        // SAFETY: whole pages of the heap's reservation outside all live allocations (checked under `live` lock).
        unsafe { VirtualFree(s as *mut _, e - s, MEM_DECOMMIT) };
        COUNTS[DECOMMIT_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        COUNTS[DECOMMITS].fetch_add(1, Relaxed);
        k.mark(s, e, false);
        released += (e - s) as u64;
    }
    released
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kept_splits_and_evicts_oldest_first() {
        let mut k = Kept { bits: Vec::new(), ranges: BTreeMap::new(), ages: BTreeSet::new(), bytes: 0, next: 0 };
        k.keep(0x1000, 0x5000); // age 0, 16 KiB
        k.keep(0x8000, 0xa000); // age 1, 8 KiB
        assert_eq!(k.bytes, 0x6000);
        // Take middle slice out of first kept range: leaves two fragments keeping age 0.
        k.take(0x2000, 0x4000);
        assert_eq!(k.bytes, 0x4000);
        assert_eq!(k.oldest(), Some((0x1000, 0x2000)));
        assert_eq!(k.oldest(), Some((0x4000, 0x5000)));
        assert_eq!(k.oldest(), Some((0x8000, 0xa000)));
        assert_eq!(k.oldest(), None);
        assert_eq!(k.bytes, 0);
    }

    #[test]
    fn kept_oldest_if_aged_respects_idle_age_and_warm_floor_split() {
        let mut k = Kept { bits: Vec::new(), ranges: BTreeMap::new(), ages: BTreeSet::new(), bytes: 0, next: 0 };
        k.keep_at(0x10_0000, 0x10_8000, 10); // 32 KiB, kept at t=10s
        k.keep_at(0x20_0000, 0x20_4000, 22); // 16 KiB, kept at t=22s (total 48 KiB)
        // Too young at t=19s (age 9 < 10).
        assert_eq!(k.oldest_if_aged(0x4000, 10, 19), None);
        assert_eq!(k.bytes, 0xC000);
        // At t=25s with floor 32 KiB (0x8000), splits the 32 KiB slab to evict only 16 KiB prefix.
        assert_eq!(k.oldest_if_aged(0x8000, 10, 25), Some((0x10_0000, 0x10_4000)));
        assert_eq!(k.bytes, 0x8000);
        assert_eq!(k.oldest_if_aged(0x8000, 10, 25), None);
        // Lower floor to 8 KiB at t=25s: remaining 16 KiB at t=10s is aged, 16 KiB at t=22s is still fresh!
        assert_eq!(k.oldest_if_aged(0x2000, 10, 25), Some((0x10_4000, 0x10_8000)));
        assert_eq!(k.oldest_if_aged(0x2000, 10, 25), None);
        // At t=32s, the second entry ages out and splits down to the 8 KiB floor.
        assert_eq!(k.oldest_if_aged(0x2000, 10, 32), Some((0x20_0000, 0x20_2000)));
        assert_eq!(k.bytes, 0x2000);
    }

    #[test]
    fn unshared_interior_pages_excludes_partial_and_neighbor_pages() {
        let mut m = BTreeMap::new();
        let entry = |len| LiveEntry { len, decommitted: 0, commit_failed: false };
        m.insert(0x1000, entry(0x800)); // below neighbor ending at 0x1800
        m.insert(0x1800, entry(0x3000)); // [0x1800, 0x4800) -> interior [0x2000, 0x4000)
        m.insert(0x4800, entry(0x1000)); // above neighbor starting at 0x4800
        assert_eq!(unshared_interior_pages(&m, 0x1800, 0x3000), Some((0x2000, 0x4000)));
        assert_eq!(unshared_interior_pages(&m, 0x1000, 0x800), None);
        // Page-aligned allocation gets all its own pages.
        m.insert(0x10000, entry(0x4000));
        assert_eq!(unshared_interior_pages(&m, 0x10000, 0x4000), Some((0x10000, 0x14000)));
    }

    #[test]
    fn recommit_retry_only_commits_matching_refused_allocation() {
        let mut m = BTreeMap::new();
        let committed = AtomicU64::new(0);
        let peak = AtomicU64::new(0);
        let a = 0x40000;
        m.insert(a, LiveEntry { len: 64, decommitted: 0, commit_failed: true });
        assert!(refused_live_at(&m, a + 32));
        assert!(!refused_live_at(&m, a + 64));
        assert_eq!(recommit_if_still_failed(&mut m, &committed, &peak, a, 64, |_, _| false), Recommit::Refused);
        assert_eq!(recommit_if_still_failed(&mut m, &committed, &peak, a, 128, |_, _| true), Recommit::Gone);
        assert_eq!(recommit_if_still_failed(&mut m, &committed, &peak, a, 64, |_, _| true), Recommit::Committed);
        assert!(!m[&a].commit_failed);
        assert_eq!(committed.load(Relaxed), PAGE as u64);
        assert_eq!(recommit_if_still_failed(&mut m, &committed, &peak, a, 64, |_, _| true), Recommit::Gone);
    }

    #[test]
    fn refused_allocation_rolls_back_live_entry_and_leaves_neighbor_intact() {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};

        struct Cleanup(usize);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                RANGE[0].store(0, Relaxed);
                RANGE[1].store(0, Relaxed);
                ALLOCATOR.store(0, Relaxed);
                PROTECT.store(0, Relaxed);
                live().clear();
                {
                    let mut k = kept();
                    k.bits.clear();
                    k.ranges.clear();
                    k.ages.clear();
                    k.bytes = 0;
                    k.next = 0;
                    KEPT_BYTES.store(0, Relaxed);
                }
                // SAFETY: reservation created by this test, globals cleared above.
                let freed = unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
                if !std::thread::panicking() {
                    assert_ne!(freed, 0);
                }
            }
        }

        const HEAP: usize = 0x1234;
        // Protection 0 forces VirtualAlloc(MEM_COMMIT) to fail without exhausting system commit.
        const REFUSED: usize = 0;
        // SAFETY: fresh 4-page reservation owned exclusively by this test.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        let _cleanup = Cleanup(base);
        arm(HEAP);
        reserved(base, 4 * PAGE, PAGE_READWRITE);
        let committed_before = COUNTS[0].load(Relaxed);
        let refused_before = COUNTS[3].load(Relaxed);

        // Null pointer, another allocator, and out-of-range addresses pass through as true.
        assert!(allocated(HEAP, 0, 64));
        assert!(allocated(HEAP + 1, base, 64));
        assert!(allocated(HEAP, base + 4 * PAGE, 64));
        assert!(live().is_empty());

        // Granted allocation is live and writable.
        assert!(allocated(HEAP, base, 64));
        // SAFETY: live committed page.
        unsafe { (base as *mut u64).write_volatile(7) };

        // Terminal refusal returns false, counts the refusal, removes from live, and leaves neighbor intact.
        PROTECT.store(REFUSED, Relaxed);
        assert!(!allocated(HEAP, base + 64, 2 * PAGE));
        assert_eq!(COUNTS[3].load(Relaxed), refused_before + 1);
        assert_eq!(COUNTS[0].load(Relaxed), committed_before + PAGE as u64);
        {
            let l = live();
            assert_eq!(l.keys().copied().collect::<Vec<_>>(), [base]);
            assert!(!refused_live_at(&l, base + 64));
        }
        // SAFETY: neighbor allocation remains live and committed.
        assert_eq!(unsafe { (base as *const u64).read_volatile() }, 7);

        // Once commits succeed again, the same range allocates and frees cleanly.
        PROTECT.store(PAGE_READWRITE as usize, Relaxed);
        assert!(allocated(HEAP, base + 64, 2 * PAGE));
        // SAFETY: tail page of the newly committed allocation.
        unsafe { ((base + 2 * PAGE) as *mut u64).write_volatile(9) };
        assert_eq!(unsafe { ((base + 2 * PAGE) as *const u64).read_volatile() }, 9);
        freeing(HEAP, base + 64);
        freeing(HEAP, base);
        assert!(live().is_empty());
        assert_eq!(COUNTS[0].load(Relaxed), committed_before);
    }
}
