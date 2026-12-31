//! Host copies of memory the GPU owns outside the title's alias pool
//! (`crate::shadow`'s owned copies), placed in shared 16 MiB `ALLOW_ONLY_BUFFERS`
//! heaps (`02-larpcity` `134918fa`, #6276).
//!
//! Eliminates hundreds of synchronous 1–3 ms WDDM `CreateCommittedResource` calls
//! on render/world-entry bursts for owned copies in `(48 KiB ..= 1 MiB]`.
//! Each placed copy holds its heap via `crate::poolheap::hold`; the heap replaced
//! on rollover is dropped **outside** [`SLABS`]'s mutex (#6276) so driver release
//! waits never stall concurrent allocations. Total heap bytes stay strictly bounded
//! by `<= 2 * live + SLACK + HEAP`; past that bound, copies fall back cleanly to
//! committed buffers until earlier copies drop.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{
    AtomicBool, AtomicU32, AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, ID3D12Heap, ID3D12Resource,
};
use windows::core::{GUID, HRESULT, IUnknown, IUnknown_Vtbl, Interface};

/// The bytes of a heap (discrete `>= 9 GiB` default: 16 MiB; UMA or `< 9 GiB` discrete: 4 MiB).
const HEAP: u64 = 16 << 20;
const HEAP_SMALL: u64 = 4 << 20;
/// Discrete VRAM budget threshold below which owned-copy slabs shrink to 4 MiB (`W6A-16`).
const SMALL_VRAM_UNDER: u64 = 9 << 30;
/// Maximum discrete VRAM budget for [`LocalRoom`] headroom-based placement
/// (`8.5 GiB`, matching `poolheap`/`heaps`/`shadow`; covers `6–8 GB` cards while
/// leaving `> 8.5 GiB` GPUs untouched).
const LOCAL_ROOM_MAX_VRAM: u64 = 8_704 << 20;
/// DXGI headroom margin required to keep new local buffer slabs on `<= 8.5 GiB`
/// discrete GPUs while `cardmem::over_target()` is latched (`20-tequila 029679d3`).
const LOCAL_ROOM_MARGIN: u64 = 768 << 20;
/// Maximum age of a DXGI sample used by [`LocalRoom`] (`20-tequila 029679d3`).
const LOCAL_ROOM_LOOK_MS: u64 = 50;
/// Transient window heap size (`RAVANA_WINDOWS_APART`, `46-ravana`): 4 MiB keeps
/// short-lived staging/transfer windows out of the long-lived 16 MiB buffer slabs.
const WINDOW_HEAP: u64 = 4 << 20;
const WINDOW_SLACK: u64 = 8 << 20;
/// Default PC heap size on `> 16 GiB` RAM vs `<= 16 GiB` RAM (`46-ravana`).
const PC_HEAP_LARGE: u64 = 64 << 20;
const PC_HEAP_SMALL: u64 = 32 << 20;
const SMALL_RAM_CEILING: u64 = 16 << 30;
/// The largest copy placed: one heap holds 16 of them at least.
pub(crate) const LARGEST: u64 = 1 << 20;
/// A buffer's placement alignment.
const ALIGN: u64 = 1 << 16;
/// What the heaps kept may hold past twice the copies alive (discrete: 64 MiB; tight/UMA: 16 MiB).
const SLACK: u64 = 64 << 20;
const TIGHT_SLACK: u64 = 16 << 20;

/// Selects the owned-copy slab size (`W6A-16`): `4 MiB` on UMA or discrete GPUs
/// whose non-zero VRAM budget is `< 9 GiB`, keeping `16 MiB` on `>= 9 GiB` GPUs
/// and when `budget == 0` (unknown / before first DXGI query / unit tests).
#[inline]
fn heap_bytes_for(is_uma: bool, budget: u64) -> u64 {
    if is_uma || (budget > 0 && budget < SMALL_VRAM_UNDER) { HEAP_SMALL } else { HEAP }
}

#[inline]
fn heap_bytes() -> u64 {
    let budget = crate::cardmem::cached_figures()
        .map(|f| f.budget)
        .filter(|&b| b > 0)
        .or_else(crate::cardmem::asked_budget)
        .unwrap_or(0);
    heap_bytes_for(crate::host::uma_opt(), budget)
}

#[inline]
fn slack_bytes() -> u64 {
    if crate::host::uma_opt() || crate::cardmem::tight_budget() { TIGHT_SLACK } else { SLACK }
}

/// Tracks actual DXGI headroom for `<= 8.5 GiB` discrete GPUs (`20-tequila 029679d3`):
/// while `cardmem::over_target()` latches to trim caches, new local buffer slabs stay
/// on-card as long as `>= 768 MiB` DXGI headroom remains after counting bytes allocated
/// since the last sample (`<= 50 ms` old) and WDDM has not evicted memory off-card.
/// Larger discrete GPUs (`> 8.5 GiB`) and UMA adapters are untouched.
#[derive(Clone, Copy, Debug, Default)]
struct LocalRoom {
    looked_ms: Option<u64>,
    used: u64,
    budget: u64,
    local_at_look: u64,
    moved_off: u64,
}

impl LocalRoom {
    const fn new() -> Self {
        Self {
            looked_ms: None,
            used: 0,
            budget: 0,
            local_at_look: 0,
            moved_off: 0,
        }
    }

    #[inline]
    const fn eligible(is_uma: bool, budget: u64) -> bool {
        !is_uma && budget > 0 && budget <= LOCAL_ROOM_MAX_VRAM
    }

    #[inline]
    fn refresh_due(&self, now_ms: u64, is_uma: bool, budget_hint: u64) -> bool {
        if !Self::eligible(is_uma, budget_hint) {
            return false;
        }
        self.looked_ms
            .is_none_or(|at| now_ms.saturating_sub(at) >= LOCAL_ROOM_LOOK_MS)
    }

    fn record(
        &mut self,
        now_ms: u64,
        is_uma: bool,
        sample: Option<(u64, u64)>,
        local_now: u64,
        moved_off: u64,
    ) {
        self.looked_ms = Some(now_ms);
        self.moved_off = moved_off;
        let Some((used, budget)) = sample.filter(|&(_, b)| Self::eligible(is_uma, b)) else {
            self.used = 0;
            self.budget = 0;
            self.local_at_look = 0;
            return;
        };
        self.used = used;
        self.budget = budget;
        self.local_at_look = local_now;
    }

    /// Whether placing one more `heap_sz` local slab leaves `>= 768 MiB` DXGI headroom.
    /// Freed slabs since the sample are NOT credited until Windows reports them.
    fn fits(&self, now_ms: u64, is_uma: bool, local_now: u64, moved_off: u64, heap_sz: u64) -> bool {
        if !Self::eligible(is_uma, self.budget) || self.moved_off > 0 || moved_off > 0 {
            return false;
        }
        let Some(at) = self.looked_ms else {
            return false;
        };
        if now_ms.saturating_sub(at) > LOCAL_ROOM_LOOK_MS {
            return false;
        }
        let grown = local_now.saturating_sub(self.local_at_look);
        let projected = self.used.saturating_add(grown).saturating_add(heap_sz);
        projected.saturating_add(LOCAL_ROOM_MARGIN) <= self.budget
    }
}

#[inline]
const fn should_block_for_tight_over(tight_over: bool, local_room_ok: bool) -> bool {
    tight_over && !local_room_ok
}

static LOCAL_ROOM: Mutex<LocalRoom> = Mutex::new(LocalRoom::new());
/// Monotonically accumulated slab bytes created via [`make_sized_with`] so freed
/// slabs (which may still be queued or uncollected by WDDM) never cancel out new
/// allocations within [`LOCAL_ROOM_LOOK_MS`] (`20-tequila 029679d3`).
static LOCAL_ALLOCATED: AtomicU64 = AtomicU64::new(0);
static LOCAL_IN_FLIGHT: AtomicU64 = AtomicU64::new(0);

struct LocalInFlight(u64);

impl Drop for LocalInFlight {
    fn drop(&mut self) {
        LOCAL_IN_FLIGHT.fetch_sub(self.0, Relaxed);
    }
}

#[inline]
fn local_allocated_bytes() -> u64 {
    LOCAL_ALLOCATED
        .load(Relaxed)
        .saturating_add(LOCAL_IN_FLIGHT.load(Relaxed))
}

#[inline]
const fn should_drop_slab_sync(over_budget: bool, commit_critical: bool, device_lost: bool) -> bool {
    over_budget || commit_critical || device_lost
}

#[inline]
fn slab_vram_short() -> bool {
    let over_budget = crate::cardmem::cached_figures().is_some_and(|f| f.over_budget());
    let commit_critical =
        crate::commit_pressure::current() >= crate::commit_pressure::CommitPressure::Critical;
    let device_lost = crate::heaps::device_lost();
    should_drop_slab_sync(over_budget, commit_critical, device_lost)
}

/// Drops an already-settled slab heap strictly outside pool locks when VRAM or
/// commit is short (`20-tequila 278bccfa`), bypassing `larp-reaper`'s coalesce
/// queue so WDDM reclaims memory immediately; otherwise offloads to `larp-reaper`.
#[inline]
fn reap_slab<T: Send + 'static>(heap: T) {
    if slab_vram_short() {
        drop(heap);
    } else {
        crate::host::reap_now(0, heap);
    }
}

fn try_admit_local_room(heap_sz: u64) -> Option<LocalInFlight> {
    let is_uma = crate::host::uma_opt() || crate::host::is_uma_if_ready();
    let budget_hint = crate::cardmem::cached_figures()
        .map(|f| f.budget)
        .filter(|&b| b > 0)
        .or_else(crate::cardmem::asked_budget)
        .unwrap_or(0);
    if !LocalRoom::eligible(is_uma, budget_hint) || crate::movedoff::moved_bytes() > 0 {
        return None;
    }
    let now_ms = crate::host::now_ms();
    let need_refresh = {
        let lr = LOCAL_ROOM.lock().unwrap_or_else(|e| e.into_inner());
        lr.refresh_due(now_ms, is_uma, budget_hint)
    };
    if need_refresh {
        let sample = crate::cardmem::figures()
            .filter(|f| f.budget > 0)
            .map(|f| (f.used, f.budget));
        let moved_now = crate::movedoff::moved_bytes();
        let mut lr = LOCAL_ROOM.lock().unwrap_or_else(|e| e.into_inner());
        if lr.refresh_due(now_ms, is_uma, budget_hint) {
            lr.record(now_ms, is_uma, sample, local_allocated_bytes(), moved_now);
        }
    }
    let lr = LOCAL_ROOM.lock().unwrap_or_else(|e| e.into_inner());
    let moved_now = crate::movedoff::moved_bytes();
    if lr.fits(now_ms, is_uma, local_allocated_bytes(), moved_now, heap_sz) {
        LOCAL_IN_FLIGHT.fetch_add(heap_sz, Relaxed);
        Some(LocalInFlight(heap_sz))
    } else {
        None
    }
}

/// Whether transient short-lived window buffers use their own dedicated 4 MiB
/// slab pool (`RAVANA_WINDOWS_APART`, default ON unless `0`).
#[inline(always)]
pub(crate) const fn windows_apart_enabled() -> bool {
    true
}

#[cfg(test)]
fn parse_bool_default_on(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// Computes the PC-side heap block size (`46-ravana`): `<= 16 GiB` total RAM
/// (or UMA) uses `32 MiB` heaps instead of `64 MiB` to curb commit spikes,
/// with optional `RAVANA_PC_HEAP_MB` override clamped to `[16, 128]` MiB.
pub(crate) fn pc_heap_bytes_for(total_ram: u64, is_uma: bool, override_mb: Option<u64>) -> u64 {
    if let Some(mb) = override_mb.filter(|&v| v > 0) {
        return (mb.clamp(16, 128)) << 20;
    }
    if is_uma || (total_ram > 0 && total_ram <= SMALL_RAM_CEILING) {
        PC_HEAP_SMALL
    } else {
        PC_HEAP_LARGE
    }
}

/// Active PC-side heap size for memory/staging pool sizing (`<= 16 GiB` -> `32 MiB`).
#[allow(dead_code)]
pub(crate) fn pc_heap_bytes() -> u64 {
    static SIZE: OnceLock<u64> = OnceLock::new();
    *SIZE.get_or_init(|| {
        let override_mb = std::env::var("RAVANA_PC_HEAP_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok());
        let total_ram = crate::host::total_physical_ram().unwrap_or(0);
        let is_uma = crate::host::uma_opt() || crate::host::is_uma_if_ready();
        let bytes = pc_heap_bytes_for(total_ram, is_uma, override_mb);
        if bytes != PC_HEAP_LARGE {
            tracing::info!(
                heap_mb = bytes >> 20,
                total_ram_mb = total_ram >> 20,
                is_uma,
                "ownedslab: using smaller PC heap block size (RAVANA <= 16 GiB / UMA)"
            );
        }
        bytes
    })
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_OWNED_SLABS")
                .ok()
                .as_deref()
                .map(str::trim)
                .map(str::to_ascii_lowercase)
                .as_deref(),
            Some("0" | "false" | "off" | "no")
        )
    })
}

/// The bytes of copies placed and alive, reserved (including in-flight
/// `CreateHeap` calls), and of published heaps kept.
#[derive(Default)]
struct Counts {
    live: AtomicU64,
    reserved: AtomicU64,
    kept: AtomicU64,
}

static COUNTS: Counts = Counts {
    live: AtomicU64::new(0),
    reserved: AtomicU64::new(0),
    kept: AtomicU64::new(0),
};

/// Stage-0 read-only observability counters `(live_bytes, reserved_bytes)` for `Pool::Copies`.
#[inline]
pub(crate) fn stage0_bytes() -> (u64, u64) {
    (COUNTS.live.load(Relaxed), COUNTS.reserved.load(Relaxed))
}

/// A heap's share of `Counts::reserved` / `Counts::kept`, given back when the
/// last copy in it and the heap's turn in its pool are over.
struct Book {
    counts: &'static Counts,
    heap_bytes: u64,
    published: bool,
}

impl Drop for Book {
    fn drop(&mut self) {
        self.counts.reserved.fetch_sub(self.heap_bytes, Relaxed);
        if self.published {
            self.counts.kept.fetch_sub(self.heap_bytes, Relaxed);
        }
    }
}

/// A copy's place: bump placements are charged to the shadow via `book`;
/// reusable slots (`W11C-7a`) are owned by the resource's private COM tag
/// (`SlotTag`) so they remain live across descriptor and list pins (`book: None`).
pub(crate) struct Placed {
    book: Option<Arc<Book>>,
    bytes: u64,
}

impl Drop for Placed {
    fn drop(&mut self) {
        if let Some(book) = &self.book {
            book.counts.live.fetch_sub(self.bytes, Relaxed);
        }
    }
}

/// Where in a heap whose next free offset is `next` a buffer of `size`
/// bytes goes (the offset, and the next free one after it); `None` if it
/// does not fit.
fn fit_in(next: u64, size: u64, heap: u64) -> Option<(u64, u64)> {
    let at = next.checked_next_multiple_of(ALIGN)?;
    let end = at.checked_add(size.checked_next_multiple_of(ALIGN)?)?;
    (end <= heap).then_some((at, end))
}

#[cfg(test)]
fn fit(next: u64, size: u64) -> Option<(u64, u64)> {
    fit_in(next, size, HEAP)
}

/// Whether one more heap may be made for a copy of `size` bytes, with
/// `live` bytes of copies alive and `kept` bytes of heaps kept.
fn may_grow_in(live: u64, kept: u64, size: u64, heap: u64, slack: u64) -> bool {
    kept.saturating_add(heap)
        <= live
            .saturating_add(size)
            .saturating_mul(2)
            .saturating_add(slack)
}

/// The heap placed in now, its next free offset, and whether a previous idle
/// sweep already saw it drained (1-sweep hysteresis, `02-larpcity #633`).
struct Now<H> {
    heap: H,
    next: u64,
    last_used: u64,
    book: Arc<Book>,
    drained_once: bool,
}

/// The heaps copies are placed in, of `H` (a host heap; a stand-in in tests).
struct Slabs<H> {
    counts: &'static Counts,
    now: Option<Now<H>>,
}

/// What a placement gave: the heap, offset, and live/kept guard, plus the
/// previous heap if replaced — dropped AFTER releasing `SLABS`'s lock (#6276).
#[cfg(test)]
struct Placing<H> {
    placed: Option<(H, u64, Placed)>,
    gone: Option<H>,
}

#[cfg(test)]
impl<H: Clone> Slabs<H> {
    fn place(&mut self, size: u64, make: impl FnOnce() -> Option<H>) -> Placing<H> {
        let mut out = Placing { placed: None, gone: None };
        if size == 0 || size > LARGEST {
            return out;
        }
        let heap_sz = heap_bytes();
        let slack_sz = slack_bytes();
        let bytes = size.next_multiple_of(ALIGN);
        let counts = self.counts;
        if let Some(n) = self.now.as_mut()
            && let Some((at, end)) = fit_in(n.next, bytes, n.book.heap_bytes)
        {
            n.next = end;
            n.last_used = crate::host::moment();
            n.drained_once = false;
            counts.live.fetch_add(bytes, Relaxed);
            let placed = Placed {
                book: Some(n.book.clone()),
                bytes,
            };
            out.placed = Some((n.heap.clone(), at, placed));
            return out;
        }
        // Hand back the outgoing heap to be dropped outside the lock (#6276).
        out.gone = self.now.take().map(|n| n.heap);
        let tight_over = crate::cardmem::tight_budget() && crate::cardmem::over_target();
        let _local_guard = if tight_over {
            try_admit_local_room(heap_sz)
        } else {
            None
        };
        if should_block_for_tight_over(tight_over, _local_guard.is_some())
            || !may_grow_in(counts.live.load(Relaxed), counts.kept.load(Relaxed), bytes, heap_sz, slack_sz)
        {
            return out;
        }
        let Some(heap) = make() else { return out };
        let Some((at, end)) = fit_in(0, bytes, heap_sz) else { return out };
        counts.reserved.fetch_add(heap_sz, Relaxed);
        counts.kept.fetch_add(heap_sz, Relaxed);
        let book = Arc::new(Book { counts, heap_bytes: heap_sz, published: true });
        counts.live.fetch_add(bytes, Relaxed);
        let placed = Placed {
            book: Some(book.clone()),
            bytes,
        };
        self.now = Some(Now {
            heap: heap.clone(),
            next: end,
            last_used: crate::host::moment(),
            book,
            drained_once: false,
        });
        out.placed = Some((heap, at, placed));
        out
    }
}

static SLABS: Mutex<Slabs<ID3D12Heap>> = Mutex::new(Slabs {
    counts: &COUNTS,
    now: None,
});

/// Dedicated transient-window slab pool (`RAVANA_WINDOWS_APART`, 4 MiB heaps)
/// so short-lived window buffers never pin or fragment 16 MiB long-lived slabs.
static WINDOW_COUNTS: Counts = Counts {
    live: AtomicU64::new(0),
    reserved: AtomicU64::new(0),
    kept: AtomicU64::new(0),
};

static WINDOW_SLABS: Mutex<Slabs<ID3D12Heap>> = Mutex::new(Slabs {
    counts: &WINDOW_COUNTS,
    now: None,
});

/// Places a short-lived transient window buffer into the dedicated 4 MiB
/// window slab pool (`RAVANA_WINDOWS_APART`); falls back to [`place`] when
/// `RAVANA_WINDOWS_APART=0`.
#[allow(dead_code)]
pub(crate) fn place_window(size: u64) -> Option<(ID3D12Heap, u64, Placed)> {
    if !windows_apart_enabled() {
        return place(size);
    }
    place_in(&WINDOW_SLABS, size, WINDOW_HEAP, WINDOW_SLACK, "transient window")
}

/// A heap and an offset in it, never placed before, for a buffer of
/// `size` bytes, and the place to keep with the copy; `None` for a copy to
/// commit on its own.
/// Wave B.5 (Wall V2-20): Drops `SLABS.lock()` across `device.CreateHeap` so
/// concurrent buffer creations never stall behind a 16 MiB WDDM heap creation!
pub(crate) fn place(size: u64) -> Option<(ID3D12Heap, u64, Placed)> {
    place_in(&SLABS, size, heap_bytes(), slack_bytes(), "host copies of memory the GPU owns")
}

fn place_in(
    pool: &Mutex<Slabs<ID3D12Heap>>,
    size: u64,
    heap_sz: u64,
    slack_sz: u64,
    label: &'static str,
) -> Option<(ID3D12Heap, u64, Placed)> {
    if !enabled() || size == 0 || size > LARGEST || crate::copyheaps::wants(size) {
        return None;
    }
    let bytes = size.next_multiple_of(ALIGN);
    // Fast path: bump-allocate inside the active slab under lock.
    {
        let mut slabs = pool.lock().unwrap_or_else(|e| e.into_inner());
        let counts = slabs.counts;
        if let Some(n) = slabs.now.as_mut()
            && let Some((at, end)) = fit_in(n.next, bytes, n.book.heap_bytes)
        {
            n.next = end;
            n.last_used = crate::host::moment();
            n.drained_once = false;
            counts.live.fetch_add(bytes, Relaxed);
            let placed = Placed {
                book: Some(n.book.clone()),
                bytes,
            };
            return Some((n.heap.clone(), at, placed));
        }
        if !may_grow_in(counts.live.load(Relaxed), counts.kept.load(Relaxed), bytes, heap_sz, slack_sz) {
            let gone = slabs.now.take().map(|n| n.heap);
            drop(slabs);
            if let Some(h) = gone {
                reap_slab(h);
            }
            return None;
        }
    }
    // Check `over_target` and `LocalRoom` strictly outside `pool.lock()`.
    let tight_over = crate::cardmem::tight_budget() && crate::cardmem::over_target();
    let local_guard = if tight_over {
        try_admit_local_room(heap_sz)
    } else {
        None
    };
    if should_block_for_tight_over(tight_over, local_guard.is_some()) {
        let mut slabs = pool.lock().unwrap_or_else(|e| e.into_inner());
        let still_full = slabs
            .now
            .as_ref()
            .is_some_and(|n| fit_in(n.next, bytes, n.book.heap_bytes).is_none());
        let gone = still_full.then(|| slabs.now.take().map(|n| n.heap)).flatten();
        drop(slabs);
        if let Some(h) = gone {
            reap_slab(h);
        }
        return None;
    }
    // Slow path: call `CreateHeap` OUTSIDE the pool lock!
    // Zero-initialized by D3D12 because `Shadow::owned_copy` callers may read
    // bump-placed buffers without an initial CPU upload (prevents stale VRAM).
    let new_heap = make_sized_with(heap_sz, label, true)?;
    // `make_sized_with` already recorded `heap_sz` in `LOCAL_ALLOCATED`.
    drop(local_guard);
    let mut slabs = pool.lock().unwrap_or_else(|e| e.into_inner());
    let counts = slabs.counts;
    // Re-check in case a peer already installed a fresh slab while we were in CreateHeap.
    if let Some(n) = slabs.now.as_mut()
        && let Some((at, end)) = fit_in(n.next, bytes, n.book.heap_bytes)
    {
        n.next = end;
        n.last_used = crate::host::moment();
        n.drained_once = false;
        counts.live.fetch_add(bytes, Relaxed);
        let placed = Placed {
            book: Some(n.book.clone()),
            bytes,
        };
        let res = (n.heap.clone(), at, placed);
        drop(slabs);
        reap_slab(new_heap);
        return Some(res);
    }
    let gone = slabs.now.take().map(|n| n.heap);
    let Some((at, end)) = fit_in(0, bytes, heap_sz) else {
        drop(slabs);
        if let Some(h) = gone {
            reap_slab(h);
        }
        reap_slab(new_heap);
        return None;
    };
    counts.reserved.fetch_add(heap_sz, Relaxed);
    counts.kept.fetch_add(heap_sz, Relaxed);
    let book = Arc::new(Book { counts, heap_bytes: heap_sz, published: true });
    counts.live.fetch_add(bytes, Relaxed);
    let placed = Placed {
        book: Some(book.clone()),
        bytes,
    };
    slabs.now = Some(Now {
        heap: new_heap.clone(),
        next: end,
        last_used: crate::host::moment(),
        book,
        drained_once: false,
    });
    drop(slabs);
    if let Some(h) = gone {
        reap_slab(h);
    }
    Some((new_heap, at, placed))
}

/// Resolves residency priority for owned-copy memory slabs (`LARP_SLAB_HOLD_PRIORITY`,
/// `V7-A7c`): strictly applies to `ID3D12Heap` memory slabs, **never** descriptor heaps.
/// Defaults to `Elevated` when `residency::enabled()` (`> 12.5 GiB` VRAM) so active slabs
/// stay ahead of cold streamed textures; `0`/`off`/`normal` disables.
fn slab_hold_priority_for(raw: Option<&str>, residency_on: bool) -> Option<crate::residency::Priority> {
    use crate::residency::Priority;
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no" | "none" | "normal") => None,
        Some("low") => Some(Priority::Low),
        Some("elevated" | "1" | "on" | "true" | "yes") => Some(Priority::Elevated),
        Some("high" | "critical") => Some(Priority::Critical),
        _ => residency_on.then_some(Priority::Elevated),
    }
}

fn slab_hold_priority() -> Option<crate::residency::Priority> {
    static PRIO: OnceLock<Option<crate::residency::Priority>> = OnceLock::new();
    *PRIO.get_or_init(|| {
        let raw = std::env::var("LARP_SLAB_HOLD_PRIORITY").ok();
        let prio = slab_hold_priority_for(raw.as_deref(), crate::residency::enabled());
        tracing::info!(?prio, "ownedslab: slab heap residency priority (LARP_SLAB_HOLD_PRIORITY)");
        prio
    })
}

fn make_sized_with(heap_sz: u64, label: &'static str, zeroed: bool) -> Option<ID3D12Heap> {
    if crate::heaps::device_lost() {
        return None;
    }
    let host = crate::host::host()?;
    let flags = if zeroed {
        D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS
    } else {
        D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | D3D12_HEAP_FLAG_CREATE_NOT_ZEROED
    };
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: heap_sz,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        },
        Alignment: 0,
        Flags: flags,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.as_ref().ok().and(heap) else {
        if let Err(err) = made.as_ref() {
            let _ = crate::heaps::creation_lost(err, label);
        }
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(error = ?made.err(), "host copies: no heap to place them in: each is made on its own (said once)")
        });
        return None;
    };
    crate::hostmem::heap(crate::hostmem::Pool::Copies, &heap);
    LOCAL_ALLOCATED.fetch_add(heap_sz, Relaxed);
    if let Some(prio) = slab_hold_priority() {
        crate::residency::set_heap(&host.device, &heap, prio);
    }
    crate::host::name(&heap, || format!("{label} ({} MiB slab)", heap_sz >> 20));
    tracing::debug!(
        live_mb = COUNTS.live.load(Relaxed) >> 20,
        kept_mb = (COUNTS.kept.load(Relaxed) + heap_sz) >> 20,
        window_kept_mb = WINDOW_COUNTS.kept.load(Relaxed) >> 20,
        slab_mb = heap_sz >> 20,
        zeroed,
        label,
        "host copies: heap made for copies of memory the GPU owns"
    );
    Some(heap)
}

// ---- slot-reusing producer-segregated copy slabs (W11C-7a: 01-vodka f6426ea + 41441a0 F1+A1) ----

#[derive(Clone, Copy, PartialEq, Eq)]
enum PoolKind {
    Owned,
    Uploaded,
}

struct ReuseHeap<H> {
    id: u64,
    heap: H,
    size: u64,
    zeroed_hwm: u64,
    free: BTreeMap<u64, u64>,
    live_bytes: u64,
    free_bytes: u64,
    empty_since: Option<u64>,
    _book: Book,
}

impl<H> ReuseHeap<H> {
    fn candidate(&self, bytes: u64, can_zero: bool) -> Option<u64> {
        if self.size - self.zeroed_hwm >= bytes {
            return Some(self.zeroed_hwm);
        }
        if !can_zero {
            return None;
        }
        self.free.iter().find_map(|(&at, &len)| (len >= bytes).then_some(at))
    }

    fn take(&mut self, offset: u64, bytes: u64) -> bool {
        let needs_zero = offset < self.zeroed_hwm;
        if needs_zero {
            let len = self.free.remove(&offset).expect("candidate offset must exist in free map");
            if len > bytes {
                self.free.insert(offset + bytes, len - bytes);
            }
        } else {
            self.zeroed_hwm += bytes;
        }
        self.empty_since = None;
        self.live_bytes += bytes;
        self.free_bytes -= bytes;
        needs_zero
    }

    fn give(&mut self, mut offset: u64, bytes: u64) {
        let mut len = bytes;
        if let Some((&at, &prev)) = self.free.range(..offset).next_back()
            && at + prev == offset
        {
            self.free.remove(&at);
            offset = at;
            len += prev;
        }
        if let Some(next) = self.free.remove(&(offset + len)) {
            len += next;
        }
        self.free.insert(offset, len);
        self.live_bytes -= bytes;
        self.free_bytes += bytes;
        if self.live_bytes == 0 {
            self.empty_since = Some(crate::host::moment());
        }
    }
}

struct ReuseSlabs<H> {
    pools: Mutex<[Vec<ReuseHeap<H>>; 2]>,
    counts: &'static Counts,
    over_budget: fn() -> bool,
    reap_one: fn(ReuseHeap<H>),
    reap_many: fn(Vec<ReuseHeap<H>>),
    reap_raw: fn(H),
}

fn reap_reuse_heap(heap: ReuseHeap<ID3D12Heap>) {
    reap_slab(heap);
}

fn reap_reuse_heaps(heaps: Vec<ReuseHeap<ID3D12Heap>>) {
    if !heaps.is_empty() {
        reap_slab(heaps);
    }
}

fn reap_raw_heap(heap: ID3D12Heap) {
    reap_slab(heap);
}

static REUSE_SLABS: ReuseSlabs<ID3D12Heap> = ReuseSlabs::new_with_reap(
    &COUNTS,
    tight_over_budget,
    reap_reuse_heap,
    reap_reuse_heaps,
    reap_raw_heap,
);

fn over_budget() -> bool {
    crate::cardmem::figures().is_some_and(|f| f.over_budget())
}

fn tight_over_budget() -> bool {
    crate::cardmem::tight_budget() && over_budget()
}

fn reuse_capacity(tight: bool) -> u64 {
    if tight { 4 << 20 } else { 8 << 20 }
}

/// Refusing a slab sends each buffer to a separate committed allocation, which
/// can cost more memory than growing even on a tight budget (`01-vodka 41441a0` A1).
fn growth_allowed(explicit: bool, cap: u64, may_grow: impl FnOnce(u64) -> bool) -> bool {
    !explicit || may_grow(cap)
}

impl<H> ReuseSlabs<H> {
    #[cfg(test)]
    const fn new(counts: &'static Counts, over_budget: fn() -> bool) -> Self {
        Self::new_with_reap(counts, over_budget, drop, drop, drop)
    }

    const fn new_with_reap(
        counts: &'static Counts,
        over_budget: fn() -> bool,
        reap_one: fn(ReuseHeap<H>),
        reap_many: fn(Vec<ReuseHeap<H>>),
        reap_raw: fn(H),
    ) -> Self {
        Self {
            pools: Mutex::new([Vec::new(), Vec::new()]),
            counts,
            over_budget,
            reap_one,
            reap_many,
            reap_raw,
        }
    }

    fn sweep(&self, idle: impl Fn(u64) -> bool) {
        let mut gone = Vec::new();
        let Ok(mut pools) = self.pools.try_lock() else { return };
        for pool in pools.iter_mut() {
            gone.extend(pool.extract_if(.., |h| h.empty_since.is_some_and(&idle)));
        }
        drop(pools);
        if !gone.is_empty() {
            (self.reap_many)(gone);
        }
    }
}

impl<H: Clone> ReuseSlabs<H> {
    fn allocate(
        &'static self,
        pool: PoolKind,
        size: u64,
        capacity: u64,
        can_zero: bool,
        allow: impl FnOnce(u64) -> bool,
        make: impl FnOnce(u64) -> Option<H>,
    ) -> Option<Slot<H>> {
        if size == 0 || size > LARGEST {
            return None;
        }
        let bytes = size.next_multiple_of(ALIGN);
        let counts = self.counts;
        let place = |heaps: &mut Vec<ReuseHeap<H>>| {
            let (h, offset) = heaps
                .iter_mut()
                .filter(|h| h.free_bytes >= bytes)
                .filter_map(|h| h.candidate(bytes, can_zero).map(|at| (h, at)))
                .min_by_key(|(h, _)| h.free_bytes)?;
            let needs_zero = h.take(offset, bytes);
            counts.live.fetch_add(bytes, Relaxed);
            Some(Slot { slabs: self, pool, heap: h.heap.clone(), heap_id: h.id, offset, bytes, needs_zero })
        };
        let mut pools = self.pools.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(hit) = place(&mut pools[pool as usize]) {
            return Some(hit);
        }
        if !may_grow_in(counts.live.load(Relaxed), counts.reserved.load(Relaxed), bytes, capacity, slack_bytes())
            || !allow(capacity)
        {
            return None;
        }
        counts.reserved.fetch_add(capacity, Relaxed);
        let mut book = Book { counts, heap_bytes: capacity, published: false };
        drop(pools);
        let heap = make(capacity)?;
        let mut pools = self.pools.lock().unwrap_or_else(|e| e.into_inner());
        let heaps = &mut pools[pool as usize];
        if let Some(hit) = place(heaps) {
            drop(pools);
            (self.reap_raw)(heap);
            return Some(hit);
        }
        counts.kept.fetch_add(capacity, Relaxed);
        book.published = true;
        heaps.push(ReuseHeap {
            id: crate::host::fresh_id(),
            heap,
            size: capacity,
            zeroed_hwm: 0,
            free: BTreeMap::new(),
            live_bytes: 0,
            free_bytes: capacity,
            empty_since: None,
            _book: book,
        });
        place(heaps)
    }
}

/// Moved into the COM tag on success; retired via `crate::host::retire` on final
/// COM release (`01-vodka 41441a0` F1) so a subsequent copy-queue zero-fill waits
/// for every in-flight submission that could still read these bytes.
struct Slot<H: 'static> {
    slabs: &'static ReuseSlabs<H>,
    pool: PoolKind,
    heap: H,
    heap_id: u64,
    offset: u64,
    bytes: u64,
    needs_zero: bool,
}

impl<H> Drop for Slot<H> {
    fn drop(&mut self) {
        let mut pools = self.slabs.pools.lock().unwrap_or_else(|e| e.into_inner());
        let heaps = &mut pools[self.pool as usize];
        let Some(index) = heaps.iter().position(|h| h.id == self.heap_id) else { return };
        heaps[index].give(self.offset, self.bytes);
        self.slabs.counts.live.fetch_sub(self.bytes, Relaxed);
        if heaps[index].live_bytes != 0 {
            return;
        }
        let other = heaps.iter().position(|h| h.id != self.heap_id && h.live_bytes == 0);
        let gone = other.is_some().then(|| heaps.swap_remove(index));
        drop(pools);
        if let Some(h) = gone {
            (self.slabs.reap_one)(h);
        }
        if !(self.slabs.over_budget)() {
            return;
        }
        // Reclaim the last empty spare when tight and over budget, querying
        // cardmem outside the pool lock to preserve lock ordering.
        let mut pools = self.slabs.pools.lock().unwrap_or_else(|e| e.into_inner());
        let heaps = &mut pools[self.pool as usize];
        let spare = heaps.iter().position(|h| h.live_bytes == 0).map(|i| heaps.swap_remove(i));
        drop(pools);
        if let Some(h) = spare {
            (self.slabs.reap_one)(h);
        }
    }
}

const SLOT_TAG_GUID: GUID = GUID::from_u128(0x5a91_6b22_1939_4f86_a8da_561b_e265_cd84);

#[repr(C)]
struct SlotTag<H: 'static> {
    methods: &'static IUnknown_Vtbl,
    refs: AtomicU32,
    slot: Slot<H>,
}

impl<H: Send + Sync> SlotTag<H> {
    const METHODS: IUnknown_Vtbl = IUnknown_Vtbl {
        QueryInterface: Self::query,
        AddRef: Self::add_ref,
        Release: Self::release,
    };

    fn unknown(slot: Slot<H>) -> IUnknown {
        let tag = Box::new(Self { methods: &Self::METHODS, refs: AtomicU32::new(1), slot });
        // SAFETY: repr(C) with the IUnknown vtable first, one owned reference.
        unsafe { IUnknown::from_raw(Box::into_raw(tag).cast()) }
    }

    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        use windows::Win32::Foundation::{E_NOINTERFACE, E_POINTER, S_OK};
        if out.is_null() {
            return E_POINTER;
        }
        // SAFETY: the caller supplies a live tag and interface pointers.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Self::add_ref(this);
                *out = this;
                return S_OK;
            }
            *out = std::ptr::null_mut();
        }
        E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live tag of this vtable's type.
        unsafe { &*this.cast::<Self>() }.refs.fetch_add(1, Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: this call consumes one owned tag reference.
        let left = unsafe { &*this.cast::<Self>() }.refs.fetch_sub(1, AcqRel) - 1;
        if left == 0 {
            // SAFETY: last reference to the Box allocated by unknown.
            let tag = unsafe { Box::from_raw(this.cast::<Self>()) };
            // Retire `slot` as `CopyHeap` so it waits for live lists and `buildq` (`BNT-138`).
            crate::host::retire_as(crate::host::Retiring::CopyHeap, 0, tag.slot);
        }
        left
    }
}

static ZERO_SOURCE: OnceLock<Option<ID3D12Resource>> = OnceLock::new();
static PENDING_ZEROS: Mutex<Vec<(ID3D12Resource, u64)>> = Mutex::new(Vec::new());
static ZEROS_WAITING: AtomicBool = AtomicBool::new(false);
/// Safety gate: stays `false` until `host.rs` wires `flush_slab_zeros` and calls
/// [`mark_zero_flush_wired`], ensuring reused slots are never exposed un-zeroed
/// or leaked in [`PENDING_ZEROS`].
static ZERO_FLUSH_WIRED: AtomicBool = AtomicBool::new(false);

/// Enables slot reuse once `host.rs` has wired `flush_slab_zeros` (`zeros_waiting` /
/// `take_pending_zeros` / `zero_source`) ahead of copy/graphics queue submissions.
#[allow(dead_code)]
pub(crate) fn mark_zero_flush_wired() {
    ZERO_FLUSH_WIRED.store(true, Release);
}

#[inline]
pub(crate) fn zero_flush_wired() -> bool {
    ZERO_FLUSH_WIRED.load(Acquire)
}

#[allow(dead_code)]
pub(crate) fn zero_source() -> Option<&'static ID3D12Resource> {
    ZERO_SOURCE
        .get_or_init(|| crate::host::host()?.uav_buffer(crate::hostmem::Pool::Copies, LARGEST))
        .as_ref()
}

/// Queues a GPU zero-fill on `copy_queue` for a recycled buffer placed outside
/// `ownedslab` (e.g. `Host::owned_title_buffer` via `heaps::buffer_enhanced`),
/// so callers never observe stale VRAM bytes from a prior resource lifetime.
pub(crate) fn queue_zero_external(dst: &ID3D12Resource, size: u64) {
    queue_zero(&PENDING_ZEROS, &ZEROS_WAITING, true, dst, size);
}

thread_local! {
    /// Per-thread count of reused copy-slab zero-fills queued via [`queue_zero`].
    /// Allows `Host::submit` to distinguish a late submit-thread allocation
    /// (which must flush before `ExecuteCommandLists`) from background
    /// recording threads allocating slots for future submissions.
    static ZEROS_QUEUED_HERE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[inline]
pub(crate) fn zeros_queued_on_thread() -> u64 {
    ZEROS_QUEUED_HERE.with(|c| c.get())
}

fn queue_zero<T: Clone>(pending: &Mutex<Vec<(T, u64)>>, waiting: &AtomicBool, needs_zero: bool, dst: &T, size: u64) {
    if needs_zero {
        let mut queue = pending.lock().unwrap_or_else(|e| e.into_inner());
        queue.push((dst.clone(), size));
        waiting.store(true, Release);
        ZEROS_QUEUED_HERE.with(|c| c.set(c.get().wrapping_add(1)));
    }
}

#[allow(dead_code)]
pub(crate) fn zeros_waiting() -> bool {
    ZEROS_WAITING.load(Acquire)
}

#[allow(dead_code)]
pub(crate) fn take_pending_zeros() -> Vec<(ID3D12Resource, u64)> {
    let mut queue = PENDING_ZEROS.lock().unwrap_or_else(|e| e.into_inner());
    ZEROS_WAITING.store(false, Release);
    std::mem::take(&mut *queue)
}

#[inline(always)]
const fn reuse_env_enabled() -> bool {
    true
}

#[inline]
const fn reuse_enabled_for(wired: bool, env_on: bool) -> bool {
    wired && env_on
}

fn reuse_enabled() -> bool {
    reuse_enabled_for(ZERO_FLUSH_WIRED.load(Acquire), reuse_env_enabled())
}

/// Logs the active copy-slab mode flags once at `Host` startup.
#[allow(dead_code)]
pub(crate) fn log_mode() {
    enabled();
    reuse_env_enabled();
}

/// Detaches the current slab once drained (`02-larpcity #633`): a drained slab
/// that still fits at least one 64 KiB [`ALIGN`] placement gets one grace sweep
/// before release, avoiding 1 s `CreateHeap` churn; an exhausted slab detaches
/// on the first idle sweep.
fn take_drained<H>(slabs: &Mutex<Slabs<H>>, idle: impl Fn(u64) -> bool) -> Option<Now<H>> {
    let mut locked = slabs.try_lock().ok()?;
    let n = locked.now.as_mut()?;
    if Arc::strong_count(&n.book) != 1 || !idle(n.last_used) {
        n.drained_once = false;
        return None;
    }
    if fit_in(n.next, ALIGN, n.book.heap_bytes).is_some() && !n.drained_once {
        n.drained_once = true;
        return None;
    }
    locked.now.take()
}

fn trim_idle<H: Send + 'static>(slabs: &Mutex<Slabs<H>>, idle: impl Fn(u64) -> bool) {
    if let Some(gone) = take_drained(slabs, idle) {
        reap_slab(gone);
    }
}

/// Called by the once-per-second host sweep and `cardmem::trim_spill_caches()`.
/// Uses `try_lock()` and drops released heaps strictly outside the pool lock.
pub(crate) fn sweep() {
    if !enabled() {
        return;
    }
    let Some(f) = crate::cardmem::figures().filter(|f| f.budget != 0) else { return };
    let (ms, frames) = if f.used > f.target() {
        (2_000, 60)
    } else if crate::cardmem::tight_budget() {
        (10_000, 300)
    } else {
        return;
    };
    let idle = |stamp| crate::host::long_ago(stamp, ms, frames);
    if reuse_enabled() {
        REUSE_SLABS.sweep(|stamp| f.over_budget() || idle(stamp));
    } else {
        trim_idle(&SLABS, idle);
    }
}

fn reuse_buffer(size: u64, pool: PoolKind) -> Option<(ID3D12Resource, Placed)> {
    let host = crate::host::host()?;
    let tight = crate::cardmem::tight_budget();
    let label = match pool {
        PoolKind::Owned => "host copies (reusable owned slab)",
        PoolKind::Uploaded => "host copies (reusable uploaded slab)",
    };
    let slot = REUSE_SLABS.allocate(
        pool,
        size,
        reuse_capacity(tight),
        !matches!(ZERO_SOURCE.get(), Some(None)),
        |cap| growth_allowed(false, cap, crate::cardmem::may_grow),
        |cap| make_sized_with(cap, label, true),
    )?;
    let needs_zero = slot.needs_zero;
    if needs_zero {
        zero_source()?;
    }
    let buffer = match pool {
        PoolKind::Owned => host.owned_title_buffer(size, Some((&slot.heap, slot.offset)))?,
        PoolKind::Uploaded => host.uav_buffer_from(&slot.heap, slot.offset, size)?,
    };
    let unknown = SlotTag::unknown(slot);
    // SAFETY: the resource retains the tag through its final COM release.
    if let Err(error) = unsafe { buffer.SetPrivateDataInterface(&SLOT_TAG_GUID, &unknown) } {
        // Quarantine the range and its heap even if the driver kept a reference.
        std::mem::forget(unknown);
        tracing::warn!(%error, "copy slab tag refused, retiring slot permanently");
        return None;
    }
    queue_zero(&PENDING_ZEROS, &ZEROS_WAITING, needs_zero, &buffer, size);
    crate::host::note_buffer("unordered access", &buffer, size);
    Some((buffer, Placed { book: None, bytes: 0 }))
}

/// Allocates a GPU-owned title buffer of `size` bytes from reusable producer-segregated
/// slabs (when `mark_zero_flush_wired()` + `LARP_COPY_SLAB_REUSE` are active), or falls
/// back to the legacy bump slab [`place`].
pub(crate) fn owned_buffer(size: u64) -> Option<(ID3D12Resource, Placed)> {
    if !enabled() || size == 0 || size > LARGEST || crate::copyheaps::wants(size) {
        return None;
    }
    if reuse_enabled() {
        return reuse_buffer(size, PoolKind::Owned);
    }
    let (heap, offset, placed) = place(size)?;
    let buffer = crate::host::host()?.owned_title_buffer(size, Some((&heap, offset)))?;
    crate::poolheap::hold(&buffer, &heap).then_some((buffer, placed))
}

/// Allocates an uploaded copy buffer of `size` bytes from the dedicated `Uploaded`
/// reusable slab pool (when `mark_zero_flush_wired()` + `LARP_COPY_SLAB_REUSE` are active).
#[allow(dead_code)]
pub(crate) fn uploaded_buffer(size: u64) -> Option<(ID3D12Resource, Placed)> {
    if !enabled() || !reuse_enabled() || size == 0 || size > LARGEST {
        return None;
    }
    reuse_buffer(size, PoolKind::Uploaded)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts() -> &'static Counts {
        Box::leak(Box::default())
    }

    #[test]
    fn copies_are_placed_one_after_another_on_64_kib() {
        assert_eq!(fit(0, 1), Some((0, ALIGN)));
        assert_eq!(fit(ALIGN, 3 * ALIGN), Some((ALIGN, 4 * ALIGN)));
        assert_eq!(fit(ALIGN + 1, ALIGN), Some((2 * ALIGN, 3 * ALIGN)));
    }

    #[test]
    fn a_copy_that_does_not_fit_asks_for_a_new_heap() {
        assert_eq!(fit(HEAP - ALIGN, ALIGN), Some((HEAP - ALIGN, HEAP)));
        assert_eq!(fit(HEAP - ALIGN, ALIGN + 1), None);
        assert_eq!(fit(HEAP, 1), None);
        assert_eq!(fit(u64::MAX - 1, ALIGN), None);
    }

    #[test]
    fn the_largest_copy_fits_a_fresh_heap_many_times() {
        const { assert!(LARGEST <= HEAP / 16) };
        assert_eq!(fit(0, LARGEST), Some((0, LARGEST)));
    }

    #[test]
    fn copies_and_heaps_are_counted_until_let_go() {
        let c = counts();
        let mut slabs = Slabs::<u32> { counts: c, now: None };
        let a = slabs.place(1, || Some(1)).placed.unwrap();
        let b = slabs.place(ALIGN + 1, || unreachable!()).placed.unwrap();
        assert_eq!((a.0, a.1, b.0, b.1), (1, 0, 1, ALIGN));
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (3 * ALIGN, HEAP));
        assert!(slabs.place(LARGEST + 1, || unreachable!()).placed.is_none());
        drop((a, b));
        assert_eq!(c.live.load(Relaxed), 0);
        assert_eq!(c.kept.load(Relaxed), HEAP);
        slabs.now = None;
        assert_eq!(c.kept.load(Relaxed), 0);
    }

    #[test]
    fn the_heap_let_go_is_handed_back() {
        let c = counts();
        let mut slabs = Slabs::<u32> { counts: c, now: None };
        let first = slabs.place(LARGEST, || Some(1));
        assert!(first.gone.is_none());
        let (_, _, keep) = first.placed.unwrap();
        let mut alive = vec![keep];
        while slabs.now.as_ref().is_some_and(|n| fit(n.next, LARGEST).is_some()) {
            alive.push(slabs.place(LARGEST, || unreachable!()).placed.unwrap().2);
        }
        let second = slabs.place(LARGEST, || Some(2));
        assert_eq!(second.gone, Some(1));
        assert_eq!(second.placed.as_ref().map(|p| (p.0, p.1)), Some((2, 0)));
        drop(alive);
        drop(second);
        c.kept.store(4 * HEAP + SLACK, Relaxed);
        while slabs.now.as_ref().is_some_and(|n| fit(n.next, LARGEST).is_some()) {
            drop(slabs.place(LARGEST, || unreachable!()));
        }
        let refused = slabs.place(LARGEST, || unreachable!());
        assert!(refused.placed.is_none());
        assert_eq!(refused.gone, Some(2));
    }

    fn churn(life: impl Fn(u32) -> Option<u32>) -> (u32, u32, u64, u64) {
        let c = counts();
        let mut slabs = Slabs::<u32> { counts: c, now: None };
        let mut alive: std::collections::BTreeMap<u32, Vec<Placed>> = Default::default();
        let mut forever = Vec::new();
        let (mut placed, mut committed, mut most) = (0, 0, 0);
        for n in 0..200_000u32 {
            alive.remove(&n);
            match slabs.place(ALIGN, || Some(n)).placed {
                Some((_, _, p)) => {
                    placed += 1;
                    match life(n) {
                        Some(l) => alive.entry(n + l.max(1)).or_default().push(p),
                        None => forever.push(p),
                    }
                }
                None => committed += 1,
            }
            let (live, kept) = (c.live.load(Relaxed), c.kept.load(Relaxed));
            most = most.max(live);
            assert!(kept <= 2 * most + SLACK + HEAP, "kept {kept} most alive {most} at {n}");
        }
        (placed, committed, c.live.load(Relaxed), c.kept.load(Relaxed))
    }

    #[test]
    fn short_lived_copies_are_all_placed() {
        let (placed, committed, _, kept) = churn(|n| Some(200 + n % 300));
        assert_eq!((placed, committed), (200_000, 0));
        assert!(kept <= 3 * HEAP, "kept {kept}");
    }

    #[test]
    fn staggered_lifetimes_stay_within_the_bound() {
        let (placed, committed, _, _) = churn(|n| Some(n.wrapping_mul(2_654_435_761) % 100_000));
        assert_eq!(placed + committed, 200_000);
    }

    #[test]
    fn copies_kept_for_good_fall_back_to_their_own_buffers() {
        let (placed, committed, _, _) = churn(|n| (n % 7 != 0).then_some(300));
        assert!(placed > 0 && committed > 0, "placed {placed} committed {committed}");
    }

    #[test]
    fn ravana_pc_heap_and_windows_apart_sizing_rules() {
        // <= 16 GiB RAM or UMA -> 32 MiB; > 16 GiB discrete -> 64 MiB; explicit override clamped [16, 128] MiB.
        assert_eq!(pc_heap_bytes_for(16 << 30, false, None), 32 << 20);
        assert_eq!(pc_heap_bytes_for(8 << 30, false, None), 32 << 20);
        assert_eq!(pc_heap_bytes_for(32 << 30, true, None), 32 << 20);
        assert_eq!(pc_heap_bytes_for(32 << 30, false, None), 64 << 20);
        assert_eq!(pc_heap_bytes_for(32 << 30, false, Some(24)), 24 << 20);
        assert_eq!(pc_heap_bytes_for(32 << 30, false, Some(8)), 16 << 20);
        assert_eq!(pc_heap_bytes_for(32 << 30, false, Some(256)), 128 << 20);
        // Transient 4 MiB window heap fits up to 4x 1 MiB copies cleanly.
        assert_eq!(fit_in(0, LARGEST, WINDOW_HEAP), Some((0, LARGEST)));
        assert_eq!(fit_in(3 * LARGEST, LARGEST, WINDOW_HEAP), Some((3 * LARGEST, WINDOW_HEAP)));
        assert_eq!(fit_in(WINDOW_HEAP, ALIGN, WINDOW_HEAP), None);
        assert!(parse_bool_default_on(None));
        assert!(!parse_bool_default_on(Some("0")));
        assert!(parse_bool_default_on(Some("1")));
    }

    #[test]
    fn small_vram_and_uma_use_4_mib_slabs() {
        // UMA always uses 4 MiB regardless of budget (including 0 / large shared pools).
        assert_eq!(heap_bytes_for(true, 0), HEAP_SMALL);
        assert_eq!(heap_bytes_for(true, 8 << 30), HEAP_SMALL);
        assert_eq!(heap_bytes_for(true, 32 << 30), HEAP_SMALL);
        // Discrete with unknown/zero budget safely keeps the 16 MiB default.
        assert_eq!(heap_bytes_for(false, 0), HEAP);
        // Discrete < 9 GiB (e.g. RTX 5060 Laptop 8 GB with 6762 MiB DXGI budget) shrinks to 4 MiB.
        assert_eq!(heap_bytes_for(false, 6_762 << 20), HEAP_SMALL);
        assert_eq!(heap_bytes_for(false, 8 << 30), HEAP_SMALL);
        assert_eq!(heap_bytes_for(false, SMALL_VRAM_UNDER - 1), HEAP_SMALL);
        // Discrete >= 9 GiB (e.g. RTX 3080 Ti 12 GB, RTX 5090 32 GB) keeps 16 MiB.
        assert_eq!(heap_bytes_for(false, SMALL_VRAM_UNDER), HEAP);
        assert_eq!(heap_bytes_for(false, 11 << 30), HEAP);
        assert_eq!(heap_bytes_for(false, 12 << 30), HEAP);
        assert_eq!(heap_bytes_for(false, 32 << 30), HEAP);
        // A 4 MiB slab still holds 4x max-size (1 MiB) copies.
        assert_eq!(fit_in(0, LARGEST, HEAP_SMALL), Some((0, LARGEST)));
        assert_eq!(fit_in(3 * LARGEST, LARGEST, HEAP_SMALL), Some((3 * LARGEST, HEAP_SMALL)));
        assert_eq!(fit_in(HEAP_SMALL, ALIGN, HEAP_SMALL), None);
    }

    fn reusable<H>(over: fn() -> bool) -> &'static ReuseSlabs<H> {
        Box::leak(Box::new(ReuseSlabs::new(counts(), over)))
    }

    fn take_slot(slabs: &'static ReuseSlabs<u64>, pool: PoolKind, bytes: u64) -> Slot<u64> {
        slabs
            .allocate(pool, bytes, 4 * ALIGN, true, |_| true, |_| Some(crate::host::fresh_id()))
            .unwrap()
    }

    #[test]
    fn reused_slot_queues_zero_and_virgin_slot_does_not() {
        let slabs = reusable(|| false);
        let pending = Mutex::new(Vec::new());
        let waiting = AtomicBool::new(false);
        let first = take_slot(slabs, PoolKind::Owned, 2 * ALIGN);
        let id = first.heap_id;
        drop(first);
        let tail = take_slot(slabs, PoolKind::Owned, 2 * ALIGN);
        assert_eq!((tail.heap_id, tail.offset), (id, 2 * ALIGN));
        queue_zero(&pending, &waiting, tail.needs_zero, &tail.offset, tail.bytes);
        assert!(!waiting.load(Acquire));
        assert!(
            slabs
                .allocate(PoolKind::Owned, ALIGN, 4 * ALIGN, false, |_| false, |_| unreachable!())
                .is_none()
        );
        let reused = take_slot(slabs, PoolKind::Owned, ALIGN);
        assert_eq!((reused.heap_id, reused.offset), (id, 0));
        queue_zero(&pending, &waiting, reused.needs_zero, &reused.offset, reused.bytes);
        assert!(waiting.load(Acquire));
        assert_eq!(*pending.lock().unwrap(), [(0, ALIGN)]);
        let split = take_slot(slabs, PoolKind::Owned, ALIGN);
        assert_eq!((split.heap_id, split.offset, split.needs_zero), (id, ALIGN, true));
    }

    #[test]
    fn slot_only_returns_after_last_ref_drop_and_coalesces_off_lock() {
        let slabs = reusable(|| false);
        let a = take_slot(slabs, PoolKind::Owned, ALIGN);
        let b = take_slot(slabs, PoolKind::Owned, ALIGN);
        let id = b.heap_id;
        let c = take_slot(slabs, PoolKind::Owned, 2 * ALIGN);
        let resource = SlotTag::unknown(b);
        let descriptor = resource.cast::<IUnknown>().unwrap();
        let list = descriptor.clone();
        drop((a, c, resource, descriptor, Placed { book: None, bytes: 0 }));
        assert_eq!(slabs.counts.live.load(Relaxed), ALIGN);
        assert!(
            slabs
                .allocate(PoolKind::Owned, 3 * ALIGN, 4 * ALIGN, true, |_| false, |_| unreachable!())
                .is_none()
        );
        drop(list);
        assert_eq!(slabs.counts.live.load(Relaxed), 0);
        let all = take_slot(slabs, PoolKind::Owned, 4 * ALIGN);
        assert_eq!((all.heap_id, all.offset, all.needs_zero), (id, 0, true));
        slabs.sweep(|_| true);
        assert_eq!(slabs.counts.kept.load(Relaxed), 4 * ALIGN);
        drop(all);
        slabs.sweep(|_| false);
        assert_eq!(slabs.counts.kept.load(Relaxed), 4 * ALIGN);
        slabs.sweep(|_| true);
        assert_eq!(slabs.counts.reserved.load(Relaxed), 0);
    }

    struct Probe(&'static ReuseSlabs<Arc<Probe>>, Arc<AtomicU64>);

    impl Drop for Probe {
        fn drop(&mut self) {
            assert!(self.0.pools.try_lock().is_ok(), "final heap release under lock");
            self.1.fetch_add(1, Relaxed);
        }
    }

    #[test]
    fn fullest_heap_first_drains_sparse_heaps_and_releases_empty_off_lock() {
        let slabs = reusable(|| false);
        let releases = Arc::new(AtomicU64::new(0));
        let take = |n| {
            slabs
                .allocate(PoolKind::Uploaded, n * ALIGN, 4 * ALIGN, true, |_| true, |_| {
                    Some(Arc::new(Probe(slabs, releases.clone())))
                })
                .unwrap()
        };
        let sparse = take(1);
        let gone = take(3);
        let full = take(3);
        drop(gone);
        let fill = take(1);
        assert_eq!(fill.heap_id, full.heap_id);
        assert_ne!(fill.heap_id, sparse.heap_id);
        drop(sparse);
        assert_eq!(releases.load(Relaxed), 0);
        drop((full, fill));
        assert_eq!(releases.load(Relaxed), 1);
        assert_eq!(slabs.counts.kept.load(Relaxed), 4 * ALIGN);
        slabs.sweep(|_| true);
        assert_eq!(releases.load(Relaxed), 2);
        assert_eq!(slabs.counts.reserved.load(Relaxed), 0);
    }

    #[test]
    fn reuse_growth_rolls_back_failure_and_losing_creator_off_lock() {
        let slabs = reusable(|| false);
        let c = slabs.counts;
        let releases = Arc::new(AtomicU64::new(0));
        let make = || Some(Arc::new(Probe(slabs, releases.clone())));
        let cap = 4 * ALIGN;
        assert!(slabs.allocate(PoolKind::Owned, ALIGN, cap, true, |_| true, |_| None).is_none());
        assert_eq!(c.reserved.load(Relaxed), 0);
        let mut peer = None;
        let hit = slabs
            .allocate(PoolKind::Owned, ALIGN, cap, true, |_| true, |_| {
                assert!(slabs.pools.try_lock().is_ok());
                assert_eq!(c.reserved.load(Relaxed), cap);
                peer = slabs.allocate(PoolKind::Owned, ALIGN, cap, true, |_| true, |_| make());
                assert_eq!((c.reserved.load(Relaxed), c.kept.load(Relaxed)), (2 * cap, cap));
                make()
            })
            .unwrap();
        assert_eq!((c.reserved.load(Relaxed), c.kept.load(Relaxed)), (cap, cap));
        assert_eq!(releases.load(Relaxed), 1);
        let peer = peer.unwrap();
        assert_eq!(hit.heap_id, peer.heap_id);
        assert_ne!(hit.offset, peer.offset);
        drop((hit, peer));
        slabs.sweep(|_| true);
        assert_eq!(releases.load(Relaxed), 2);
    }

    #[test]
    fn owned_and_uploaded_never_share_a_heap_and_growth_is_not_auto_gated() {
        let slabs = reusable(|| false);
        let owned = take_slot(slabs, PoolKind::Owned, ALIGN);
        let uploaded = take_slot(slabs, PoolKind::Uploaded, ALIGN);
        assert_ne!(owned.heap, uploaded.heap);
        assert_ne!(owned.heap_id, uploaded.heap_id);
        drop((owned, uploaded));
        assert_eq!(slabs.counts.kept.load(Relaxed), 8 * ALIGN);

        // A1 (`01-vodka 41441a0`): tight + over-budget still grows unless explicitly gated.
        let tight_slabs = reusable(|| true);
        let cap = reuse_capacity(true);
        assert_eq!(cap, 4 << 20);
        assert_eq!(reuse_capacity(false), 8 << 20);
        let alloc = |explicit| {
            tight_slabs.allocate(PoolKind::Owned, ALIGN, cap, true, |n| growth_allowed(explicit, n, |_| false), Some)
        };
        assert!(alloc(true).is_none());
        let first = alloc(false).unwrap();
        assert_eq!(first.heap, 4 << 20);
        let second = tight_slabs
            .allocate(PoolKind::Owned, ALIGN, cap, true, |_| unreachable!(), |_| unreachable!())
            .unwrap();
        assert_eq!(second.heap_id, first.heap_id);
        drop((first, second));
        assert_eq!(tight_slabs.counts.reserved.load(Relaxed), 0);
        // Safety latch stays off until `host.rs` calls `mark_zero_flush_wired()`;
        // an earlier live test in the same binary may have already initialized
        // `Host`, so verify both the pure latch rule and its live atomic coupling.
        assert!(!reuse_enabled_for(false, true));
        assert!(!reuse_enabled_for(true, false));
        assert!(reuse_enabled_for(true, true));
        assert_eq!(reuse_enabled(), ZERO_FLUSH_WIRED.load(Acquire) && reuse_env_enabled());
    }

    #[test]
    fn reuse_slabs_routes_evicted_and_losing_heaps_through_reap_callbacks_off_lock() {
        static REAP_ONE_CALLS: AtomicU64 = AtomicU64::new(0);
        static REAP_MANY_CALLS: AtomicU64 = AtomicU64::new(0);
        static REAP_RAW_CALLS: AtomicU64 = AtomicU64::new(0);

        fn on_one(h: ReuseHeap<u64>) {
            REAP_ONE_CALLS.fetch_add(1, Relaxed);
            drop(h);
        }
        fn on_many(hs: Vec<ReuseHeap<u64>>) {
            REAP_MANY_CALLS.fetch_add(hs.len() as u64, Relaxed);
            drop(hs);
        }
        fn on_raw(h: u64) {
            REAP_RAW_CALLS.fetch_add(1, Relaxed);
            let _ = h;
        }

        REAP_ONE_CALLS.store(0, Relaxed);
        REAP_MANY_CALLS.store(0, Relaxed);
        REAP_RAW_CALLS.store(0, Relaxed);
        let slabs: &'static ReuseSlabs<u64> = Box::leak(Box::new(ReuseSlabs::new_with_reap(
            counts(),
            || false,
            on_one,
            on_many,
            on_raw,
        )));
        let cap = 4 * ALIGN;
        let a = slabs.allocate(PoolKind::Owned, 3 * ALIGN, cap, true, |_| true, |_| Some(1)).unwrap();
        let b = slabs.allocate(PoolKind::Owned, 3 * ALIGN, cap, true, |_| true, |_| Some(2)).unwrap();
        assert_ne!(a.heap_id, b.heap_id);
        drop(a);
        assert_eq!(REAP_ONE_CALLS.load(Relaxed), 0);
        drop(b);
        assert_eq!(REAP_ONE_CALLS.load(Relaxed), 1);
        slabs.sweep(|_| true);
        assert_eq!(REAP_MANY_CALLS.load(Relaxed), 1);

        // Losing creator race hands its redundant heap to `reap_raw`.
        let mut peer = None;
        let hit = slabs
            .allocate(PoolKind::Owned, ALIGN, cap, true, |_| true, |_| {
                peer = slabs.allocate(PoolKind::Owned, ALIGN, cap, true, |_| true, |_| Some(3));
                Some(4)
            })
            .unwrap();
        assert_eq!(REAP_RAW_CALLS.load(Relaxed), 1);
        drop((hit, peer));
        slabs.sweep(|_| true);
        assert_eq!(REAP_MANY_CALLS.load(Relaxed), 2);
    }

    #[test]
    fn zeros_queued_on_thread_tracks_only_reused_slots_on_current_thread() {
        let pending = Mutex::new(Vec::<(u64, u64)>::new());
        let waiting = AtomicBool::new(false);
        let before = zeros_queued_on_thread();
        queue_zero(&pending, &waiting, false, &0, ALIGN);
        assert_eq!(zeros_queued_on_thread(), before);
        queue_zero(&pending, &waiting, true, &ALIGN, ALIGN);
        assert_eq!(zeros_queued_on_thread(), before + 1);
        // Background thread queueing does not move this thread's counter.
        let bg_before = std::thread::spawn(move || {
            let pending_bg = Mutex::new(Vec::<(u64, u64)>::new());
            let waiting_bg = AtomicBool::new(false);
            let b0 = zeros_queued_on_thread();
            queue_zero(&pending_bg, &waiting_bg, true, &0, ALIGN);
            assert_eq!(zeros_queued_on_thread(), b0 + 1);
            b0
        })
        .join()
        .unwrap();
        assert_eq!(bg_before, 0);
        assert_eq!(zeros_queued_on_thread(), before + 1);
    }

    #[test]
    fn take_drained_retains_reusable_slab_one_sweep_and_detaches_exhausted() {
        let c = counts();
        let slabs = Mutex::new(Slabs::<u32> { counts: c, now: None });
        // Reusable slab gets one grace sweep when idle, then detaches on the second.
        let p = slabs.lock().unwrap().place(ALIGN, || Some(1)).placed.unwrap();
        drop(p);
        assert!(take_drained(&slabs, |_| true).is_none());
        assert_eq!(c.kept.load(Relaxed), HEAP);
        assert!(take_drained(&slabs, |_| true).is_some());
        assert_eq!(c.kept.load(Relaxed), 0);
        // Reusing a drained slab resets the grace flag.
        let p = slabs.lock().unwrap().place(ALIGN, || Some(2)).placed.unwrap();
        drop(p);
        assert!(take_drained(&slabs, |_| true).is_none());
        let p2 = slabs.lock().unwrap().place(ALIGN, || unreachable!()).placed.unwrap();
        drop(p2);
        assert!(take_drained(&slabs, |_| true).is_none());
        assert!(take_drained(&slabs, |_| false).is_none());
        assert!(take_drained(&slabs, |_| true).is_none());
        assert!(take_drained(&slabs, |_| true).is_some());
        // Exhausted slab detaches immediately on the first idle sweep.
        let mut alive = Vec::new();
        while slabs.lock().unwrap().now.as_ref().is_none_or(|n| fit(n.next, LARGEST).is_some()) {
            alive.push(slabs.lock().unwrap().place(LARGEST, || Some(3)).placed.unwrap().2);
        }
        assert!(take_drained(&slabs, |_| true).is_none());
        drop(alive);
        assert!(take_drained(&slabs, |_| true).is_some());
    }

    #[test]
    fn slab_hold_priority_and_64k_cbv_tail_alignment() {
        use crate::residency::Priority;
        assert_eq!(slab_hold_priority_for(None, true), Some(Priority::Elevated));
        assert_eq!(slab_hold_priority_for(None, false), None);
        assert_eq!(slab_hold_priority_for(Some("0"), true), None);
        assert_eq!(slab_hold_priority_for(Some("normal"), true), None);
        assert_eq!(slab_hold_priority_for(Some("low"), false), Some(Priority::Low));
        assert_eq!(slab_hold_priority_for(Some("high"), false), Some(Priority::Critical));
        assert_eq!(slab_hold_priority_for(Some("1"), false), Some(Priority::Elevated));
        // BC ownedslab uses 64 KiB ALIGN slots only (no page-slot sub-allocation), so
        // every slot leaves a full 64 KiB CBV window inside the heap (`85-vodka-slim fe6f2d4`).
        let (at, end) = fit_in(0, 1, HEAP_SMALL).unwrap();
        assert_eq!((at, end - at), (0, ALIGN));
        assert!(end <= HEAP_SMALL);
    }

    #[test]
    fn local_room_keeps_6_to_8gb_discrete_local_with_768_mib_headroom_and_50ms_tracking() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;

        // Eligible strictly on `<= 8.5 GiB` discrete GPUs; `> 8.5 GiB`, `0`, and UMA stay untouched.
        for budget in [5_226 * MIB, 6_771 * MIB, 7_400 * MIB, 8 * GIB, LOCAL_ROOM_MAX_VRAM] {
            assert!(LocalRoom::eligible(false, budget));
            assert!(!LocalRoom::eligible(true, budget));
        }
        for budget in [0, LOCAL_ROOM_MAX_VRAM + 1, 10 * GIB, 12 * GIB, 16 * GIB, 24 * GIB] {
            assert!(!LocalRoom::eligible(false, budget));
        }

        // Exact 768 MiB headroom boundary for `4 MiB` slabs on 6 GB and 8 GB budgets.
        for budget in [5_226 * MIB, 6_771 * MIB, 8 * GIB] {
            let mut lr = LocalRoom::new();
            assert!(!lr.fits(1_000, false, 0, 0, HEAP_SMALL), "uninitialized must fall back");
            assert!(lr.refresh_due(1_000, false, budget));
            let used_ok = budget - LOCAL_ROOM_MARGIN - HEAP_SMALL;
            lr.record(1_000, false, Some((used_ok, budget)), 0, 0);
            assert!(!lr.refresh_due(1_049, false, budget));
            assert!(lr.refresh_due(1_050, false, budget));
            assert!(lr.fits(1_000, false, 0, 0, HEAP_SMALL));
            assert!(lr.fits(1_050, false, 0, 0, HEAP_SMALL));
            assert!(!lr.fits(1_051, false, 0, 0, HEAP_SMALL), "sample past 50 ms is stale");

            lr.record(2_000, false, Some((used_ok + 1, budget)), 0, 0);
            assert!(!lr.fits(2_000, false, 0, 0, HEAP_SMALL), "1 byte short of 768 MiB must spill");
        }

        // Burst tracking within 50 ms counts recent allocs and ignores frees until next DXGI sample.
        let budget = 6_771 * MIB;
        let used = budget - 1_068 * MIB; // 300 MiB above the 768 MiB floor
        let before = 1_500 * MIB;
        let mut lr = LocalRoom::new();
        lr.record(5_000, false, Some((used, budget)), before, 0);
        let mut local = before;
        let mut stayed = 0u64;
        let mut spilled = 0u64;
        for _ in 0..(800 * MIB / HEAP_SMALL) {
            if lr.fits(5_010, false, local, 0, HEAP_SMALL) {
                local += HEAP_SMALL;
                stayed += HEAP_SMALL;
            } else {
                spilled += HEAP_SMALL;
            }
        }
        assert_eq!((stayed, spilled), (300 * MIB, 500 * MIB));
        assert!(lr.fits(5_010, false, before - 200 * MIB, 0, HEAP_SMALL));
        assert!(!lr.fits(5_010, false, before + 300 * MIB, 0, HEAP_SMALL));

        // Any WDDM eviction (`moved_off > 0`) or failed DXGI query immediately falls back.
        assert!(!lr.fits(5_010, false, before, 1, HEAP_SMALL));
        lr.record(6_000, false, Some((used, budget)), before, 64 * MIB);
        assert!(!lr.fits(6_000, false, before, 0, HEAP_SMALL));
        lr.record(7_000, false, None, before, 0);
        assert!(!lr.fits(7_000, false, before, 0, HEAP_SMALL));
        lr.record(8_000, false, Some((10 * GIB, 12 * GIB)), 0, 0);
        assert!(!lr.fits(8_000, false, 0, 0, HEAP_SMALL), "> 8.5 GiB stays untouched");

        assert!(!should_block_for_tight_over(false, false));
        assert!(!should_block_for_tight_over(false, true));
        assert!(!should_block_for_tight_over(true, true));
        assert!(should_block_for_tight_over(true, false));
    }

    #[test]
    fn local_room_monotonic_counter_does_not_credit_freed_slabs() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let budget = 8 * GIB;
        let used = budget - LOCAL_ROOM_MARGIN - HEAP_SMALL; // exactly 1 slab of headroom

        let mut lr = LocalRoom::new();
        let start_alloc = 1_000 * MIB;
        lr.record(10_000, false, Some((used, budget)), start_alloc, 0);
        // Slab A (4 MiB) is created and freed (queued on reaper, still counted by WDDM).
        // A monotonic counter advances to `start_alloc + 4 MiB` and never decrements,
        // so allocating slab B (4 MiB) within 50 ms is correctly refused.
        let after_alloc_and_free = start_alloc + HEAP_SMALL;
        assert!(
            !lr.fits(10_010, false, after_alloc_and_free, 0, HEAP_SMALL),
            "freed slab must not offset new allocation within 50 ms DXGI window"
        );
        // Once the next DXGI sample (>= 50 ms) reports the freed slab, headroom returns.
        lr.record(10_050, false, Some((used, budget)), after_alloc_and_free, 0);
        assert!(lr.fits(10_050, false, after_alloc_and_free, 0, HEAP_SMALL));
    }

    #[test]
    fn should_drop_slab_sync_bypasses_reaper_when_short() {
        assert!(!should_drop_slab_sync(false, false, false));
        assert!(should_drop_slab_sync(true, false, false));
        assert!(should_drop_slab_sync(false, true, false));
        assert!(should_drop_slab_sync(false, false, true));
        assert!(should_drop_slab_sync(true, true, true));
    }
}
