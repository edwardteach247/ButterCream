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

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, ID3D12Heap,
};

/// The bytes of a heap (discrete `>= 9 GiB` default: 16 MiB; UMA or `< 9 GiB` discrete: 4 MiB).
const HEAP: u64 = 16 << 20;
const HEAP_SMALL: u64 = 4 << 20;
/// Discrete VRAM budget threshold below which owned-copy slabs shrink to 4 MiB (`W6A-16`).
const SMALL_VRAM_UNDER: u64 = 9 << 30;
/// Transient window heap size (`RAVANA_WINDOWS_APART`, `46-ravana`): 4 MiB keeps
/// short-lived staging/transfer windows out of the long-lived 16 MiB buffer slabs.
const WINDOW_HEAP: u64 = 4 << 20;
const WINDOW_SLACK: u64 = 8 << 20;
/// Default PC heap size on `> 16 GiB` RAM vs `<= 16 GiB` RAM (`46-ravana`).
const PC_HEAP_LARGE: u64 = 64 << 20;
const PC_HEAP_SMALL: u64 = 32 << 20;
const SMALL_RAM_CEILING: u64 = 16 << 30;
/// The largest copy placed: one heap holds 16 of them at least.
const LARGEST: u64 = 1 << 20;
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

/// Whether transient short-lived window buffers use their own dedicated 4 MiB
/// slab pool (`RAVANA_WINDOWS_APART`, default ON unless `0`).
pub(crate) fn windows_apart_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_bool_default_on(std::env::var("RAVANA_WINDOWS_APART").ok().as_deref()))
}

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

/// The bytes of copies placed and alive, and of the heaps that hold them
/// (with the one placed in now).
#[derive(Default)]
struct Counts {
    live: AtomicU64,
    kept: AtomicU64,
}

static COUNTS: Counts = Counts {
    live: AtomicU64::new(0),
    kept: AtomicU64::new(0),
};

/// A heap's share of `Counts::kept`, given back when the last copy in it
/// and the heap's turn as the one placed in are over.
struct Book {
    counts: &'static Counts,
    heap_bytes: u64,
}

impl Drop for Book {
    fn drop(&mut self) {
        self.counts.kept.fetch_sub(self.heap_bytes, Relaxed);
    }
}

/// A copy's place: kept with the copy, it counts the copy's bytes as alive
/// and its heap as kept until the copy is let go.
pub(crate) struct Placed {
    book: Arc<Book>,
    bytes: u64,
}

impl Drop for Placed {
    fn drop(&mut self) {
        self.book.counts.live.fetch_sub(self.bytes, Relaxed);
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

/// The heap placed in now, and its next free offset.
struct Now<H> {
    heap: H,
    next: u64,
    book: Arc<Book>,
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
            counts.live.fetch_add(bytes, Relaxed);
            let placed = Placed {
                book: n.book.clone(),
                bytes,
            };
            out.placed = Some((n.heap.clone(), at, placed));
            return out;
        }
        // Hand back the outgoing heap to be dropped outside the lock (#6276).
        out.gone = self.now.take().map(|n| n.heap);
        let tight_over = crate::cardmem::tight_budget() && crate::cardmem::over_target();
        if tight_over
            || !may_grow_in(counts.live.load(Relaxed), counts.kept.load(Relaxed), bytes, heap_sz, slack_sz)
        {
            return out;
        }
        let Some(heap) = make() else { return out };
        let Some((at, end)) = fit_in(0, bytes, heap_sz) else { return out };
        counts.kept.fetch_add(heap_sz, Relaxed);
        let book = Arc::new(Book { counts, heap_bytes: heap_sz });
        counts.live.fetch_add(bytes, Relaxed);
        let placed = Placed {
            book: book.clone(),
            bytes,
        };
        self.now = Some(Now {
            heap: heap.clone(),
            next: end,
            book,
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
    if !enabled() || size == 0 || size > LARGEST {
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
            counts.live.fetch_add(bytes, Relaxed);
            let placed = Placed {
                book: n.book.clone(),
                bytes,
            };
            return Some((n.heap.clone(), at, placed));
        }
        let tight_over = crate::cardmem::tight_budget() && crate::cardmem::over_target();
        if tight_over
            || !may_grow_in(counts.live.load(Relaxed), counts.kept.load(Relaxed), bytes, heap_sz, slack_sz)
        {
            let gone = slabs.now.take().map(|n| n.heap);
            drop(slabs);
            drop(gone);
            return None;
        }
    }
    // Slow path: call `CreateHeap` OUTSIDE the pool lock!
    let new_heap = make_sized(heap_sz, label)?;
    let mut slabs = pool.lock().unwrap_or_else(|e| e.into_inner());
    let counts = slabs.counts;
    // Re-check in case a peer already installed a fresh slab while we were in CreateHeap.
    if let Some(n) = slabs.now.as_mut()
        && let Some((at, end)) = fit_in(n.next, bytes, n.book.heap_bytes)
    {
        n.next = end;
        counts.live.fetch_add(bytes, Relaxed);
        let placed = Placed {
            book: n.book.clone(),
            bytes,
        };
        let res = (n.heap.clone(), at, placed);
        drop(slabs);
        drop(new_heap);
        return Some(res);
    }
    let gone = slabs.now.take().map(|n| n.heap);
    let Some((at, end)) = fit_in(0, bytes, heap_sz) else {
        drop(slabs);
        drop(gone);
        drop(new_heap);
        return None;
    };
    counts.kept.fetch_add(heap_sz, Relaxed);
    let book = Arc::new(Book { counts, heap_bytes: heap_sz });
    counts.live.fetch_add(bytes, Relaxed);
    let placed = Placed {
        book: book.clone(),
        bytes,
    };
    slabs.now = Some(Now {
        heap: new_heap.clone(),
        next: end,
        book,
    });
    drop(slabs);
    drop(gone);
    Some((new_heap, at, placed))
}

fn make_sized(heap_sz: u64, label: &'static str) -> Option<ID3D12Heap> {
    let host = crate::host::host()?;
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: heap_sz,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.as_ref().ok().and(heap) else {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(error = ?made.err(), "host copies: no heap to place them in: each is made on its own (said once)")
        });
        return None;
    };
    crate::hostmem::heap(crate::hostmem::Pool::Copies, &heap);
    crate::host::name(&heap, || format!("{label} ({} MiB slab)", heap_sz >> 20));
    tracing::debug!(
        live_mb = COUNTS.live.load(Relaxed) >> 20,
        kept_mb = (COUNTS.kept.load(Relaxed) + heap_sz) >> 20,
        window_kept_mb = WINDOW_COUNTS.kept.load(Relaxed) >> 20,
        slab_mb = heap_sz >> 20,
        label,
        "host copies: heap made for copies of memory the GPU owns"
    );
    Some(heap)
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
}
